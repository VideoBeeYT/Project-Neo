// Project Neo: Volta (sm_70) HMMA prompt attention, sparse cell lists + int8 KV cache.
// attn_tc2: shared-staging rewrite of attn_tc.cuh (same math, same `part` layout, same numeric order).
//
// Differences from attn_tc.cuh:
//  - Each warp stages its 32-key K (then V) tile into a private shared raw-row buffer [32][272 B]
//    with coalesced 16-byte loads across the warp (17 uint4 per lane, rows fetched whole) instead
//    of per-lane 16-bit scattered __ldg loads in tc_load8 / the PV loop.
//  - QK reads the staged rows from shared (funnel-shifted aligned 32-bit loads, still exact int8
//    values decoded to f16, per-block fp32 scale), PV reads staged V rows from shared.
//  - Same HMMA fragment maps, same QK/PV product order, same online softmax and P layout.
//    Only the K/V load path changes; outputs are bit-identical to attn_tc when QLO is equal.
// sm_60: kernel body is empty; the host launcher falls back to qsa_attend_c on pre-Volta.
#pragma once
#include "kvs.h"
#include <cuda_fp16.h>

namespace neo {
namespace {

constexpr int TC2_HD = 256, TC2_N = 32, TC2_NW = 4, TC2_PLD = 40, TC2_RB = 272;

__device__ __forceinline__ float t2_sel(bool c, float a, float b) { return c ? a : b; }

__device__ __forceinline__ uint32_t t2_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// 4 int8 codes (bytes of w) -> two f16x2 registers, exact: (1024 + code + 128) - 1152
__device__ __forceinline__ void t2_dec4(uint32_t w, uint32_t& o0, uint32_t& o1) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t b0 = __byte_perm(u, 0x64646464u, 0x4140);
    const uint32_t b1 = __byte_perm(u, 0x64646464u, 0x4342);
    asm("sub.f16x2 %0, %1, %2;" : "=r"(o0) : "r"(b0), "r"(0x64806480u));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(o1) : "r"(b1), "r"(0x64806480u));
}

__device__ __forceinline__ uint32_t t2_hmul2(uint32_t a, uint32_t b) {
    uint32_t o;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(b));
    return o;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ void t2_mma_rc(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void t2_mma_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// 8 codes at qs[off..off+7] of block `blk`, from a staged 272-byte row in shared memory.
// The row layout is [half d][32 int8 qs] x 8; qs start at byte 34*blk + 2 (2-mod-4 aligned).
// Three aligned 32-bit shared reads are funnel-shifted when needed; no 16-bit loads.
__device__ __forceinline__ void t2_load8_sh(const uint8_t* row, int blk, int off, uint32_t out[4]) {
    const uintptr_t a = (uintptr_t)(row + blk * 34 + 2 + off);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a & ~(uintptr_t)3u);
    const uint32_t w0 = w[0], w1 = w[1];
    uint32_t a0, a1;
    if (a & 2u) {
        const uint32_t w2 = w[2];
        a0 = __funnelshift_r(w0, w1, 16);
        a1 = __funnelshift_r(w1, w2, 16);
    } else {
        a0 = w0;
        a1 = w1;
    }
    t2_dec4(a0, out[0], out[1]);
    t2_dec4(a1, out[2], out[3]);
}
#endif

// row address of cell p, head kvh of a card with NK cache heads (val 0 = K, 1 = V), int8 RB=272.
// Same addressing as attnc.cu's addr / attn_tc.cuh's tc_row (ring / cached block / staging row / flat).
template <bool S_, int NK>
__device__ __forceinline__ const uint8_t* t2_row(const KVView& kv, int p, int kvh, int val, int lob) {
    constexpr int RB = TC2_RB;
    const uint8_t* b = (const uint8_t*)(val ? kv.v : kv.k);
    long off;
    if (S_) {
        int m = p - lob;
        m = m >= kv.ring ? m - kv.ring : m;
        const int s = __ldg(kv.slot + (p >> 2));
        const bool ring = p >= kv.lo, stg = (s & KVS_STAGE) != 0;
        const int n = ring ? (m >> 2) : (s & ~KVS_STAGE);
        const uint8_t* e = stg ? (val ? kv.sv : kv.sk) : (val ? kv.cv : kv.ck);
        const int st = !ring && !stg ? (int)kv.cstep : NK * KVS_HEAD;
        b = ring ? b : e;
        off = (long)n * st + ((ring ? m : p) & 3) * (NK * RB);
    } else {
        off = (long)p * (NK * RB);
    }
    return b + off + kvh * RB;
}

template <bool S_, int NK, bool QLO>
__global__ void __launch_bounds__(TC2_NW * 32, 2)
k_qsa_attend_tc2(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                 const int* __restrict__ dpos, int T, int n_head, float scale,
                 const int* __restrict__ cells, const int* __restrict__ ncell, int lmax, int t1, int t2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int kvh = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int t = t1 + (int)blockIdx.z * TC2_NW + warp;
    if (t >= T || t >= t2) return;  // t2: DuoHalf/segmented token range
    __shared__ __align__(16) uint8_t raw[TC2_NW][TC2_N * TC2_RB + 16];  // per-warp staged K/V rows
    __shared__ __align__(16) uint16_t P[TC2_NW][8 * TC2_PLD];
    __shared__ __align__(8) float Alpha[TC2_NW][8];
    __shared__ const uint8_t* rowp[TC2_NW][TC2_N];

    const int nl = ncell ? ncell[t] : -1;
    const int* cl = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
    const int pos0 = *dpos;
    const int limit = nl >= 0 ? nl : pos0 + t + 1;
    const int chunk = (pos0 + max(T, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    const int lob = S_ ? kv.lo - kv.lo % kv.ring : 0;
    const int maxk = max(p1 - 1, 0);

    auto cell_pos = [&](int k) -> int {
        if (nl >= 0) return __ldg(cl + min(max(k, 0), maxk));
        return min(max(k, 0), maxk);
    };

    const int b0 = lane & 1, b1 = (lane >> 1) & 1, b2 = (lane >> 2) & 1, b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
    const int pos = (lane & 3) + 4 * b4;  // lane row/col index 0..7
    const int qp = (lane >> 2) & 3;       // quadpair: dims 64 qp .. +63
    const int rA = b0 | (b4 << 2);        // output rows of this lane: rA and rA + 2
    const int rB = rA + 2;

    // Q fragments: this lane's head pos, dims 64 qp + 8 j .. +7, f16 hi (+ lo)
    uint4 qb[8], qbl[8];
    {
        const float* qp0 = q + (((size_t)t * n_head + kvh * 8 + pos) * TC2_HD) + 64 * qp;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 x = __ldg((const float4*)(qp0 + 8 * j));
            const float4 y = __ldg((const float4*)(qp0 + 8 * j + 4));
            qb[j] = make_uint4(t2_pack_h2(x.x, x.y), t2_pack_h2(x.z, x.w), t2_pack_h2(y.x, y.y), t2_pack_h2(y.z, y.w));
            if constexpr (QLO) {
                __half2 h0 = __floats2half2_rn(x.x, x.y), h1 = __floats2half2_rn(x.z, x.w);
                __half2 h2 = __floats2half2_rn(y.x, y.y), h3 = __floats2half2_rn(y.z, y.w);
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
                qbl[j] = make_uint4(t2_pack_h2(x.x - f0.x, x.y - f0.y), t2_pack_h2(x.z - f1.x, x.w - f1.y),
                                    t2_pack_h2(y.x - f2.x, y.y - f2.y), t2_pack_h2(y.z - f3.x, y.w - f3.y));
            }
        }
    }

    // PV accumulators: acc[m][e][i] -> head ((i&2)|b0|4*b4), dim 64 qp + 8 m + 4 e + (c&3) + 32 (c>>2)
    float acc[4][2][8];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[m][e][i] = 0.f;
    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, sum[4] = {0.f, 0.f, 0.f, 0.f};
    uint16_t* pw = P[warp];
    uint8_t* rw = raw[warp];

    // Stage one 32-row K (val=0) or V (val=1) tile into this warp's shared raw buffer.
    // Each row is 17 contiguous aligned uint4 (272 bytes: 8 x (half scale + 32 int8)).
    // Consecutive lanes take consecutive 16-byte chunks: ~17 lanes per row, fully coalesced.
    auto stage = [&](int s0, int val) {
        rowp[warp][lane] = t2_row<S_, NK>(kv, cell_pos(s0 + lane), kvh, val, lob);
        __syncwarp();
#pragma unroll
        for (int it = 0; it < 17; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx / 17;
            const int u = idx - r * 17;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(rowp[warp][r]) + u);
            *reinterpret_cast<uint4*>(rw + r * TC2_RB + u * 16) = v;
        }
        __syncwarp();
    };

    for (int s0 = p0; s0 < p1; s0 += TC2_N) {
        const int ns = min(TC2_N, p1 - s0);
        stage(s0, 0);
        // ---- QK: 4 key groups of 8 keys, exact int8 K codes in f16, block scale in fp32 ----
        float tot[4][8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t* krow = rw + (g * 8 + pos) * TC2_RB;
            const uint8_t* krowA = rw + (g * 8 + rA) * TC2_RB;
            const uint8_t* krowB = rw + (g * 8 + rB) * TC2_RB;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int b = 2 * qp + e;
                float cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * e + jj;
                    uint32_t kc[4];
                    t2_load8_sh(krow, b, 8 * jj, kc);
                    t2_mma_rc(cur, kc[0], kc[1], qb[j].x, qb[j].y);
                    t2_mma_rc(cur, kc[2], kc[3], qb[j].z, qb[j].w);
                    if constexpr (QLO) {
                        t2_mma_rc(cur, kc[0], kc[1], qbl[j].x, qbl[j].y);
                        t2_mma_rc(cur, kc[2], kc[3], qbl[j].z, qbl[j].w);
                    }
                }
                const float dA = __half2float(__ushort_as_half(*(const uint16_t*)(krowA + 34 * b)));
                const float dB = __half2float(__ushort_as_half(*(const uint16_t*)(krowB + 34 * b)));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dd = (i & 2) ? dB : dA;
                    if (e == 0) tot[g][i] = cur[i] * dd;
                    else tot[g][i] = fmaf(cur[i], dd, tot[g][i]);
                }
            }
        }
        __syncwarp();
        // reduce the 4 quadpairs into one key group per lane (N = 32 path of basalt's QSA union HMMA)
        float r1[2][8];
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float send = t2_sel(b2, tot[k][i], tot[k + 2][i]);
                const float keep = t2_sel(b2, tot[k + 2][i], tot[k][i]);
                r1[k][i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
            }
        float scv[8];
        const int gkey = 2 * b2 + b3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float send = t2_sel(b3, r1[0][i], r1[1][i]);
            const float keep = t2_sel(b3, r1[1][i], r1[0][i]);
            float x = keep + __shfl_xor_sync(0xffffffffu, send, 8);
            const int r = ((i & 2) | b0 | (b4 << 2));
            if (gkey * 8 + r >= ns) x = -INFINITY;
            scv[i] = x == -INFINITY ? -INFINITY : x * scale;
        }
        // ---- online softmax over this 32-key stage ----
        float alpha[4];
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            const int i0 = (hs & 1) + 4 * (hs >> 1);
            float m = fmaxf(scv[i0], scv[i0 + 2]);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
            const float prev = mx[hs];
            const float mn = fmaxf(prev, m);
            alpha[hs] = prev == -INFINITY ? (mn == -INFINITY ? 1.f : 0.f) : expf(prev - mn);
            mx[hs] = mn;
        }
        float ts[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hs = (i & 1) + 2 * (i >> 2);
            const float pr = scv[i] == -INFINITY ? 0.f : expf(scv[i] - mx[hs]);
            ts[hs] += pr;
            const int r = gkey * 8 + ((i & 2) | b0 | (b4 << 2));
            const int h = (i & 1) + 2 * b1 + 4 * (i >> 2);
            pw[h * TC2_PLD + r] = __half_as_ushort(__float2half_rn(pr));
        }
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) sum[hs] = fmaf(sum[hs], alpha[hs], ts[hs]);
        if ((lane & ~2) == 0) {
#pragma unroll
            for (int hs = 0; hs < 4; ++hs) Alpha[warp][(hs & 1) + 2 * b1 + 4 * (hs >> 1)] = alpha[hs];
        }
        __syncwarp();
        {
            const float aa = Alpha[warp][b0 + 4 * b4], ab = Alpha[warp][2 + b0 + 4 * b4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[m][e][i] *= (i & 2) ? ab : aa;
        }
        // ---- stage V into the same per-warp raw buffer (K no longer needed) ----
        stage(s0, 1);
        // ---- PV: P (heads x keys, f16) x V (keys x dims, q8_0 decoded+scaled f16) ----
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const uint4 pa = *reinterpret_cast<const uint4*>(pw + pos * TC2_PLD + 8 * kp);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint32_t a0 = hf ? pa.z : pa.x, a1 = hf ? pa.w : pa.y;
                const int r = 8 * kp + 4 * hf + (lane & 3);
                const uint8_t* vrow = rw + r * TC2_RB;
                const int b = 2 * qp + b4;
                const __half dh = __ushort_as_half(*(const uint16_t*)(vrow + 34 * b));
                __half2 d2h = __halves2half2(dh, dh);
                const uint32_t d2 = *reinterpret_cast<uint32_t*>(&d2h);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t vc[4];
                    t2_load8_sh(vrow, b, 8 * m, vc);
                    const uint4 vv = make_uint4(t2_hmul2(vc[0], d2), t2_hmul2(vc[1], d2), t2_hmul2(vc[2], d2), t2_hmul2(vc[3], d2));
                    t2_mma_rr(acc[m][0], a0, a1, vv.x, vv.y);
                    t2_mma_rr(acc[m][1], a0, a1, vv.z, vv.w);
                }
            }
        }
        __syncwarp();
    }

    // ---- write part[t][kvh*8 + h][c]: [m, l, acc[256]] ----
    const int nch = gridDim.y;
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int cc = 2 * b1 + 4 * (i >> 2);
                const int h = kvh * 8 + ((i & 2) | b0 | (b4 << 2));
                const int d = 64 * qp + 8 * m + 4 * e + (cc & 3) + 32 * (cc >> 2);
                float* o = part + (((size_t)t * n_head + h) * nch + c) * (TC2_HD + 2);
                o[2 + d] = acc[m][e][i];
                o[3 + d] = acc[m][e][i + 1];
            }
    float l[4];
#pragma unroll
    for (int hs = 0; hs < 4; ++hs) {
        l[hs] = sum[hs];
        l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 1);
        l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 4);
        l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 8);
        l[hs] += __shfl_xor_sync(0xffffffffu, l[hs], 16);
    }
    if ((lane & ~2) == 0) {
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            const int h = kvh * 8 + ((hs & 1) + 2 * b1 + 4 * (hs >> 1));
            float* o = part + (((size_t)t * n_head + h) * nch + c) * (TC2_HD + 2);
            o[0] = mx[hs];
            o[1] = l[hs];
        }
    }
#endif
}

}  // namespace
}  // namespace neo
