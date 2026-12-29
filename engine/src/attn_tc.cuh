// Project Neo: Volta (sm_70) HMMA prompt attention, sparse cell lists + int8 KV cache.
//
// k_qsa_attend_tc: one warp per (token, KV head, chunk), 4 warps per CTA (each warp its own token).
// 8 query heads of one KV head (G=8, head_dim=256) are all held by the warp:
//   QK: mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32, A = 8 key rows, B = 8 query heads.
//       K is decoded from q8_0 blocks to EXACT int8 values in f16 (no scale rounding); each 32-dim
//       block's scale is applied in fp32 after the 4 k4 steps of that block; Q = q_hi + q_lo (two
//       f16s, template QLO) is used against the exact K codes, so scores are near fp32-exact.
//   PV: mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32, A = P (8 heads x 4 keys, f16),
//       B = V (4 keys x 8 dims, f16 decoded + scaled per q8_0 block, as attnc/basalt).
// Output: the same `part` layout as qsa_attend_c/k_qsa_attend_s (m, l, acc[256] per
// (t, head, chunk), merged by k_qsa_combine), natural-log softmax statistics.
//
// This header is included by attnc.cu only. sm_60 compilation sees an empty kernel; the host
// launcher falls back to qsa_attend_c on non-sm_70 devices.
#pragma once
#include "kvs.h"
#include <cuda_fp16.h>

namespace neo {
namespace {

constexpr int TC_HD = 256, TC_N = 32, TC_NW = 4, TC_PLD = 40;  // 32 keys/stage, 4 warps/CTA

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ void tc_mma_rc(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_mma_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ float tc_sel(bool c, float a, float b) { return c ? a : b; }

__device__ __forceinline__ uint32_t tc_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// 4 int8 codes (bytes of w) -> two f16x2 registers, exact: (1024 + code + 128) - 1152
__device__ __forceinline__ void tc_dec4(uint32_t w, uint32_t& o0, uint32_t& o1) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t b0 = __byte_perm(u, 0x64646464u, 0x4140);
    const uint32_t b1 = __byte_perm(u, 0x64646464u, 0x4342);
    asm("sub.f16x2 %0, %1, %2;" : "=r"(o0) : "r"(b0), "r"(0x64806480u));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(o1) : "r"(b1), "r"(0x64806480u));
}

// signed int8 code -> f16 (not scaled), exact
__device__ __forceinline__ uint32_t tc_hmul2(uint32_t a, uint32_t b) {
    uint32_t o;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(b));
    return o;
}

// q8_0 row: 8 blocks of (half d, 32 int8). Same 34-byte layout as block_q8_0.
struct TcQ8 {
    uint16_t d;
    int8_t qs[32];
};

// 8 codes at qs[off..off+7] of block `blk` -> 4 f16x2 (exact int8 values in f16)
__device__ __forceinline__ void tc_load8(const TcQ8* row, int blk, int off, uint32_t out[4]) {
    const uint16_t* w = (const uint16_t*)(row[blk].qs + off);
    const uint32_t a = (uint32_t)__ldg(w) | ((uint32_t)__ldg(w + 1) << 16);
    const uint32_t b = (uint32_t)__ldg(w + 2) | ((uint32_t)__ldg(w + 3) << 16);
    tc_dec4(a, out[0], out[1]);
    tc_dec4(b, out[2], out[3]);
}

// row address of cell p, head kvh of a card with NK cache heads (val 0 = K, 1 = V), int8 RB=272.
// Same addressing as attnc.cu's addr (ring / cached block / staging row / flat).
template <bool S_, int NK>
__device__ __forceinline__ const TcQ8* tc_row(const KVView& kv, int p, int kvh, int val, int lob) {
    constexpr int RB = 272;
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
    return (const TcQ8*)(b + off + kvh * RB);
}

template <bool S_, int NK, bool QLO>
__global__ void __launch_bounds__(TC_NW * 32, 2)
k_qsa_attend_tc(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                const int* __restrict__ dpos, int T, int n_head, float scale,
                const int* __restrict__ cells, const int* __restrict__ ncell, int lmax, int t1, int t2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int kvh = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int t = t1 + (int)blockIdx.z * TC_NW + warp;
    if (t >= T || t >= t2) return;  // t2: DuoHalf/segmented token range
    __shared__ __align__(16) uint16_t P[TC_NW][8 * TC_PLD];
    __shared__ float Alpha[TC_NW][8];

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
        const float* qp0 = q + (((size_t)t * n_head + kvh * 8 + pos) * TC_HD) + 64 * qp;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 x = __ldg((const float4*)(qp0 + 8 * j));
            const float4 y = __ldg((const float4*)(qp0 + 8 * j + 4));
            qb[j] = make_uint4(tc_pack_h2(x.x, x.y), tc_pack_h2(x.z, x.w), tc_pack_h2(y.x, y.y), tc_pack_h2(y.z, y.w));
            if constexpr (QLO) {
                __half2 h0 = __floats2half2_rn(x.x, x.y), h1 = __floats2half2_rn(x.z, x.w);
                __half2 h2 = __floats2half2_rn(y.x, y.y), h3 = __floats2half2_rn(y.z, y.w);
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
                qbl[j] = make_uint4(tc_pack_h2(x.x - f0.x, x.y - f0.y), tc_pack_h2(x.z - f1.x, x.w - f1.y),
                                    tc_pack_h2(y.x - f2.x, y.y - f2.y), tc_pack_h2(y.z - f3.x, y.w - f3.y));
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

    for (int s0 = p0; s0 < p1; s0 += TC_N) {
        const int ns = min(TC_N, p1 - s0);
        // ---- QK: 4 key groups of 8 keys, exact int8 K codes in f16, block scale in fp32 ----
        float tot[4][8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int kp = min(s0 + g * 8 + pos, maxk);
            const TcQ8* kr = tc_row<S_, NK>(kv, cell_pos(kp), kvh, 0, lob);
            const TcQ8* ka = tc_row<S_, NK>(kv, cell_pos(min(s0 + g * 8 + rA, maxk)), kvh, 0, lob);
            const TcQ8* kb = tc_row<S_, NK>(kv, cell_pos(min(s0 + g * 8 + rB, maxk)), kvh, 0, lob);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int b = 2 * qp + e;
                float cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * e + jj;
                    uint32_t kc[4];
                    tc_load8(kr, b, 8 * jj, kc);
                    tc_mma_rc(cur, kc[0], kc[1], qb[j].x, qb[j].y);
                    tc_mma_rc(cur, kc[2], kc[3], qb[j].z, qb[j].w);
                    if constexpr (QLO) {
                        tc_mma_rc(cur, kc[0], kc[1], qbl[j].x, qbl[j].y);
                        tc_mma_rc(cur, kc[2], kc[3], qbl[j].z, qbl[j].w);
                    }
                }
                const float dA = __half2float(__ushort_as_half(ka[b].d));
                const float dB = __half2float(__ushort_as_half(kb[b].d));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dd = (i & 2) ? dB : dA;
                    if (e == 0) tot[g][i] = cur[i] * dd;
                    else tot[g][i] = fmaf(cur[i], dd, tot[g][i]);
                }
            }
        }
        // reduce the 4 quadpairs into one key group per lane (N = 32 path of basalt's QSA union HMMA)
        float r1[2][8];
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float send = tc_sel(b2, tot[k][i], tot[k + 2][i]);
                const float keep = tc_sel(b2, tot[k + 2][i], tot[k][i]);
                r1[k][i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
            }
        float scv[8];
        const int gkey = 2 * b2 + b3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float send = tc_sel(b3, r1[0][i], r1[1][i]);
            const float keep = tc_sel(b3, r1[1][i], r1[0][i]);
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
            pw[h * TC_PLD + r] = __half_as_ushort(__float2half_rn(pr));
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
        // ---- PV: P (heads x keys, f16) x V (keys x dims, q8_0 decoded+scaled f16) ----
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const uint4 pa = *reinterpret_cast<const uint4*>(pw + pos * TC_PLD + 8 * kp);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint32_t a0 = hf ? pa.z : pa.x, a1 = hf ? pa.w : pa.y;
                const int r = 8 * kp + 4 * hf + (lane & 3);
                const TcQ8* vr = tc_row<S_, NK>(kv, cell_pos(min(s0 + r, maxk)), kvh, 1, lob);
                const int b = 2 * qp + b4;
                const __half dh = __ushort_as_half(vr[b].d);
                __half2 d2h = __halves2half2(dh, dh);
                const uint32_t d2 = *reinterpret_cast<uint32_t*>(&d2h);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t vc[4];
                    tc_load8(vr, b, 8 * m, vc);
                    const uint4 vv = make_uint4(tc_hmul2(vc[0], d2), tc_hmul2(vc[1], d2), tc_hmul2(vc[2], d2), tc_hmul2(vc[3], d2));
                    tc_mma_rr(acc[m][0], a0, a1, vv.x, vv.y);
                    tc_mma_rr(acc[m][1], a0, a1, vv.z, vv.w);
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
                float* o = part + (((size_t)t * n_head + h) * nch + c) * (TC_HD + 2);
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
            float* o = part + (((size_t)t * n_head + h) * nch + c) * (TC_HD + 2);
            o[0] = mx[hs];
            o[1] = l[hs];
        }
    }
#endif
}

}  // namespace
}  // namespace neo
