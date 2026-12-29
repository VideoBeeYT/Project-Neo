// hcupmix8.cuh - Project Neo V100/ml_70 patch, agent_densehc.
//
// Fused hyper-connection up-projection + mix for PROMPT windows (n >= 32) on Q8L weights:
// replaces, for the lean (NEO_HC_MIX_PREP) prompt path, the four steps
//     hc_lo(li)  ->  k_xprep(lo)  ->  Q8H up-GEMM (gate = lo @ Wup^T, 8192 x T fp32)  ->  hc_mix_prep(res, scales, nw, gate)
// with two launches:
//     k_lo16   : lo = silu(li * 0.25); writes scaled fp16 lo_xh + lo_sinv (bit-identical to k_xprep(hc_lo(li))) and inject
//     k_upmix  : 128-row (32 columns d x 4 streams) x 128-token tile HMMA (sm_70 mma.m8n8k4, same staging, same k order and
//                scale fold as q8h.cuh) whose epilogue keeps the 4x32 gate values in shared memory and directly computes
//                mixed[t][d] = 0.25 * sum_s fmaf(((res*scale)*nw), sigmoid(gate), acc)
//                = hc_mix_prep's exact arithmetic, WITHOUT ever writing or reading the [T, 8192] fp32 gate tensor.
// The fp16/xh prep of `mixed` is left to the existing k_xprep on the next GEMM (hc_mix_prep's xh/sinv/xs16 outputs are
// invalidated in the wrapper), so this header needs no Scratch knowledge.
//
// Gated by env NEO_HC_UPMIX8 (default 0) at the model call site / ops.cu wrapper. sm_60 compile-safe (empty kernel body).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace neo {
namespace hcup8 {

constexpr int E = 2048;           // n_embd
constexpr int BR = 128;           // weight rows per tile = 4 streams x 32 columns
constexpr int BD = 32;            // columns d per tile
constexpr int BT = 128;           // tokens per tile
constexpr int BK = 64;
constexpr int NT = 256;
constexpr int LD = 2 * BK + 16;   // fp16 row stride in shared (bytes: 144)
constexpr int STAGE = (BR + BT) * LD;
constexpr int SC = 2 * (BR + BT) * 4;
constexpr int SMEM = 2 * STAGE + 2 * SC;   // 77,824 B, same opt-in as q8h.cuh
constexpr int XEXP = 4;           // GH_XEXP with default NEO_GH_FLUSH=16 (gemmh.cuh)

__device__ __forceinline__ float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_max_(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// one warp per token: lo = silu(li*0.25) (hc_lo), scaled to fp16 as k_xprep would (max in [2^(XEXP-1), 2^XEXP)),
// plus inject = li[n_lo : n_lo+4] * 0.25 (hc_lo). 32 threads, grid = n.
__global__ void __launch_bounds__(32) k_lo16(const float* __restrict__ li, int ld, int nr, int n_lo, int has_inject,
                                             float* __restrict__ inject_out, __half* __restrict__ lo_xh,
                                             float* __restrict__ lo_sinv) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* row = li + (size_t)t * ld;
    const float4 a = __ldg(reinterpret_cast<const float4*>(row + 8 * lane));
    const float4 b = __ldg(reinterpret_cast<const float4*>(row + 8 * lane + 4));
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float x = v[e] * 0.25f;
        v[e] = x / (1.0f + expf(-x));  // silu(li * inv), ops.cu
    }
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(v[e]));
    mx = warp_max_(mx);
    int ex = 0;
    if (mx > 0.f && mx <= 3.0e38f) frexpf(mx, &ex);
    const int s = max(min(XEXP - ex, 60), -60);
    const float sc = ldexpf(1.f, s);
    __align__(16) __half h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) h[e] = __float2half_rn(v[e] * sc);
    *reinterpret_cast<uint4*>(lo_xh + (size_t)t * 256 + lane * 8) = *reinterpret_cast<const uint4*>(h);
    if (lane == 0) lo_sinv[t] = ldexpf(1.f, -s);
    if (has_inject && lane < 4 && n_lo + lane < nr) inject_out[t * 4 + lane] = __ldg(row + n_lo + lane) * 0.25f;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ void i8x4(unsigned w, unsigned& lo, unsigned& hi) {
    const unsigned u = w ^ 0x80808080u;
    lo = __byte_perm(u, 0x64646464u, 0x5140);
    hi = __byte_perm(u, 0x64646464u, 0x5342);
    asm("sub.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
}
__device__ __forceinline__ void st16(unsigned char* d, uint4 v) {
    uint4 lo, hi;
    i8x4(v.x, lo.x, lo.y); i8x4(v.y, lo.z, lo.w);
    i8x4(v.z, hi.x, hi.y); i8x4(v.w, hi.z, hi.w);
    reinterpret_cast<uint4*>(d)[0] = lo;
    reinterpret_cast<uint4*>(d)[1] = hi;
}
__device__ __forceinline__ void mma(float (&c)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma0(float (&c)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%12,%12,%12,%12,%12,%12,%12,%12};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}
#endif

struct Params {
    const uint8_t* W;      // Q8L Wup: 4*E rows, K=256, 272 B rows (256 int8 + 8 fp16 scales)
    size_t rb;             // 272
    const __half* xh;      // lo_xh [n][256]
    const float* sinv;     // lo_sinv [n]
    const float* res;      // [n][4][E]
    const float* scales;   // [n][4]  (lean xn)
    const float* nw;       // [4][E]  hc_norm weight
    float* mixed;          // [n][E]
    int n;
};

__global__ void __launch_bounds__(NT, 1) kernel(const Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    extern __shared__ __align__(16) unsigned char qsm[];
    float* const ssc = reinterpret_cast<float*>(qsm + 2 * STAGE);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rt = blockIdx.x;                 // 0..E/BD-1
    const int tok0 = blockIdx.y * BT;
    const int ntok = min(BT, p.n - tok0);
    if (ntok <= 0) return;
    const int d0 = rt * BD;
    const int K = 256, nk = K / BK;            // 4

    const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
    const int wr = warp & 1, wt = warp >> 1;
    const int fa = (wr * 64 + hf * 8 + (qp & 1) * 4 + li) * LD;
    const int fb = (BR + wt * 32 + hf * 8 + (qp >> 1) * 4 + li) * LD;
    const int cr = wr * 64 + hf * 8 + (qp & 1) * 4 + (lane & 1);
    const int ct = wt * 32 + (qp >> 1) * 4 + (lane & 2);

    float accf[4][2][8], acc[4][2][8];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[g][h][x] = 0.0f;

    struct Ld {
        uint4 w[2];
        uint4 a[2][2];
        float sa, sw;
    };
    const int sb = tid >> 7, sx = tid & 127;
    // tile row lr in [0,128): stream s = lr>>5, column d = d0 + (lr&31); global W row = s*E + d
    const auto load = [&](Ld& L, int kt) {
        const int k0 = kt * BK;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int it = tid + h * NT, r = it >> 2, c = (it & 3) * 16;
            const int k = k0 + c;
            const size_t grow = (size_t)((r >> 5) * E + d0 + (r & 31));
            const uint8_t* q = p.W + grow * p.rb + k;   // K=256: one 272 B block
            L.w[h] = __ldg(reinterpret_cast<const uint4*>(q));
            if (r < ntok) {
                const __half* xr = p.xh + (size_t)(tok0 + r) * K + k;
                L.a[h][0] = __ldg(reinterpret_cast<const uint4*>(xr));
                L.a[h][1] = __ldg(reinterpret_cast<const uint4*>(xr + 8));
            } else {
                L.a[h][0] = L.a[h][1] = make_uint4(0, 0, 0, 0);
            }
        }
        L.sa = sx < ntok ? __ldg(p.sinv + (tok0 + sx)) : 0.f;
        const int srow = sx >> 5, dcol = d0 + (sx & 31);
        const int k = k0 + sb * 32;
        const uint8_t* q = p.W + (size_t)(srow * E + dcol) * p.rb;
        L.sw = __half2float(__ldg(reinterpret_cast<const __half*>(q + 256 + 2 * (k >> 5))));
    };
    const auto store = [&](const Ld& L, int b) {
        unsigned char* s = qsm + b * STAGE;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int it = tid + h * NT, r = it >> 2, c = (it & 3) * 16;
            st16(s + r * LD + 2 * c, L.w[h]);
            unsigned char* xd = s + (BR + r) * LD + 2 * c;
            reinterpret_cast<uint4*>(xd)[0] = L.a[h][0];
            reinterpret_cast<uint4*>(xd)[1] = L.a[h][1];
        }
        float* sc = ssc + b * (2 * (BR + BT));
        sc[sb * BT + sx] = L.sa;
        sc[2 * BT + sb * BR + sx] = L.sw;
    };

    Ld L;
    const auto stage = [&](int kt) {
        if (kt + 1 < nk) load(L, kt + 1);
        const unsigned char* s = qsm + (kt & 1) * STAGE;
        const float* sc = ssc + (kt & 1) * (2 * (BR + BT));
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
            for (int k8 = 0; k8 < 4; ++k8) {
                const int kk = blk * 4 + k8;
                uint4 a[4], b[2];
#pragma unroll
                for (int g = 0; g < 4; ++g) a[g] = *reinterpret_cast<const uint4*>(s + fa + g * 16 * LD + 16 * kk);
#pragma unroll
                for (int h = 0; h < 2; ++h) b[h] = *reinterpret_cast<const uint4*>(s + fb + h * 16 * LD + 16 * kk);
#pragma unroll
                for (int g = 0; g < 4; ++g)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if (k8 == 0) mma0(accf[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
                        else mma(accf[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
                    }
#pragma unroll
                for (int g = 0; g < 4; ++g)
#pragma unroll
                    for (int h = 0; h < 2; ++h) mma(accf[g][h], a[g].z, a[g].w, b[h].z, b[h].w);
            }
            float da[2][4], dw[4][2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) da[h][j] = sc[blk * BT + ct + 16 * h + (j & 1) + 8 * (j >> 1)];
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int j = 0; j < 2; ++j) dw[g][j] = sc[2 * BT + blk * BR + cr + 16 * g + 2 * j];
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int x = 0; x < 8; ++x)
                        acc[g][h][x] = fmaf(accf[g][h][x], __fmul_rn(da[h][(x & 1) + 2 * (x >> 2)], dw[g][(x >> 1) & 1]),
                                            acc[g][h][x]);
        }
        if (kt + 1 < nk) store(L, (kt + 1) & 1);
        __syncthreads();
    };

    load(L, 0);
    store(L, 0);
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) stage(kt);
    __syncthreads();

    // gates into shared: gsm[stream][token][d_local], 4*128*32 floats = 64 KiB (overlays the stages)
    float* const gsm = reinterpret_cast<float*>(qsm);
    constexpr int STRIDE_S = BT * BD;
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                const int row = cr + 16 * g + (x & 2);
                const int tok = ct + 16 * h + (x & 1) + 8 * (x >> 2);
                gsm[(row >> 5) * STRIDE_S + tok * BD + (row & 31)] = acc[g][h][x];
            }
    __syncthreads();

    // mix: same arithmetic as k_hc_mix_prep (hc_mix_prep)
    for (int idx = tid; idx < ntok * BD; idx += NT) {
        const int t = idx >> 5, dl = idx & 31, d = d0 + dl;
        const int tt = tok0 + t;
        const float* rp = p.res + (size_t)tt * 4 * E + d;
        const float* sp = p.scales + (size_t)tt * 4;
        const float x0 = ((__ldg(rp + 0 * E) * __ldg(sp + 0)) * __ldg(p.nw + 0 * E + d));
        const float x1 = ((__ldg(rp + 1 * E) * __ldg(sp + 1)) * __ldg(p.nw + 1 * E + d));
        const float x2 = ((__ldg(rp + 2 * E) * __ldg(sp + 2)) * __ldg(p.nw + 2 * E + d));
        const float x3 = ((__ldg(rp + 3 * E) * __ldg(sp + 3)) * __ldg(p.nw + 3 * E + d));
        const float g0 = gsm[0 * STRIDE_S + t * BD + dl], g1 = gsm[1 * STRIDE_S + t * BD + dl];
        const float g2 = gsm[2 * STRIDE_S + t * BD + dl], g3 = gsm[3 * STRIDE_S + t * BD + dl];
        float acc = x0 * sigm_(g0);
        acc = fmaf(x1, sigm_(g1), acc);
        acc = fmaf(x2, sigm_(g2), acc);
        acc = fmaf(x3, sigm_(g3), acc);
        p.mixed[(size_t)tt * E + d] = acc * 0.25f;
    }
#endif
}

inline bool launch(const uint8_t* W, size_t rb, const float* li, int ld, int nr, int n_lo, bool has_inject,
                   const float* res, const float* scales, const float* nw, float* mixed, float* inject,
                   __half* lo_xh, float* lo_sinv, int n, int n_embd, cudaStream_t st) {
    if (!W || !li || !res || !scales || !nw || !mixed || !lo_xh || !lo_sinv) return false;
    if (n_embd != E || rb != 272 || n <= 0 || n_lo != 256 || ld < n_lo || (ld & 3)) return false;
    if (has_inject && (!inject || ld < n_lo + 4)) return false;
    static const bool on = [] { const char* e = std::getenv("NEO_HC_UPMIX8"); return e && e[0] == '1'; }();
    if (!on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static bool ok[64] = {}, attr[64] = {};
    if (!ok[dev]) {
        cudaDeviceProp pr;
        if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) return false;
        ok[dev] = pr.major >= 7;
    }
    if (!ok[dev]) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return false;
        attr[dev] = true;
    }
    k_lo16<<<(unsigned)n, 32, 0, st>>>(li, ld, nr, n_lo, has_inject ? 1 : 0, inject, lo_xh, lo_sinv);
    if (cudaGetLastError() != cudaSuccess) return false;
    Params p{};
    p.W = W; p.rb = rb; p.xh = lo_xh; p.sinv = lo_sinv; p.res = res; p.scales = scales; p.nw = nw; p.mixed = mixed; p.n = n;
    const int row_tiles = E / BD;                    // 64
    const int tok_tiles = (n + BT - 1) / BT;
    kernel<<<dim3(row_tiles, tok_tiles), NT, SMEM, st>>>(p);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace hcup8
}  // namespace neo
