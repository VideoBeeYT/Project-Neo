// Project Neo: Volta (sm_70) dense Q8L prompt GEMM, adapted from Basalt-volta's volta_q8_hmma_kernel.
// 128 rows x 128 tokens tile, 8 warps, K stages of 64 through two shared buffers, exact int8 codes widened
// to FP16 in shared, FP32 accumulators with a fresh zero-start HMMA accumulator per 32-value block and
// fp32 scale fold. Neo Q8L weights (256 int8 + 8 fp16 scales per 272 B) and Neo's scaled FP16 activations
// (sinv per 256 values) are used directly; activation values are NOT quantized to int8.
#pragma once
#include <algorithm>
#include <cuda_fp16.h>
#include <cmath>

namespace neo {
namespace q8h {

constexpr int BR = 128, BT = 128, BK = 64, NT = 256;
constexpr int LD = 2 * BK + 16;                    // FP16 rows: 128 B + 16 B padding
constexpr int STAGE = (BR + BT) * LD;              // 36,864 B
constexpr int SC = 2 * (BR + BT) * 4;              // one stage's FP32 scales
constexpr int OLD = BR + 4;                        // epilogue tile [token][row]
constexpr int SMEM = 2 * STAGE + 2 * SC;           // 77,824 B (opt-in on V100)

struct Args {
    const uint8_t* W;      // Q8L rows: K/256 blocks of (256 int8 + 8 fp16 scales)
    size_t rb;             // W.row_bytes
    const __half* xh;      // [tokens][K] scaled FP16 activations
    const float* sinv;     // [tokens][K/256] activation inverse scales
    float* Y;              // [tokens][ldy], token-major
    int ldy, M, K;
    const GTile* tiles;    // device dense token tiles
    const int* ntiles;     // device tile count
    int max_tiles;         // host grid token tiles
    int mode;              // 0 store, otherwise add
    int group;             // token tiles per raster group
};

// four int8 codes as two FP16 pairs (values 0-1 and 2-3), exactly q - 128
__device__ __forceinline__ void i8x4(unsigned w, unsigned& lo, unsigned& hi) {
    const unsigned u = w ^ 0x80808080u;
    lo = __byte_perm(u, 0x64646464u, 0x5140);
    hi = __byte_perm(u, 0x64646464u, 0x5342);
    asm("sub.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
}

__device__ __forceinline__ void st16(unsigned char* d, uint4 v) {
    uint4 lo, hi;
    i8x4(v.x, lo.x, lo.y);
    i8x4(v.y, lo.z, lo.w);
    i8x4(v.z, hi.x, hi.y);
    i8x4(v.w, hi.z, hi.w);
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

__global__ void __launch_bounds__(NT, 1) kernel(const Args p) {
    extern __shared__ __align__(16) unsigned char qsm[];
    float* const ssc = reinterpret_cast<float*>(qsm + 2 * STAGE);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // raster: p.group token tiles, their row tiles in turn, the token tiles fastest inside a group
    const int row_tiles = (p.M + BR - 1) / BR;
    const int id = blockIdx.x, span = p.group * row_tiles;
    const int gr = id / span, in = id - gr * span;
    const int gn = min(p.group, p.max_tiles - gr * p.group);
    const int rt = in / gn;
    const int tt = gr * p.group + (in - rt * gn);
    if (rt >= row_tiles || tt >= p.max_tiles || tt >= *p.ntiles) return;
    const GTile tl = p.tiles[tt];
    const int row0 = rt * BR, tok0 = tl.start, ntok = tl.cnt;
    if (ntok <= 0) return;
    const int K = p.K;
    const int nk = K / BK;

    const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
    const int wr = warp & 1, wt = warp >> 1;
    const int fa = (wr * 64 + hf * 8 + (qp & 1) * 4 + li) * LD;
    const int fb = (BR + wt * 32 + hf * 8 + (qp >> 1) * 4 + li) * LD;
    // C fragment: rows wr*64 + 16g + cr + (x&2), tokens wt*32 + 16h + ct + (x&1) + 8*(x>>2)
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
        uint4 a[2][2];  // 16 fp16 values = 32 B per h
        float sa, sw;
    };
    const int sb = tid >> 7, sx = tid & 127;
    const auto load = [&](Ld& L, int kt) {
        const int k0 = kt * BK;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int it = tid + h * NT, r = it >> 2, c = (it & 3) * 16;
            const int k = k0 + c;
            const int lr = row0 + r;
            if (lr < p.M) {
                const uint8_t* q = p.W + (size_t)lr * p.rb + (size_t)(k >> 8) * 272 + (k & 255);
                L.w[h] = __ldg(reinterpret_cast<const uint4*>(q));
            } else {
                L.w[h] = make_uint4(0, 0, 0, 0);
            }
            if (r < ntok) {
                const __half* xr = p.xh + (size_t)(tok0 + r) * K + k;
                L.a[h][0] = __ldg(reinterpret_cast<const uint4*>(xr));
                L.a[h][1] = __ldg(reinterpret_cast<const uint4*>(xr + 8));
            } else {
                L.a[h][0] = L.a[h][1] = make_uint4(0, 0, 0, 0);
            }
        }
        L.sa = sx < ntok ? __ldg(p.sinv + (size_t)(tok0 + sx) * (K / 256) + (k0 >> 8)) : 0.f;
        const int lr = row0 + sx;
        if (lr < p.M) {
            const int k = k0 + sb * 32;
            const uint8_t* q = p.W + (size_t)lr * p.rb + (size_t)(k >> 8) * 272;
            L.sw = __half2float(__ldg(reinterpret_cast<const __half*>(q + 256 + 2 * ((k & 255) >> 5))));
        } else {
            L.sw = 0.f;
        }
    };
    const auto store = [&](const Ld& L, int b) {
        unsigned char* s = qsm + b * STAGE;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int it = tid + h * NT, r = it >> 2, c = (it & 3) * 16;
            // weights: even row 128 is weights, odd area after BR is activations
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
                        if (k8 == 0)
                            mma0(accf[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
                        else
                            mma(accf[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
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

    // epilogue through shared memory [token][row], then two row stores per thread
    float* t32 = reinterpret_cast<float*>(qsm);
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x)
                t32[(ct + 16 * h + (x & 1) + 8 * (x >> 2)) * OLD + cr + 16 * g + (x & 2)] = acc[g][h][x];
    __syncthreads();
    const int rp = (tid & 63) * 2, r = row0 + rp;
    if (r >= p.M) return;
#pragma unroll 4
    for (int t = tid >> 6; t < BT; t += NT / 64) {
        if (t >= ntok) break;
        const int tk = tok0 + t;
        const float2 v = *reinterpret_cast<const float2*>(t32 + t * OLD + rp);
        float2* o = reinterpret_cast<float2*>(p.Y + (size_t)tk * p.ldy + r);
        if (p.mode) {
            const float2 q = *o;
            *o = make_float2(q.x + v.x, q.y + v.y);
        } else {
            *o = v;
        }
    }
}

inline bool launch(const DW& W, const __half* xh, const float* sinv, float* Y, int ldy, const GTile* tiles, const int* ntiles,
                   int max_tiles, int mode, cudaStream_t st) {
    if (!xh || !sinv || !tiles || max_tiles <= 0) return false;
    if (W.K < 256 || (W.K & 255) || W.M <= 0 || (W.M & 127)) return false;
    const int row_tiles = W.M / BR;
    int dev = 0;
    cudaGetDevice(&dev);
    static bool attr[64] = {};
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return false;
        attr[dev] = true;
    }
    Args p{};
    p.W = W.d;
    p.rb = W.row_bytes;
    p.xh = xh;
    p.sinv = sinv;
    p.Y = Y;
    p.ldy = ldy;
    p.M = (int)W.M;
    p.K = (int)W.K;
    p.tiles = tiles;
    p.ntiles = ntiles;
    p.max_tiles = max_tiles;
    p.mode = mode;
    p.group = std::min(8, max_tiles);
    const unsigned grid = (unsigned)(max_tiles * row_tiles);
    kernel<<<grid, NT, SMEM, st>>>(p);
    return true;
}

}  // namespace q8h
}  // namespace neo
