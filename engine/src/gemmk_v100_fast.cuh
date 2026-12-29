// Project Neo: V100 (sm_70) routed-expert prompt GEMM for raw Q4_K / Q5_K / Q6_K - 512-thread variant.
//
// Same 256-row x 64-token tile, shared layout, fp16/fp32 arithmetic and flush order as k_gemmM (gemmm.cuh), so
// results are bit-identical to k_gemmM. Differences:
//  - 512 threads / 16 warps instead of 256 / 8 warps: 2x active warps per SM (1 CTA/SM on V100, smem ~51.2 KB).
//    Each warp computes a 32-row x 32-token slab (4 token tiles of 8) instead of 32x64, halving the per-thread
//    register tile (64 instead of 128 float accumulators + temporaries; target <=128 regs/thread).
//  - Two threads per weight row: each decodes one 16-value half of the 32-value stage from raw K-quant bytes
//    (as gemmk_kmma_v100.cuh), instead of one thread loading/decoding both halves with gc_load/ge_dec. This cuts
//    weight load/header traffic and decode instructions per thread.
//  - Eight threads per activation token row: each loads 4 fp16 values (8 B) per stage.
//  - Header/scales: only the 16-value scale/min this thread owns is loaded (no full 16 B header per stage for
//    Q4_K/Q5_K).
//
// Enable with NEO_KFAST=1 (default 0), tiles remain bt=64 (same tile builder as k_gemmM).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace neo {
namespace kfast_v100 {

constexpr int BM = 256;
constexpr int BT = 64;
constexpr int RB = 80;
constexpr int XO = BM * RB;               // 20480
constexpr int SB = (BM + BT) * RB;        // 25600; two buffers = 51200 B
constexpr int SMEM = 2 * SB;
constexpr int THREADS = 512;
constexpr int WARPS = 16;

__device__ __forceinline__ int mma_row_slot(int r) { return (r & ~0x0c) | ((r & 0x04) << 1) | ((r & 0x08) >> 1); }

__device__ __forceinline__ void mma884(float (&d)[8], const uint2 a, const uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%13,%14,%15,%16,%17,%18,%19};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]));
#else
    (void)d; (void)a; (void)b;
#endif
}

__device__ __forceinline__ uint2 c6_to_f16(const uint32_t c) {
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x4140), hi = __byte_perm(c, 0x64646464u, 0x4342);
    const half2 off = __halves2half2(__ushort_as_half(0x6420), __ushort_as_half(0x6420));  // 1056
    const half2 l = __hsub2(*(const half2*)&lo, off), h = __hsub2(*(const half2*)&hi, off);
    return make_uint2(*(const uint32_t*)&l, *(const uint32_t*)&h);
}

template <int T> __host__ __device__ constexpr int block_bytes() { return T == T_Q6_K ? 210 : T == T_Q5_K ? 176 : 144; }
template <int T> __host__ __device__ constexpr bool has_min() { return T == T_Q4_K || T == T_Q5_K; }

struct RawQ6 { uint32_t ql[5], qh[5]; uint32_t rsel, sc, d; };
struct RawQ5 { uint4 w, h; uint32_t sc, d; };
struct RawQ4 { uint4 w; uint32_t sc, d; };
template <int T> struct RawT;
template <> struct RawT<T_Q6_K> { using type = RawQ6; };
template <> struct RawT<T_Q5_K> { using type = RawQ5; };
template <> struct RawT<T_Q4_K> { using type = RawQ4; };

// This thread's 16-value half (wh = 0/1) of stage k (multiple of 32), raw K-quant bytes.
template <int T>
__device__ __forceinline__ void load_w(const uint8_t* __restrict__ rowptr, int k, int wh,
                                       typename RawT<T>::type& r) {
    if constexpr (T == T_Q6_K) {
        const int st = (k >> 5) & 7;
        const int ph = st & 1;
        const int nib = (st >> 1) & 1;
        const int n = (st >> 2) & 1;
        const uint8_t* const b = rowptr + (size_t)(k >> 8) * 210;
        const uintptr_t pl = (uintptr_t)(b + 64 * n + 32 * ph);
        const uintptr_t phh = (uintptr_t)(b + 128 + 32 * n);
        const uintptr_t off = (uintptr_t)(16 * wh);
        const uint32_t* const wl = (const uint32_t*)((pl & ~(uintptr_t)3) + off);
        const uint32_t* const whp = (const uint32_t*)((phh & ~(uintptr_t)3) + off);
#pragma unroll
        for (int i = 0; i < 5; ++i) { r.ql[i] = __ldg(wl + i); r.qh[i] = __ldg(whp + i); }
        r.rsel = (pl & 2) ? 0x5432u : 0x3210u;
        r.sc = __ldg(b + 192 + 8 * n + 4 * nib + 2 * ph + wh);
        r.d = __ldg((const uint16_t*)(b + 208));
    } else {
        constexpr int QB = block_bytes<T>();
        const int g = (k >> 6) & 3;
        const int ph = (k >> 5) & 1;
        const uint8_t* const b = rowptr + (size_t)(k >> 8) * QB;
        if constexpr (T == T_Q4_K) {
            const uint4* q = (const uint4*)(b + 16 + 32 * g);
            r.w = __ldg(q + wh);
        } else {
            const uint4* q = (const uint4*)(b + 48 + 32 * g);
            r.w = __ldg(q + wh);
            const uint4* h = (const uint4*)(b + 16);
            r.h = __ldg(h + wh);
        }
        const int j = 2 * g + ph;
        const uint8_t* const ub = b + (wh ? 8 : 4);
        if (j < 4) {
            r.sc = (uint32_t)(__ldg(ub + j) & 63);
        } else {
            const uint8_t ubyte = __ldg(ub + (j - 4));
            const uint8_t wbyte = __ldg(b + 12 + (j - 4));
            r.sc = (uint32_t)(((wbyte >> (4 * wh)) & 15) | (((ubyte >> 6) & 3) << 4));
        }
        r.d = __ldg((const uint16_t*)(b + (wh ? 2 : 0)));
    }
}

template <int T>
__device__ __forceinline__ void put_w(const typename RawT<T>::type& r, int k, int wh, char* __restrict__ dst,
                                      float* __restrict__ dst_d) {
    if constexpr (T == T_Q6_K) {
        const int st = (k >> 5) & 7;
        const int ph = st & 1;
        const int nib = (st >> 1) & 1;
        const int q = 2 * nib + ph;
        uint2 f[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t l = __byte_perm(r.ql[j], r.ql[j + 1], r.rsel);
            const uint32_t h = __byte_perm(r.qh[j], r.qh[j + 1], r.rsel);
            const uint32_t lq = (q & 2) ? ((l >> 4) & 0x0f0f0f0fu) : (l & 0x0f0f0f0fu);
            const uint32_t v = lq | (((h >> (2 * q)) << 4) & 0x30303030u);
            f[j] = c6_to_f16(v);
        }
        *(uint4*)dst = make_uint4(f[0].x, f[0].y, f[1].x, f[1].y);
        *(uint4*)(dst + 16) = make_uint4(f[2].x, f[2].y, f[3].x, f[3].y);
        *dst_d = __half2float(__ushort_as_half((unsigned short)r.d)) * (float)(int8_t)(r.sc & 0xff);
    } else {
        const int g = (k >> 6) & 3;
        const int ph = (k >> 5) & 1;
        const uint32_t ws[4] = {r.w.x, r.w.y, r.w.z, r.w.w};
        uint32_t hs[4] = {0, 0, 0, 0};
        if constexpr (T == T_Q5_K) { hs[0] = r.h.x; hs[1] = r.h.y; hs[2] = r.h.z; hs[3] = r.h.w; }
        uint32_t o[8];
        const uint32_t cu = 0x66006600u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b = (ws[kk] >> (4 * ph)) & 0x0f0f0f0fu;
            if constexpr (T == T_Q5_K) b |= (((hs[kk] >> (2 * g + ph)) & 0x01010101u) << 4);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t u = __byte_perm(b, 0x66666666u, p ? 0x4342 : 0x4140);
                const half2 f = __hsub2(*(const half2*)&u, *(const half2*)&cu);
                o[2 * kk + p] = *(const uint32_t*)&f;
            }
        }
        *(uint4*)dst = make_uint4(o[0], o[1], o[2], o[3]);
        *(uint4*)(dst + 16) = make_uint4(o[4], o[5], o[6], o[7]);
        *dst_d = __half2float(__ushort_as_half((unsigned short)r.d)) * (float)r.sc;
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS, 1) k_gemm_fast(
    const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M, const __half* __restrict__ Xh,
    const float* __restrict__ sinv, const float* __restrict__ xs16, const int* __restrict__ xrow,
    float* __restrict__ Y, int ldy, const int* __restrict__ yrow, const GTile* __restrict__ tiles,
    const int* __restrict__ ntiles) {
    constexpr bool MIN = has_min<T>();
    constexpr int FL = T == T_Q6_K ? 16 : 32;
    const int tix = blockIdx.y;
    if (tix >= *ntiles) return;
    const GTile tl = tiles[tix];
    const int m0 = blockIdx.x * BM;
    const int tid = threadIdx.x;
    extern __shared__ uint4 sm_u4[];
    char* const sm = (char*)sm_u4;
    using Raw = typename RawT<T>::type;

    // Weight staging: 2 threads per row (wh = 0/1 -> 16-value half of the 32-value stage).
    const int wrow = tid >> 1, wh = tid & 1;
    const int wslot = mma_row_slot(wrow);
    const uint8_t* const wr = W + (size_t)tl.e * eb + (size_t)(m0 + wrow < M ? m0 + wrow : 0) * rb;
    char* const wst = sm + wslot * RB + 32 * wh;
    char* const wsd = sm + wslot * RB + 64 + 4 * wh;

    // Activation staging: 8 threads per token row (xp = 0..7), 4 fp16 values / 8 B each.
    const int xtok = tid >> 3, xp = tid & 7;
    const int xi = tl.start + (xtok < tl.cnt ? xtok : 0);
    const int xrr = xrow ? xrow[xi] : xi;
    const __half* const xsl = Xh + (size_t)xrr * K + xp * 4;
    const float* const sil = sinv + (size_t)xrr * (K / 256);
    const float* const sml = xs16 ? xs16 + (size_t)xrr * (K / 16) : nullptr;
    char* const xst = sm + XO + xtok * RB + 8 * xp;
    char* const xsd = sm + XO + xtok * RB + (xp == 0 ? 64 : 68);

    uint2 xv = make_uint2(0, 0);
    float2 xsm = make_float2(0.f, 0.f);
    float xsi = 0.f;
    Raw raw;
    auto load = [&](int k) {
        if (xp < 2) {
            xsi = __ldg(sil + (k >> 8));
            if constexpr (MIN) if (xp == 0) xsm = __ldg((const float2*)(sml + (k >> 4)));
        }
        xv = __ldg((const uint2*)(xsl + k));
        load_w<T>(wr, k, wh, raw);
    };
    auto put = [&](int k, int bo) {
        put_w<T>(raw, k, wh, wst + bo, (float*)(wsd + bo));
        *(uint2*)(xst + bo) = xv;
        if (xp == 0) *(float*)(xsd + bo) = MIN ? (xsm.x + xsm.y) : xsi;
        else if (xp == 1) *(float*)(xsd + bo) = xsi;
    };

    load(0);
    put(0, 0);
    __syncthreads();

    // 16 warps: 8 row slabs of 32 rows x 2 token slabs of 32 tokens (same per-warp math as k_gemmM, half the tokens).
    const int lane = tid & 31, warp = tid >> 5;
    const int lq = (lane >> 2) & 3, lh = lane >> 4, ll = lane & 3;
    const int warp_row0 = (warp & 7) * 32;
    const int warp_tok0 = (warp >> 3) * 32;
    const int a_row = warp_row0 + 8 * lq + ll + 4 * lh;
    const int a_slot = mma_row_slot(a_row);
    const int b_lane = ll + 4 * lh;
    const int cnt = tl.cnt - warp_tok0;
    int nt = cnt <= 0 ? 0 : (cnt + 7) / 8;
    if (nt > 4) nt = 4;
    constexpr int NJ = 4;
    float tc[NJ][8], acc[NJ][8];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) tc[j][e] = acc[j][e] = 0.f;

    int bo = 0;
    for (int k0 = 0; k0 < K; k0 += 32) {
        const bool more = k0 + 32 < K;
        if (more) load(k0 + 32);
        const char* const smb = sm + bo;
        auto flush = [&](int fh) {
            const int d_off = 64 + (MIN ? 0 : 4 * fh);
            float dE[8], mE[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 8 * lq + (lane & 1) + 2 * ((e >> 1) & 1) + 4 * lh;
                const char* rp = smb + mma_row_slot(warp_row0 + r) * RB;
                dE[e] = *(const float*)(rp + d_off);
                if constexpr (MIN) mE[e] = *(const float*)(rp + 68);
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j < nt) {
                    const int tbase = warp_tok0 + j * 8 + 2 * ((lane >> 1) & 1);
                    float si4[4], xs4[4];
                    const int toff[4] = {0, 1, 4, 5};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const char* xrowp = smb + XO + (tbase + toff[q]) * RB;
                        si4[q] = *(const float*)(xrowp + 68);
                        if constexpr (MIN) xs4[q] = *(const float*)(xrowp + 64);
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int ti = (e & 1) + 2 * (e >> 2);
                        const float si = si4[ti];
                        acc[j][e] = fmaf(dE[e] * si, tc[j][e], acc[j][e]);
                        if constexpr (MIN) acc[j][e] = fmaf(-(mE[e] * si), xs4[ti], acc[j][e]);
                        tc[j][e] = 0.f;
                    }
                }
            }
        };
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const uint4 a = *(const uint4*)(smb + a_slot * RB + 16 * k8);
            const uint2 a0 = make_uint2(a.x, a.y), a1 = make_uint2(a.z, a.w);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (j < nt) {
                    const int tok = warp_tok0 + j * 8 + b_lane;
                    const uint4 b = *(const uint4*)(smb + XO + tok * RB + 16 * k8);
                    mma884(tc[j], a0, make_uint2(b.x, b.y));
                    mma884(tc[j], a1, make_uint2(b.z, b.w));
                }
            }
            if constexpr (FL == 16) {
                if ((k8 & 1) == 1) flush((k8 >> 1) & 1);
            } else {
                if (k8 == 3) flush(0);
            }
        }
        if (more) {
            bo = SB - bo;
            put(k0 + 32, bo);
        }
        __syncthreads();
    }

    // Output staging through shared memory, 32 tokens x 256 rows per round, 4 rows per store (same as k_gemmM).
    constexpr int SROW = BM + 4, CT = 32;
    static_assert((size_t)CT * SROW * 4 <= (size_t)2 * SB, "output staging");
    float* const S = (float*)sm;
    const bool v4 = (((size_t)Y | ((size_t)ldy * 4)) & 15) == 0;
#pragma unroll
    for (int c = 0; c < BT / CT; ++c) {
        if (c * CT >= tl.cnt) break;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if (j < nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tok = warp_tok0 + j * 8 + 2 * ((lane >> 1) & 1) + (e & 1) + 4 * (e >> 2);
                    if (tok >= c * CT && tok < (c + 1) * CT) {
                        const int r = warp_row0 + 8 * lq + (lane & 1) + 2 * ((e >> 1) & 1) + 4 * lh;
                        S[(tok - c * CT) * SROW + r] = acc[j][e];
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < CT * BM / 4; idx += THREADS) {
            const int t = idx / (BM / 4), r = 4 * (idx % (BM / 4)), tk = c * CT + t;
            if (tk >= tl.cnt || m0 + r >= M) continue;
            const int yr = yrow ? yrow[tl.start + tk] : tl.start + tk;
            float* d = Y + (size_t)yr * ldy + m0 + r;
            const float4 v = *(const float4*)(S + t * SROW + r);
            if (v4 && m0 + r + 4 <= M) {
                *(float4*)d = v;
            } else {
                const float e[4] = {v.x, v.y, v.z, v.w};
                for (int q = 0; q < 4 && m0 + r + q < M; ++q) d[q] = e[q];
            }
        }
        __syncthreads();
    }
}

template <int T>
inline void launch(const uint8_t* W, size_t rb, size_t eb, int K, int M, const __half* Xh, const float* sinv,
                   const float* xs16, const int* xrow, float* Y, int ldy, const int* yrow, const GTile* tiles,
                   const int* ntiles, int max_tiles, cudaStream_t st) {
    const int gridx = (M + BM - 1) / BM;
    const dim3 grid((unsigned)gridx, (unsigned)max_tiles, 1);
    static int attr_dev = -1;
    int cur_dev = -1;
    cudaGetDevice(&cur_dev);
    if (attr_dev != cur_dev) {
        cudaFuncSetAttribute(k_gemm_fast<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        attr_dev = cur_dev;
    }
    k_gemm_fast<T><<<grid, THREADS, SMEM, st>>>(W, rb, eb, K, M, Xh, sinv, xs16, xrow, Y, ldy, yrow, tiles, ntiles);
}

}  // namespace kfast_v100
}  // namespace neo
