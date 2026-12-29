// Project Neo: V100 (sm_70) tensor-core prompt GEMM (NEO_MMA, default on where a card reports sm_70+).
//
// Same staged shared layout / fp16 weights+activations / fp32 scale+min flush as k_gemmC (gemmc.cuh), with Volta
// tensor cores: warp slab 32 rows x 64 tokens = 8 token tiles of 8, mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
// with FP32 accumulators. Weight rows are stored in a swizzled slot (row bits 2 and 3 swapped) so 16-byte/8-byte
// A-fragment loads hit distinct shared banks. Dense tiles are 128x128 (RB=80, 16-byte aligned, one uint4 load feeds two
// k=4 steps); expert tiles are 256x64 (RB=72, uint2 loads). Flushed every scale block as in k_gemmN/k_gemmC.
#pragma once
#include <cuda_fp16.h>

namespace neo {

inline bool gemm_mma_available() {
    static int ok = -1;
    if (ok < 0) {
        int dev = 0, maj = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        ok = maj >= 7 ? 1 : 0;
    }
    return ok != 0;
}

__device__ __forceinline__ int mma_row_slot(int r) { return (r & ~0x0c) | ((r & 0x04) << 1) | ((r & 0x08) >> 1); }

__device__ __forceinline__ void mma884(float (&d)[8], uint2 a, uint2 b) {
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

template <int T>
__global__ void __launch_bounds__(256, 1) k_gemmM(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                                  const __half* __restrict__ Xh, const float* __restrict__ sinv,
                                                  const float* __restrict__ xs16, const int* __restrict__ xrow,
                                                  float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                                  const GTile* __restrict__ tiles, const int* __restrict__ ntiles, int mode,
                                                  float* __restrict__ part, size_t pstride, int swapxy, int dbg) {
    constexpr bool DENSE = gc_dense<T>(), MIN = gh_min<T>();
    constexpr int FL = gn_flush<T>();
    constexpr int BM = DENSE ? 128 : 256, BT = DENSE ? 128 : 64, RB = 80;
    constexpr int XO = BM * RB, SB = (BM + BT) * RB;
    const int tix = swapxy ? blockIdx.x : blockIdx.y;
    if (tix >= *ntiles) return;
    const GTile tl = tiles[tix];
    const int m0 = (swapxy ? blockIdx.y : blockIdx.x) * BM;
    extern __shared__ uint4 sm_u4[];  // 2 * SB bytes, 16-byte aligned
    char* const sm = (char*)sm_u4;
    constexpr bool KQT = gc_kq<T>();
    constexpr bool NOTAB = DENSE || KQT;
    __shared__ __align__(16) uint32_t tabs[NOTAB ? 1 : gc_tab_words<T>()];
    __shared__ uint32_t i4t[T == T_I4L ? 256 : 1];
    const int tid = threadIdx.x;
    QTab tb;
    GlTab tg;
    if constexpr (d2_type<T>()) tg = gc_tab_load<T>(tabs);
    else if constexpr (!NOTAB && T != T_IQ1_M) tb = qtab_load<T>(tabs);
    if constexpr (T == T_I4L)
        if (tid < 256) i4t[tid] = gn_pair(kvalues_iq4nl[tid & 15], kvalues_iq4nl[tid >> 4]);
    // staging roles (identical work split to k_gemmC's N=0 path)
    const int wrow = tid % BM, wh = tid / BM;
    const int wslot = mma_row_slot(wrow);
    const uint8_t* wr = W + (size_t)tl.e * eb + (size_t)(m0 + wrow < M ? m0 + wrow : 0) * rb;
    constexpr int XT = 256 / BT, XN = 4 / XT;
    const int xtok = tid / XT, xp = tid % XT;
    const int xi = tl.start + (xtok < tl.cnt ? xtok : 0), xrr = xrow ? xrow[xi] : xi;
    const __half* xsl = Xh + (size_t)xrr * K + xp * XN * 8;
    const float* sil = sinv + (size_t)xrr * (K / 256);
    const float* sml = xs16 + (size_t)xrr * (K / 16);
    char* const wst = sm + wslot * RB + 32 * wh;
    char* const wsd = sm + wslot * RB + 64 + 4 * wh;
    char* const xst = sm + XO + xtok * RB + 16 * XN * xp;
    char* const xsd = sm + XO + xtok * RB + 64 + 4 * (xp & 1);
    uint4 xv[XN];
    float2 xsm = make_float2(0.f, 0.f);
    float xsi = 0.f;
    GcRaw raw;
    auto load = [&](int k) {
        const uint4* p = (const uint4*)(xsl + k);
#pragma unroll
        for (int u = 0; u < XN; ++u) xv[u] = __ldg(p + u);
        if constexpr (MIN) xsm = __ldg((const float2*)(sml + (k >> 4)));
        xsi = __ldg(sil + (k >> 8));
        gc_load<T>(wr, k >> 6, (k >> 5) & 1, wh, raw);
    };
    auto put = [&](int k, int bo) {
        const int ph = (k >> 5) & 1;
#pragma unroll
        for (int hh = 0; hh < (DENSE ? 1 : 2); ++hh) {
            uint4 v0, v1;
            float d;
            if constexpr (DENSE) {
                gc_dec<T>(raw.w, wh, v0, v1, i4t);
                d = gc_dm<T>(raw, ph, wh);
            } else {
                ge_dec<T>(raw, ph, hh, v0, v1, d, tg, tb);
            }
            gc_store<true>(wst + bo + 32 * hh, v0);
            gc_store<true>(wst + bo + 32 * hh + 16, v1);
            if (DENSE || FL == 16 || KQT || hh == 0) *(float*)(wsd + bo + 4 * hh) = d;
        }
#pragma unroll
        for (int u = 0; u < XN; ++u) gc_store<DENSE>(xst + bo + 16 * u, xv[u]);
        if (!MIN) *(float*)(xsd + bo) = xsi;
        else *(float*)(xsd + bo) = (xp & 1) ? xsi : xsm.x + xsm.y;
    };
    const int kb = (int)((long)K / 128 * blockIdx.z / gridDim.z) * 128;
    const int ke = (int)((long)K / 128 * (blockIdx.z + 1) / gridDim.z) * 128;
    load(kb);
    __syncthreads();  // tables
    put(kb, 0);
    __syncthreads();

    // warp slab: 32 rows x 64 tokens (dense 4 row groups x 2 token groups; experts 8 row groups x 1 token group)
    const int lane = tid & 31, warp = tid >> 5;
    const int lq = (lane >> 2) & 3, lh = lane >> 4, ll = lane & 3;
    const int warp_row0 = DENSE ? (warp & 3) * 32 : warp * 32;
    const int warp_tok0 = DENSE ? (warp >> 2) * 64 : 0;
    const int a_row = warp_row0 + 8 * lq + ll + 4 * lh;
    const int a_slot = mma_row_slot(a_row);
    const int b_lane = ll + 4 * lh;
    int cnt = DENSE ? (tl.cnt - warp_tok0) : tl.cnt;
    int nt = cnt <= 0 ? 0 : (cnt + 7) / 8;
    if (nt > 8) nt = 8;
    float tc[8][8], acc[8][8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) tc[j][e] = acc[j][e] = 0.f;

    int bo = 0;
    for (int k0 = kb; k0 < ke; k0 += 32) {
        const bool more = k0 + 32 < ke;
        const int kn = more ? k0 + 32 : kb;
        load(kn);
        const char* const smb = sm + bo;
        auto flush = [&](int fh) {
            const int d_off = 64 + 4 * (FL == 16 ? fh : 0);
            float dE[8], mE[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 8 * lq + (lane & 1) + 2 * ((e >> 1) & 1) + 4 * lh;
                const char* rp = smb + mma_row_slot(warp_row0 + r) * RB;
                dE[e] = *(const float*)(rp + d_off);
                if constexpr (MIN) mE[e] = *(const float*)(rp + 68);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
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
        if (!(dbg & 1)) {
#pragma unroll
            for (int k8 = 0; k8 < 4; ++k8) {
                const uint4 a = *(const uint4*)(smb + a_slot * RB + 16 * k8);
                const uint2 a0 = make_uint2(a.x, a.y), a1 = make_uint2(a.z, a.w);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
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
        }
        bo = SB - bo;
        put(kn, bo);
        __syncthreads();
    }

    // output staging through shared memory, coalesced 4-row stores
    constexpr int SROW = BM + 4, CT = DENSE ? 64 : 32;
    static_assert((size_t)CT * SROW * 4 <= (size_t)2 * SB, "output staging");
    float* const S = (float*)sm;
    float* const dst = gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y;
    const bool add = mode && gridDim.z == 1;
    const bool v4 = (((size_t)dst | ((size_t)ldy * 4)) & 15) == 0;
#pragma unroll
    for (int c = 0; c < BT / CT; ++c) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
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
        for (int idx = tid; idx < CT * BM / 4; idx += 256) {
            const int t = idx / (BM / 4), r = 4 * (idx % (BM / 4)), tk = c * CT + t;
            if (tk >= tl.cnt || m0 + r >= M) continue;
            const int yr = yrow ? yrow[tl.start + tk] : tl.start + tk;
            float* d = dst + (size_t)yr * ldy + m0 + r;
            const float4 v = *(const float4*)(S + t * SROW + r);
            if (v4 && !add && m0 + r + 4 <= M) {
                *(float4*)d = v;
            } else {
                const float e[4] = {v.x, v.y, v.z, v.w};
                for (int q = 0; q < 4 && m0 + r + q < M; ++q) d[q] = add ? d[q] + e[q] : e[q];
            }
        }
        __syncthreads();
    }
}

}  // namespace neo
