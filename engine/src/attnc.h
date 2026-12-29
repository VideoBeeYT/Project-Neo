// Project Neo: k_qsa_attend_c (attnc.cu), called by qsa_attend (ops.cu)
#pragma once
#include "kvs.h"

namespace neo {
// part of the tokens [t1, t2): per (token, head, chunk) the running max, the sum of weights and the 256 weighted sums
void qsa_attend_c(const float* q, const KVView& kv, float* part, const int* dpos, int T, int n_head, int n_kv, int nch, float scale,
                  const int* cells, const int* ncell, int lmax, int t1, int t2, cudaStream_t st);
// Project Neo V100: Volta HMMA prompt attention (attn_tc.cuh), same contract as qsa_attend_c (int8 KV, cells, T > 16, G=8, HD=256)
void qsa_attend_tc(const float* q, const KVView& kv, float* part, const int* dpos, int T, int n_head, int n_kv, int nch, float scale,
                   const int* cells, const int* ncell, int lmax, int t1, int t2, cudaStream_t st);
// Project Neo V100: shared-staging Volta HMMA prompt attention (attn_tc2.cuh), same contract as qsa_attend_tc.
void qsa_attend_tc2(const float* q, const KVView& kv, float* part, const int* dpos, int T, int n_head, int n_kv, int nch, float scale,
                    const int* cells, const int* ncell, int lmax, int t1, int t2, cudaStream_t st);
}  // namespace neo
