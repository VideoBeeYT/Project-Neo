# Tesla V100 (sm_70) working profile

> **ABANDONED / NO LONGER MAINTAINED.** This Tesla V100 fork was published only so the Project Neo owner could see the V100 fork himself. It is not maintained. On Tesla V100, [BeeFast](https://github.com/VideoBeeYT/BeeFast) is much faster. The upstream [JahadTK/Project-Neo](https://github.com/JahadTK/Project-Neo) remains the official Project Neo project.

This branch is based on upstream **Project Neo 1.2.1** (`370f902`, tag `v1.2.1`) and adds an opt-in,
**separate** Tesla V100 (sm_70) working profile for 2 x V100-16GB (`swift4` on cards `0+1`).
The default build remains the upstream Tesla P100 (sm_60) engine and is unchanged when the profile is off.

**Practical guide:** [V100_RELEASE.md](V100_RELEASE.md) - **Benchmarks:** [V100_BENCHMARKS.md](V100_BENCHMARKS.md) -
**Verification status:** [V100_VERIFICATION.md](V100_VERIFICATION.md)

## Build

The V100 profile is an **sm_70-only** engine. Its Volta kernels emit `mma.sync.aligned.m8n8k4` (HMMA.884)
unconditionally, so they are compiled for `sm_70` only; do not pass `60;70` to a profile build.
The P100 engine is built without the profile, as upstream (`sm_60` only).

```bash
# V100 profile (sm_70 only): plain build script auto-detects a V100 host
bash engine/build.sh engine/build-v100
# or force it explicitly:
NEO_V100_PROFILE=1 CUDA_HOME=/usr/local/cuda-12.9 bash engine/build.sh engine/build-v100

# explicit CMake recipe (same flags as the reference host)
cmake -S engine -B engine/build-v100 -DNEO_V100_PROFILE=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13
cmake --build engine/build-v100 --target neo_api -j3
python3 -c "import sys; sys.path.insert(0,'setup'); from neolib import engine; print(engine.install('engine/build-v100/libneo.so','built on this computer (V100 sm_70)'))"

# upstream P100 baseline (sm_60 only, profile off)
NEO_V100_PROFILE=0 bash engine/build.sh engine/build-p100
```

`engine/build.sh` chooses the first existing of `/usr/local/cuda-12.9`, `/usr/local/cuda-12.6`,
`/usr/local/cuda` when `CUDA_HOME` is unset. `JOBS=N` limits compile jobs; on hosts under 24 GB RAM it
defaults to at most 3. The default target builds `libneo.so`, `neo_cli` and the test binaries that
`tests/full_test.py` needs (`duo_dump`, `len_dump`, `test_slots`, `test_restore`,
`test_store_sizes`, `test_logprobs`, `test_multi_ctx`, `test_shared_store`). The library must be rebuilt
and reinstalled (`neolib.engine.install`) after any change under `engine/src`, because `./neo` keys the
installed engine by a hash of the source.

`NEO_V100_PROFILE=ON` sets `NEO_V100_PROFILE=1` for the C++ sources and defaults
`CMAKE_CUDA_ARCHITECTURES` to `70`. The runtime card check in a profile build requires compute capability
7.x (`sm_70`, Tesla V100); a P100 is rejected with a clear message. A default build requires major 6, as upstream.

## Engine changes (all on top of upstream v1.2.1)

| area | files | gate / default |
| --- | --- | --- |
| build option, sm_70 profile | `engine/CMakeLists.txt`, `engine/build.sh` | `NEO_V100_PROFILE=ON`; off by default |
| runtime tuning | `profile/v100-sm70.env` | sourced by the user before `./neo start` |
| V100 card recognition | `setup/neolib/system.py` | PCI IDs `1db4`, `1db5`, `1db6` and `V100` in the name |
| `swift4` model variant | `setup/neolib/models.py`, `setup/neolib/conf.py` | additive; `swift4` = Swift Qwen4-35B-A3B Q4_K_XL + its 11.5 GB IQ4_NL table |
| HMMA.884 prompt GEMM for dense/expert K-quants | `engine/src/gemmm.cuh`, `gemmc_a.cu`, `gemmc_b.cu`, `gemmc_d.cu` | compiled only in the profile; runtime CC >= 7 and `NEO_MMA=1` (default 1) |
| dense Q8L HMMA prompt GEMMs | `engine/src/q8h.cuh`, `q8h2.cuh`, `q8h3.cuh` | profile build; opt-in `NEO_Q8H=1`, `NEO_Q8H2=1` (2 = `q8h3`) |
| fused HC up-projection + mix | `engine/src/hcupmix8.cuh`, `ops.cu`, `ops.h`, `model.cu` | opt-in `NEO_HC_UPMIX8=1` (returns false when off) |
| Volta HMMA prompt attention | `engine/src/attn_tc.cuh`, `attn_tc2.cuh`, `attnc.cu`, `attnc.h` | opt-in `NEO_ATTN_TC=1`, `NEO_ATTN_TC2=1`; INT8 K/V, full-context ring only |
| sm_70 streaming weight loads | `engine/src/q8l.cuh` | profile build and `__CUDA_ARCH__ >= 700`; `.cs` instead of `.cg` |
| SM-count-scaled decode grids | `engine/src/kq.cuh`, `gemm.cu`, `gemm.h` | device SM count; defaults equal the old P100 values on a 56-SM card |
| optional group-32 INT4 QSA K/V | `engine/src/kvs.h`, `ops.cu`, `model.cu` | opt-in `NEO_KV_INT4=1`; requires full-context ring; off in the tested profile |
| optional expert prefill kernels | `engine/src/gemmk_kmma_v100.cuh`, `gemmk_v100_fast.cuh` | opt-in `NEO_KMMA=1`, `NEO_KFAST=1`; off and not part of the published numbers |
| MTP chain hooks | `engine/src/gen.cpp`, `api.cpp` | profile build only: `NEO_MTP_MAX` up to 15, `NEO_FORCE_DRAFT`, `NEO_DRAFT_FILE` |
| parallel two-card load | `engine/src/model.cu`, `duo.cu`, `duo.h`, `mem.cpp` | profile build only; `DuoPeer(..., wait_ready=false)` and thread-local load allocator; upstream 1.2.1 staged host-memory duo exchange kept |
| lazy GDN on linked cards | `engine/src/model.cu` | profile build only; also skips legacy GDN snapshots with `NEO_GDN_KEEP=0` |
| shared, arithmetic-neutral | `engine/src/sample.cu` | register-held top-p/top-k short list; skip the unused top-p mass sum; applies to both builds |
| profiling print | `engine/src/model.cu` | `NEO_PROF_PRINT=1` (off by default) |

`NEO_GRAPHS=1` must **not** be enabled on linked (duo) cards: the upstream multi-stream graph capture cannot
capture `duo.cu`'s cross-stream event waits, and the profile leaves graph capture off for duo.

## Runtime profile (`profile/v100-sm70.env`)

Source it before `./neo start` (it only sets environment variables; P100 builds ignore the V100 kernels but
this profile is meant for V100 hosts only):

| variable | tested value | purpose |
| --- | ---: | --- |
| `NEO_KQ3_BLOCKS` / `NEO_KQ_BLOCKS` | `160` / `80` | 80-SM decode grids (2 CTAs/SM) |
| `NEO_LS_BLOCKS` / `NEO_MV_BLOCKS` | `320` / `320` | lane-sliced decode grids (4 CTAs/SM) |
| `NEO_MTP_MAX` | `8` | longer MTP draft chain (profile build raises the cap from 5 to 15) |
| `NEO_FORCE_DRAFT` | `2` | minimum drafts per speculative step |
| `NEO_DUO_ROWS_DIRECT` / `NEO_DUO_BOX_DIRECT` | `0` / `0` | small decode mailboxes via mapped host memory; large prompt copies stay direct when P2P works |
| `NEO_DRAFT_VOCAB` | `32768` | 32K draft head (also the upstream default in 1.2.1) |
| `NEO_GDN_KEEP` | `0` | with lazy GDN on duo, skip legacy GDN snapshots |
| `NEO_KV_INT4` | `0` | keep INT8 K/V; INT4 is opt-in and requires the whole context in VRAM |
| `NEO_Q8H` | `1` | 256-thread Q8L HMMA prompt kernel |
| `NEO_Q8H2` | `1` | 512-thread 16-warp Q8L HMMA prompt kernel (`2` selects `q8h3`) |
| `NEO_HC_UPMIX8` | `1` | fused HC up-projection + mix |
| `NEO_ATTN_TC2` | `1` | shared-staging Volta HMMA prompt attention |
| `NEO_ATTN_TC` | unset (`0`) | older HMMA attention path, kept for A/B |
| `NEO_KMMA` / `NEO_KFAST` | unset (`0`) | optional expert prefill kernels, off |
| `NEO_MMA` | unset (default `1`) | HMMA.884 prompt GEMM (`NEO_MMA=0` forces the upstream path) |

`./neo start` derives `NEO_KV_STREAM`, `NEO_NGRAM`, `NEO_INDEX_BITS` and `NEO_DRAFT_SET` from `neo.conf`;
the start wrapper in [V100_RELEASE.md](V100_RELEASE.md) sources the profile; `./neo start` sets `NEO_KV_STREAM=1` by default.

## Findings and limits

- The V100 profile is built and measured only on **2 x Tesla V100-PCIE-16GB (sm_70)** with the `swift4`
  variant on both cards as one (`0+1`), 128K context measured and 256K context loaded. Single-card V100,
  other V100 variants (including V100S), several conversations (`slots > 1`), images and other model
  files have not been verified on V100; V100S is **untested**.
- Warm decode with INT8 K/V and `.cs` loads is ~10% faster than the optional INT4 K/V in the tested runs;
  INT4 saves ~352 MiB per card at 128K but is not used by the profile.
- Upstream 1.2.1's staged host-memory duo exchange is preserved; the V100 changes only add the optional
  `wait_ready` constructor argument used for parallel two-card loading and thread-local allocator
  bookkeeping in `mem.cpp`.
- A few shared changes in `sample.cu` (register short list, skipping the top-p mass when it is not asked
  for) are not gated on the profile; they keep the same arithmetic order and answers.
- The reference host measured the **1.2.0-based V100 working tree**, before this rebase onto 1.2.1.
  The final 1.2.1-based tree has not yet been benchmarked or passed through `tests/full_test.py`; see
  [V100_VERIFICATION.md](V100_VERIFICATION.md). Card-free CI passes on commit `7cb3589`
  ([run 52594938193](https://github.com/VideoBeeYT/Project-Neo/actions/runs/52594938193)): Python tests,
  sm_70 V100-profile compile with the full-test binaries, and sm_60 default P100 compile.
