# Project Neo V100 fork - `v1.2.1-v100.1`

> **ABANDONED / NO LONGER MAINTAINED.** This Tesla V100 fork was published only so the Project Neo owner could see the V100 fork himself. It is not maintained. On Tesla V100, [BeeFast](https://github.com/VideoBeeYT/BeeFast) is much faster. The upstream [JahadTK/Project-Neo](https://github.com/JahadTK/Project-Neo) remains the official Project Neo project.

Based on upstream Project Neo **1.2.1** (`370f902`, tag `v1.2.1`), adding a separate, opt-in Tesla
V100-16GB (sm_70) engine profile for 2-card `swift4` inference.

## Highlights

- **Separate sm_70 V100 engine:** `NEO_V100_PROFILE=ON` builds an sm_70-only engine; the default
  build remains the upstream P100 (sm_60) engine. `engine/build.sh` auto-detects a V100 host and
  enables the profile (sm_70); P100 hosts keep the upstream sm_60 build.
- **`swift4` model variant:** Swift Qwen4-35B-A3B Q4_K_XL plus its 11.5 GB IQ4_NL table, sized for
  two 16 GB cards (`0+1`). V100 cards are recognized by setup (`1db4`, `1db5`, `1db6`, or `V100` in
  the name).
- **V100 kernels:** HMMA.884 prompt GEMM (`gemmm.cuh`), dense Q8L HMMA kernels (`q8h.cuh`,
  `q8h2.cuh`, optional `q8h3.cuh`), fused HC up+mix (`hcupmix8.cuh`), Volta HMMA prompt attention
  (`attn_tc.cuh`, `attn_tc2.cuh`), sm_70 `.cs` weight loads, SM-count-scaled decode grids, optional
  group-32 INT4 QSA K/V (off by default), optional expert prefill kernels `NEO_KMMA` / `NEO_KFAST`
  (off).
- **Profile runtime:** `profile/v100-sm70.env`; MTP draft-chain hooks (`NEO_MTP_MAX=8`,
  `NEO_FORCE_DRAFT=2`, `NEO_DRAFT_VOCAB=32768`), lazy GDN on linked cards with `NEO_GDN_KEEP=0`.
- **Parallel two-card load** in the profile build, keeping upstream 1.2.1's staged host-memory duo
  exchange unchanged.
- **Docs, results and CI:** `docs/V100_RELEASE.md`, `docs/V100_PROFILE.md`,
  `docs/V100_BENCHMARKS.md`, `docs/V100_VERIFICATION.md`, `docs/neo.conf.v100-256k.example`,
  `bench/results-v100/` (raw 39K-prompt logs), `bench/v100_bench39k.py`, and
  `.github/workflows/v100-build.yml` (card-free Python tests, sm_70 profile compile, sm_60 default
  compile).
- **Upstream 1.2.1 included:** its faster two-card system-memory prompt reading and Python 3.9-3.11
  `tests/full_test.py` fix.

## Measured results

Reference host: 2 x Tesla V100-PCIE-16GB, ECC on, 200 W cap, stock clocks, 128K context,
`profile/v100-sm70.env`, `swift4` on `0+1`. Method: `bench/v100_bench39k.py` (39,194-token prompt,
256-token answer, greedy, thinking `xhigh`). Full tables: `docs/V100_BENCHMARKS.md`; raw logs:
`bench/results-v100/`.

| measure (1.2.0-based V100 tree) | tokens/s |
| --- | ---: |
| fresh prefill | 4,173.7 - 4,207.5 |
| fresh decode | 203.8 - 218.6 |
| cached decode | 251.0 - 262.2; up to 266.3 with lazy GDN + `NEO_GDN_KEEP=0` |

256K context (`context 262144`, `batch 4096`, `index_bits 8`) loaded on the same host
(`bench/results-v100/server-256k.txt`): 12.87 GB weights + 1.57 GB INT8 K/V per card, 410 MiB free
per card after load; no 256K speed log was retained, so no 256K speed is claimed.

These numbers are from the 1.2.0-based V100 working tree (same V100 kernels and profile, before the
rebase onto 1.2.1); they have not been re-measured on the final 1.2.1 tree yet.

## Verification status

- Card-free Python tests and compile checks run in GitHub Actions; see
  `docs/V100_VERIFICATION.md` for current results.
- **`tests/full_test.py run` has not been run on V100 yet.** Upstream requires a passed report from
  the card for a port or engine PR; commands and how to share the report are in
  `docs/V100_VERIFICATION.md`.
- V100S, single-card V100, `slots > 1`, images and models other than `swift4` are untested.
- **Abandoned:** this fork is no longer maintained; on Tesla V100, BeeFast
  (https://github.com/VideoBeeYT/BeeFast) is much faster. Upstream JahadTK/Project-Neo remains the
  official Project Neo project.

## Upgrade and compatibility

- Base: upstream **v1.2.1** (`370f902`). Default builds without `NEO_V100_PROFILE` are the upstream
  P100 (sm_60) engine. The V100 profile is sm_70-only.
- Do **not** run `./neo update` on this fork; it would install the upstream P100 engine.
- Build with `bash engine/build.sh` on a V100 host (or the explicit sm_70 CMake recipe in
  `docs/V100_RELEASE.md`), install with `neolib.engine.install`, then follow the guide.
