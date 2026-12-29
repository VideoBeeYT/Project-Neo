# Project Neo V100 (sm_70) release guide

> **ABANDONED / NO LONGER MAINTAINED.** This Tesla V100 fork was published only so the Project Neo owner could see the V100 fork himself. It is not maintained. On Tesla V100, [BeeFast](https://github.com/VideoBeeYT/BeeFast) is much faster. The upstream [JahadTK/Project-Neo](https://github.com/JahadTK/Project-Neo) remains the official Project Neo project.

This is the **Project Neo V100 fork**, based on upstream **Project Neo 1.2.1** (`370f902`, tag
`v1.2.1`) and released as `v1.2.1-v100.1` (branch `v100-sm70`). It adds a separate, opt-in Tesla
V100 (sm_70) engine profile on top of the upstream engine. The default build is still the upstream
Tesla P100 (sm_60) engine.

- [V100_PROFILE.md](V100_PROFILE.md): what the profile changes, runtime flags, build details.
- [V100_BENCHMARKS.md](V100_BENCHMARKS.md): measured results, method and limits.
- [V100_VERIFICATION.md](V100_VERIFICATION.md): what is and is not verified, and how to run upstream's
  `tests/full_test.py` acceptance test.

> **Status:** ABANDONED / NO LONGER MAINTAINED. Historical snapshot published only so the Project Neo
> owner could see the V100 fork; not an upstream-accepted port. On Tesla V100, BeeFast
> (https://github.com/VideoBeeYT/BeeFast) is much faster. The 128K numbers are from the 1.2.0-based
> working tree; the final 1.2.1 tree is compile-checked and card-free tests run in CI (see
> [V100_VERIFICATION.md](V100_VERIFICATION.md)), but `tests/full_test.py` was never run on V100. V100S
> is untested.

> **Do not run `./neo update` on this fork.** Upstream's update replaces the engine with the
> upstream P100 ready-made build, which has no V100 profile. Pull this fork and rebuild/install the
> V100 engine instead.

## What this fork adds

All V100 engine code is built only in a `NEO_V100_PROFILE=ON` build, which is an **sm_70-only** engine.
The default build (profile off) remains upstream's sm_60-only P100 engine.

- **V100 profile build option** (`NEO_V100_PROFILE=ON`, `profile/v100-sm70.env`) and `engine/build.sh`
  auto-detection on V100 hosts (sm_70; P100 hosts keep the upstream sm_60 build).
- **V100 kernels:** HMMA.884 prompt GEMM (`gemmm.cuh`), dense Q8L HMMA kernels (`q8h.cuh`,
  `q8h2.cuh`, optional `q8h3.cuh`), fused HC up+mix (`hcupmix8.cuh`), Volta HMMA prompt attention
  (`attn_tc.cuh`, `attn_tc2.cuh`), sm_70 `.cs` weight loads (`q8l.cuh`), SM-count-scaled grids, optional
  group-32 INT4 QSA K/V (`NEO_KV_INT4=1`, off in the profile), and optional off-by-default expert
  kernels (`NEO_KMMA=1`, `NEO_KFAST=1`).
- **V100 card recognition** (`setup/neolib/system.py`) and the additive **`swift4`** model variant:
  UkisAI Swift Qwen4-35B-A3B Q4_K_XL weights plus their own 11.5 GB IQ4_NL table, sized for two 16 GB
  cards working as one (`0+1`).
- **Parallel two-card load** in the profile build: both cards load their halves concurrently while
  upstream 1.2.1's staged host-memory duo exchange is kept unchanged.
- **MTP draft-chain hooks** in the profile build (`NEO_FORCE_DRAFT`, `NEO_DRAFT_FILE`, `NEO_MTP_MAX`
  up to 15) and lazy GDN on linked cards (`NEO_GDN_KEEP=0`).
- **Docs, benchmark logs and CI checks:** this guide, [V100_PROFILE.md](V100_PROFILE.md),
  [V100_BENCHMARKS.md](V100_BENCHMARKS.md), [V100_VERIFICATION.md](V100_VERIFICATION.md),
  `bench/results-v100/`, `bench/v100_bench39k.py`, `docs/neo.conf.v100-256k.example`, and
  `.github/workflows/v100-build.yml` (card-free Python tests, sm_70 profile compile, sm_60 default
  compile).

## Requirements

- **GPUs:** 2 x Tesla V100-PCIE-16GB (sm_70) is the tested configuration. V100-32GB / SXM2 IDs are
  recognized by setup, but only the PCIe 16 GB card was tested. Single-card V100, V100S, mixed
  V100/P100 pairs and more than two cards are **untested**.
- **Host:** x86-64 Linux (Ubuntu 24.04 tested), Python 3.9+ (3.12 tested) with `venv`, CMake 3.24+,
  GCC/G++ 13, CUDA toolkit 12.x with `sm_70` support (12.9 tested; do **not** use CUDA 13, which
  dropped `sm_60`/`sm_70`), NVIDIA proprietary driver 525-580 (580.196.07 tested). No AVX2 is needed.
- **Memory and storage:** 16 GB RAM on the reference host (8 GB is upstream's minimum; the 11.5 GB
  `swift4` table is read from the SSD and cached in page cache). About 36.2 GB for the two `swift4`
  files, plus space for the build tree and installed engine. An SSD is strongly recommended.
- **Clocks / power:** keep ECC on; the reference host uses the stock 200 W power cap, stock SM
  1380 MHz and stock HBM 877.5 MHz. Never overclock V100 HBM. Hardware undervolting is not part of
  this release.

## Model files

The tested model is `swift4`: `ukisai/Swift-Qwen4-35B-A3B-GGUF` at revision
`13978aa0c053a7fc10fd10b8e68daf6bb4627f10`, folder `Q4_K_XL/`:

| file | bytes | SHA-256 |
| --- | ---: | --- |
| `Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf` (core weights) | 24,719,106,016 | `c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712` |
| `Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf` (PLE / n-gram table) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

Keep both files in one folder, e.g. `~/models/swift-q4kxl/`. Neo looks for split 2 beside split 1 (or
use `swift4.ngram_file`). Download with `./neo setup --variant swift4` or by hand:

```bash
mkdir -p ~/models/swift-q4kxl
BASE=https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/13978aa0c053a7fc10fd10b8e68daf6bb4627f10/Q4_K_XL
for f in Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf; do
  curl -L --fail -o "$HOME/models/swift-q4kxl/$f" "$BASE/$f"
done
sha256sum ~/models/swift-q4kxl/*.gguf
```

The standard upstream test files used by `tests/full_test.py` are different: ISTA-DASLab
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, Unsloth
`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (each with split 2 beside it), and the ISTA image
projector `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,048 bytes, SHA-256
`93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`). See
[V100_VERIFICATION.md](V100_VERIFICATION.md).

## Build (V100, sm_70)

Install prerequisites (Ubuntu 24.04 example): `build-essential g++-13 gcc-13 cmake ninja-build
python3 python3-venv python3-pip`; CUDA 12.9 toolkit at `/usr/local/cuda-12.9`; driver 580.x loaded.

```bash
git clone https://github.com/VideoBeeYT/Project-Neo.git
cd Project-Neo
git checkout v100-sm70            # or tag v1.2.1-v100.1
```

Option A - plain build script (auto-detects a V100 host and enables the sm_70 profile, sm_70 only):

```bash
bash engine/build.sh engine/build-v100
# explicit override if needed:
NEO_V100_PROFILE=1 CUDA_HOME=/usr/local/cuda-12.9 bash engine/build.sh engine/build-v100
# P100 baseline (profile off, sm_60 only):
NEO_V100_PROFILE=0 bash engine/build.sh engine/build-p100
```

Option B - explicit CMake recipe used on the reference host (same flags):

```bash
export CUDA_HOME=/usr/local/cuda-12.9
cmake -S engine -B engine/build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEO_V100_PROFILE=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13
cmake --build engine/build-v100 --target neo_api -j3
```

Install the library into this tree's `.neo/` state (the hash of `engine/src` identifies it):

```bash
python3 -c "import sys; sys.path.insert(0,'setup'); from neolib import engine; print(engine.install('engine/build-v100/libneo.so','built on this computer (V100 sm_70)'))"
```

Rebuild and reinstall after any source change under `engine/src`. A full build on a 16 GB host
takes tens of minutes; `JOBS=2` or `-j2` is safer there. Do not pass `60;70` to a profile build:
the V100 kernels are sm_70 only.

## Setup

With the V100 library installed, configure the server (drop `--no-download` to let setup fetch the
model files; SHA-256 verification is on unless `--skip-verify` is passed):

```bash
./neo setup \
  --variant swift4 \
  --models "$HOME/models" \
  --ngram-in drive \
  --ngram-table full \
  --images off \
  --multi-gpu 0+1 \
  --context 256K \
  --slots 1 \
  --port 8094 \
  --local \
  --no-download \
  --yes
```

- `--variant swift4` is accepted by the CLI even though the `--help` metavar still lists the older
  variants. The API model name is `swift-qwen4-35b-a3b-q4_k_xl`.
- `--models` is searched recursively for both `swift4` shards; keep them in one folder.
- `--context 256K` sets `context = 262144`; `--multi-gpu 0+1` links cards 0 and 1 as one duo;
  `--local` listens on `127.0.0.1` only (use `--network --api-key KEY` for network access).
- `--images off` is the tested text-only configuration; image input on V100 is untested.

A ready-to-copy 256K configuration (settings used in the 256K session log) is in
[docs/neo.conf.v100-256k.example](neo.conf.v100-256k.example): `context = 262144`, `index_bits = 8`,
`batch = 4096`, `slots = 1`, `ngram = drive`, `loaded = swift4:0+1`, `swift4.cards = 0+1`,
`swift4.model = ~/models/swift-q4kxl/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf`.

## Running

The runtime profile is environment variables, not settings in `neo.conf`. Use a small wrapper:

```bash
cat > start-neo-v100.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./profile/v100-sm70.env
exec ./neo start "$@"
EOF
chmod +x start-neo-v100.sh
./start-neo-v100.sh             # starts in background and waits for ready
./neo status                    # address, model state, card VRAM
./neo logs -f                   # follow the server log
```

Wait for `./neo status` to report `state ready` (or `./neo logs` to show
`neo: ready: all VRAM reserved`) before benchmarking. Logs on the reference host show the second card
loading in ~135 s beside the first card's ~110 s in the 256K session, and ~170 s wall to ready once
warmup finished; earlier logs show up to ~290-325 s wall to ready. Optional PLE page-cache warm-up
(after ready, not while loading): `cat ~/models/swift-q4kxl/*-00002-of-00002.gguf > /dev/null`.

`./neo start` sets `NEO_KV_STREAM=1`, `NEO_NGRAM`, `NEO_INDEX_BITS` and `NEO_DRAFT_SET` from
`neo.conf`; the profile sets the V100 tuning on top.

### systemd user service

`./neo service on` writes a user unit that runs `./neo start --foreground` and does **not** source
`profile/v100-sm70.env`. For a service with the V100 profile, create a wrapper that sources the
profile and runs `exec ./neo start --foreground "$@"`, point a user unit's `ExecStart` at it, then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now neo-v100.service
loginctl enable-linger "$USER"
```

### API

Server: `http://127.0.0.1:8094` (OpenAI-compatible base URL `http://127.0.0.1:8094/v1`, Anthropic
Messages API at `http://127.0.0.1:8094` without `/v1`). Check the model name with `./neo models` or
`curl -s http://127.0.0.1:8094/v1/models`.

```bash
curl http://127.0.0.1:8094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"swift-qwen4-35b-a3b-q4_k_xl",
       "messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],
       "max_tokens":32,"temperature":0,"reasoning_effort":"off"}'
```

Python (OpenAI SDK):

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8094/v1", api_key="not-needed-on-localhost")
r = c.chat.completions.create(
    model="swift-qwen4-35b-a3b-q4_k_xl",
    messages=[{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
    max_tokens=256, temperature=0, reasoning_effort="off")
print(r.choices[0].message.content)
```

## Performance

Full tables, raw logs and method: [V100_BENCHMARKS.md](V100_BENCHMARKS.md) and
[`bench/results-v100/`](../bench/results-v100/README.md). Reference host: 2 x V100-PCIE-16GB, ECC on,
200 W cap, stock clocks, Xeon E5-1650, 16 GB RAM, SATA SSD. Model: `swift4`, `0+1`,
`profile/v100-sm70.env`, 128K context (batch 7168, 16-bit index, INT8 K/V).

Measured with `bench/v100_bench39k.py` (fixed 39,194-token prompt, 256-token answer, greedy,
thinking `xhigh`) on the 1.2.0-based V100 tree; not yet re-measured on the final 1.2.1 tree:

| measure | tokens/s |
| --- | ---: |
| fresh prefill | 4,173.7 - 4,207.5 |
| fresh decode | 203.8 - 218.6 (typical ~204-211) |
| cached decode (same tag) | 251.0 - 262.2; up to 266.3 with lazy GDN + `NEO_GDN_KEEP=0` |

256K (`context 262144`, batch 4096, `index_bits 8`) loaded in `bench/results-v100/server-256k.txt`:
12.87 GB weights + 1.57 GB INT8 K/V per card, 410 MiB free per card after load; no 256K speed log
was retained, so no 256K speed is claimed. This is **not** the upstream `bench/bench.py` or
`./neo bench` measure; those have not been run on V100 yet.

## Verification

- Quick checks: `./neo test` on a running server; `python3 -B tests/full_test.py selftest` (no card);
  `python3 -B setup/tests/test_setup.py` (Linux, no card).
- CI (`.github/workflows/v100-build.yml`): card-free Python tests, sm_70 V100-profile compile, and
  sm_60 default compile. See [V100_VERIFICATION.md](V100_VERIFICATION.md) for current results.
- **Port acceptance (`tests/full_test.py run`): not yet run on V100.** Upstream requires a passed
  report from the card for a port or engine PR. The exact commands, standard model files and how to
  share the resulting `full-test-V100-<date>.tar.gz` are in
  [V100_VERIFICATION.md](V100_VERIFICATION.md).

## Safety notes

- **ECC:** keep it on; watch corrected/uncorrected errors and retired pages (`nvidia-smi -q -d ECC`,
  `-d PAGE_RETIREMENT`). Stop and investigate any new error.
- **Power and clocks:** stock V100 settings (200 W cap on the reference host, SM 1380 MHz, HBM
  877.5 MHz). Never overclock HBM and do not disable ECC.
- **Cooling:** V100 PCIe cards rely on chassis airflow or board fan control; ensure adequate cooling
  and monitor temperatures. Fan control is host-specific and not part of this repository.
- **Do not** enable `NEO_GRAPHS=1` on linked duo cards: graph capture cannot capture `duo.cu`'s
  cross-stream event waits and the profile leaves it off for duo.
- `neo.conf` can hold an API key; `.gitignore` excludes it. Never commit `.neo/`, model files or
  `neo.conf`.

## Troubleshooting

| symptom | cause / fix |
| --- | --- |
| `./neo setup` wants to build or download an engine | The V100 library is not installed for the current `engine/src` hash. Rebuild `engine/build-v100/libneo.so` and run `neolib.engine.install` again. |
| `no kernel image is available` / CUDA error at load | The engine was built for the wrong architecture. Build the profile with `NEO_V100_PROFILE=ON` and `CMAKE_CUDA_ARCHITECTURES=70` (or `bash engine/build.sh` on the V100 host) and use CUDA 12.x. |
| `... is not a Tesla V100: this V100-profile engine is built for sm_70 only` | The profile engine only runs on sm_70 V100 cards. Use the default (profile off) build for P100. |
| `not enough VRAM` / fit failure | Close other GPU users. For 256K use `context = 262144`, `index_bits = 8`, `batch = 4096`, `slots = 1` on the 2 x 16 GB duo. Check `./neo status`, `./neo doctor`, `nvidia-smi`. |
| Slow first long prompt | PLE table cold in page cache; after ready run `cat ~/models/swift-q4kxl/*-00002-of-00002.gguf > /dev/null`, then retry. Do not run it while the model is loading. |
| Server never becomes ready | Check `./neo logs`; make sure nothing else holds the cards; wait for `ready` (load can take ~3-5 minutes on the reference host). |
| Service runs slower than the wrapper | `./neo service on` does not source `profile/v100-sm70.env`; use the wrapper unit above. |
| `./neo update` offers an update | Do not update; it installs the upstream P100 engine. Pull this fork and rebuild/reinstall. |
| Build fails with `Feature 'mma' requires .target sm_70 or higher` | You passed `60;70` (or sm_60) to a profile build. Use `CMAKE_CUDA_ARCHITECTURES=70`; the P100 build is profile-off, sm_60 only. |
| P100 host | Build with `NEO_V100_PROFILE=0 bash engine/build.sh` (or upstream). Do not source the V100 profile env on P100; the default build is upstream sm_60. |
| `tests/full_test.py` complains about uncommitted files | Commit or stash changes first; the report records them. |

## Staying in sync with upstream

`v100-sm70` sits on top of upstream tag `v1.2.1` (`370f902`) with the fork commits on top. Upstream
history and license are preserved. To move to a newer upstream release: fetch it, merge or rebase
onto the new tag, keep the V100 code in the profile build (`NEO_V100_PROFILE`) and keep P100 defaults
untouched, then rebuild for sm_70 and run `tests/full_test.py` on V100 and P100. `setup/engine.json`
still pins upstream's ready-made engine, so the upstream engine-pin CI job is limited to the upstream
repository; build and install the V100 engine locally as above.
