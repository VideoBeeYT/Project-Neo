# V100 port: verification status and how to run the upstream full test

> **ABANDONED / NO LONGER MAINTAINED.** This Tesla V100 fork was published only so the Project Neo owner could see the V100 fork himself. It is not maintained. On Tesla V100, [BeeFast](https://github.com/VideoBeeYT/BeeFast) is much faster. The upstream [JahadTK/Project-Neo](https://github.com/JahadTK/Project-Neo) remains the official Project Neo project.

Upstream's rule for a port (wiki: *Contributing*, section *The full test*):

> `tests/full_test.py` runs every test in one command. It is for people who changed Neo's code or ported it
> to another card... A pull request with a port or a change to the engine needs a passed report from the
> card it is for. We then run the same code on P100s, where nothing may change or get slower. Keep code for
> another card apart from the P100's, and send it in parts: support first, then each speedup.

The script writes `full-test-CARD-DATE.tar.gz` (report and logs, with user name, computer name and
folders removed) and `python3 tests/full_test.py compare THEIRS OURS` compares two reports of the same
model files. Results are shared by attaching that archive to an issue or pull request at
<https://github.com/JahadTK/Project-Neo>; the script sends nothing anywhere. This fork does **not** open an
upstream issue or pull request on your behalf.

## Current status (release `v1.2.1-v100.1`)

| check | status |
| --- | --- |
| Upstream base | v1.2.1 (`370f902`), unchanged upstream history below the fork commits |
| Card-free Python tests (setup, server, `full_test.py selftest`) | **PASS** - GitHub Actions [`v100-build` run 52594938193](https://github.com/VideoBeeYT/Project-Neo/actions/runs/52594938193) on commit `7cb3589` (Python 3.12): setup tests, server tests, `tests/full_test.py selftest` |
| V100 profile engine compiles (sm_70, CUDA 12.9, card-free CI) | **PASS** - same [run 52594938193](https://github.com/VideoBeeYT/Project-Neo/actions/runs/52594938193), CUDA 12.9 container, `NEO_V100_PROFILE=ON`, `CMAKE_CUDA_ARCHITECTURES=70`: `neo_api`, `neo_cli`, `duo_dump`, `len_dump`, `test_slots`, `test_restore`, `test_store_sizes`, `test_logprobs`, `test_multi_ctx`, `test_shared_store` built (compile only, no GPU) |
| Default P100 engine compiles (sm_60, no profile, card-free CI) | **PASS** - same [run 52594938193](https://github.com/VideoBeeYT/Project-Neo/actions/runs/52594938193), CUDA 12.9 container, profile off, `CMAKE_CUDA_ARCHITECTURES=60`: `neo_api` built (compile only, no GPU) |
| Runtime on reference 2 x V100-16GB host | V100 profile engine built and served `swift4` in the 1.2.0-based working tree; 128K and 256K sessions logged in `bench/results-v100/server-128k.txt` and `server-256k.txt`; 39K benchmark logs in `bench/results-v100/` |
| `tests/full_test.py run` on V100 | **NOT RUN yet** (requires two idle V100s and the standard upstream models; see below) |
| `./neo bench` / Scream-P100 `bench.py` table on V100 | **NOT RUN yet**; the published numbers use `bench/v100_bench39k.py` (different methodology) |
| Accuracy gates on V100 (perplexity, logits vs reference, needles, known answers) | **NOT RUN yet** as a `full_test.py` report |
| V100 single-card, V100S, `slots > 1`, images, other models | **untested** (V100S explicitly untested) |

What the runtime logs do establish: the V100 profile built for sm_70 on the reference host loaded and
served `swift4` on two V100-PCIE-16GB cards with 128K context (batch 7168, 16-bit index, INT8 K/V) and
loaded 256K context (batch 4096, 8-bit index, 1.57 GB INT8 K/V per card, 410 MiB free after load).
They do **not** establish that the final 1.2.1-based tree has been re-measured or has passed the full
test. The build change for the final tree is that the V100 profile is now strictly sm_70-only (the
profiled kernels emit `mma.sync` for sm_70 and cannot be compiled in an sm_60 pass), so both builds are
compiled separately.

## How to run the full test on V100

Requirements: two idle V100s (reference: 2 x V100-PCIE-16GB), CUDA 12.x (12.9 tested), a host compiler
CUDA accepts (gcc/g++ 13), CMake 3.24+, Python 3.9+, at least 16 GB RAM, 5 GB free disk beside the models
on an SSD, and the standard upstream test models (not `swift4`):

- `IQ3_XXS-00001-of-00002.gguf` (ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`) with its
  split 2 beside it;
- `UD-Q4_K_XL-00001-of-00002.gguf` (Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`) with its
  split 2 beside it;
- `mmproj-Qwen4-35B-A3B-BF16.gguf` (ISTA-DASLab image projector, 902,822,048 bytes).

```bash
# 1. Build the engine and every test binary into engine/build.
#    On a V100 host build.sh now auto-selects the sm_70 V100 profile; NEO_V100_PROFILE=1 forces it.
bash engine/build.sh

# 2. Packages for the server and the two SDK tests.
./neo setup ...                            # once, so its private Python venv exists
python3 -m venv sdk && sdk/bin/pip install openai anthropic pydantic

# 3. Commit first: the report records the commit and any uncommitted changes.
git status

# 4. Run everything (hours; two cards are taken completely; it asks before starting unless --yes).
python3 tests/full_test.py run \
  --one /path/to/IQ3_XXS-00001-of-00002.gguf \
  --two /path/to/UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --cards 0,1 --build engine/build \
  --sdk-python sdk/bin/python \
  --faster 1.65 --yes
```

- `--faster 1.65` only scales the time estimate for V100; `--estimate` prints the estimate without
  starting; `--resume` continues after an interruption; `--only` runs a subset but yields `INCOMPLETE`.
- The script writes `full-test/report.md`, `full-test/report.json` and
  `full-test-V100-<date>.tar.gz` (the exact file name is printed at the end).
- Compare with an upstream report of the same model files, if one is available:
  `python3 tests/full_test.py compare THEIR_REPORT.tar.gz full-test-V100-<date>.tar.gz`.
- Share: attach `full-test-V100-<date>.tar.gz` to an issue or pull request at
  <https://github.com/JahadTK/Project-Neo> (or open an issue at
  <https://github.com/VideoBeeYT/Project-Neo> with the archive and host details). Do not paste API keys or
  `neo.conf`; the report is designed to strip personal paths and names, but read it before posting.

This fork is **abandoned and no longer maintained**; it was published only so the Project Neo owner
could see the V100 fork himself. On Tesla V100, BeeFast (https://github.com/VideoBeeYT/BeeFast) is much
faster. The upstream JahadTK/Project-Neo remains the official Project Neo project. No `full_test.py`
report exists for this fork and it is not an upstream-accepted port.
