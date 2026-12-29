# V100 benchmarks

> **ABANDONED / NO LONGER MAINTAINED.** This Tesla V100 fork was published only so the Project Neo owner could see the V100 fork himself. It is not maintained. On Tesla V100, [BeeFast](https://github.com/VideoBeeYT/BeeFast) is much faster. The upstream [JahadTK/Project-Neo](https://github.com/JahadTK/Project-Neo) remains the official Project Neo project.

Measured on the reference host in December 2026 with the V100 (sm_70) profile and the `swift4` model
variant. Raw logs and the full method are in [`bench/results-v100/`](../bench/results-v100/README.md);
the benchmark script is [`bench/v100_bench39k.py`](../bench/v100_bench39k.py).

These are **not** the same measure as the tables in the upstream README and wiki: those use
Scream-P100's `bench/bench.py` (`fresh`, `edit`, `long`) or `./neo bench`. The numbers below come from
one fixed **39,194-token** prompt (summarize technical notes in about 100 words), a 256-token answer,
greedy (`temperature 0.0`) and thinking effort `xhigh`. A "fresh" run reads the prompt and writes the
answer; "cached" repeats the same conversation tag and measures warm decode only. A direct
`bench/bench.py` / `./neo bench` run on V100 has not been done yet.

## Reference host

- 2 x Tesla V100-PCIE-16GB (80 SM, sm_70, PCIe Gen 3 x16), ECC on, 200 W cap, stock clocks (SM 1380 MHz, HBM 877.5 MHz)
- Intel Xeon E5-1650 (6 cores, no AVX2), 16 GB RAM, 115 GB SATA SSD
- Ubuntu 24.04, CUDA 12.9, GCC 13, Python 3.12, NVIDIA driver 580.196.07
- `swift4` (Swift Qwen4-35B-A3B Q4_K_XL + 11.5 GB IQ4_NL table on SSD), cards `0+1` as one
- `profile/v100-sm70.env`; 128K runs: `context 131072`, `batch 7168`, 16-bit index, INT8 K/V

## Results

### 1.2.0 lineage, 128K context

The numbers below were measured on the 1.2.0-based V100 working tree (the same V100 kernels and runtime
profile this fork carries, before the rebase onto upstream 1.2.1). They have **not** been re-measured on
the final 1.2.1-based tree yet.

| run (raw log in `bench/results-v100/`) | fresh prefill tok/s | fresh decode tok/s | cached decode tok/s |
| --- | ---: | ---: | ---: |
| `base` | 4,202.7 | 211.3 | 255.5 / 255.6 / 255.5 |
| `nc` | 4,173.7 | 204.0 | 251.6 / 251.5 / 251.7 |
| `fastwarm` | 4,207.5 | 203.8 | 251.0 / 251.4 / 251.2 |
| `fastfull` | 4,207.5 | 206.8 | 254.1 / 254.3 / 252.2 |
| `lazy` (lazy GDN on linked cards) | 4,207.1 | 218.6 | 262.2 / 261.9 / 261.8 |
| `keep0` (`NEO_GDN_KEEP=0`) | 4,100.9 | 145.6 * | 251.1 / 255.6 / 249.7 |
| `keep0b` (lazy GDN + `NEO_GDN_KEEP=0`) | - | - | 255.3 / 266.3 / 266.0 / 266.3 |

\* First request after a cold server start; an outlier, not the steady-state fresh decode. `keep0b` only
re-ran cached tags. A separate fresh-tag autobench (`A`/`B`/`C`) gave 4,077.9 / 4,192.5 / 4,095.5 tok/s
prefill and 188.4 / 207.0 / 206.7 tok/s fresh decode.

Summary for the tested profile: **~4.17–4.21k tok/s** fresh prefill, **~204–219 tok/s** fresh decode,
and **~251–262 tok/s** cached decode (up to **266.3 tok/s** with lazy GDN and `NEO_GDN_KEEP=0`) on the
39K prompt.

### 1.1.0 lineage, 128K context (for reference)

| run | fresh prefill tok/s | fresh decode tok/s | cached decode tok/s |
| --- | ---: | ---: | ---: |
| `int8cs` (INT8 K/V, sm_70 `.cs` loads) | 3,962.2 | 182.1 | 251.9 / 252.6 / 252.7 |
| `int4cs` (`NEO_KV_INT4=1`, `.cs` loads) | 3,955.6 | 184.7 | 230.6 / 230.4 / 230.7 |
| `final` | 3,988.8 | 188.2 | 233.2 / 233.1 / 233.1 |

INT4 K/V saves ~352 MiB per card at 128K but is ~9% slower warm decode, so the profile keeps INT8 K/V.
Three-domain fresh runs at 39K (`domains`): prose 190.9, code 177.1, structured 183.3 tok/s decode
(3,891.7 / 3,878.7 / 3,731.0 tok/s prefill).

### 256K context

`bench/results-v100/server-256k.txt` is the server log of a 256K load (`context 262144`, `batch 4096`,
`index_bits 8`, INT8 K/V, `swift4` on `0+1`):

- weights 12.87 GB per card, INT8 K/V 1.57 GB per card, 410 MiB free per card after load (312 MiB
  reported free when ready);
- second card loaded in 135.2 s beside the first card's 109.7 s (parallel two-card load);
- server reported `ctx 262144, batch 4096, index 8 bits, effort xhigh` and served requests.

No 256K speed log was retained, so no 256K speed is claimed. The 128K server log is
`bench/results-v100/server-128k.txt` (131072 context, batch 7168, 16-bit index, 268 MiB free per card
after load).

## Limits

- Only `swift4` on 2 x V100-16GB (`0+1`) is measured; single-card V100, `slots > 1`, images and other
  models are untested here.
- 300+ tok/s decode on 2 x V100-16GB is not claimed for this GGUF model and profile.
- V100S is untested.
