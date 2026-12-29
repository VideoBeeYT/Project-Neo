> **ABANDONED / NO LONGER MAINTAINED.** This Tesla V100 fork was published only so the Project Neo owner could see the V100 fork himself. It is not maintained. On Tesla V100, [BeeFast](https://github.com/VideoBeeYT/BeeFast) is much faster. The upstream [JahadTK/Project-Neo](https://github.com/JahadTK/Project-Neo) remains the official Project Neo project.

Measurements of the Project Neo V100 (sm_70) profile, December 2026.

Reference host: 2 x Tesla V100-PCIE-16GB (80 SM, sm_70, PCIe Gen 3 x16), ECC on, 200 W power cap per card, stock clocks (SM 1380 MHz, HBM 877.5 MHz); Intel Xeon E5-1650 (6 cores, no AVX2), 16 GB RAM, 115 GB SATA SSD; Ubuntu 24.04, CUDA 12.9, GCC 13, Python 3.12, NVIDIA driver 580.196.07.

Model: Swift Qwen4-35B-A3B Q4_K_XL (variant `swift4`, UkisAI): core weights + 11.5 GB IQ4_NL table read from the SSD (`ngram = drive`), on two cards as one (`0+1`). The 1.2.0 runs used context 131072, batch 7168, 16-bit index, INT8 K/V (`server-128k.txt`); the V100 runtime profile is `profile/v100-sm70.env` (80-SM decode grids, MTP cap 8, minimum 2 drafts, 32K draft vocab, mapped-host small duo mailboxes, dense/HC/attention Volta prompt kernels).

Method: `bench/v100_bench39k.py`, one fixed 39,194-token prompt, answer up to 256 tokens, greedy (`temperature: 0.0`), `reasoning_effort: xhigh` (thinking on, the server's default), streaming off. Each run writes JSON lines with the server's timings. A *fresh* run uses a new conversation tag: the prompt is read from scratch and then the answer is written. The clustered rows after it reuse the stored conversation snapshot (prompt reading a few ms) and measure warm decode only. Loop guard is the server default (`nudge`); nothing else runs on the host during the runs.

The numbers below were measured on the **1.2.0-based V100 working tree** (the V100 kernels and runtime profile that this fork carries, before the rebase onto upstream 1.2.1). They have **not been re-measured on the final 1.2.1-based tree** yet; see `docs/V100_VERIFICATION.md`. Raw logs are in this folder as found on the reference host.

### 1.2.0 lineage (128K context)

| raw log (`1.2.0-swift4-0+1-39k-*.jsonl`) | fresh prefill tok/s | fresh decode tok/s | cached decode tok/s (repeats) |
| --- | ---: | ---: | ---: |
| `base` | 4,202.7 | 211.3 | 255.5 / 255.6 / 255.5 |
| `nc` | 4,173.7 | 204.0 | 251.6 / 251.5 / 251.7 |
| `fastwarm` | 4,207.5 | 203.8 | 251.0 / 251.4 / 251.2 |
| `fastfull` | 4,207.5 | 206.8 | 254.1 / 254.3 / 252.2 |
| `lazy` (lazy GDN on linked cards) | 4,207.1 | 218.6 | 262.2 / 261.9 / 261.8 |
| `keep0` (`NEO_GDN_KEEP=0`) | 4,100.9 | 145.6 * | 251.1 / 255.6 / 249.7 |
| `keep0b` (lazy GDN + `NEO_GDN_KEEP=0`) | - | - | 255.3 / 266.3 / 266.0 / 266.3 |

\* First request after a cold server start; an outlier, not the steady-state fresh decode. `keep0b` only re-ran cached tags.

`1.2.0-swift4-0+1-autobench-39k.txt` is a separate `bench/v100_bench39k.py` run with three fresh tags (A, B, C): 4,077.9 / 4,192.5 / 4,095.5 tok/s prefill and 188.4 / 207.0 / 206.7 tok/s fresh decode.

### 1.1.0 lineage (128K context, for reference)

| raw log (`1.1.0-swift4-0+1-39k-*.jsonl`) | fresh prefill tok/s | fresh decode tok/s | cached decode tok/s |
| --- | ---: | ---: | ---: |
| `int8cs` (INT8 K/V, sm_70 `.cs` loads) | 3,962.2 | 182.1 | 251.9 / 252.6 / 252.7 |
| `int4cs` (`NEO_KV_INT4=1`, `.cs` loads) | 3,955.6 | 184.7 | 230.6 / 230.4 / 230.7 |
| `final` | 3,988.8 | 188.2 | 233.2 / 233.1 / 233.1 |

`1.1.0-swift4-0+1-39k-domains.jsonl` has fresh runs with three different 39K prompts: prose 3,891.7 prefill / 190.9 decode, code 3,878.7 / 177.1, structured 3,731.0 / 183.3 (tok/s). INT4 K/V saves ~352 MiB per card at 128K but costs ~9% warm decode, so the profile keeps INT8 K/V and INT4 is opt-in.

### 256K context

`server-256k.txt` is the server log of a 256K load (`context = 262144`, `batch = 4096`, `index_bits = 8`, INT8 K/V, `swift4` on `0+1`):

- weights 12.87 GB per card, INT8 K/V 1.57 GB per card, 410 MiB free per card after load (312 MiB reported free once ready);
- second card loaded in 135.2 s beside the first card's 109.7 s;
- server reported `ctx 262144, batch 4096, index 8 bits, effort xhigh` and served requests.

No 256K speed log was retained, so no 256K speed is claimed here. `server-128k.txt` is the corresponding 128K load log (131072 context, batch 7168, 16-bit index, 268 MiB free per card after load).
