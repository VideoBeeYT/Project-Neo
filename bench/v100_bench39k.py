#!/usr/bin/env python3
"""V100 39K-prompt benchmark used for the results in bench/results-v100/.

One fixed 39,194-token prompt, a 256-token answer, greedy, thinking effort xhigh.
The first request with a new tag reads the prompt and writes the answer; later
requests with the same tag reuse the stored conversation snapshot (warm decode).

Usage: python3 bench/v100_bench39k.py [TAG ...]     (default tags: A B C)
Env:   V100_BENCH_URL   default http://127.0.0.1:8094/v1/chat/completions
       V100_BENCH_MODEL default swift-qwen4-35b-a3b-q4_k_xl
"""
import json, os, sys, time, urllib.request

PARA = ("The Volta V100 GPU has 5120 CUDA cores, 640 tensor cores, 16 GB HBM2 with 900 GB/s bandwidth, and executes the mma.sync.aligned.m8n8k4 FP16 tensor core instruction. "
        "A mixture-of-experts model routes each token to top-k experts out of many, so decode is memory bandwidth bound while prefill can exploit tensor cores. "
        "Attention with two key-value heads and sixteen query heads compresses keys and values, and rotary position embeddings rotate only sixty-four of the 256 head dimensions. ")
URL = os.environ.get("V100_BENCH_URL", "http://127.0.0.1:8094/v1/chat/completions")
MODEL = os.environ.get("V100_BENCH_MODEL", "swift-qwen4-35b-a3b-q4_k_xl")

def run(tag):
    long_text = (f"[note {tag}] " + PARA) + "\n\n" + "\n\n".join(f"[{i}] {PARA}" for i in range(1, 302))
    prompt = "Read the following technical notes carefully and then summarize the key hardware facts in about one hundred words.\n\n" + long_text
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256,
            "temperature": 0.0, "reasoning_effort": "xhigh"}
    t0 = time.time()
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    u = d.get("usage", {}); tm = d.get("timings", {})
    return {"run": tag, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "prompt_ms": round(tm.get("prompt_ms", 0), 1), "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
            "pred_ms": round(tm.get("predicted_ms", 0), 1), "pred_tps": round(tm.get("predicted_per_second", 0), 1),
            "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"), "steps": tm.get("steps"),
            "wall": round(time.time() - t0, 2),
            "preview": (d["choices"][0]["message"].get("content") or "")[:80]}

for tag in (sys.argv[1:] or list("ABC")):
    print(json.dumps(run(tag)), flush=True)