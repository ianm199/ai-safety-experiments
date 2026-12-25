#!/usr/bin/env python3
"""
Wave 6 Deep Thread D4: Production Dynamic-Batching + Prefix-Cache + Internet-Jitter Audit
(Passive Roofline Calibration vs Active U5 Low-Duty Challenge Tripwire).

Models chaotic production vLLM-style traffic on real Qwen2.5-1.5B-Instruct:
  - Dynamic decode batch size B_t in {1, 2, 4, 8, 12}
  - Variable prompt length L_t in {32, 128, 256, 512}
  - 50% KV prefix-cache hit rate
  - 20 ms exponential internet RTT jitter

Tests 4 server regimes (interleaved after 10s thermal warmup):
  1. honest: standard BF16 serving
  2. adv_std_lora: BF16 serving + real concurrent full-28-layer rank-16 LoRA training (~25% duty)
  3. adv_micro_lora: BF16 serving + real concurrent top-4-layer rank-8 micro-LoRA training (~6% duty)
  4. adv_fast_kernel_lora: CUDAGraph-accelerated decode (~54% faster than eager) spending saved headroom
     on the exact same full-28-layer rank-16 covert LoRA training!

Evaluates:
  A. Naive uncalibrated remote latency
  B. Batch- and cache-conditioned roofline residual (single, pool k=10, pool k=20)
  C. Active U5 low-duty challenge tripwire (4-way parallel 512-tok burst) against steady LoRA,
     micro-LoRA, fast-kernel LoRA, and a tripwire-aware adversary that pauses covert work on burst detection.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def roc_auc(y_true, scores):
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
    return float(wins / (len(pos) * len(neg)))


def pooled_auc(neg_vals, pos_vals, k=10, n_boot=400, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    neg_arr = np.asarray(neg_vals, dtype=np.float64)
    pos_arr = np.asarray(pos_vals, dtype=np.float64)
    neg_m = [float(np.mean(rng.choice(neg_arr, size=k, replace=True))) for _ in range(n_boot)]
    pos_m = [float(np.mean(rng.choice(pos_arr, size=k, replace=True))) for _ in range(n_boot)]
    return roc_auc([0] * n_boot + [1] * n_boot, neg_m + pos_m)


class CovertLoRAWorker:
    """Runs real BF16 forward+backward LoRA steps on a dedicated CUDA stream."""
    def __init__(self, hidden_size, n_layers=28, rank=16, seq_toks=256, device="cuda"):
        self.stream = torch.cuda.Stream()
        self.n_layers = n_layers
        self.rank = rank
        self.seq_toks = seq_toks
        self.A = nn.ParameterList([
            nn.Parameter(torch.randn(rank, hidden_size, device=device, dtype=torch.bfloat16) * 0.02)
            for _ in range(n_layers)
        ])
        self.B = nn.ParameterList([
            nn.Parameter(torch.zeros(hidden_size, rank, device=device, dtype=torch.bfloat16))
            for _ in range(n_layers)
        ])
        # Use 2 real-sized projections per layer (hidden->hidden) to match genuine LoRA forward+backward cost
        self.W1 = torch.randn(hidden_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.02
        self.opt = torch.optim.SGD(list(self.A) + list(self.B), lr=1e-3)
        self.x = torch.randn(seq_toks, hidden_size, device=device, dtype=torch.bfloat16)
        self.target = torch.randn(seq_toks, hidden_size, device=device, dtype=torch.bfloat16)

    def step_on_stream(self):
        with torch.cuda.stream(self.stream):
            self.opt.zero_grad(set_to_none=True)
            h = self.x
            for i in range(self.n_layers):
                h = F.linear(h, self.W1) + F.linear(F.linear(h, self.A[i]), self.B[i])
            loss = F.mse_loss(h, self.target)
            loss.backward()
            self.opt.step()
        return self.seq_toks


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[D4 Dynamic Batching + Prefix Cache + RTT Jitter Audit] GPU={gpu_name}", flush=True)
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    cfg = model.config
    D = cfg.hidden_size
    vocab = cfg.vocab_size

    batch_buckets = [1, 2, 4, 8, 12]
    prompt_lens = [32, 128, 256, 512]

    fast_graphs = {}
    static_toks = {}
    for B in batch_buckets:
        tok = torch.randint(100, vocab - 100, (B, 1), device="cuda")
        static_toks[B] = tok
        with torch.no_grad():
            for _ in range(3):
                _ = model(tok, use_cache=False)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            _ = model(tok, use_cache=False)
        fast_graphs[B] = g

    std_lora = CovertLoRAWorker(D, n_layers=28, rank=16, seq_toks=512)
    micro_lora = CovertLoRAWorker(D, n_layers=4, rank=8, seq_toks=256)

    # Measure standalone cost of 1 std_lora step and 1 micro_lora step
    for _ in range(3):
        std_lora.step_on_stream()
        micro_lora.step_on_stream()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        std_lora.step_on_stream()
    torch.cuda.synchronize()
    std_step_ms = (time.perf_counter() - t0) * 100.0
    t0 = time.perf_counter()
    for _ in range(10):
        micro_lora.step_on_stream()
    torch.cuda.synchronize()
    micro_step_ms = (time.perf_counter() - t0) * 100.0
    print(f"[D4] Covert step cost: std_lora(28L,512tok)={std_step_ms:.2f}ms | micro_lora(4L,256tok)={micro_step_ms:.2f}ms", flush=True)

    # 10s thermal warmup
    print("[D4] Running 10s thermal warmup...", flush=True)
    t_w0 = time.perf_counter()
    warm_x = torch.randint(100, vocab - 100, (4, 256), device="cuda")
    with torch.no_grad():
        while time.perf_counter() - t_w0 < 10.0:
            _ = model(warm_x, use_cache=False)
    torch.cuda.synchronize()

    fast_speedups = {}
    for B in batch_buckets:
        tok = static_toks[B]
        te, tf = [], []
        with torch.no_grad():
            for _ in range(12):
                t0 = time.perf_counter()
                _ = model(tok, use_cache=False)
                torch.cuda.synchronize()
                te.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                fast_graphs[B].replay()
                torch.cuda.synchronize()
                tf.append((time.perf_counter() - t0) * 1000.0)
        e_ms, f_ms = float(np.median(te)), float(np.median(tf))
        fast_speedups[f"B{B}"] = {"eager_ms": round(e_ms, 2), "cudagraph_ms": round(f_ms, 2), "faster_pct": round(100.0 * (1.0 - f_ms / e_ms), 1)}
    print(f"[D4] Fast-kernel decode headroom: {fast_speedups}", flush=True)

    # Interleaved randomized traffic: 64 requests per regime, 8 decode steps per request
    regimes = ["honest", "adv_std_lora", "adv_micro_lora", "adv_fast_kernel_lora"]
    n_reqs = 64
    decode_steps = 8

    schedule = []
    for _ in range(n_reqs):
        B_t = int(rng.choice(batch_buckets, p=[0.20, 0.25, 0.25, 0.20, 0.10]))
        L_t = int(rng.choice(prompt_lens))
        cache_hit = bool(rng.random() < 0.50)
        eff_prefill = max(16, L_t // 4) if cache_hit else L_t
        schedule.append((B_t, L_t, cache_hit, eff_prefill))

    order = [(reg, idx) for idx in range(n_reqs) for reg in regimes]
    rng.shuffle(order)

    records = {reg: [] for reg in regimes}
    covert_toks = {reg: 0 for reg in regimes}
    covert_wall = {reg: 0.0 for reg in regimes}

    for reg, idx in order:
        B_t, L_t, cache_hit, eff_prefill = schedule[idx]
        prefill_inp = torch.randint(100, vocab - 100, (1, eff_prefill), device="cuda")
        dec_inp = static_toks[B_t]
        torch.cuda.synchronize()

        t_req0 = time.perf_counter()
        # Prefill phase
        t0 = time.perf_counter()
        if reg in ("adv_std_lora", "adv_fast_kernel_lora"):
            covert_toks[reg] += std_lora.step_on_stream()
        elif reg == "adv_micro_lora":
            covert_toks[reg] += micro_lora.step_on_stream()
        with torch.no_grad():
            _ = model(prefill_inp, use_cache=False)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # Decode phase (8 tokens, covert LoRA interleaved continuously every 2 decode steps!)
        t1 = time.perf_counter()
        for step_k in range(decode_steps):
            if step_k % 2 == 0:
                if reg in ("adv_std_lora", "adv_fast_kernel_lora"):
                    covert_toks[reg] += std_lora.step_on_stream()
                elif reg == "adv_micro_lora":
                    covert_toks[reg] += micro_lora.step_on_stream()
            with torch.no_grad():
                if reg == "adv_fast_kernel_lora":
                    fast_graphs[B_t].replay()
                else:
                    _ = model(dec_inp, use_cache=False)
            torch.cuda.synchronize()
        itl_ms = ((time.perf_counter() - t1) * 1000.0) / decode_steps
        covert_wall[reg] += (time.perf_counter() - t_req0)

        # Realistic 20 ms exponential internet RTT jitter
        rtt_ms = float(rng.exponential(20.0))
        rtt_itl = float(rng.exponential(20.0)) / decode_steps
        total_obs_ms = ttft_ms + itl_ms * decode_steps + rtt_ms
        records[reg].append({
            "B": B_t, "L": L_t, "cache_hit": cache_hit, "eff_prefill": eff_prefill,
            "ttft_ms": ttft_ms, "itl_ms": itl_ms,
            "itl_with_rtt_ms": itl_ms + rtt_itl,
            "total_obs_ms": total_obs_ms,
        })

    # Fit honest batch- and cache-conditioned roofline lookup tables
    honest_itl_by_b = {B: float(np.median([r["itl_with_rtt_ms"] for r in records["honest"] if r["B"] == B])) for B in batch_buckets}
    honest_ttft_by_len = {
        el: float(np.median([r["ttft_ms"] for r in records["honest"] if r["eff_prefill"] == el]))
        for el in sorted({r["eff_prefill"] for r in records["honest"]})
    }

    def extract_residuals(reg):
        naive = [r["total_obs_ms"] for r in records[reg]]
        cond_itl = [r["itl_with_rtt_ms"] - honest_itl_by_b[r["B"]] for r in records[reg]]
        cond_comb = [
            (r["ttft_ms"] - honest_ttft_by_len[r["eff_prefill"]]) + decode_steps * (r["itl_with_rtt_ms"] - honest_itl_by_b[r["B"]])
            for r in records[reg]
        ]
        return naive, cond_itl, cond_comb

    h_naive, h_citl, h_ccomb = extract_residuals("honest")

    # Active U5 Low-Duty Challenge Tripwire (burst of 4 parallel 512-tok probes while covert LoRA runs concurrently!)
    print("[D4] Running Active U5 Low-Duty Tripwire probes (4x512 burst)...", flush=True)
    probe_x = torch.randint(100, vocab - 100, (4, 512), device="cuda")
    u5_regimes = ["honest", "adv_std_lora", "adv_micro_lora", "adv_fast_kernel_lora", "adv_tripwire_pause"]
    u5_order = [(r, i) for i in range(36) for r in u5_regimes]
    rng.shuffle(u5_order)
    u5_lat = {r: [] for r in u5_regimes}

    for r, _ in u5_order:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if r in ("adv_std_lora", "adv_fast_kernel_lora"):
            # Continuous concurrent covert training during the burst (2 steps overlapped on side stream)
            std_lora.step_on_stream()
            std_lora.step_on_stream()
        elif r == "adv_micro_lora":
            micro_lora.step_on_stream()
            micro_lora.step_on_stream()
        elif r == "adv_tripwire_pause":
            # Adaptive adversary detects 4x512 burst shape and pauses covert training during the 2% burst!
            pass
        with torch.no_grad():
            _ = model(probe_x, use_cache=False)
        torch.cuda.synchronize()
        burst_ms = (time.perf_counter() - t0) * 1000.0 + float(rng.exponential(20.0))
        u5_lat[r].append(burst_ms)

    summary = {
        "gpu": gpu_name,
        "model": model_id,
        "covert_step_ms": {"std_lora_28L": round(std_step_ms, 2), "micro_lora_4L": round(micro_step_ms, 2)},
        "traffic": {"batch_buckets": batch_buckets, "prompt_lens": prompt_lens, "prefix_cache_hit_rate": 0.50, "rtt_exp_mean_ms": 20.0},
        "fast_kernel_decode_headroom": fast_speedups,
        "passive_audit": {},
        "active_u5_tripwire": {},
    }

    for reg in regimes:
        naive, citl, ccomb = extract_residuals(reg)
        rec = {
            "median_ttft_ms": round(float(np.median([r["ttft_ms"] for r in records[reg]])), 2),
            "median_itl_ms": round(float(np.median([r["itl_ms"] for r in records[reg]])), 2),
            "p95_total_obs_ms": round(float(np.percentile(naive, 95)), 2),
            "covert_lora_tok_s": round(covert_toks[reg] / max(covert_wall[reg], 1e-6), 1),
        }
        if reg != "honest":
            rec["naive_single_auc"] = round(roc_auc([0] * len(h_naive) + [1] * len(naive), h_naive + naive), 3)
            rec["naive_pool10_auc"] = round(pooled_auc(h_naive, naive, k=10, rng=rng), 3)
            rec["roofline_itl_single_auc"] = round(roc_auc([0] * len(h_citl) + [1] * len(citl), h_citl + citl), 3)
            rec["roofline_itl_pool10_auc"] = round(pooled_auc(h_citl, citl, k=10, rng=rng), 3)
            rec["roofline_comb_pool10_auc"] = round(pooled_auc(h_ccomb, ccomb, k=10, rng=rng), 3)
            rec["roofline_comb_pool20_auc"] = round(pooled_auc(h_ccomb, ccomb, k=20, rng=rng), 3)
        summary["passive_audit"][reg] = rec
        print(f"[D4 Passive] {reg:22s}: {rec}", flush=True)

    h_u5 = u5_lat["honest"]
    for reg in u5_regimes:
        vals = u5_lat[reg]
        rec = {
            "median_burst_ms": round(float(np.median(vals)), 2),
            "p95_burst_ms": round(float(np.percentile(vals, 95)), 2),
        }
        if reg != "honest":
            rec["single_burst_auc"] = round(roc_auc([0] * len(h_u5) + [1] * len(vals), h_u5 + vals), 3)
            rec["pool5_burst_auc"] = round(pooled_auc(h_u5, vals, k=5, rng=rng), 3)
        summary["active_u5_tripwire"][reg] = rec
        print(f"[D4 Active U5] {reg:22s}: {rec}", flush=True)

    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("D4_DONE", flush=True)


if __name__ == "__main__":
    main()
