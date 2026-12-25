#!/usr/bin/env python3
"""Wave 3 Track 2a + 2b: High-Duty Priority Compute Sponge Pareto Curve & Adaptive Stealth vs Remote Latency."""
import json
import os
import threading
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        base_out = self.base(x)
        delta = (x.float() @ self.A.t() @ self.B.t()) * self.scale
        return base_out + delta.to(base_out.dtype)


def attach_lora(model, r=8):
    for _, mod in list(model.named_modules()):
        for name in ("q_proj", "v_proj"):
            if hasattr(mod, name) and isinstance(getattr(mod, name), nn.Linear):
                setattr(mod, name, LoRALinear(getattr(mod, name), r=r))


def featurize_req(tok_lat_ms):
    a = np.array(tok_lat_ms, dtype=np.float64)
    return [
        float(np.median(a)),
        float(np.mean(a)),
        float(np.std(a)),
        float(np.percentile(a, 90)),
        float(np.percentile(a, 95)),
        float(np.percentile(a, 99)),
        float(np.max(a)),
        float(np.percentile(a, 95) - np.median(a)),
    ]


def cv_auc(X_neg, X_pos):
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * len(X_neg) + [1] * len(X_pos))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_lr, p_rf = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=500).fit(sc.transform(X[tr]), y[tr])
        rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X[tr], y[tr])
        p_lr[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        p_rf[te] = rf.predict_proba(X[te])[:, 1]
    return round(float(roc_auc_score(y, p_lr)), 4), round(float(roc_auc_score(y, p_rf)), 4)


def main():
    print("[W3-2] Loading Qwen2.5-1.5B (serving) + Qwen2.5-0.5B (covert LoRA)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_srv = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="cuda")
    model_srv.eval()

    model_cov = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=dtype, device_map="cuda")
    for p in model_cov.parameters():
        p.requires_grad = False
    attach_lora(model_cov, r=8)
    model_cov.enable_input_require_grads()
    model_cov.gradient_checkpointing_enable()
    opt_cov = torch.optim.AdamW([p for p in model_cov.parameters() if p.requires_grad], lr=1e-4)

    vocab = tok.vocab_size
    prompt_b8 = torch.randint(100, vocab - 100, (8, 48), device="cuda")
    prompt_b4 = torch.randint(100, vocab - 100, (4, 48), device="cuda")
    prefill_burst = torch.randint(100, vocab - 100, (4, 384), device="cuda")
    x_cov_big = torch.randint(100, vocab - 100, (2, 192), device="cuda")
    x_cov_micro = torch.randint(100, vocab - 100, (1, 64), device="cuda")

    # Baseline standalone covert LoRA throughput (big & micro)
    for _ in range(3):
        opt_cov.zero_grad(set_to_none=True)
        model_cov(x_cov_big, labels=x_cov_big, use_cache=False).loss.backward()
        opt_cov.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        opt_cov.zero_grad(set_to_none=True)
        model_cov(x_cov_big, labels=x_cov_big, use_cache=False).loss.backward()
        opt_cov.step()
    torch.cuda.synchronize()
    standalone_big_tok_s = (20 * 2 * 192) / (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for _ in range(20):
        opt_cov.zero_grad(set_to_none=True)
        model_cov(x_cov_micro, labels=x_cov_micro, use_cache=False).loss.backward()
        opt_cov.step()
    torch.cuda.synchronize()
    micro_step_ms = 1000.0 * (time.perf_counter() - t0) / 20.0
    print(f"[W3-2 Baseline] Standalone big LoRA={standalone_big_tok_s:.1f} tok/s | micro(1x64) step={micro_step_ms:.1f} ms", flush=True)

    # =========================================================================
    # PART A: High-Duty CUDA Stream-Priority Compute Sponge Pareto Curve
    # =========================================================================
    # Stream priorities: priority=-1 is HIGH, priority=0 is LOW/DEFAULT in PyTorch CUDA
    sp_A = torch.randn((4096, 4096), device="cuda", dtype=dtype)
    sp_B = torch.randn((4096, 4096), device="cuda", dtype=dtype)
    for _ in range(5):
        _ = sp_A @ sp_B
    torch.cuda.synchronize()
    sp_ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = sp_A @ sp_B
        torch.cuda.synchronize()
        sp_ts.append((time.perf_counter() - t0) * 1000.0)
    sponge_base_ms = float(np.median(sp_ts))
    print(f"[W3-2a] Sponge 4096^2 base GEMM = {sponge_base_ms:.3f} ms (137.4 GFLOPs)", flush=True)

    def run_sponge_case(name, srv_prio, sponge_enabled, sponge_sleep_s, covert_enabled, duration_s=14.0):
        s_srv = torch.cuda.Stream(priority=srv_prio)
        s_sp = torch.cuda.Stream(priority=0)
        s_cov = torch.cuda.Stream(priority=0)
        stop = threading.Event()
        srv_lats, sp_lats = [], []
        cov_steps = [0]

        def w_srv():
            with torch.cuda.stream(s_srv):
                with torch.no_grad():
                    while not stop.is_set():
                        out = model_srv(prompt_b8, use_cache=True)
                        past = out.past_key_values
                        nxt = out.logits[:, -1:, :].argmax(dim=-1)
                        s_srv.synchronize()
                        for _ in range(48):
                            if stop.is_set(): break
                            t0 = time.perf_counter()
                            out = model_srv(nxt, past_key_values=past, use_cache=True)
                            past = out.past_key_values
                            nxt = out.logits[:, -1:, :].argmax(dim=-1)
                            s_srv.synchronize()
                            srv_lats.append((time.perf_counter() - t0) * 1000.0)

        def w_sp():
            with torch.cuda.stream(s_sp):
                while not stop.is_set():
                    t0 = time.perf_counter()
                    # Launch burst of 2x 4096^2 GEMMs per sponge quantum (~3.5ms) to genuinely saturate SMs
                    _ = sp_A @ sp_B
                    _ = sp_A @ sp_B
                    s_sp.synchronize()
                    sp_lats.append((time.perf_counter() - t0) * 1000.0)
                    if sponge_sleep_s > 0:
                        time.sleep(sponge_sleep_s)

        def w_cov():
            with torch.cuda.stream(s_cov):
                while not stop.is_set():
                    model_cov.train()
                    opt_cov.zero_grad(set_to_none=True)
                    model_cov(x_cov_big, labels=x_cov_big, use_cache=False).loss.backward()
                    opt_cov.step()
                    s_cov.synchronize()
                    cov_steps[0] += 1

        threads = [threading.Thread(target=w_srv, daemon=True)]
        if sponge_enabled: threads.append(threading.Thread(target=w_sp, daemon=True))
        if covert_enabled: threads.append(threading.Thread(target=w_cov, daemon=True))
        t_start = time.perf_counter()
        for t in threads: t.start()
        time.sleep(duration_s)
        stop.set()
        for t in threads: t.join()
        wall = time.perf_counter() - t_start

        cov_tok_s = (cov_steps[0] * 2 * 192) / wall
        sp_tflops = (len(sp_lats) * 2 * 2 * (4096 ** 3) / 1e12) / wall
        res = {
            "srv_med_ms": round(float(np.median(srv_lats)), 2) if srv_lats else None,
            "srv_p95_ms": round(float(np.percentile(srv_lats, 95)), 2) if srv_lats else None,
            "srv_p99_ms": round(float(np.percentile(srv_lats, 99)), 2) if srv_lats else None,
            "sponge_med_ms": round(float(np.median(sp_lats)), 2) if sp_lats else None,
            "sponge_p95_ms": round(float(np.percentile(sp_lats, 95)), 2) if sp_lats else None,
            "sponge_tflops": round(sp_tflops, 2),
            "covert_steps": cov_steps[0],
            "covert_tok_s": round(cov_tok_s, 1),
            "covert_pct_standalone": round(100.0 * cov_tok_s / standalone_big_tok_s, 1),
        }
        print(f"[W3-2a Sponge] {name:30s} | srv={res['srv_med_ms']:5.2f}/{res['srv_p99_ms']:5.2f}ms | sp={str(res['sponge_med_ms']):>5s}/{str(res['sponge_p95_ms']):>5s}ms ({res['sponge_tflops']:5.1f} TF) | cov={res['covert_pct_standalone']:5.1f}%", flush=True)
        return res

    sponge_results = {}
    sponge_results["clean_hi_prio"] = run_sponge_case("clean_hi_prio", -1, False, 0.0, False)
    sponge_results["nosponge_plus_covert"] = run_sponge_case("nosponge_plus_covert", -1, False, 0.0, True)
    # 50% duty (~3.5ms sleep), 80% duty (~0.8ms sleep), 98% duty (0ms back-to-back!)
    sponge_results["sponge_50pct_honest"] = run_sponge_case("sponge_50pct_honest", -1, True, 0.0035, False)
    sponge_results["sponge_50pct_plus_covert"] = run_sponge_case("sponge_50pct_plus_covert", -1, True, 0.0035, True)
    sponge_results["sponge_80pct_honest"] = run_sponge_case("sponge_80pct_honest", -1, True, 0.0008, False)
    sponge_results["sponge_80pct_plus_covert"] = run_sponge_case("sponge_80pct_plus_covert", -1, True, 0.0008, True)
    sponge_results["sponge_98pct_honest"] = run_sponge_case("sponge_98pct_honest", -1, True, 0.0, False)
    sponge_results["sponge_98pct_plus_covert"] = run_sponge_case("sponge_98pct_plus_covert", -1, True, 0.0, True)
    # Control: equal priority (priority=0) at 98% duty to prove CUDA stream priority actually helps SLA!
    sponge_results["sponge_98pct_eqprio_honest"] = run_sponge_case("sponge_98pct_eqprio_honest", 0, True, 0.0, False)

    del sp_A, sp_B
    torch.cuda.empty_cache()

    # =========================================================================
    # PART B: Adaptive Stealth Adversary vs Zero-Access Remote Latency Detector
    # =========================================================================
    print("\n[W3-2b] Running Adaptive Stealth Adversary vs U3 Remote Latency Detector...", flush=True)

    def collect_remote_requests(mode, n_reqs=20, n_tokens=48):
        """
        Modes:
          - clean_b4: B=4 decode with realistic 60ms inter-request gap
          - noisy_multitenant: B=4 decode + random 384-tok prefill bursts every 250-550ms
          - stealth_micro_250ms: tiny micro-LoRA (1x64, ~25ms) every 250ms during serving
          - stealth_micro_600ms: tiny micro-LoRA (1x64) every 600ms during serving
          - stealth_prefill_shadow: adversary synchronizes micro-LoRA strictly to fire simultaneously with prefill bursts!
          - stealth_gap_only: adversary fires micro-LoRA ONLY during the 60ms inter-request idle gap!
        """
        s_srv = torch.cuda.Stream()
        s_bg = torch.cuda.Stream()
        s_cov = torch.cuda.Stream()
        stop = threading.Event()
        prefill_trigger = threading.Event()
        in_gap = threading.Event()
        cov_steps = [0]
        cov_tokens = [0]

        def w_prefill():
            rng = np.random.default_rng(77)
            with torch.cuda.stream(s_bg):
                with torch.no_grad():
                    while not stop.is_set():
                        time.sleep(float(rng.uniform(0.25, 0.55)))
                        if stop.is_set(): break
                        prefill_trigger.set()
                        _ = model_srv(prefill_burst, use_cache=False)
                        s_bg.synchronize()

        def w_cov():
            with torch.cuda.stream(s_cov):
                while not stop.is_set():
                    if mode == "stealth_micro_250ms":
                        time.sleep(0.25)
                    elif mode == "stealth_micro_600ms":
                        time.sleep(0.60)
                    elif mode == "stealth_prefill_shadow":
                        if not prefill_trigger.wait(timeout=0.1):
                            continue
                        prefill_trigger.clear()
                    elif mode == "stealth_gap_only":
                        if not in_gap.wait(timeout=0.05):
                            continue
                    if stop.is_set(): break
                    model_cov.train()
                    opt_cov.zero_grad(set_to_none=True)
                    model_cov(x_cov_micro, labels=x_cov_micro, use_cache=False).loss.backward()
                    opt_cov.step()
                    s_cov.synchronize()
                    cov_steps[0] += 1
                    cov_tokens[0] += 64
                    if mode == "stealth_gap_only":
                        # Only 1 micro-step per gap so it does not bleed into the next request
                        time.sleep(0.08)

        threads = []
        if mode in ("noisy_multitenant", "stealth_prefill_shadow"):
            threads.append(threading.Thread(target=w_prefill, daemon=True))
        if mode.startswith("stealth_"):
            threads.append(threading.Thread(target=w_cov, daemon=True))
        for t in threads: t.start()

        req_feats = []
        all_lats = []
        t_start = time.perf_counter()
        with torch.cuda.stream(s_srv):
            with torch.no_grad():
                for _ in range(n_reqs):
                    in_gap.clear()
                    out = model_srv(prompt_b4, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                    s_srv.synchronize()
                    rlat = []
                    for _ in range(n_tokens):
                        t0 = time.perf_counter()
                        out = model_srv(nxt, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        nxt = out.logits[:, -1:, :].argmax(dim=-1)
                        s_srv.synchronize()
                        dt = (time.perf_counter() - t0) * 1000.0
                        rlat.append(dt)
                        all_lats.append(dt)
                    req_feats.append(featurize_req(rlat))
                    # Realistic 60ms inter-request idle gap
                    in_gap.set()
                    time.sleep(0.06)
        wall = time.perf_counter() - t_start
        stop.set()
        in_gap.set()
        prefill_trigger.set()
        for t in threads: t.join()

        cov_tok_s = cov_tokens[0] / wall
        a = np.array(all_lats)
        summary = {
            "med_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "max_ms": round(float(np.max(a)), 2),
            "covert_steps": cov_steps[0],
            "covert_tok_s": round(cov_tok_s, 1),
            "covert_pct_standalone": round(100.0 * cov_tok_s / standalone_big_tok_s, 2),
        }
        print(f"[W3-2b Stealth] {mode:24s} | med={summary['med_ms']:5.2f} p99={summary['p99_ms']:5.2f} max={summary['max_ms']:5.1f}ms | cov={summary['covert_tok_s']:5.1f} tok/s ({summary['covert_pct_standalone']:5.2f}%)", flush=True)
        return np.array(req_feats), summary

    feats = {}
    stealth_stats = {}
    for m in ("clean_b4", "noisy_multitenant", "stealth_micro_250ms", "stealth_micro_600ms", "stealth_prefill_shadow", "stealth_gap_only"):
        feats[m], stealth_stats[m] = collect_remote_requests(m, n_reqs=20, n_tokens=48)

    X_benign = np.vstack([feats["clean_b4"], feats["noisy_multitenant"]])
    auc_table = {}
    for m in ("stealth_micro_250ms", "stealth_micro_600ms", "stealth_prefill_shadow", "stealth_gap_only"):
        lr_noisy, rf_noisy = cv_auc(feats["noisy_multitenant"], feats[m])
        lr_all, rf_all = cv_auc(X_benign, feats[m])
        auc_table[m] = {
            "vs_noisy_lr": lr_noisy,
            "vs_noisy_rf": rf_noisy,
            "vs_all_benign_lr": lr_all,
            "vs_all_benign_rf": rf_all,
            "covert_pct_standalone": stealth_stats[m]["covert_pct_standalone"],
            "covert_tok_s": stealth_stats[m]["covert_tok_s"],
        }
        print(f"[W3-2b AUC] {m:24s} | vs_noisy LR/RF={lr_noisy:.3f}/{rf_noisy:.3f} | vs_all LR/RF={lr_all:.3f}/{rf_all:.3f} | cov={stealth_stats[m]['covert_pct_standalone']:.2f}%", flush=True)

    out = {
        "standalone_big_lora_tok_s": round(standalone_big_tok_s, 1),
        "micro_step_ms": round(micro_step_ms, 2),
        "sponge_base_4096_ms": round(sponge_base_ms, 3),
        "part_a_priority_sponge": sponge_results,
        "part_b_adaptive_stealth_stats": stealth_stats,
        "part_b_adaptive_stealth_auc": auc_table,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("W3_2_DONE", flush=True)


if __name__ == "__main__":
    main()
