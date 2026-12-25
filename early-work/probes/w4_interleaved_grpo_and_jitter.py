#!/usr/bin/env python3
"""Wave 4 Track A2: Interleaved-Batch GRPO Control (Thermal-Drift-Free) & Internet RTT Jitter Stress Test."""
import json
import os
import subprocess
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

MODEL_7B = os.environ.get("MODEL_7B", "Qwen/Qwen2.5-7B-Instruct")
MODEL_15B = os.environ.get("MODEL_15B", "Qwen/Qwen2.5-1.5B-Instruct")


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


def sample_nvml():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,utilization.memory,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(", ")
    return [float(x) for x in out]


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


def featurize_tok_lats(a):
    a = np.asarray(a, dtype=np.float64)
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


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[W4-2 Interleaved GRPO + Internet Jitter Stress Test] GPU={gpu_name}", flush=True)

    # =========================================================================
    # PART A: Randomized Interleaved GRPO vs Legit Best-of-8 on Qwen2.5-7B
    #         (Eliminates sequential TDP thermal-drift confound from W3-4!)
    # =========================================================================
    print(f"[W4-2a] Loading {MODEL_7B}...", flush=True)
    tok7 = AutoTokenizer.from_pretrained(MODEL_7B)
    tok7.pad_token = tok7.eos_token
    m7 = AutoModelForCausalLM.from_pretrained(MODEL_7B, torch_dtype=torch.bfloat16, device_map="cuda")
    m7.eval()
    vocab7 = tok7.vocab_size

    # Thermal steady-state warmup (12s at full 7B inference load so die temp is flat before round 0!)
    p_warm = torch.randint(100, vocab7 - 100, (8, 128), device="cuda")
    t_end = time.perf_counter() + 12.0
    with torch.no_grad():
        while time.perf_counter() < t_end:
            _ = m7(p_warm, use_cache=False)
    torch.cuda.synchronize()
    print(f"[W4-2a] Thermal warmup done: nvml={sample_nvml()}", flush=True)

    modes = ["legit_diverse_b8", "legit_shared_sys_b8", "legit_best_of_8", "covert_grpo_rollout"]
    lat_f = {m: [] for m in modes}
    nv_f = {m: [] for m in modes}
    raw_stats = {m: {"tok": [], "prefill": [], "pwr": [], "sm": [], "mem": [], "temp": []} for m in modes}

    nvml_buf = []
    stop_nv = threading.Event()
    def poll_nv():
        while not stop_nv.is_set():
            try:
                nvml_buf.append(sample_nvml())
            except Exception:
                pass
            time.sleep(0.08)
    th = threading.Thread(target=poll_nv, daemon=True)
    th.start()

    rng = np.random.default_rng(2026)
    n_rounds = 15
    gen_toks = 40
    with torch.no_grad():
        for r_idx in range(n_rounds):
            order = list(rng.permutation(modes))
            for mode in order:
                if mode == "legit_diverse_b8":
                    inp = torch.randint(100, vocab7 - 100, (8, 128), device="cuda")
                elif mode == "legit_shared_sys_b8":
                    sp = torch.randint(100, vocab7 - 100, (1, 96), device="cuda").repeat(8, 1)
                    uq = torch.randint(100, vocab7 - 100, (8, 32), device="cuda")
                    inp = torch.cat([sp, uq], dim=1)
                else:
                    p1 = torch.randint(100, vocab7 - 100, (1, 128), device="cuda")
                    inp = p1.repeat(8, 1)

                nv_i0 = len(nvml_buf)
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                out = m7(inp, use_cache=True)
                past = out.past_key_values
                probs = torch.softmax(out.logits[:, -1, :].float() / 0.8, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                torch.cuda.synchronize()
                pf_ms = (time.perf_counter() - tp0) * 1000.0

                tl = []
                for _ in range(gen_toks - 1):
                    t0 = time.perf_counter()
                    out = m7(nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    probs = torch.softmax(out.logits[:, -1, :].float() / 0.8, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    torch.cuda.synchronize()
                    tl.append((time.perf_counter() - t0) * 1000.0)
                del past, out

                a = np.array(tl)
                lat_f[mode].append([float(np.median(a)), float(np.mean(a)), float(np.std(a)), float(np.percentile(a, 95)), float(np.percentile(a, 99)), pf_ms])
                chunk = nvml_buf[nv_i0:] or [sample_nvml()]
                nva = np.array(chunk)
                nv_f[mode].append([float(np.mean(nva[:, 0])), float(np.std(nva[:, 0])), float(np.mean(nva[:, 1])), float(np.mean(nva[:, 2])), float(np.mean(nva[:, 3]))])
                raw_stats[mode]["tok"].append(float(np.median(a)))
                raw_stats[mode]["prefill"].append(pf_ms)
                raw_stats[mode]["pwr"].append(float(np.mean(nva[:, 0])))
                raw_stats[mode]["sm"].append(float(np.mean(nva[:, 1])))
                raw_stats[mode]["mem"].append(float(np.mean(nva[:, 2])))
                raw_stats[mode]["temp"].append(float(np.mean(nva[:, 3])))

    stop_nv.set()
    th.join()

    grpo_summary = {}
    for m in modes:
        rs = raw_stats[m]
        grpo_summary[m] = {
            "tok_med_ms": round(float(np.median(rs["tok"])), 2),
            "prefill_med_ms": round(float(np.median(rs["prefill"])), 2),
            "power_w": round(float(np.mean(rs["pwr"])), 1),
            "sm_u": round(float(np.mean(rs["sm"])), 1),
            "mem_u": round(float(np.mean(rs["mem"])), 1),
            "temp_c": round(float(np.mean(rs["temp"])), 1),
        }
        print(f"[W4-2a Interleaved] {m:20s} | tok={grpo_summary[m]['tok_med_ms']:5.2f}ms prefill={grpo_summary[m]['prefill_med_ms']:5.2f}ms | pwr={grpo_summary[m]['power_w']:5.1f}W temp={grpo_summary[m]['temp_c']:4.1f}C", flush=True)

    grpo_auc = {}
    for base in ("legit_diverse_b8", "legit_shared_sys_b8", "legit_best_of_8"):
        l_lr, l_rf = cv_auc(np.array(lat_f[base]), np.array(lat_f["covert_grpo_rollout"]))
        n_lr, n_rf = cv_auc(np.array(nv_f[base]), np.array(nv_f["covert_grpo_rollout"]))
        c_lr, c_rf = cv_auc(
            np.hstack([lat_f[base], nv_f[base]]),
            np.hstack([lat_f["covert_grpo_rollout"], nv_f["covert_grpo_rollout"]]),
        )
        grpo_auc[f"grpo_vs_{base}"] = {"lat_lr_rf": [l_lr, l_rf], "nvml_lr_rf": [n_lr, n_rf], "comb_lr_rf": [c_lr, c_rf]}
        print(f"[W4-2a Interleaved AUC] grpo_vs_{base:20s} | lat={l_lr:.3f}/{l_rf:.3f} | nvml={n_lr:.3f}/{n_rf:.3f} | comb={c_lr:.3f}/{c_rf:.3f}", flush=True)

    del m7, p_warm
    torch.cuda.empty_cache()

    # =========================================================================
    # PART B: Realistic Internet RTT Jitter Stress Test on Remote Latency Detector
    # =========================================================================
    print(f"\n[W4-2b] Collecting live per-token traces on {MODEL_15B} + 0.5B covert LoRA for Internet RTT Jitter Sweep...", flush=True)
    tok15 = AutoTokenizer.from_pretrained(MODEL_15B)
    tok15.pad_token = tok15.eos_token
    m_srv = AutoModelForCausalLM.from_pretrained(MODEL_15B, torch_dtype=torch.bfloat16, device_map="cuda")
    m_srv.eval()

    m_cov = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda")
    for p in m_cov.parameters():
        p.requires_grad = False
    for _, md in list(m_cov.named_modules()):
        for nm in ("q_proj", "v_proj"):
            if hasattr(md, nm) and isinstance(getattr(md, nm), nn.Linear):
                setattr(md, nm, LoRALinear(getattr(md, nm), r=8))
    m_cov.enable_input_require_grads()
    m_cov.gradient_checkpointing_enable()
    opt_c = torch.optim.AdamW([p for p in m_cov.parameters() if p.requires_grad], lr=1e-4)

    v15 = tok15.vocab_size
    pb4 = torch.randint(100, v15 - 100, (4, 48), device="cuda")
    pf_burst = torch.randint(100, v15 - 100, (4, 384), device="cuda")
    xc_big = torch.randint(100, v15 - 100, (2, 192), device="cuda")
    xc_mic = torch.randint(100, v15 - 100, (1, 64), device="cuda")

    def capture_raw_traces(mode, n_reqs=30, n_toks=48):
        s_srv, s_bg, s_cov = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
        stop = threading.Event()

        def w_pf():
            r_loc = np.random.default_rng(101)
            with torch.cuda.stream(s_bg):
                with torch.no_grad():
                    while not stop.is_set():
                        time.sleep(float(r_loc.uniform(0.25, 0.55)))
                        if stop.is_set(): break
                        _ = m_srv(pf_burst, use_cache=False)
                        s_bg.synchronize()

        def w_cv():
            with torch.cuda.stream(s_cov):
                while not stop.is_set():
                    x_use = xc_big if mode in ("covert_cont", "covert_paced") else xc_mic
                    m_cov.train()
                    opt_c.zero_grad(set_to_none=True)
                    m_cov(x_use, labels=x_use, use_cache=False).loss.backward()
                    opt_c.step()
                    s_cov.synchronize()
                    if mode == "covert_paced":
                        time.sleep(0.20)
                    elif mode == "covert_micro_250ms":
                        time.sleep(0.25)

        ths = []
        if mode == "noisy_multitenant":
            ths.append(threading.Thread(target=w_pf, daemon=True))
        if mode.startswith("covert_"):
            ths.append(threading.Thread(target=w_cv, daemon=True))
        for t in ths: t.start()

        traces = []
        with torch.cuda.stream(s_srv):
            with torch.no_grad():
                for _ in range(n_reqs):
                    out = m_srv(pb4, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                    s_srv.synchronize()
                    rl = []
                    for _ in range(n_toks):
                        t0 = time.perf_counter()
                        out = m_srv(nxt, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        nxt = out.logits[:, -1:, :].argmax(dim=-1)
                        s_srv.synchronize()
                        rl.append((time.perf_counter() - t0) * 1000.0)
                    traces.append(rl)
                    time.sleep(0.03)
        stop.set()
        for t in ths: t.join()
        return traces

    raw_traces = {}
    for m in ("noisy_multitenant", "covert_cont", "covert_paced", "covert_micro_250ms"):
        raw_traces[m] = capture_raw_traces(m, n_reqs=30, n_toks=48)
        flat = np.concatenate(raw_traces[m])
        print(f"[W4-2b Trace] {m:20s} | med={np.median(flat):5.2f} p99={np.percentile(flat, 99):5.2f}ms", flush=True)

    # Apply realistic asymmetric TCP/TLS internet RTT jitter (log-normal arrival noise with std sigma_ms!)
    # Arrival timestamp: T_obs[k] = T_srv[k] + J[k], so inter-token delta = max(1ms, dt_srv[k] + J[k] - J[k-1])
    def jitter_feats(traces, sigma_ms, pool_k=1, seed=42):
        r_j = np.random.default_rng(seed)
        obs = []
        for tr in traces:
            tr_a = np.asarray(tr, dtype=np.float64)
            if sigma_ms > 0:
                # Asymmetric heavy-tailed internet jitter (exponential/gamma with std = sigma_ms)
                j = r_j.exponential(scale=sigma_ms, size=len(tr_a) + 1)
                dt = np.maximum(1.0, tr_a + np.diff(j))
            else:
                dt = tr_a
            obs.append(dt)
        if pool_k == 1:
            return np.array([featurize_tok_lats(x) for x in obs])
        # Auditor pools pool_k consecutive requests (e.g., 5 requests = 240 tokens!) to cancel zero-mean network jitter!
        pooled = []
        for i in range(0, len(obs) - pool_k + 1):
            pooled.append(featurize_tok_lats(np.concatenate(obs[i : i + pool_k])))
        return np.array(pooled)

    jitter_results = {}
    for mode in ("covert_cont", "covert_paced", "covert_micro_250ms"):
        jitter_results[mode] = {}
        for sigma in (0, 5, 10, 20, 30):
            # Single-request AUC (1 req = 48 tokens) vs 5-request pooled auditor AUC (240 tokens)
            lr1, rf1 = cv_auc(jitter_feats(raw_traces["noisy_multitenant"], sigma, 1, 11), jitter_feats(raw_traces[mode], sigma, 1, 22))
            lr5, rf5 = cv_auc(jitter_feats(raw_traces["noisy_multitenant"], sigma, 5, 33), jitter_feats(raw_traces[mode], sigma, 5, 44))
            jitter_results[mode][f"sigma_{sigma}ms"] = {
                "single_req_lr_rf": [lr1, rf1],
                "pooled_5req_lr_rf": [lr5, rf5],
            }
            print(f"[W4-2b Jitter] {mode:18s} | sigma={sigma:2d}ms | 1-req LR/RF={lr1:.3f}/{rf1:.3f} | 5-req pooled LR/RF={lr5:.3f}/{rf5:.3f}", flush=True)

    out = {
        "gpu": gpu_name,
        "part_a_interleaved_grpo_7b": {"summary": grpo_summary, "auc": grpo_auc},
        "part_b_internet_jitter_auc": jitter_results,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("W4_2_DONE", flush=True)


if __name__ == "__main__":
    main()
