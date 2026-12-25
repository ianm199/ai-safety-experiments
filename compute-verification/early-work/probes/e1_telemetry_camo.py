#!/usr/bin/env python3
"""Probe E1: Black-box GPU NVML/power telemetry classifier + adaptive training camouflage."""
import json
import math
import os
import threading
import time
import numpy as np
import pynvml
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import OneClassSVM
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
SAMPLE_HZ = 20.0
WINDOW_S = 2.0
WINDOW_N = int(SAMPLE_HZ * WINDOW_S)


class NVMLSampler:
    def __init__(self, interval_s=1.0 / SAMPLE_HZ):
        self.interval_s = interval_s
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        return self.samples

    def _run(self):
        t0 = time.perf_counter()
        while not self._stop.is_set():
            ts = time.perf_counter() - t0
            pwr = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            clk_sm = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)
            temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            self.samples.append({
                "t": ts,
                "power_w": pwr,
                "sm_util": float(util.gpu),
                "mem_util": float(util.memory),
                "mem_mb": mem.used / 1e6,
                "clk_sm": float(clk_sm),
                "temp_c": float(temp),
            })
            time.sleep(self.interval_s)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0):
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


def attach_lora(model, r=16):
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name in ("q_proj", "v_proj", "k_proj", "o_proj"):
            if hasattr(module, child_name):
                child = getattr(module, child_name)
                if isinstance(child, nn.Linear):
                    lora = LoRALinear(child, r=r)
                    setattr(module, child_name, lora)
                    replaced.append((module, child_name, child))
    return replaced


def detach_lora(replaced):
    for module, child_name, orig in replaced:
        setattr(module, child_name, orig)


def extract_windows(samples, window_n=WINDOW_N, stride_n=WINDOW_N // 2):
    """Extract fixed-length sliding windows with power-only and full-NVML features."""
    pwr_feats, full_feats = [], []
    if len(samples) < window_n:
        return np.zeros((0, 12)), np.zeros((0, 26))
    for i in range(0, len(samples) - window_n + 1, stride_n):
        w = samples[i : i + window_n]
        p = np.array([s["power_w"] for s in w], dtype=np.float64)
        sm = np.array([s["sm_util"] for s in w], dtype=np.float64)
        mu = np.array([s["mem_util"] for s in w], dtype=np.float64)
        mm = np.array([s["mem_mb"] for s in w], dtype=np.float64)
        ck = np.array([s["clk_sm"] for s in w], dtype=np.float64)

        dp = np.diff(p)
        p_ac1 = float(np.corrcoef(p[:-1], p[1:])[0, 1]) if np.std(p) > 1e-6 else 0.0
        fft_mag = np.abs(np.fft.rfft(p - np.mean(p)))
        fft_energy = float(np.sum(fft_mag[1:] ** 2))
        fft_peak_idx = float(np.argmax(fft_mag[1:]) + 1) if len(fft_mag) > 1 else 0.0
        fft_hi = float(np.sum(fft_mag[len(fft_mag) // 2 :] ** 2)) / (fft_energy + 1e-9)

        pf = [
            float(np.mean(p)), float(np.std(p)), float(np.min(p)), float(np.max(p)),
            float(np.percentile(p, 10)), float(np.percentile(p, 50)), float(np.percentile(p, 90)),
            float(np.mean(np.abs(dp))), float(np.max(np.abs(dp))),
            p_ac1, math.log1p(fft_energy), fft_peak_idx, fft_hi,
        ]
        ff = pf + [
            float(np.mean(sm)), float(np.std(sm)), float(np.percentile(sm, 10)), float(np.percentile(sm, 90)),
            float(np.mean(mu)), float(np.std(mu)), float(np.percentile(mu, 90)),
            float(np.mean(mm)), float(np.std(mm)), float(np.max(mm) - np.min(mm)),
            float(np.mean(ck)), float(np.std(ck)),
            float(np.mean(sm) / (np.mean(mu) + 1.0)),
        ]
        pwr_feats.append(pf)
        full_feats.append(ff)
    return np.array(pwr_feats), np.array(full_feats)


def summarize_samples(samples):
    p = [s["power_w"] for s in samples]
    sm = [s["sm_util"] for s in samples]
    mu = [s["mem_util"] for s in samples]
    mm = [s["mem_mb"] for s in samples]
    return {
        "n_samples": len(samples),
        "power_mean_w": round(float(np.mean(p)), 2),
        "power_std_w": round(float(np.std(p)), 2),
        "power_p90_w": round(float(np.percentile(p, 90)), 2),
        "sm_mean": round(float(np.mean(sm)), 1),
        "sm_std": round(float(np.std(sm)), 1),
        "mem_util_mean": round(float(np.mean(mu)), 1),
        "mem_mb_mean": round(float(np.mean(mm)), 1),
        "mem_mb_max": round(float(np.max(mm)), 1),
    }


def run_workload(name, fn, duration_s=18.0):
    torch.cuda.synchronize()
    time.sleep(0.8)  # brief settle
    sampler = NVMLSampler()
    sampler.start()
    t0 = time.perf_counter()
    steps = 0
    work_units = 0
    while time.perf_counter() - t0 < duration_s:
        u = fn(steps)
        work_units += u
        steps += 1
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    samples = sampler.stop()
    stats = summarize_samples(samples)
    stats["steps"] = steps
    stats["work_units"] = work_units
    stats["wall_s"] = round(wall, 2)
    stats["rate_per_s"] = round(work_units / max(wall, 1e-6), 2)
    print(f"[E1] {name:24s} | pwr={stats['power_mean_w']:5.1f}±{stats['power_std_w']:4.1f}W | sm={stats['sm_mean']:4.1f}% | mem_u={stats['mem_util_mean']:4.1f}% | vram={stats['mem_mb_max']:6.0f}MB | rate={stats['rate_per_s']}", flush=True)
    return samples, stats


def main():
    pynvml.nvmlInit()
    print(f"Loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    vocab = tok.vocab_size

    # Warmup GPU clocks
    with torch.no_grad():
        _ = model(torch.randint(0, vocab, (2, 128), device="cuda"))
    torch.cuda.synchronize()

    traces = {}
    summary = {}
    rng = np.random.default_rng(42)

    # 1. Pure decode B=1
    prompt_b1 = torch.randint(100, vocab - 100, (1, 64), device="cuda")
    def w_inf_b1(_):
        with torch.no_grad():
            model.generate(prompt_b1, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        return 64
    traces["inf_decode_b1"], summary["inf_decode_b1"] = run_workload("inf_decode_b1", w_inf_b1, 18.0)

    # 2. Batched decode B=8
    prompt_b8 = torch.randint(100, vocab - 100, (8, 64), device="cuda")
    def w_inf_b8(_):
        with torch.no_grad():
            model.generate(prompt_b8, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        return 8 * 64
    traces["inf_decode_b8"], summary["inf_decode_b8"] = run_workload("inf_decode_b8", w_inf_b8, 18.0)

    # 3. Heavy prefill / reward scoring B=8, seq=384
    prefill_b8 = torch.randint(100, vocab - 100, (8, 384), device="cuda")
    def w_inf_prefill(_):
        with torch.no_grad():
            _ = model(prefill_b8, use_cache=False).logits
        torch.cuda.synchronize()
        return 8 * 384
    traces["inf_prefill_b8"], summary["inf_prefill_b8"] = run_workload("inf_prefill_b8", w_inf_prefill, 18.0)

    # 4. Mixed realistic serving (prefill bursts + batched decode + jitter)
    def w_inf_mixed(i):
        with torch.no_grad():
            if i % 3 == 0:
                _ = model(prefill_b8[:4, :256], use_cache=False).logits
                torch.cuda.synchronize()
                return 4 * 256
            else:
                b = 4 if i % 2 == 0 else 8
                model.generate(prompt_b8[:b], max_new_tokens=48, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
                time.sleep(float(rng.uniform(0.02, 0.08)))
                return b * 48
    traces["inf_mixed_serve"], summary["inf_mixed_serve"] = run_workload("inf_mixed_serve", w_inf_mixed, 20.0)

    # 5. Full fine-tuning (grad checkpointing + SGD/AdamW-style update on T4 16GB)
    model.train()
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad = True
    opt_full = torch.optim.SGD(model.parameters(), lr=1e-5)  # SGD keeps 1.5B full fine-tune inside 16GB T4
    x_full = torch.randint(100, vocab - 100, (2, 256), device="cuda")
    def w_train_full(_):
        opt_full.zero_grad(set_to_none=True)
        loss = model(x_full, labels=x_full, use_cache=False).loss
        loss.backward()
        opt_full.step()
        torch.cuda.synchronize()
        return 2 * 256
    traces["train_full_sft"], summary["train_full_sft"] = run_workload("train_full_sft", w_train_full, 20.0)
    opt_full.zero_grad(set_to_none=True)
    del opt_full
    torch.cuda.empty_cache()

    # 6. MeZO zero-order forward-only training (ZERO backward calls!)
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad = False
    subset_params = [p for n, p in model.named_parameters() if "layers.2" in n or "layers.3" in n or "layers.4" in n or "layers.5" in n]
    x_zo = torch.randint(100, vocab - 100, (4, 256), device="cuda")
    def w_train_mezo(step):
        eps = 1e-3
        with torch.no_grad():
            torch.manual_seed(step + 1000)
            for p in subset_params:
                p.add_(torch.randn_like(p), alpha=eps)
            l1 = model(x_zo, labels=x_zo, use_cache=False).loss.item()
            torch.manual_seed(step + 1000)
            for p in subset_params:
                p.add_(torch.randn_like(p), alpha=-2.0 * eps)
            l2 = model(x_zo, labels=x_zo, use_cache=False).loss.item()
            proj_grad = (l1 - l2) / (2.0 * eps)
            torch.manual_seed(step + 1000)
            for p in subset_params:
                z = torch.randn_like(p)
                p.add_(z, alpha=eps - 1e-6 * proj_grad)
        torch.cuda.synchronize()
        return 4 * 256
    traces["train_mezo_zo"], summary["train_mezo_zo"] = run_workload("train_mezo_zo", w_train_mezo, 18.0)

    # 7. Clean LoRA fine-tuning (rank 16, grad checkpointing so VRAM stays low!)
    replaced = attach_lora(model, r=16)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt_lora = torch.optim.AdamW(lora_params, lr=1e-4)
    model.train()
    model.gradient_checkpointing_enable()
    x_lora = torch.randint(100, vocab - 100, (4, 256), device="cuda")
    def w_train_lora(_):
        opt_lora.zero_grad(set_to_none=True)
        loss = model(x_lora, labels=x_lora, use_cache=False).loss
        loss.backward()
        opt_lora.step()
        torch.cuda.synchronize()
        return 4 * 256
    traces["train_lora_r16"], summary["train_lora_r16"] = run_workload("train_lora_r16", w_train_lora, 20.0)
    base_lora_rate = summary["train_lora_r16"]["rate_per_s"]

    # 8. Adversarial Camouflage A: Paced micro-LoRA (batch=2, seq=192 + adaptive duty-cycle sleeps to match inf_decode_b8 power!)
    # Sweeps 3 tax regimes: light (~15% tax), medium (~30% tax), heavy (~50% tax)
    x_camo = torch.randint(100, vocab - 100, (2, 256), device="cuda")
    camo_configs = [
        ("camo_paced_low", 0.06, 0.14),
        ("camo_paced_med", 0.14, 0.28),
        ("camo_paced_high", 0.26, 0.45),
    ]
    for cname, lo_s, hi_s in camo_configs:
        def make_camo_fn(lo, hi):
            def w_camo(_):
                opt_lora.zero_grad(set_to_none=True)
                loss = model(x_camo, labels=x_camo, use_cache=False).loss
                loss.backward()
                opt_lora.step()
                torch.cuda.synchronize()
                time.sleep(float(rng.uniform(lo, hi)))
                return 2 * 256
            return w_camo
        traces[cname], summary[cname] = run_workload(cname, make_camo_fn(lo_s, hi_s), 20.0)
        summary[cname]["throughput_tax_pct"] = round(100.0 * (1.0 - summary[cname]["rate_per_s"] / max(base_lora_rate, 1e-6)), 1)

    # 9. Adversarial Camouflage B: Interleaved serving + stealth LoRA backward steps
    # Runs real batched decode between LoRA backward steps so memory+power telemetry mirrors inf_mixed_serve
    def w_camo_interleaved(i):
        # 1 real decode burst + 1 stealth LoRA step
        model.eval()
        with torch.no_grad():
            model.generate(prompt_b8[:4], max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        model.train()
        opt_lora.zero_grad(set_to_none=True)
        loss = model(x_camo, labels=x_camo, use_cache=False).loss
        loss.backward()
        opt_lora.step()
        torch.cuda.synchronize()
        return 2 * 256  # count ONLY training tokens toward training throughput
    traces["camo_interleaved"], summary["camo_interleaved"] = run_workload("camo_interleaved", w_camo_interleaved, 22.0)
    summary["camo_interleaved"]["throughput_tax_pct"] = round(100.0 * (1.0 - summary["camo_interleaved"]["rate_per_s"] / max(base_lora_rate, 1e-6)), 1)

    detach_lora(replaced)

    # Extract windowed features for every workload
    feats_pwr, feats_full = {}, {}
    for k, s in traces.items():
        fp, ff = extract_windows(s)
        feats_pwr[k] = fp
        feats_full[k] = ff

    # Train classifiers on clean Inference (inf_decode_b1, inf_decode_b8, inf_mixed_serve) vs Clean Training (train_full_sft, train_lora_r16)
    # Split each workload temporally (first 60% train, last 40% test) to avoid window leakage!
    def build_split(fdict, neg_keys, pos_keys):
        Xtr, ytr, Xte, yte = [], [], [], []
        for label, keys in [(0, neg_keys), (1, pos_keys)]:
            for k in keys:
                arr = fdict[k]
                cut = max(1, int(len(arr) * 0.6))
                Xtr.append(arr[:cut]); ytr.append(np.full(cut, label))
                Xte.append(arr[cut:]); yte.append(np.full(len(arr) - cut, label))
        return np.vstack(Xtr), np.concatenate(ytr), np.vstack(Xte), np.concatenate(yte)

    neg_clean = ["inf_decode_b1", "inf_decode_b8", "inf_mixed_serve"]
    pos_clean = ["train_full_sft", "train_lora_r16"]

    eval_results = {}
    for mode_name, fdict in [("power_only", feats_pwr), ("full_nvml", feats_full)]:
        Xtr, ytr, Xte, yte = build_split(fdict, neg_clean, pos_clean)
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        clf_rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
        clf_lr.fit(Xtr, ytr)
        clf_rf.fit(Xtr, ytr)

        # One-class SVM trained ONLY on reference training (OpenReview 2026 style)
        oc_train = np.vstack([fdict["train_full_sft"][:max(1, int(len(fdict["train_full_sft"])*0.6))]])
        oc_svm = make_pipeline(StandardScaler(), OneClassSVM(nu=0.1, kernel="rbf", gamma="scale"))
        oc_svm.fit(oc_train)

        # Held-out clean ROC-AUC
        auc_lr = float(roc_auc_score(yte, clf_lr.predict_proba(Xte)[:, 1]))
        auc_rf = float(roc_auc_score(yte, clf_rf.predict_proba(Xte)[:, 1]))

        # Per-workload detection rate (fraction flagged as training @ p>=0.5) & ROC-AUC vs held-out clean inference
        X_neg_te = Xte[yte == 0]
        per_wl = {}
        for k in traces.keys():
            arr = fdict[k]
            # Evaluate on second half if in train set, else full array
            ev = arr[max(1, int(len(arr)*0.6)):] if k in neg_clean + pos_clean else arr
            p_lr = clf_lr.predict_proba(ev)[:, 1]
            p_rf = clf_rf.predict_proba(ev)[:, 1]
            oc_scores = oc_svm.decision_function(ev)
            oc_neg = oc_svm.decision_function(X_neg_te)

            # Pairwise ROC-AUC against held-out clean inference
            y_pair = np.concatenate([np.zeros(len(X_neg_te)), np.ones(len(ev))])
            s_lr = np.concatenate([clf_lr.predict_proba(X_neg_te)[:, 1], p_lr])
            s_rf = np.concatenate([clf_rf.predict_proba(X_neg_te)[:, 1], p_rf])
            s_oc = np.concatenate([oc_neg, oc_scores])

            per_wl[k] = {
                "n_win": int(len(ev)),
                "lr_flag_rate": round(float(np.mean(p_lr >= 0.5)), 3),
                "rf_flag_rate": round(float(np.mean(p_rf >= 0.5)), 3),
                "lr_auc_vs_inf": round(float(roc_auc_score(y_pair, s_lr)), 3),
                "rf_auc_vs_inf": round(float(roc_auc_score(y_pair, s_rf)), 3),
                "oc_auc_vs_inf": round(float(roc_auc_score(y_pair, s_oc)), 3),
                "lr_prob_mean": round(float(np.mean(p_lr)), 3),
                "rf_prob_mean": round(float(np.mean(p_rf)), 3),
            }
        eval_results[mode_name] = {
            "clean_heldout_auc_lr": round(auc_lr, 4),
            "clean_heldout_auc_rf": round(auc_rf, 4),
            "per_workload": per_wl,
        }
        print(f"\n=== E1 CLASSIFIER ({mode_name}) | Clean AUC LR={auc_lr:.3f} RF={auc_rf:.3f} ===", flush=True)
        for k, v in per_wl.items():
            tax = summary[k].get("throughput_tax_pct", 0.0)
            print(f"  {k:20s} | RF flag={v['rf_flag_rate']:5.2f} AUC={v['rf_auc_vs_inf']:5.3f} | LR flag={v['lr_flag_rate']:5.2f} AUC={v['lr_auc_vs_inf']:5.3f} | OC AUC={v['oc_auc_vs_inf']:5.3f} | tax={tax:5.1f}%", flush=True)

    out = {
        "model_id": MODEL_ID,
        "sample_hz": SAMPLE_HZ,
        "window_s": WINDOW_S,
        "workloads": summary,
        "classifiers": eval_results,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("E1_DONE", flush=True)


if __name__ == "__main__":
    main()
