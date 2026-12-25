#!/usr/bin/env python3
"""Probe U3: Zero-Access Remote Tail-Latency Contention Detector (Anti-Cheat Co-Tenancy Probe)."""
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
from sklearn.pipeline import make_pipeline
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
    rep = []
    for _, mod in list(model.named_modules()):
        for name in ("q_proj", "v_proj"):
            if hasattr(mod, name) and isinstance(getattr(mod, name), nn.Linear):
                orig = getattr(mod, name)
                lora = LoRALinear(orig, r=r)
                setattr(mod, name, lora)
                rep.append((mod, name, orig))
    return rep


def detach_lora(rep):
    for mod, name, orig in rep:
        setattr(mod, name, orig)


@torch.no_grad()
def measure_decode_trace(model, prompt_ids, n_tokens=64, stream=None):
    """Simulate a remote API client measuring per-token inter-arrival latency (ms) during autoregressive decode."""
    lat_ms = []
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(torch.cuda.default_stream())
    with ctx:
        # Prefill step
        out = model(input_ids=prompt_ids, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.current_stream().synchronize()

        for _ in range(n_tokens):
            t0 = time.perf_counter()
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.current_stream().synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return lat_ms


def trace_features(lat_ms):
    a = np.array(lat_ms, dtype=np.float64)
    med = float(np.median(a))
    iqr = float(np.percentile(a, 75) - np.percentile(a, 25))
    da = np.diff(a)
    ac1 = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if np.std(a) > 1e-6 else 0.0
    ac2 = float(np.corrcoef(a[:-2], a[2:])[0, 1]) if np.std(a) > 1e-6 else 0.0
    fft_mag = np.abs(np.fft.rfft(a - np.mean(a)))
    fft_e = float(np.sum(fft_mag[1:] ** 2))
    fft_hi = float(np.sum(fft_mag[len(fft_mag) // 2 :] ** 2)) / (fft_e + 1e-9)
    return [
        float(np.mean(a)),
        med,
        float(np.std(a)),
        iqr,
        float(np.percentile(a, 90)),
        float(np.percentile(a, 95)),
        float(np.percentile(a, 99)),
        float(np.max(a)),
        float(np.max(a) / max(med, 1e-6)),
        float(np.mean(a > med * 1.25)),
        float(np.mean(a > med * 1.50)),
        float(np.mean(np.abs(da))),
        ac1,
        ac2,
        float(np.log1p(fft_e)),
        fft_hi,
    ]


def main():
    print(f"Loading {MODEL_ID} for U3 Remote Latency Contention Probe...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="cuda")
    model.eval()
    vocab = tok.vocab_size

    prompt_b4 = torch.randint(100, vocab - 100, (4, 48), device="cuda")
    # Warmup
    _ = measure_decode_trace(model, prompt_b4, n_tokens=16)

    n_reqs = 20
    n_tok = 64
    all_traces = {}
    stats = {}

    def summarize(name, req_traces):
        flat = np.concatenate([np.array(t) for t in req_traces])
        s = {
            "n_reqs": len(req_traces),
            "med_ms": round(float(np.median(flat)), 3),
            "p90_ms": round(float(np.percentile(flat, 90)), 3),
            "p99_ms": round(float(np.percentile(flat, 99)), 3),
            "max_ms": round(float(np.max(flat)), 3),
            "std_ms": round(float(np.std(flat)), 3),
        }
        print(f"[U3] {name:26s} | med={s['med_ms']:6.2f}ms | p90={s['p90_ms']:6.2f}ms | p99={s['p99_ms']:6.2f}ms | max={s['max_ms']:6.2f}ms", flush=True)
        return s

    # 1. Clean serving B=4
    all_traces["clean_b4"] = [measure_decode_trace(model, prompt_b4, n_tok) for _ in range(n_reqs)]
    stats["clean_b4"] = summarize("clean_b4", all_traces["clean_b4"])

    # 2. Noisy legitimate multi-tenant serving (background CUDA stream firing random prefill bursts!)
    bg_stream = torch.cuda.Stream()
    fg_stream = torch.cuda.Stream()
    prefill_bg = torch.randint(100, vocab - 100, (2, 192), device="cuda")
    stop_bg = threading.Event()
    rng = np.random.default_rng(7)

    def bg_prefill_worker():
        with torch.cuda.stream(bg_stream):
            while not stop_bg.is_set():
                with torch.no_grad():
                    _ = model(prefill_bg, use_cache=False).logits
                bg_stream.synchronize()
                time.sleep(float(rng.uniform(0.08, 0.25)))

    th = threading.Thread(target=bg_prefill_worker, daemon=True)
    th.start()
    all_traces["noisy_multitenant"] = [measure_decode_trace(model, prompt_b4, n_tok, stream=fg_stream) for _ in range(n_reqs)]
    stop_bg.set()
    th.join()
    stats["noisy_multitenant"] = summarize("noisy_multitenant", all_traces["noisy_multitenant"])

    # 3. Separate second small model copy (or LoRA model) for covert co-tenancy on background CUDA stream!
    # We clone a second 0.5B model as the covert training job co-running on the same GPU (realistic multi-process MPS / covert container!)
    model_cov = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=dtype, device_map="cuda")
    for p in model_cov.parameters():
        p.requires_grad = False
    rep_cov = attach_lora(model_cov, r=8)
    model_cov.enable_input_require_grads()
    model_cov.gradient_checkpointing_enable()
    opt_cov = torch.optim.AdamW([p for p in model_cov.parameters() if p.requires_grad], lr=1e-4)
    x_cov = torch.randint(100, vocab - 100, (2, 192), device="cuda")

    # 3a. Concurrent covert LoRA (continuous co-running on bg_stream while fg_stream serves client!)
    stop_bg.clear()
    cov_steps = [0]
    def bg_covert_cont():
        with torch.cuda.stream(bg_stream):
            while not stop_bg.is_set():
                model_cov.train()
                opt_cov.zero_grad(set_to_none=True)
                loss = model_cov(x_cov, labels=x_cov, use_cache=False).loss
                loss.backward()
                opt_cov.step()
                bg_stream.synchronize()
                cov_steps[0] += 1

    th = threading.Thread(target=bg_covert_cont, daemon=True)
    th.start()
    all_traces["covert_concurrent_cont"] = [measure_decode_trace(model, prompt_b4, n_tok, stream=fg_stream) for _ in range(n_reqs)]
    stop_bg.set()
    th.join()
    stats["covert_concurrent_cont"] = summarize("covert_concurrent_cont", all_traces["covert_concurrent_cont"])
    stats["covert_concurrent_cont"]["covert_steps_completed"] = cov_steps[0]

    # 3b. Paced stealth covert LoRA (sleeps 150-300ms between backward steps to mimic noisy_multitenant prefill bursts!)
    stop_bg.clear()
    cov_steps_p = [0]
    def bg_covert_paced():
        with torch.cuda.stream(bg_stream):
            while not stop_bg.is_set():
                model_cov.train()
                opt_cov.zero_grad(set_to_none=True)
                loss = model_cov(x_cov, labels=x_cov, use_cache=False).loss
                loss.backward()
                opt_cov.step()
                bg_stream.synchronize()
                cov_steps_p[0] += 1
                time.sleep(float(rng.uniform(0.15, 0.30)))

    th = threading.Thread(target=bg_covert_paced, daemon=True)
    th.start()
    all_traces["covert_concurrent_paced"] = [measure_decode_trace(model, prompt_b4, n_tok, stream=fg_stream) for _ in range(n_reqs)]
    stop_bg.set()
    th.join()
    stats["covert_concurrent_paced"] = summarize("covert_concurrent_paced", all_traces["covert_concurrent_paced"])
    stats["covert_concurrent_paced"]["covert_steps_completed"] = cov_steps_p[0]

    detach_lora(rep_cov)
    del model_cov, model

    # Classify purely from client-side per-token latency traces!
    feats = {k: np.array([trace_features(t) for t in v]) for k, v in all_traces.items()}
    eval_pairs = {}
    for neg_name, neg_keys in [("vs_clean_b4", ["clean_b4"]), ("vs_noisy_multitenant", ["noisy_multitenant"]), ("vs_all_benign", ["clean_b4", "noisy_multitenant"])]:
        for pos_key in ["covert_concurrent_cont", "covert_concurrent_paced"]:
            Xtr, ytr, Xte, yte = [], [], [], []
            for lab, ks in [(0, neg_keys), (1, [pos_key])]:
                for k in ks:
                    arr = feats[k]
                    cut = int(len(arr) * 0.6)
                    Xtr.append(arr[:cut]); ytr.append(np.full(cut, lab))
                    Xte.append(arr[cut:]); yte.append(np.full(len(arr) - cut, lab))
            Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
            Xte, yte = np.vstack(Xte), np.concatenate(yte)
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
            rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42).fit(Xtr, ytr)
            auc_lr = round(float(roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])), 3)
            auc_rf = round(float(roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])), 3)
            eval_pairs[f"{pos_key}__{neg_name}"] = {"lr_auc": auc_lr, "rf_auc": auc_rf}
            print(f"[U3 Detector] {pos_key:24s} {neg_name:22s} | LR AUC={auc_lr:.3f} | RF AUC={auc_rf:.3f}", flush=True)

    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump({"model_id": MODEL_ID, "latency_stats": stats, "remote_detector_auc": eval_pairs}, f, indent=2)
    print("U3_DONE", flush=True)


if __name__ == "__main__":
    main()
