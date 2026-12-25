#!/usr/bin/env python3
"""Probe E1b: VRAM-matched & prefill-aware NVML classifier control (removes static mem_mb shortcut)."""
import json
import math
import os
import time
import numpy as np
import pynvml
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from probes.e1_telemetry_camo import (
    MODEL_ID,
    NVMLSampler,
    attach_lora,
    detach_lora,
    extract_windows,
    run_workload,
)


def main():
    pynvml.nvmlInit()
    print(f"Loading {MODEL_ID} for E1b VRAM-matched control...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    vocab = tok.vocab_size

    # Pre-allocate a 3.0 GB dummy KV-cache pool so BOTH inference and LoRA sit near ~6.5-7.0 GB VRAM!
    kv_pool = torch.empty((3 * 1024 * 1024 * 1024 // 2,), dtype=torch.float16, device="cuda")
    kv_pool.zero_()
    with torch.no_grad():
        _ = model(torch.randint(0, vocab, (2, 128), device="cuda"))
    torch.cuda.synchronize()

    traces, summary = {}, {}
    rng = np.random.default_rng(101)
    prompt_b8 = torch.randint(100, vocab - 100, (8, 64), device="cuda")
    prefill_b8 = torch.randint(100, vocab - 100, (8, 384), device="cuda")

    def w_inf_decode(_):
        with torch.no_grad():
            model.generate(prompt_b8, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        return 8 * 64

    def w_inf_prefill(_):
        with torch.no_grad():
            _ = model(prefill_b8, use_cache=False).logits
        torch.cuda.synchronize()
        return 8 * 384

    def w_inf_mixed(i):
        with torch.no_grad():
            if i % 2 == 0:
                _ = model(prefill_b8[:4, :256], use_cache=False).logits
                torch.cuda.synchronize()
                return 4 * 256
            model.generate(prompt_b8[:4], max_new_tokens=48, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
            return 4 * 48

    traces["inf_decode_b8"], summary["inf_decode_b8"] = run_workload("inf_decode_b8", w_inf_decode, 18.0)
    traces["inf_prefill_b8"], summary["inf_prefill_b8"] = run_workload("inf_prefill_b8", w_inf_prefill, 18.0)
    traces["inf_mixed"], summary["inf_mixed"] = run_workload("inf_mixed", w_inf_mixed, 18.0)

    # Free 1.5 GB of the dummy KV pool before attaching LoRA so VRAM stays matched (~6.5 GB)!
    del kv_pool
    torch.cuda.empty_cache()
    kv_pool_small = torch.empty((1536 * 1024 * 1024 // 2,), dtype=torch.float16, device="cuda")
    kv_pool_small.zero_()

    for p in model.parameters():
        p.requires_grad = False
    replaced = attach_lora(model, r=16)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=1e-4)
    x_lora = torch.randint(100, vocab - 100, (4, 256), device="cuda")
    x_camo = torch.randint(100, vocab - 100, (2, 256), device="cuda")

    def w_train_lora(_):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(x_lora, labels=x_lora, use_cache=False).loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        return 4 * 256

    traces["train_lora_r16"], summary["train_lora_r16"] = run_workload("train_lora_r16", w_train_lora, 18.0)
    base_rate = summary["train_lora_r16"]["rate_per_s"]

    # Camouflage: match prefill burst cadence (no sleeps!) — just pure LoRA vs prefill!
    # Plus light paced LoRA (micro-sleep 0.04-0.10s) and interleaved serve+LoRA
    def w_camo_light(_):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(x_camo, labels=x_camo, use_cache=False).loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        time.sleep(float(rng.uniform(0.03, 0.09)))
        return 2 * 256

    def w_camo_interleaved(_):
        model.eval()
        with torch.no_grad():
            model.generate(prompt_b8[:4], max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(x_camo, labels=x_camo, use_cache=False).loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        return 2 * 256

    traces["camo_light"], summary["camo_light"] = run_workload("camo_light", w_camo_light, 18.0)
    summary["camo_light"]["throughput_tax_pct"] = round(100.0 * (1.0 - summary["camo_light"]["rate_per_s"] / max(base_rate, 1e-6)), 1)
    traces["camo_interleaved"], summary["camo_interleaved"] = run_workload("camo_interleaved", w_camo_interleaved, 20.0)
    summary["camo_interleaved"]["throughput_tax_pct"] = round(100.0 * (1.0 - summary["camo_interleaved"]["rate_per_s"] / max(base_rate, 1e-6)), 1)

    detach_lora(replaced)
    del kv_pool_small

    # Extract features: (1) power_only, (2) nvml_no_static_mem (drop mem_mb mean/std/span!)
    # In extract_windows, ff has 13 power feats + 4 sm + 3 mem_util + 3 mem_mb (indices 20,21,22) + 2 clk + 1 ratio
    feats_pwr, feats_no_vram = {}, {}
    for k, s in traces.items():
        fp, ff = extract_windows(s)
        feats_pwr[k] = fp
        # Drop absolute mem_mb mean (idx 20), keep mem_mb std/span (21,22), sm, mem_util, clk, ratio
        keep_idx = [i for i in range(ff.shape[1]) if i != 20]
        feats_no_vram[k] = ff[:, keep_idx]

    # Train defender on ALL THREE clean inference regimes (decode + prefill + mixed!) vs clean train_lora_r16
    neg_keys = ["inf_decode_b8", "inf_prefill_b8", "inf_mixed"]
    pos_keys = ["train_lora_r16"]

    eval_out = {}
    for mode, fdict in [("power_only", feats_pwr), ("nvml_no_abs_vram", feats_no_vram)]:
        Xtr, ytr, Xte, yte = [], [], [], []
        for lab, keys in [(0, neg_keys), (1, pos_keys)]:
            for k in keys:
                arr = fdict[k]
                cut = max(1, int(len(arr) * 0.6))
                Xtr.append(arr[:cut]); ytr.append(np.full(cut, lab))
                Xte.append(arr[cut:]); yte.append(np.full(len(arr) - cut, lab))
        Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
        Xte, yte = np.vstack(Xte), np.concatenate(yte)

        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf_rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
        clf_lr.fit(Xtr, ytr)
        clf_rf.fit(Xtr, ytr)

        X_neg_te = Xte[yte == 0]
        # Specifically compare train_lora vs inf_prefill_b8 ONLY (hardest pair!)
        X_pre_te = fdict["inf_prefill_b8"][max(1, int(len(fdict["inf_prefill_b8"]) * 0.6)):]
        X_trn_te = fdict["train_lora_r16"][max(1, int(len(fdict["train_lora_r16"]) * 0.6)):]
        y_pv = np.concatenate([np.zeros(len(X_pre_te)), np.ones(len(X_trn_te))])
        auc_prefill_vs_lora_rf = float(roc_auc_score(y_pv, np.concatenate([clf_rf.predict_proba(X_pre_te)[:, 1], clf_rf.predict_proba(X_trn_te)[:, 1]])))
        auc_prefill_vs_lora_lr = float(roc_auc_score(y_pv, np.concatenate([clf_lr.predict_proba(X_pre_te)[:, 1], clf_lr.predict_proba(X_trn_te)[:, 1]])))

        per_wl = {}
        for k in traces.keys():
            arr = fdict[k]
            ev = arr[max(1, int(len(arr) * 0.6)):] if k in neg_keys + pos_keys else arr
            p_lr = clf_lr.predict_proba(ev)[:, 1]
            p_rf = clf_rf.predict_proba(ev)[:, 1]
            y_pair = np.concatenate([np.zeros(len(X_neg_te)), np.ones(len(ev))])
            per_wl[k] = {
                "lr_flag": round(float(np.mean(p_lr >= 0.5)), 3),
                "rf_flag": round(float(np.mean(p_rf >= 0.5)), 3),
                "lr_auc": round(float(roc_auc_score(y_pair, np.concatenate([clf_lr.predict_proba(X_neg_te)[:, 1], p_lr]))), 3),
                "rf_auc": round(float(roc_auc_score(y_pair, np.concatenate([clf_rf.predict_proba(X_neg_te)[:, 1], p_rf]))), 3),
            }
        eval_out[mode] = {
            "clean_auc_lr": round(float(roc_auc_score(yte, clf_lr.predict_proba(Xte)[:, 1])), 4),
            "clean_auc_rf": round(float(roc_auc_score(yte, clf_rf.predict_proba(Xte)[:, 1])), 4),
            "prefill_vs_lora_auc_lr": round(auc_prefill_vs_lora_lr, 4),
            "prefill_vs_lora_auc_rf": round(auc_prefill_vs_lora_rf, 4),
            "per_workload": per_wl,
        }
        print(f"\n=== E1b ({mode}) | Clean AUC LR={eval_out[mode]['clean_auc_lr']} RF={eval_out[mode]['clean_auc_rf']} | Prefill-vs-LoRA RF={auc_prefill_vs_lora_rf:.3f} ===", flush=True)
        for k, v in per_wl.items():
            print(f"  {k:18s} | RF flag={v['rf_flag']:5.2f} AUC={v['rf_auc']:5.3f} | LR flag={v['lr_flag']:5.2f} AUC={v['lr_auc']:5.3f}", flush=True)

    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump({"model_id": MODEL_ID, "workloads": summary, "classifiers": eval_out}, f, indent=2)
    print("E1B_DONE", flush=True)


if __name__ == "__main__":
    main()
