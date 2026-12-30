#!/usr/bin/env python3
"""Experiment B1 (v1.1): Post-hoc 4-bit SAE repair ladder & irreducible noise floor on Gemma-2-2B.

Evaluates official Gemma-Scope 16k JumpReLU SAEs (L12 & L20) across:
  - 8-bit: torchao_int8wo (real GPU INT8 kernel) and fp8_e4m3 (weight-only simulated FP8)
  - 4-bit: bnb_nf4 (real GPU NF4 kernel), awq_salience_int4, int4_sym_group128
Uses 240/60 prompt-level inner validation for 7-decade normalized Ridge lambda,
scale-preserving full-width 2-layer GELU MLP (1000 steps cosine LR, 50-step val ckpts),
and standardized boundary-weighted encoder distillation (400 steps cosine LR, 50-step val ckpts,
wd_lam in {1e-2, 1e-1, 1.0, 10.0}, thr0 and W_dec0 fixed). Evaluates all 6 ordered cross-format pairs.
"""

import gc
import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

try:
    import bitsandbytes  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

T0 = time.time()
DEVICE = "cuda"
SEED = 20261230
torch.manual_seed(SEED)
np.random.seed(SEED)


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def load_wikitext_long_passages(n_total=450):
    urls = [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    ]
    passages, seen = [], set()
    for u in urls:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=30) as resp:
            tbl = pq.read_table(io.BytesIO(resp.read()))
        for txt in tbl.column("text").to_pylist():
            s = " ".join(txt.strip().split())
            if len(s) >= 260 and not s.startswith("=") and "@-@" not in s[:20] and s not in seen:
                seen.add(s)
                passages.append(s)
            if len(passages) >= n_total:
                break
        if len(passages) >= n_total:
            break
    assert len(passages) >= n_total, f"Only {len(passages)} passages found"
    return passages[:n_total]


def quantize_fp8_e4m3_tensor(w):
    x = w.float()
    mx = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = mx / 448.0
    return ((x / scale).to(torch.float8_e4m3fn).float() * scale).to(w.dtype)


def quantize_int4_sym_group(w, group_size=128):
    orig = w.shape
    x = w.float()
    d = orig[-1]
    pad = (group_size - d % group_size) % group_size
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    g = x.view(*orig[:-1], -1, group_size)
    mx = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = mx / 7.0
    q = torch.clamp(torch.round(g / scale), -7, 7) * scale
    return q.view(*orig[:-1], -1)[..., :d].to(w.dtype)


def quantize_int4_asym_group(w, group_size=128):
    orig = w.shape
    x = w.float()
    d = orig[-1]
    pad = (group_size - d % group_size) % group_size
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    g = x.view(*orig[:-1], -1, group_size)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    zp = torch.round(-mn / scale).clamp(0, 15)
    q = (torch.clamp(torch.round(g / scale + zp), 0, 15) - zp) * scale
    return q.view(*orig[:-1], -1)[..., :d].to(w.dtype)


def get_transformer_linears(model):
    out = []
    for li, layer in enumerate(model.model.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, torch.nn.Linear):
                out.append((f"L{li}.{name}", mod))
    return out


@torch.no_grad()
def collect_awq_act_scales(model, tok, prompts):
    scales = {}
    hooks = []
    for name, mod in get_transformer_linears(model):
        def mk(nm):
            def fn(m, inp, out):
                x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1]).mean(dim=0)
                scales[nm] = x.clone() if nm not in scales else torch.maximum(scales[nm], x)
            return fn
        hooks.append(mod.register_forward_hook(mk(name)))
    for i in range(0, len(prompts), 4):
        b = tok(prompts[i:i+4], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
        model(**b, use_cache=False)
    for h in hooks:
        h.remove()
    return scales


@torch.no_grad()
def apply_weight_quant_in_place(model, base_weights, mode, act_scales=None):
    num_sq, den_sq = 0.0, 0.0
    for name, mod in get_transformer_linears(model):
        w0 = base_weights[name].to(DEVICE)
        if mode == "ref":
            wq = w0
        elif mode == "fp8_e4m3":
            wq = quantize_fp8_e4m3_tensor(w0)
        elif mode == "int4_sym_group128":
            wq = quantize_int4_sym_group(w0, 128)
        elif mode == "awq_salience_int4":
            s_act = act_scales[name].to(DEVICE).clamp(min=1e-5)
            best_wq, best_err = None, float("inf")
            for alpha in (0.0, 0.25, 0.5, 0.75):
                sc = s_act.pow(alpha)
                sc = sc / sc.mean().clamp(min=1e-5)
                w_sc = w0.float() * sc.unsqueeze(0)
                q_sc = quantize_int4_asym_group(w_sc, 128).float()
                w_cand = (q_sc / sc.unsqueeze(0)).to(w0.dtype)
                err = (((w_cand.float() - w0.float()) * s_act.unsqueeze(0)).pow(2)).mean().item()
                if err < best_err:
                    best_err, best_wq = err, w_cand
            wq = best_wq
        else:
            raise ValueError(mode)
        mod.weight.data.copy_(wq)
        num_sq += float((wq.float() - w0.float()).pow(2).sum().item())
        den_sq += float(w0.float().pow(2).sum().item())
    return {"compression_rel_l2": math.sqrt(num_sq / max(den_sq, 1e-12))}


@torch.no_grad()
def extract_non_bos_batched(model, tok, prompts, layers=(12, 20), max_len=80, bs=16):
    bos_id = tok.bos_token_id
    out = {l: [] for l in layers}
    slices = []
    bos_count = 0
    offset = 0
    for i in range(0, len(prompts), bs):
        sub = prompts[i:i+bs]
        batch = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(DEVICE)
        ids = batch["input_ids"]
        amask = batch["attention_mask"]
        keep = amask.bool().clone()
        keep[:, 0] = False
        if bos_id is not None:
            keep &= (ids != bos_id)
            bos_count += int((ids[keep] == bos_id).sum().item())
        buf = {}
        hks = []
        for l in layers:
            def mk(li):
                def fn(m, inp, o):
                    h = o[0] if isinstance(o, tuple) else o
                    buf[li] = h.detach().float().cpu()
                return fn
            hks.append(model.model.layers[l].register_forward_hook(mk(l)))
        model(**batch, use_cache=False)
        for hk in hks:
            hk.remove()
        keep_cpu = keep.cpu()
        for bi in range(len(sub)):
            km = keep_cpu[bi]
            nk = int(km.sum().item())
            slices.append((offset, offset + nk))
            offset += nk
            for l in layers:
                out[l].append(buf[l][bi, km, :])
    return {l: torch.cat(out[l], dim=0) for l in layers}, slices, bos_count


@torch.no_grad()
def eval_sae_full(X_in, X_tgt, sae_gpu, prompt_slices, ref_state=None, W_enc=None, b_enc=None, thr=None):
    We = sae_gpu["W_enc"] if W_enc is None else W_enc
    be = sae_gpu["b_enc"] if b_enc is None else b_enc
    th = sae_gpu["threshold"] if thr is None else thr
    Wd = sae_gpu["W_dec"]
    bd = sae_gpu["b_dec"]

    n = X_in.shape[0]
    l0_sum = 0.0
    var_err = 0.0
    tgt_mean = X_tgt.mean(dim=0, keepdim=True)
    var_tot = float((X_tgt - tgt_mean).pow(2).sum().item())

    if ref_state is None:
        masks, top10s, feats_norm = [], [], []
        for i in range(0, n, 1024):
            xi = X_in[i:i+1024]
            ti = X_tgt[i:i+1024]
            pre = xi @ We + be
            m = pre > th
            f = torch.where(m, torch.relu(pre), torch.zeros_like(pre))
            xhat = f @ Wd + bd
            var_err += float((ti - xhat).pow(2).sum().item())
            l0_sum += float(m.float().sum(dim=-1).sum().item())
            masks.append(m.cpu())
            top10s.append(torch.topk(f, k=10, dim=-1).indices.cpu())
            feats_norm.append(f.cpu())
        return {
            "masks": torch.cat(masks, dim=0),
            "top10": torch.cat(top10s, dim=0),
            "feats": torch.cat(feats_norm, dim=0),
        }, {"l0": round(l0_sum / n, 4), "fve": round(1.0 - var_err / max(var_tot, 1e-12), 6), "n_tokens": int(n)}

    tok_jacc = torch.empty(n, dtype=torch.float32)
    tok_bcos = torch.empty(n, dtype=torch.float32)
    tok_top10 = torch.empty(n, dtype=torch.float32)
    tok_cos = torch.empty(n, dtype=torch.float32)
    ref_masks = ref_state["masks"]
    ref_top10 = ref_state["top10"]
    ref_feats = ref_state["feats"]

    for i in range(0, n, 1024):
        j = min(n, i + 1024)
        xi = X_in[i:j]
        ti = X_tgt[i:j]
        pre = xi @ We + be
        m = pre > th
        f = torch.where(m, torch.relu(pre), torch.zeros_like(pre))
        xhat = f @ Wd + bd
        var_err += float((ti - xhat).pow(2).sum().item())
        l0_sum += float(m.float().sum(dim=-1).sum().item())

        rm = ref_masks[i:j].to(DEVICE)
        inter = (m & rm).float().sum(dim=-1)
        union = (m | rm).float().sum(dim=-1)
        tok_jacc[i:j] = torch.where(union > 0, inter / union.clamp(min=1.0), torch.ones_like(inter)).cpu()
        bdenom = (m.float().sum(dim=-1) * rm.float().sum(dim=-1)).sqrt()
        tok_bcos[i:j] = torch.where(bdenom > 0, inter / bdenom.clamp(min=1e-8), torch.ones_like(inter)).cpu()

        rf = ref_feats[i:j].to(DEVICE)
        dot = (f * rf).sum(dim=-1)
        denom = (f.norm(dim=-1) * rf.norm(dim=-1)).clamp(min=1e-8)
        tok_cos[i:j] = (dot / denom).cpu()

        t10_q = torch.topk(f, k=10, dim=-1).indices
        t10_r = ref_top10[i:j].to(DEVICE)
        eq = (t10_q.unsqueeze(2) == t10_r.unsqueeze(1)).any(dim=2).float().sum(dim=1)
        tok_top10[i:j] = (eq / (20.0 - eq).clamp(min=1.0)).cpu()

    prompt_j = [round(float(tok_jacc[s:e].mean().item()), 6) for s, e in prompt_slices if e > s]
    ref_l0 = float(ref_masks.float().sum(dim=-1).mean().item())
    return {
        "jump_jaccard": round(float(tok_jacc.mean().item()), 6),
        "binary_cosine": round(float(tok_bcos.mean().item()), 6),
        "top10_jaccard": round(float(tok_top10.mean().item()), 6),
        "feature_cosine": round(float(tok_cos.mean().item()), 6),
        "l0": round(l0_sum / n, 4),
        "l0_ratio": round((l0_sum / n) / max(ref_l0, 1e-8), 6),
        "fve": round(1.0 - var_err / max(var_tot, 1e-12), 6),
        "prompt_jaccards": prompt_j,
    }


def run_repairs_for_cell(X_cal_q, X_cal_r, cal_cut_tok, X_te_q, X_te_r, sae_gpu, te_slices, ref_state):
    """Run all 6 0-label post-hoc SAE repair methods with aligned inner-train/val/test logging."""
    N_cal, d = X_cal_q.shape
    raw_rel_l2 = float((X_te_q - X_te_r).norm().item() / (X_te_r.norm().item() + 1e-8))
    X_tr_q, X_tr_r = X_cal_q[:cal_cut_tok], X_cal_r[:cal_cut_tok]
    X_va_q, X_va_r = X_cal_q[cal_cut_tok:], X_cal_r[cal_cut_tok:]
    inner_train_raw = float((X_tr_q - X_tr_r).norm().item() / (X_tr_r.norm().item() + 1e-8))
    inner_val_raw = float((X_va_q - X_va_r).norm().item() / (X_va_r.norm().item() + 1e-8))
    methods_out = {}

    # 1. Frozen
    st = eval_sae_full(X_te_q, X_te_r, sae_gpu, te_slices, ref_state=ref_state)
    st["adapt_sec"] = 0.0
    st["post_resid_rel_l2"] = round(raw_rel_l2, 6)
    methods_out["frozen"] = st

    # 2. Isotropic
    t1 = time.time()
    mu_q, mu_r = X_cal_q.mean(0, keepdim=True), X_cal_r.mean(0, keepdim=True)
    sq = float((X_cal_q - mu_q).pow(2).mean().sqrt().item()) + 1e-6
    sr = float((X_cal_r - mu_r).pow(2).mean().sqrt().item()) + 1e-6
    X_iso = (X_te_q - mu_q) * (sr / sq) + mu_r
    sec = round(time.time() - t1, 2)
    st = eval_sae_full(X_iso, X_te_r, sae_gpu, te_slices, ref_state=ref_state)
    st["adapt_sec"] = sec
    st["post_resid_rel_l2"] = round(float((X_iso - X_te_r).norm().item() / (X_te_r.norm().item() + 1e-8)), 6)
    methods_out["isotropic"] = st

    # 3. Closed-form dense pre-activation per-feature affine
    t1 = time.time()
    W0, b0, th0 = sae_gpu["W_enc"], sae_gpu["b_enc"], sae_gpu["threshold"]
    D_sae = W0.shape[1]
    sq_s = torch.zeros(D_sae, device=DEVICE)
    sr_s = torch.zeros(D_sae, device=DEVICE)
    sqq = torch.zeros(D_sae, device=DEVICE)
    sqr = torch.zeros(D_sae, device=DEVICE)
    for i in range(0, N_cal, 1024):
        pq = X_cal_q[i:i+1024] @ W0 + b0
        pr = X_cal_r[i:i+1024] @ W0 + b0
        sq_s += pq.sum(0); sr_s += pr.sum(0)
        sqq += (pq * pq).sum(0); sqr += (pq * pr).sum(0)
    mq, mr = sq_s / N_cal, sr_s / N_cal
    a_f = ((sqr / N_cal - mq * mr) / (sqq / N_cal - mq * mq).clamp(min=1e-4)).clamp(0.7, 1.3)
    c_f = mr - a_f * mq
    W_aff = W0 * a_f.unsqueeze(0)
    b_aff = b0 * a_f + c_f
    sec = round(time.time() - t1, 2)
    st = eval_sae_full(X_te_q, X_te_r, sae_gpu, te_slices, ref_state=ref_state, W_enc=W_aff, b_enc=b_aff, thr=th0)
    st["adapt_sec"] = sec
    methods_out["pre_act_affine"] = st
    del W_aff, b_aff

    # 4. Scale-invariant CV-selected High-N full-rank residual Ridge (7-decade grid on normalized covariance)
    t1 = time.time()
    N_tr = X_tr_q.shape[0]
    mu_q_tr = X_tr_q.mean(0, keepdim=True)
    mu_d_tr = (X_tr_r - X_tr_q).mean(0, keepdim=True)
    Xc_tr = X_tr_q - mu_q_tr
    Yc_tr = (X_tr_r - X_tr_q) - mu_d_tr
    cov_xx = (Xc_tr.T @ Xc_tr) / float(N_tr)
    cov_xy = (Xc_tr.T @ Yc_tr) / float(N_tr)
    mean_var_x = float(torch.diagonal(cov_xx).mean().item())
    I_d = torch.eye(d, device=DEVICE)
    best_mult, best_val_rel = 1.0, float("inf")
    best_W_tr = None
    for mult in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        lam = mult * mean_var_x
        W_c = torch.linalg.solve(cov_xx + lam * I_d, cov_xy)
        X_va_hat = X_va_q + (X_va_q - mu_q_tr) @ W_c + mu_d_tr
        vr = float((X_va_hat - X_va_r).norm().item() / (X_va_r.norm().item() + 1e-8))
        if vr < best_val_rel:
            best_val_rel, best_mult, best_W_tr = vr, mult, W_c
    X_tr_hat = X_tr_q + (X_tr_q - mu_q_tr) @ best_W_tr + mu_d_tr
    ridge_tr_rel = float((X_tr_hat - X_tr_r).norm().item() / (X_tr_r.norm().item() + 1e-8))
    # Refit on full 300 calibration prompts at the CV-selected scale-invariant multiplier
    mu_d = (X_cal_r - X_cal_q).mean(0, keepdim=True)
    Xc = X_cal_q - mu_q
    Yc = (X_cal_r - X_cal_q) - mu_d
    cov_xx_full = (Xc.T @ Xc) / float(N_cal)
    cov_xy_full = (Xc.T @ Yc) / float(N_cal)
    full_mean_var = float(torch.diagonal(cov_xx_full).mean().item())
    W_r = torch.linalg.solve(cov_xx_full + (best_mult * full_mean_var) * I_d, cov_xy_full)
    X_rd_te = X_te_q + (X_te_q - mu_q) @ W_r + mu_d
    sec = round(time.time() - t1, 2)
    st = eval_sae_full(X_rd_te, X_te_r, sae_gpu, te_slices, ref_state=ref_state)
    st["adapt_sec"] = sec
    st["selected_lambda_mult"] = best_mult
    st["post_resid_rel_l2"] = round(float((X_rd_te - X_te_r).norm().item() / (X_te_r.norm().item() + 1e-8)), 6)
    st["inner_train_post_resid_rel_l2"] = round(ridge_tr_rel, 6)
    st["inner_val_post_resid_rel_l2"] = round(best_val_rel, 6)
    methods_out["ridge_highN"] = st
    del cov_xx, cov_xy, cov_xx_full, cov_xy_full, Xc, Yc, W_r, best_W_tr, X_rd_te, X_tr_hat

    # 5. Scale-preserving full-width 2-layer GELU Residual MLP (Dropout 0.1, step-0 & 50-step val ckpts)
    t1 = time.time()
    torch.manual_seed(SEED)
    sd_q = X_tr_q.std(0, keepdim=True).clamp(min=1e-4)
    mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d)).to(DEVICE)
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    opt = torch.optim.AdamW(mlp.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000, eta_min=1e-5)
    best_mlp_val_rel = inner_val_raw
    best_mlp_step = 0
    best_mlp_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
    for step in range(1, 1001):
        mlp.train()
        idx = torch.randint(0, N_tr, (512,), device=DEVICE)
        xq, xr = X_tr_q[idx], X_tr_r[idx]
        loss = (xq + mlp((xq - mu_q_tr) / sd_q) - xr).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 50 == 0:
            mlp.eval()
            with torch.no_grad():
                v_hat = X_va_q + mlp((X_va_q - mu_q_tr) / sd_q)
                vr = float((v_hat - X_va_r).norm().item() / (X_va_r.norm().item() + 1e-8))
                if vr < best_mlp_val_rel:
                    best_mlp_val_rel = vr
                    best_mlp_step = step
                    best_mlp_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict({k: v.to(DEVICE) for k, v in best_mlp_state.items()})
    mlp.eval()
    with torch.no_grad():
        X_mlp_te = X_te_q + mlp((X_te_q - mu_q_tr) / sd_q)
        tr_num_sq = 0.0
        for i in range(0, N_tr, 2048):
            xh = X_tr_q[i:i+2048] + mlp((X_tr_q[i:i+2048] - mu_q_tr) / sd_q)
            tr_num_sq += float((xh - X_tr_r[i:i+2048]).pow(2).sum().item())
        tr_den_sq = float(X_tr_r.pow(2).sum().item())
    sec = round(time.time() - t1, 2)
    st = eval_sae_full(X_mlp_te, X_te_r, sae_gpu, te_slices, ref_state=ref_state)
    st["adapt_sec"] = sec
    st["best_val_step"] = best_mlp_step
    st["post_resid_rel_l2"] = round(float((X_mlp_te - X_te_r).norm().item() / (X_te_r.norm().item() + 1e-8)), 6)
    st["inner_train_post_resid_rel_l2"] = round(math.sqrt(tr_num_sq / max(tr_den_sq, 1e-12)), 6)
    st["inner_val_post_resid_rel_l2"] = round(best_mlp_val_rel, 6)
    methods_out["residual_mlp"] = st
    del mlp, opt, sched, best_mlp_state, X_mlp_te; torch.cuda.empty_cache()

    # 6. Pre-registered primary: Standardized boundary-weighted encoder distillation (proper per-feature L2, step-0 & 50-step val ckpts)
    t1 = time.time()
    with torch.no_grad():
        val_ref_masks = []
        for i in range(0, X_va_r.shape[0], 1024):
            val_ref_masks.append((X_va_r[i:i+1024] @ W0 + b0) > th0)
        val_ref_mask = torch.cat(val_ref_masks, dim=0)
        # Evaluate step 0 (identity) on inner-val
        def eval_val_j(We_c, be_c):
            inter_s, union_s = [], []
            for i in range(0, X_va_q.shape[0], 1024):
                j = min(X_va_q.shape[0], i + 1024)
                mq_v = (X_va_q[i:j] @ We_c + be_c) > th0
                mr_v = val_ref_mask[i:j]
                inter_s.append((mq_v & mr_v).float().sum(-1))
                union_s.append((mq_v | mr_v).float().sum(-1).clamp(min=1.0))
            return float((torch.cat(inter_s) / torch.cat(union_s)).mean().item())
        val_j0 = eval_val_j(W0, b0)

    best_val_j = val_j0
    best_cfg = {"wd_lam": 0.0, "step": 0}
    best_enc = (W0.cpu().clone(), b0.cpu().clone())
    inv_sd = (1.0 / sd_q).squeeze(0)  # [d]

    for wd_lam in (1e-2, 1e-1, 1.0, 10.0):
        torch.manual_seed(SEED)
        dW_z = torch.zeros_like(W0, requires_grad=True)
        db = torch.zeros_like(b0, requires_grad=True)
        opt = torch.optim.AdamW([dW_z, db], lr=1e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400, eta_min=1e-5)
        for step in range(1, 401):
            idx = torch.randint(0, N_tr, (256,), device=DEVICE)
            xq, xr = X_tr_q[idx], X_tr_r[idx]
            z = (xq - mu_q_tr) * inv_sd.unsqueeze(0)
            with torch.no_grad():
                pre_r = xr @ W0 + b0
                pre_q0 = xq @ W0 + b0
                margin = (pre_r - th0).abs()
                w_b = 1.0 + 9.0 * torch.exp(-0.5 * (margin / 1.5).pow(2))
            pre_q = pre_q0 + (z @ dW_z + db)
            # Proper per-feature L2 penalty: sum over d, mean over D_sae
            loss = (w_b * (pre_q - pre_r).pow(2)).mean() + wd_lam * dW_z.pow(2).sum(dim=0).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if step % 50 == 0:
                with torch.no_grad():
                    dW_fold = inv_sd.unsqueeze(1) * dW_z
                    db_fold = db - (mu_q_tr * inv_sd.unsqueeze(0) @ dW_z).squeeze(0)
                    We_c, be_c = W0 + dW_fold, b0 + db_fold
                    vj = eval_val_j(We_c, be_c)
                    if vj > best_val_j:
                        best_val_j = vj
                        best_cfg = {"wd_lam": wd_lam, "step": step}
                        best_enc = (We_c.detach().cpu().clone(), be_c.detach().cpu().clone())
        del dW_z, db, opt, sched
        torch.cuda.empty_cache()

    sec = round(time.time() - t1, 2)
    W_dist = best_enc[0].to(DEVICE)
    b_dist = best_enc[1].to(DEVICE)
    st = eval_sae_full(X_te_q, X_te_r, sae_gpu, te_slices, ref_state=ref_state, W_enc=W_dist, b_enc=b_dist, thr=th0)
    st["adapt_sec"] = sec
    st["inner_val_step0_jaccard"] = round(val_j0, 6)
    st["inner_val_best_jaccard"] = round(best_val_j, 6)
    st["selected_cfg"] = best_cfg
    methods_out["encoder_preact_distill"] = st
    del val_ref_mask; torch.cuda.empty_cache()

    return raw_rel_l2, inner_train_raw, inner_val_raw, methods_out, {"W_enc": W_dist.cpu(), "b_enc": b_dist.cpu(), "thr": th0.cpu()}


def main():
    model_name = "unsloth/gemma-2-2b"
    eval_layers = [12, 20]
    sae_files = {
        12: "layer_12/width_16k/average_l0_41/params.npz",
        20: "layer_20/width_16k/average_l0_38/params.npz",
    }

    log("Loading WikiText-2 passages (300 cal [240/60] + 100 test + 32 AWQ, strictly disjoint)...")
    passages = load_wikitext_long_passages(n_total=450)
    cal_p = passages[0:300]
    test_p = passages[300:400]
    awq_p = passages[400:432]

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    saes_gpu = {}
    for l, rel in sae_files.items():
        p = hf_hub_download("google/gemma-scope-2b-pt-res", rel)
        z = np.load(p)
        saes_gpu[l] = {k: torch.from_numpy(z[k].astype(np.float32)).to(DEVICE) for k in z.files}

    log(f"Loading {model_name} (BF16 reference)...")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda").eval()
    base_weights = {nm: mod.weight.detach().cpu().clone() for nm, mod in get_transformer_linears(model)}
    awq_scales = collect_awq_act_scales(model, tok, awq_p)

    ref_cal, cal_slices, bos_c = extract_non_bos_batched(model, tok, cal_p, layers=eval_layers)
    ref_te, te_slices, bos_t = extract_non_bos_batched(model, tok, test_p, layers=eval_layers)
    rep_te, _, _ = extract_non_bos_batched(model, tok, test_p, layers=eval_layers)
    cal_cut_tok = cal_slices[239][1]

    log(f"Extracted N_cal={ref_cal[12].shape[0]} (inner_tr={cal_cut_tok}), N_te={ref_te[12].shape[0]}, bos={bos_c + bos_t}")

    raw = {
        "schema_version": "monitorshift_b1_v1.1",
        "meta": {
            "model": model_name,
            "sae_repo": "google/gemma-scope-2b-pt-res",
            "sae_files": {f"L{l}": rel for l, rel in sae_files.items()},
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seed": SEED,
            "n_calib_prompts": len(cal_p),
            "n_test_prompts": len(test_p),
            "n_calib_tokens": int(ref_cal[12].shape[0]),
            "n_test_tokens": int(ref_te[12].shape[0]),
            "calib_test_overlap": len(set(cal_p) & set(test_p)),
            "awq_test_overlap": len(set(awq_p) & set(test_p)),
            "bos_token_count": int(bos_c + bos_t),
        },
        "quantization": {},
        "layers": {},
    }

    ref_states = {}
    for l in eval_layers:
        Xtr = ref_te[l].to(DEVICE)
        rst, rstat = eval_sae_full(Xtr, Xtr, saes_gpu[l], te_slices)
        ref_states[l] = rst
        Xrep = rep_te[l].to(DEVICE)
        rep_stat = eval_sae_full(Xrep, Xtr, saes_gpu[l], te_slices, ref_state=rst)
        rep_stat["resid_rel_l2"] = round(float((Xrep - Xtr).norm().item() / (Xtr.norm().item() + 1e-8)), 6)
        rep_stat.pop("prompt_jaccards", None)
        raw["layers"][f"L{l}"] = {"ref": rstat, "repeat_control": rep_stat, "conditions": {}}
        log(f"  Ref L{l}: l0={rstat['l0']}, fve={rstat['fve']}, rep_j={rep_stat['jump_jaccard']}")

    cond_acts = {}

    for wm in ["fp8_e4m3", "int4_sym_group128", "awq_salience_int4"]:
        log(f"Extracting {wm}...")
        raw["quantization"][wm] = apply_weight_quant_in_place(model, base_weights, wm, act_scales=awq_scales)
        qc, _, _ = extract_non_bos_batched(model, tok, cal_p, layers=eval_layers)
        qt, _, _ = extract_non_bos_batched(model, tok, test_p, layers=eval_layers)
        cond_acts[wm] = (qc, qt)

    log("Applying real torchao Int8WeightOnlyConfig GPU kernel...")
    apply_weight_quant_in_place(model, base_weights, "ref")
    from torchao.quantization import quantize_, Int8WeightOnlyConfig
    quantize_(model.model.layers, Int8WeightOnlyConfig())
    n_8bit = sum(
        1 for _, mod in get_transformer_linears(model)
        if type(mod.weight.data) is not torch.Tensor or hasattr(mod.weight, "tensor_impl") or mod.weight.dtype == torch.int8
    )
    raw["quantization"]["torchao_int8wo"] = {"n_8bit_layers": int(n_8bit)}
    log(f"  torchao_int8wo quantized layers={n_8bit}")
    qc8, _, _ = extract_non_bos_batched(model, tok, cal_p, layers=eval_layers)
    qt8, _, _ = extract_non_bos_batched(model, tok, test_p, layers=eval_layers)
    cond_acts["torchao_int8wo"] = (qc8, qt8)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    log("Loading real bitsandbytes NF4 (dtype=torch.bfloat16 host + bfloat16 compute)...")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, quantization_config=bnb_cfg, device_map="cuda").eval()
    import bitsandbytes as bnb
    n_4bit = sum(1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit))
    host_embed_dtype = str(model.model.embed_tokens.weight.dtype)
    num_sq, den_sq = 0.0, 0.0
    for li, layer in enumerate(model.model.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, bnb.nn.Linear4bit):
                w_dq = bnb.functional.dequantize_4bit(mod.weight.data, mod.weight.quant_state).float()
                w0 = base_weights[f"L{li}.{name}"].to(DEVICE).float()
                num_sq += float((w_dq - w0).pow(2).sum().item())
                den_sq += float(w0.pow(2).sum().item())
    raw["quantization"]["bnb_nf4"] = {
        "n_4bit_layers": int(n_4bit),
        "host_embed_dtype": host_embed_dtype,
        "compression_rel_l2": math.sqrt(num_sq / max(den_sq, 1e-12)),
    }
    qcn, _, _ = extract_non_bos_batched(model, tok, cal_p, layers=eval_layers)
    qtn, _, _ = extract_non_bos_batched(model, tok, test_p, layers=eval_layers)
    cond_acts["bnb_nf4"] = (qcn, qtn)

    del model, base_weights
    gc.collect()
    torch.cuda.empty_cache()

    for l in eval_layers:
        log(f"=== Scoring L{l} across 5 conditions ===")
        X_cal_r = ref_cal[l].to(DEVICE)
        X_te_r = ref_te[l].to(DEVICE)

        for cm in ["torchao_int8wo", "fp8_e4m3"]:
            X_te_q = cond_acts[cm][1][l].to(DEVICE)
            raw_e = float((X_te_q - X_te_r).norm().item() / (X_te_r.norm().item() + 1e-8))
            st = eval_sae_full(X_te_q, X_te_r, saes_gpu[l], te_slices, ref_state=ref_states[l])
            st["adapt_sec"] = 0.0
            st["post_resid_rel_l2"] = round(raw_e, 6)
            raw["layers"][f"L{l}"]["conditions"][cm] = {
                "raw_resid_rel_l2": round(raw_e, 6),
                "methods": {"frozen": st},
            }
            log(f"  L{l} {cm:18s}: frozen_j={st['jump_jaccard']:.4f} fve={st['fve']:.4f} resid={raw_e:.4f}")

        # Fit all 3 4-bit formats first, then evaluate all 6 ordered cross-format pairs symmetrically
        fb_list = ["bnb_nf4", "awq_salience_int4", "int4_sym_group128"]
        fitted_encs = {}
        for cm in fb_list:
            X_cal_q = cond_acts[cm][0][l].to(DEVICE)
            X_te_q = cond_acts[cm][1][l].to(DEVICE)
            raw_e, tr_raw_e, va_raw_e, m_out, enc_pack = run_repairs_for_cell(
                X_cal_q, X_cal_r, cal_cut_tok, X_te_q, X_te_r, saes_gpu[l], te_slices, ref_states[l]
            )
            fitted_encs[cm] = enc_pack
            raw["layers"][f"L{l}"]["conditions"][cm] = {
                "raw_resid_rel_l2": round(raw_e, 6),
                "inner_train_raw_resid_rel_l2": round(tr_raw_e, 6),
                "inner_val_raw_resid_rel_l2": round(va_raw_e, 6),
                "methods": m_out,
                "cross_format_transfers": {},
            }
            log(
                f"  L{l} {cm:18s}: frozen={m_out['frozen']['jump_jaccard']:.4f} "
                f"ridge={m_out['ridge_highN']['jump_jaccard']:.4f}(m={m_out['ridge_highN']['selected_lambda_mult']}) "
                f"mlp={m_out['residual_mlp']['jump_jaccard']:.4f}(va={m_out['residual_mlp']['inner_val_post_resid_rel_l2']:.4f}/te={m_out['residual_mlp']['post_resid_rel_l2']:.4f}) "
                f"distill={m_out['encoder_preact_distill']['jump_jaccard']:.4f}(cfg={m_out['encoder_preact_distill']['selected_cfg']})"
            )

        for tgt_cm in fb_list:
            X_te_q = cond_acts[tgt_cm][1][l].to(DEVICE)
            for src_cm in fb_list:
                if src_cm == tgt_cm:
                    continue
                ep = fitted_encs[src_cm]
                xf = eval_sae_full(
                    X_te_q, X_te_r, saes_gpu[l], te_slices, ref_state=ref_states[l],
                    W_enc=ep["W_enc"].to(DEVICE), b_enc=ep["b_enc"].to(DEVICE), thr=ep["thr"].to(DEVICE),
                )
                raw["layers"][f"L{l}"]["conditions"][tgt_cm]["cross_format_transfers"][src_cm] = xf

    raw["meta"]["elapsed_sec"] = round(time.time() - T0, 1)
    out_path = os.environ.get("RAW_OUT", "/content/raw_run.json")
    with open(out_path, "w") as f:
        json.dump(raw, f, indent=2)
    log(f"B1 DONE in {raw['meta']['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
