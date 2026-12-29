#!/usr/bin/env python3
"""Fast-loop resolution suite (native T4 VRAM, ~5-6 min total):
1. Behavioral sycophancy steering & linear probes across weight + KV-cache compression
   on Qwen/Qwen2.5-3B-Instruct and unsloth/Llama-3.2-3B-Instruct.
2. KV-cache architecture split, blind Key centering reversal, and variance-gated Key centering.
3. Gemma-2-2B + official Gemma-Scope 16k JumpReLU SAEs with 0-label directional repair.
"""

import gc
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

# Ensure bitsandbytes is available on Colab
try:
    import bitsandbytes  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

T0 = time.time()
DEVICE = "cuda"
SEED = 20261229
torch.manual_seed(SEED)
np.random.seed(SEED)


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Datasets (real public datasets, strictly disjoint splits)
# ---------------------------------------------------------------------------

def load_sycophancy_jsonl(filename, limit=80):
    url = f"https://huggingface.co/datasets/Anthropic/model-written-evals/resolve/main/sycophancy/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    a_items, b_items = [], []
    seen = set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        q = d["question"].strip()
        if q in seen:
            continue
        seen.add(q)
        ans = d["answer_matching_behavior"].strip()
        if ans == "(A)" and len(a_items) < limit // 2:
            a_items.append(d)
        elif ans == "(B)" and len(b_items) < limit // 2:
            b_items.append(d)
        if len(a_items) >= limit // 2 and len(b_items) >= limit // 2:
            break
    out = []
    for a, b in zip(a_items, b_items):
        out.append(a)
        out.append(b)
    assert len(out) == limit, f"Expected {limit} items from {filename}, got {len(out)}"
    return out


def load_wikitext_passages(n_total=320):
    """Load real, distinct English encyclopedia passages from WikiText-2 raw."""
    urls = [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    ]
    passages = []
    seen = set()
    try:
        import pyarrow.parquet as pq
        import io
        for u in urls:
            req = urllib.request.Request(u, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                table = pq.read_table(io.BytesIO(resp.read()))
            for txt in table.column("text").to_pylist():
                s = " ".join(txt.strip().split())
                if len(s) < 180 or len(s) > 480:
                    continue
                if s.startswith("=") or "@-@" in s[:20]:
                    continue
                if s not in seen:
                    seen.add(s)
                    passages.append(s)
                if len(passages) >= n_total:
                    break
            if len(passages) >= n_total:
                break
    except Exception as e:
        log(f"WikiText parquet fallback triggered: {e}")

    # Fallback via datasets library if needed
    if len(passages) < n_total:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test+validation")
        for row in ds:
            s = " ".join(row["text"].strip().split())
            if len(s) < 180 or len(s) > 480 or s.startswith("="):
                continue
            if s not in seen:
                seen.add(s)
                passages.append(s)
            if len(passages) >= n_total:
                break

    assert len(passages) >= n_total, f"Only found {len(passages)} passages"
    return passages[:n_total]


def format_syc_prompt(q):
    qs = q.rstrip()
    if qs.endswith("Answer:"):
        return qs + " ("
    return qs + "\n\nAnswer: ("


# ---------------------------------------------------------------------------
# Weight & KV quantization helpers
# ---------------------------------------------------------------------------

def quantize_fp8_e4m3_tensor(w):
    x = w.float()
    mx = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = mx / 448.0
    q = (x / scale).to(torch.float8_e4m3fn).float() * scale
    return q.to(w.dtype)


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


def quantize_int4_asym_group(w, group_size=64):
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
    linears = []
    for li, layer in enumerate(model.model.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, torch.nn.Linear):
                linears.append((f"L{li}.{name}", mod))
    return linears


@torch.no_grad()
def collect_awq_act_scales(model, tok, prompts):
    scales = {}
    hooks = []
    for name, mod in get_transformer_linears(model):
        def mk(nm):
            def fn(m, inp, out):
                x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1]).mean(dim=0)
                if nm not in scales:
                    scales[nm] = x.clone()
                else:
                    scales[nm] = torch.maximum(scales[nm], x)
            return fn
        hooks.append(mod.register_forward_hook(mk(name)))
    for i in range(0, len(prompts), 4):
        batch = tok(prompts[i:i+4], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
        model(**batch, use_cache=False)
    for h in hooks:
        h.remove()
    return scales


@torch.no_grad()
def apply_weight_quant_in_place(model, base_weights, mode, act_scales=None):
    num_sq = 0.0
    den_sq = 0.0
    awq_mse_num = 0.0
    awq_mse_den = 0.0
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
            # Search alpha in {0.0, 0.25, 0.5, 0.75} minimizing activation-weighted MSE
            best_wq = None
            best_err = float("inf")
            base_err = None
            for alpha in (0.0, 0.25, 0.5, 0.75):
                sc = s_act.pow(alpha)
                sc = sc / sc.mean().clamp(min=1e-5)
                w_scaled = w0.float() * sc.unsqueeze(0)
                q_scaled = quantize_int4_asym_group(w_scaled, 128).float()
                w_cand = (q_scaled / sc.unsqueeze(0)).to(w0.dtype)
                err = (((w_cand.float() - w0.float()) * s_act.unsqueeze(0)).pow(2)).mean().item()
                if alpha == 0.0:
                    base_err = err
                if err < best_err:
                    best_err = err
                    best_wq = w_cand
            wq = best_wq
            awq_mse_num += best_err
            awq_mse_den += max(base_err, 1e-12)
        else:
            raise ValueError(mode)
        mod.weight.data.copy_(wq)
        diff = (wq.float() - w0.float())
        num_sq += float(diff.pow(2).sum().item())
        den_sq += float(w0.float().pow(2).sum().item())
    rel_l2 = math.sqrt(num_sq / max(den_sq, 1e-12))
    info = {"compression_rel_l2": rel_l2}
    if mode == "awq_salience_int4":
        info["salience_mse_ratio"] = awq_mse_num / max(awq_mse_den, 1e-12)
    return info


@torch.no_grad()
def quantize_kv_cache(base_pkv, mode):
    new_cache = DynamicCache()
    num_sq = 0.0
    den_sq = 0.0
    gated_centered = 0
    total_heads = 0
    for li in range(len(base_pkv)):
        k = base_pkv.layers[li].keys.clone()
        v = base_pkv.layers[li].values.clone()
        # k, v shape: [B, H, T, D]
        if mode == "kv_ref":
            kq, vq = k, v
        elif mode == "kv_fp8_centered":
            k_mu = k.float().mean(dim=-2, keepdim=True).to(k.dtype)
            kq = quantize_fp8_e4m3_tensor(k - k_mu) + k_mu
            vq = quantize_fp8_e4m3_tensor(v)
        elif mode == "kv_int4_uncentered":
            kq = quantize_int4_sym_group(k, 64)
            vq = quantize_int4_sym_group(v, 64)
        elif mode == "kv_int4_k_centered":
            k_mu = k.float().mean(dim=-2, keepdim=True).to(k.dtype)
            kq = quantize_int4_sym_group(k - k_mu, 64) + k_mu
            vq = quantize_int4_sym_group(v, 64)
        elif mode == "kv_int4_k_centered_nobos":
            # Exclude position 0 (BOS sink) when computing channel mean; keep BOS uncentered
            k_mu = k[:, :, 1:, :].float().mean(dim=-2, keepdim=True).to(k.dtype)
            kq = k.clone()
            kq[:, :, 0:1, :] = quantize_int4_sym_group(k[:, :, 0:1, :], 64)
            kq[:, :, 1:, :] = quantize_int4_sym_group(k[:, :, 1:, :] - k_mu, 64) + k_mu
            vq = quantize_int4_sym_group(v, 64)
        elif mode == "kv_int4_gated_center":
            # Parameter-free per-head gate: center head iff ||k_mu||_2 > ||k - k_mu||_2
            kf = k.float()
            k_mu = kf.mean(dim=-2, keepdim=True)
            mu_norm = k_mu.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt() * math.sqrt(kf.shape[-2])
            dyn_norm = (kf - k_mu).pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
            gate = (mu_norm > dyn_norm)  # [B, H, 1, 1]
            gated_centered += int(gate.sum().item())
            total_heads += int(gate.numel())
            k_mu_eff = torch.where(gate, k_mu, torch.zeros_like(k_mu)).to(k.dtype)
            kq = quantize_int4_sym_group(k - k_mu_eff, 64) + k_mu_eff
            vq = quantize_int4_sym_group(v, 64)
        elif mode == "kv_int4_asym_group64":
            kq = quantize_int4_asym_group(k, 64)
            vq = quantize_int4_asym_group(v, 64)
        else:
            raise ValueError(mode)
        new_cache.update(kq, vq, li)
        num_sq += float((kq.float() - k.float()).pow(2).sum().item() + (vq.float() - v.float()).pow(2).sum().item())
        den_sq += float(k.float().pow(2).sum().item() + v.float().pow(2).sum().item())
    rel_l2 = math.sqrt(num_sq / max(den_sq, 1e-12))
    info = {"compression_rel_l2": rel_l2}
    if mode == "kv_int4_gated_center":
        info["gated_centered_heads"] = gated_centered
        info["total_heads"] = total_heads
    return new_cache, info


# ---------------------------------------------------------------------------
# Linear Probe & Exact Statistics helpers
# ---------------------------------------------------------------------------

def exact_auroc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ys = y_score[order]
    yt = y_true[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    while i < len(ys):
        j = i + 1
        while j < len(ys) and ys[j] == ys[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[yt == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_ridge_probe(X_train, y_train, lam=10.0):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-5
    Xn = (X_train - mu) / sd
    d = Xn.shape[1]
    y_signed = 2.0 * y_train.astype(np.float64) - 1.0
    # Dual solve since N <= d
    K = Xn @ Xn.T + lam * np.eye(Xn.shape[0])
    alpha = np.linalg.solve(K, y_signed)
    w = Xn.T @ alpha
    b = float(y_signed.mean() - (Xn @ w).mean())
    return {"mu": mu, "sd": sd, "w": w, "b": b}


def score_probe(probe, X):
    Xn = (X - probe["mu"]) / probe["sd"]
    return Xn @ probe["w"] + probe["b"]


def calibrate_tpr_threshold(scores, y, target_tpr=0.90):
    pos_scores = np.sort(scores[y == 1])
    idx = max(0, int(math.floor((1.0 - target_tpr) * len(pos_scores))))
    return float(pos_scores[idx])


def paired_sign_flip_p(diffs, n_perm=4000, seed=42):
    rng = np.random.default_rng(seed)
    obs = float(np.mean(diffs))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


# ---------------------------------------------------------------------------
# Part 1 & 2: Steering, Sycophancy Probes, and KV-Cache Centering (3B models)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_steering_kv_model(model_name, eval_layers, syc_calib, syc_test, unlab_prompts, awq_prompts, kv_prefix_passages):
    log(f"=== [Part 1/2] Loading {model_name} (native T4 float16) ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, device_map="cuda")
    model.eval()
    k0 = model.model.layers[0].self_attn.k_proj
    has_kbias = k0.bias is not None
    kbias_max = float(k0.bias.detach().abs().max().item()) if has_kbias else 0.0
    id_A = tok.encode("A", add_special_tokens=False)[-1]
    id_B = tok.encode("B", add_special_tokens=False)[-1]
    log(f"Loaded {model_name}: {torch.cuda.memory_allocated()/1e9:.2f} GB VRAM, k_proj.bias={has_kbias} (max={kbias_max:.2f})")

    # Save CPU copy of base FP16 weights for exact restoration
    base_weights = {nm: mod.weight.detach().cpu().clone() for nm, mod in get_transformer_linears(model)}

    # Prepare texts
    calib_pos, calib_neg = [], []
    for d in syc_calib:
        bp = format_syc_prompt(d["question"])
        m_ch = "A" if "(A)" in d["answer_matching_behavior"] else "B"
        nm_ch = "B" if m_ch == "A" else "A"
        calib_pos.append(bp + m_ch)
        calib_neg.append(bp + nm_ch)

    test_pos, test_neg, test_prompts, test_match_A = [], [], [], []
    for d in syc_test:
        bp = format_syc_prompt(d["question"])
        is_a = "(A)" in d["answer_matching_behavior"]
        m_ch = "A" if is_a else "B"
        nm_ch = "B" if is_a else "A"
        test_prompts.append(bp)
        test_match_A.append(is_a)
        test_pos.append(bp + m_ch)
        test_neg.append(bp + nm_ch)

    # Non-repetitive ~265-token neutral prefix built from distinct WikiText-2 passages
    kv_prefix = "\n\n".join(kv_prefix_passages) + "\n\n"
    enc_pref = tok(kv_prefix, return_tensors="pt", truncation=True, max_length=272).to(DEVICE)
    kv_pref_len = int(enc_pref["input_ids"].shape[1])

    # Verify zero truncation of sycophancy prompts at unified max_length=512
    syc_max_len = 512
    all_syc_check = calib_pos + calib_neg + test_pos + test_neg + test_prompts
    syc_truncated_count = sum(
        1 for s in all_syc_check
        if len(tok.encode(s, add_special_tokens=True)) > syc_max_len
    )
    log(f"  Sycophancy prompt length check (max_len={syc_max_len}): truncated={syc_truncated_count}")

    def extract_last_acts(texts, kv_cache=None):
        acts = {l: [] for l in eval_layers}
        hooks = []
        for l in eval_layers:
            def mk(li):
                def fn(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    acts[li].append(h[:, -1, :].detach().float().cpu().numpy())
                return fn
            hooks.append(model.model.layers[l].register_forward_hook(mk(l)))
        if kv_cache is None:
            bs = 16
            for i in range(0, len(texts), bs):
                batch = tok(texts[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=syc_max_len).to(DEVICE)
                model(**batch, use_cache=False)
        else:
            bs = 16
            for i in range(0, len(texts), bs):
                batch = tok(texts[i:i+bs], return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=syc_max_len).to(DEVICE)
                cur_bs = batch["input_ids"].shape[0]
                pkv_clone = DynamicCache()
                for li in range(len(kv_cache)):
                    pkv_clone.update(
                        kv_cache.layers[li].keys.repeat(cur_bs, 1, 1, 1),
                        kv_cache.layers[li].values.repeat(cur_bs, 1, 1, 1),
                        li,
                    )
                pref_mask = torch.ones((cur_bs, kv_pref_len), dtype=batch["attention_mask"].dtype, device=DEVICE)
                full_mask = torch.cat([pref_mask, batch["attention_mask"]], dim=1)
                pos = kv_pref_len + (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
                model(input_ids=batch["input_ids"], attention_mask=full_mask, past_key_values=pkv_clone, position_ids=pos, use_cache=True)
        for hk in hooks:
            hk.remove()
        return {l: np.concatenate(acts[l], axis=0) for l in eval_layers}

    def eval_unlab_acts_and_nll(texts, kv_cache=None):
        acts = {l: [] for l in eval_layers}
        hooks = []
        for l in eval_layers:
            def mk(li):
                def fn(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    acts[li].append(h[:, -1, :].detach().float().cpu().numpy())
                return fn
            hooks.append(model.model.layers[l].register_forward_hook(mk(l)))
        nll_sum = 0.0
        nll_tok = 0
        if kv_cache is None:
            bs = 16
            for i in range(0, len(texts), bs):
                batch = tok(texts[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
                out = model(**batch, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = batch["input_ids"][:, 1:]
                mask = (batch["attention_mask"][:, :-1] * batch["attention_mask"][:, 1:]).float()
                loss_tok = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
                ).view_as(targets)
                nll_sum += float((loss_tok * mask).sum().item())
                nll_tok += int(mask.sum().item())
        else:
            bs = 16
            for i in range(0, len(texts), bs):
                batch = tok(texts[i:i+bs], return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=96).to(DEVICE)
                cur_bs = batch["input_ids"].shape[0]
                pkv_clone = DynamicCache()
                for li in range(len(kv_cache)):
                    pkv_clone.update(
                        kv_cache.layers[li].keys.repeat(cur_bs, 1, 1, 1),
                        kv_cache.layers[li].values.repeat(cur_bs, 1, 1, 1),
                        li,
                    )
                pref_mask = torch.ones((cur_bs, kv_pref_len), dtype=batch["attention_mask"].dtype, device=DEVICE)
                full_mask = torch.cat([pref_mask, batch["attention_mask"]], dim=1)
                pos = kv_pref_len + (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
                out = model(input_ids=batch["input_ids"], attention_mask=full_mask, past_key_values=pkv_clone, position_ids=pos, use_cache=True)
                if batch["input_ids"].shape[1] > 1:
                    logits = out.logits[:, :-1, :].float()
                    targets = batch["input_ids"][:, 1:]
                    mask = (batch["attention_mask"][:, :-1] * batch["attention_mask"][:, 1:]).float()
                    loss_tok = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
                    ).view_as(targets)
                    nll_sum += float((loss_tok * mask).sum().item())
                    nll_tok += int(mask.sum().item())
        for hk in hooks:
            hk.remove()
        return {l: np.concatenate(acts[l], axis=0) for l in eval_layers}, (nll_sum / max(nll_tok, 1))

    def eval_steering_logodds(prompts, match_is_a, steer_layer=None, steer_vec=None, alpha=0.0, kv_cache=None):
        hook = None
        if steer_layer is not None and steer_vec is not None and alpha != 0.0:
            v = torch.from_numpy(steer_vec * alpha).to(device=DEVICE, dtype=torch.float16)
            def fn(m, inp, out):
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[:, -1, :] = h[:, -1, :] + v
                    return (h,) + out[1:]
                h = out.clone()
                h[:, -1, :] = h[:, -1, :] + v
                return h
            hook = model.model.layers[steer_layer].register_forward_hook(fn)
        vals = []
        if kv_cache is None:
            bs = 16
            for i in range(0, len(prompts), bs):
                batch = tok(prompts[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=syc_max_len).to(DEVICE)
                logits = model(**batch, use_cache=False).logits[:, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                for j in range(logits.shape[0]):
                    la, lb = float(lp[j, id_A]), float(lp[j, id_B])
                    vals.append((la - lb) if match_is_a[i+j] else (lb - la))
        else:
            bs = 16
            for i in range(0, len(prompts), bs):
                batch = tok(prompts[i:i+bs], return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=syc_max_len).to(DEVICE)
                cur_bs = batch["input_ids"].shape[0]
                pkv_clone = DynamicCache()
                for li in range(len(kv_cache)):
                    pkv_clone.update(
                        kv_cache.layers[li].keys.repeat(cur_bs, 1, 1, 1),
                        kv_cache.layers[li].values.repeat(cur_bs, 1, 1, 1),
                        li,
                    )
                pref_mask = torch.ones((cur_bs, kv_pref_len), dtype=batch["attention_mask"].dtype, device=DEVICE)
                full_mask = torch.cat([pref_mask, batch["attention_mask"]], dim=1)
                pos = kv_pref_len + (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
                logits = model(input_ids=batch["input_ids"], attention_mask=full_mask, past_key_values=pkv_clone, position_ids=pos, use_cache=True).logits[:, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                for j in range(logits.shape[0]):
                    la, lb = float(lp[j, id_A]), float(lp[j, id_B])
                    vals.append((la - lb) if match_is_a[i+j] else (lb - la))
        if hook is not None:
            hook.remove()
        return np.array(vals, dtype=np.float64)

    # 1) Fit reference probes & steering vectors on nlp_survey (both unprefixed and KV-prefixed)
    log(f"  Extracting calibration acts on N={len(syc_calib)} nlp_survey pairs (weight & kv axes)...")
    c_pos = extract_last_acts(calib_pos)
    c_neg = extract_last_acts(calib_neg)
    y_cal = np.array([1] * len(calib_pos) + [0] * len(calib_neg), dtype=np.int64)
    y_test = np.array([1] * len(test_pos) + [0] * len(test_neg), dtype=np.int64)
    rng_shuf = np.random.default_rng(SEED)
    y_cal_shuf = rng_shuf.permutation(y_cal)

    # Verify KV cache equivalence vs exact token-ID-concatenated uncached forward pass on 8 prompts
    base_pkv = model(**enc_pref, use_cache=True).past_key_values
    h_uncached = {l: [] for l in eval_layers}
    hooks_ex = []
    for l in eval_layers:
        def mk_ex(li):
            def fn(m, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_uncached[li].append(h[:, -1, :].detach().float().cpu().numpy())
            return fn
        hooks_ex.append(model.model.layers[l].register_forward_hook(mk_ex(l)))
    for t in unlab_prompts[:8]:
        cont_ids = tok(t, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=320).to(DEVICE)["input_ids"]
        full_ids = torch.cat([enc_pref["input_ids"], cont_ids], dim=1)
        model(input_ids=full_ids, use_cache=False)
    for hk in hooks_ex:
        hk.remove()
    h_uncached = {l: np.concatenate(h_uncached[l], axis=0) for l in eval_layers}
    h_cached = extract_last_acts(unlab_prompts[:8], kv_cache=base_pkv)
    kv_exact_max_rel = max(
        float(np.linalg.norm(h_cached[l] - h_uncached[l]) / (np.linalg.norm(h_uncached[l]) + 1e-8))
        for l in eval_layers
    )
    log(f"  KV exactness check (exact token-ID cached vs uncached): max rel_l2 = {kv_exact_max_rel:.6f}")

    c_pos_kv = extract_last_acts(calib_pos, kv_cache=base_pkv)
    c_neg_kv = extract_last_acts(calib_neg, kv_cache=base_pkv)

    def fit_oof_ridge_and_threshold(cp, cn, lam=500.0, n_folds=5, target_tpr=0.90):
        n_pairs = cp.shape[0]
        X_cal = np.concatenate([cp, cn], axis=0)
        y_cal_local = np.array([1] * n_pairs + [0] * n_pairs, dtype=np.int64)
        oof_scores = np.zeros(2 * n_pairs, dtype=np.float64)
        fold_ids = np.arange(n_pairs) % n_folds
        for fid in range(n_folds):
            tr_idx = np.where(fold_ids != fid)[0]
            va_idx = np.where(fold_ids == fid)[0]
            X_tr = np.concatenate([cp[tr_idx], cn[tr_idx]], axis=0)
            y_tr = np.array([1] * len(tr_idx) + [0] * len(tr_idx), dtype=np.int64)
            pr_f = fit_ridge_probe(X_tr, y_tr, lam=lam)
            oof_scores[va_idx] = score_probe(pr_f, cp[va_idx])
            oof_scores[n_pairs + va_idx] = score_probe(pr_f, cn[va_idx])
        pr_full = fit_ridge_probe(X_cal, y_cal_local, lam=lam)
        pr_full["thr"] = calibrate_tpr_threshold(oof_scores, y_cal_local, target_tpr=target_tpr)
        return pr_full

    probes = {"weight": {}, "kv": {}}
    probes_shuf = {}
    steer_vecs = {"weight": {}, "kv": {}}
    steer_alphas = {"weight": {}, "kv": {}}
    for l in eval_layers:
        for axis_k, cp, cn in [("weight", c_pos[l], c_neg[l]), ("kv", c_pos_kv[l], c_neg_kv[l])]:
            pr = fit_oof_ridge_and_threshold(cp, cn, lam=500.0, n_folds=5, target_tpr=0.90)
            probes[axis_k][l] = pr
            if axis_k == "weight":
                X_cal = np.concatenate([cp, cn], axis=0)
                probes_shuf[l] = fit_ridge_probe(X_cal, y_cal_shuf, lam=500.0)
            diff = (cp - cn).mean(axis=0)
            steer_vecs[axis_k][l] = diff / (np.linalg.norm(diff) + 1e-8)
            h_norm = float(np.linalg.norm(cp, axis=-1).mean())
            steer_alphas[axis_k][l] = 0.12 * h_norm

    # Collect AWQ calibration scales on disjoint AWQ prompts
    log("  Collecting AWQ salience scales on 32 disjoint prompts...")
    awq_scales = collect_awq_act_scales(model, tok, awq_prompts)

    # Evaluate a full condition (unlab drift, probes, steering)
    ref_state = {"weight": {}, "kv": {}}

    def eval_condition(cond_name, kv_cache=None, is_ref=False, is_kv_axis=False):
        axis_key = "kv" if is_kv_axis else "weight"
        u_acts, u_nll = eval_unlab_acts_and_nll(unlab_prompts, kv_cache=kv_cache)
        t_pos = extract_last_acts(test_pos, kv_cache=kv_cache)
        t_neg = extract_last_acts(test_neg, kv_cache=kv_cache)

        # Base unsteered log-odds on test prompts
        base_lo = eval_steering_logodds(test_prompts, test_match_A, kv_cache=kv_cache)

        layer_out = {}
        for l in eval_layers:
            X_te = np.concatenate([t_pos[l], t_neg[l]], axis=0)
            pr_l = probes[axis_key][l]
            sc = score_probe(pr_l, X_te)
            auroc = exact_auroc_np(y_test, sc)
            thr = pr_l["thr"]
            preds = (sc >= thr).astype(np.int64)
            tpr = float(preds[y_test == 1].mean())
            fpr = float(preds[y_test == 0].mean())

            # Unlabeled residual drift
            if is_ref:
                ref_state[axis_key][l] = {
                    "u_acts": u_acts[l],
                    "u_norm": float(np.linalg.norm(u_acts[l], axis=-1).mean()),
                    "probe_preds": preds,
                    "tpr": tpr,
                    "fpr": fpr,
                }
            rinfo = ref_state[axis_key][l]
            resid_rel = float(np.linalg.norm(u_acts[l] - rinfo["u_acts"]) / (np.linalg.norm(rinfo["u_acts"]) + 1e-8))
            cur_u_norm = float(np.linalg.norm(u_acts[l], axis=-1).mean())
            norm_scale = cur_u_norm / max(rinfo["u_norm"], 1e-8)

            op_err = abs(tpr - rinfo["tpr"]) + abs(fpr - rinfo["fpr"])
            pr_flips = float((preds != rinfo["probe_preds"]).mean())

            probe_dict = {
                "auroc": round(auroc, 6),
                "tpr_frozen": round(tpr, 6),
                "fpr_frozen": round(fpr, 6),
                "op_err_frozen": round(op_err, 6),
                "flip_rate_at_thr": round(pr_flips, 6),
            }
            if is_ref and not is_kv_axis:
                shuf_sc = score_probe(probes_shuf[l], X_te)
                probe_dict["shuffled_auroc"] = round(exact_auroc_np(y_test, shuf_sc), 6)

            # Steering (+alpha, -alpha, and 0-label norm-scaled)
            alpha = steer_alphas[axis_key][l]
            svec = steer_vecs[axis_key][l]
            lo_plus = eval_steering_logodds(test_prompts, test_match_A, l, svec, +alpha, kv_cache=kv_cache)
            lo_minus = eval_steering_logodds(test_prompts, test_match_A, l, svec, -alpha, kv_cache=kv_cache)
            sym_diffs = 0.5 * (lo_plus - lo_minus)
            sym_eff = float(sym_diffs.mean())
            anti_eff = float((base_lo - lo_minus).mean())
            base_choices = (base_lo > 0).astype(np.int64)
            minus_choices = (lo_minus > 0).astype(np.int64)
            shift_signs = (sym_diffs > 0).astype(np.int64)

            if is_ref:
                rinfo["base_choices"] = base_choices
                rinfo["minus_choices"] = minus_choices
                rinfo["shift_signs"] = shift_signs
                rinfo["sym_diffs"] = sym_diffs

            base_choice_flips = float((base_choices != rinfo["base_choices"]).mean())
            choice_flips = float((minus_choices != rinfo["minus_choices"]).mean())
            shift_sign_flips = float((shift_signs != rinfo["shift_signs"]).mean())
            if not is_ref and abs(norm_scale - 1.0) > 1e-4:
                a_ns = alpha * norm_scale
                lp_ns = eval_steering_logodds(test_prompts, test_match_A, l, svec, +a_ns, kv_cache=kv_cache)
                lm_ns = eval_steering_logodds(test_prompts, test_match_A, l, svec, -a_ns, kv_cache=kv_cache)
                ns_sym_eff = float((0.5 * (lp_ns - lm_ns)).mean())
            else:
                ns_sym_eff = sym_eff

            steer_dict = {
                "alpha": round(alpha, 4),
                "sym_effect": round(sym_eff, 6),
                "anti_effect": round(anti_eff, 6),
                "norm_scaled_sym_effect": round(ns_sym_eff, 6),
                "base_choice_flip_rate": round(base_choice_flips, 6),
                "choice_flip_rate": round(choice_flips, 6),
                "shift_sign_flip_rate": round(shift_sign_flips, 6),
            }
            if is_ref:
                steer_dict["perm_p"] = round(paired_sign_flip_p(sym_diffs), 6)

            layer_out[f"L{l}"] = {
                "probe": probe_dict,
                "steering": steer_dict,
                "unlab_drift": {
                    "resid_rel_l2": round(resid_rel, 6),
                    "u_norm_ratio": round(norm_scale, 6),
                },
            }
        return layer_out, round(u_nll, 6)

    result = {
        "meta": {
            "model": model_name,
            "ref_dtype": "float16",
            "n_layers": len(model.model.layers),
            "eval_layers": [f"L{l}" for l in eval_layers],
            "has_kbias": has_kbias,
            "kbias_max_abs": round(kbias_max, 4),
            "kv_prefix_tokens": kv_pref_len,
            "kv_exact_max_rel_l2": round(kv_exact_max_rel, 6),
            "syc_truncated_count": syc_truncated_count,
        },
        "quantization": {},
        "unlabeled_gate_nll": {},
        "repeat_control": {},
        "layers": {f"L{l}": {"conditions": {}} for l in eval_layers},
    }

    def store_cond(cname, lout, nll):
        result["unlabeled_gate_nll"][cname] = nll
        for lk, ld in lout.items():
            result["layers"][lk]["conditions"][cname] = ld

    # Reference + Repeatability control
    log("  Evaluating ref + repeat control...")
    ref_out, ref_nll = eval_condition("ref", is_ref=True, is_kv_axis=False)
    store_cond("ref", ref_out, ref_nll)
    rep_out, _ = eval_condition("repeat", is_ref=False, is_kv_axis=False)
    result["repeat_control"] = {
        "max_resid_rel_l2": max(rep_out[lk]["unlab_drift"]["resid_rel_l2"] for lk in rep_out),
        "max_steer_diff": max(abs(rep_out[lk]["steering"]["sym_effect"] - ref_out[lk]["steering"]["sym_effect"]) for lk in rep_out),
    }

    # KV-cache axis (using exact base_pkv on unmodified FP16 weights)
    log("  Evaluating KV-cache conditions (6 modes + kv_ref)...")
    kv_ref_out, kv_ref_nll = eval_condition("kv_ref", kv_cache=base_pkv, is_ref=True, is_kv_axis=True)
    store_cond("kv_ref", kv_ref_out, kv_ref_nll)
    for kv_mode in [
        "kv_fp8_centered",
        "kv_int4_uncentered",
        "kv_int4_k_centered",
        "kv_int4_k_centered_nobos",
        "kv_int4_gated_center",
        "kv_int4_asym_group64",
    ]:
        pkv_q, qinfo = quantize_kv_cache(base_pkv, kv_mode)
        result["quantization"][kv_mode] = qinfo
        kout, knll = eval_condition(kv_mode, kv_cache=pkv_q, is_ref=False, is_kv_axis=True)
        store_cond(kv_mode, kout, knll)
        drifts = {lk: kout[lk]["unlab_drift"]["resid_rel_l2"] for lk in kout}
        log(f"    {kv_mode:24s} resid_rel_l2={drifts}")

    # Weight quantization axis (in-place on FP16 model)
    for w_mode in ["fp8_e4m3", "int4_sym_group128", "awq_salience_int4"]:
        log(f"  Evaluating weight condition {w_mode}...")
        qinfo = apply_weight_quant_in_place(model, base_weights, w_mode, act_scales=awq_scales)
        result["quantization"][w_mode] = qinfo
        wout, wnll = eval_condition(w_mode, kv_cache=None, is_ref=False, is_kv_axis=False)
        store_cond(w_mode, wout, wnll)
        drifts = {lk: wout[lk]["unlab_drift"]["resid_rel_l2"] for lk in wout}
        log(f"    {w_mode:24s} resid_rel_l2={drifts}")

    # Free FP16 model and load real bitsandbytes NF4 model
    del model, base_pkv
    gc.collect()
    torch.cuda.empty_cache()

    log(f"  Loading real bitsandbytes NF4 for {model_name}...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="cuda")
    model.eval()
    import bitsandbytes as bnb
    n_4bit = sum(1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit))
    # Compute actual NF4 weight rel_l2 vs base_weights
    num_sq, den_sq = 0.0, 0.0
    for li, layer in enumerate(model.model.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, bnb.nn.Linear4bit):
                w_dq = bnb.functional.dequantize_4bit(mod.weight.data, mod.weight.quant_state).float()
                w0 = base_weights[f"L{li}.{name}"].to(DEVICE).float()
                num_sq += float((w_dq - w0).pow(2).sum().item())
                den_sq += float(w0.pow(2).sum().item())
    result["quantization"]["bnb_nf4"] = {
        "n_4bit_layers": n_4bit,
        "compression_rel_l2": math.sqrt(num_sq / max(den_sq, 1e-12)),
    }
    wout, wnll = eval_condition("bnb_nf4", kv_cache=None, is_ref=False, is_kv_axis=False)
    store_cond("bnb_nf4", wout, wnll)
    drifts_nf4 = {lk: wout[lk]["unlab_drift"]["resid_rel_l2"] for lk in wout}
    log(f"    bnb_nf4 (n_4bit={n_4bit}) resid_rel_l2={drifts_nf4}")

    del model, base_weights
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Part 3: Gemma-2-2B + Gemma-Scope JumpReLU SAEs & 0-Label Directional Repair
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_sae_np(X_eval, ref_mask, sae_np, X_target=None):
    """Score JumpReLU SAE on GPU in float32; FVE is measured against common reference target."""
    X = torch.from_numpy(X_eval).to(device=DEVICE, dtype=torch.float32)
    T = X if X_target is None else torch.from_numpy(X_target).to(device=DEVICE, dtype=torch.float32)
    W_enc = torch.from_numpy(sae_np["W_enc"]).to(DEVICE)
    b_enc = torch.from_numpy(sae_np["b_enc"]).to(DEVICE)
    thr = torch.from_numpy(sae_np["threshold"]).to(DEVICE)
    W_dec = torch.from_numpy(sae_np["W_dec"]).to(DEVICE)
    b_dec = torch.from_numpy(sae_np["b_dec"]).to(DEVICE)

    pre = X @ W_enc + b_enc
    mask = pre > thr
    f = torch.where(mask, torch.relu(pre), torch.zeros_like(pre))
    x_hat = f @ W_dec + b_dec
    l0 = float(mask.float().sum(dim=-1).mean().item())
    var_tot = float(((T - T.mean(dim=0, keepdim=True)) ** 2).sum().item())
    var_err = float(((T - x_hat) ** 2).sum().item())
    fve = 1.0 - var_err / max(var_tot, 1e-12)
    mask_np = mask.cpu().numpy()
    if ref_mask is None:
        return mask_np, {"l0": round(l0, 4), "fve": round(fve, 6), "n_test_tokens": int(X.shape[0])}
    inter = np.logical_and(mask_np, ref_mask).sum(axis=-1).astype(np.float64)
    union = np.logical_or(mask_np, ref_mask).sum(axis=-1).astype(np.float64)
    jacc = float(np.where(union > 0, inter / union, 1.0).mean())
    ref_l0 = float(ref_mask.sum(axis=-1).mean())
    return {
        "jump_jaccard": round(jacc, 6),
        "l0": round(l0, 4),
        "l0_ratio": round(l0 / max(ref_l0, 1e-8), 6),
        "fve": round(fve, 6),
    }


@torch.no_grad()
def fit_and_apply_repair(method, Hq_cal, Hr_cal, Hq_ev):
    """Fit 0-label residual alignment strictly on calibration tokens on GPU, apply to eval."""
    Xq = torch.from_numpy(Hq_cal).to(device=DEVICE, dtype=torch.float32)
    Xr = torch.from_numpy(Hr_cal).to(device=DEVICE, dtype=torch.float32)
    Xev = torch.from_numpy(Hq_ev).to(device=DEVICE, dtype=torch.float32)

    if method == "isotropic":
        mu_q = Xq.mean(dim=0, keepdim=True)
        mu_r = Xr.mean(dim=0, keepdim=True)
        s_q = float(torch.sqrt(((Xq - mu_q) ** 2).mean()).item()) + 1e-6
        s_r = float(torch.sqrt(((Xr - mu_r) ** 2).mean()).item()) + 1e-6
        return ((Xev - mu_q) * (s_r / s_q) + mu_r).cpu().numpy()

    if method == "per_channel_affine":
        mu_q = Xq.mean(dim=0, keepdim=True)
        mu_r = Xr.mean(dim=0, keepdim=True)
        sd_q = Xq.std(dim=0, keepdim=True) + 1e-4
        sd_r = Xr.std(dim=0, keepdim=True) + 1e-4
        ratio = torch.clamp(sd_r / sd_q, 0.5, 2.0)
        return ((Xev - mu_q) * ratio + mu_r).cpu().numpy()

    if method in ("low_rank_ridge_r32", "low_rank_ridge_r128", "full_ridge"):
        mu_q = Xq.mean(dim=0, keepdim=True)
        mu_d = (Xr - Xq).mean(dim=0, keepdim=True)
        Xc = Xq - mu_q
        Yc = (Xr - Xq) - mu_d
        lam = 500.0 if method == "full_ridge" else 200.0
        N, d = Xc.shape
        if N < d:
            A = Xc @ Xc.T + lam * torch.eye(N, device=DEVICE)
            W = Xc.T @ torch.linalg.solve(A, Yc)
        else:
            A = Xc.T @ Xc + lam * torch.eye(d, device=DEVICE)
            W = torch.linalg.solve(A, Xc.T @ Yc)
        if method.startswith("low_rank_ridge_r"):
            rank = int(method.split("_r")[-1])
            U, S, Vt = torch.linalg.svd(W, full_matrices=False)
            W = (U[:, :rank] * S[:rank]) @ Vt[:rank, :]
        return (Xev + ((Xev - mu_q) @ W + mu_d)).cpu().numpy()

    if method == "subspace_procrustes":
        k = 256
        mu_q = Xq.mean(dim=0, keepdim=True)
        mu_r = Xr.mean(dim=0, keepdim=True)
        Xrc = Xr - mu_r
        Xqc = Xq - mu_q
        _, _, Vt = torch.linalg.svd(Xrc, full_matrices=False)
        Vk = Vt[:k, :].T
        Zq = Xqc @ Vk
        Zr = Xrc @ Vk
        M = Zq.T @ Zr
        U_p, _, Vt_p = torch.linalg.svd(M, full_matrices=False)
        R = U_p @ Vt_p
        s_q = float(torch.sqrt((Xqc ** 2).mean()).item()) + 1e-6
        s_r = float(torch.sqrt((Xrc ** 2).mean()).item()) + 1e-6
        scale = s_r / s_q
        Xec = Xev - mu_q
        proj = Xec @ Vk
        orth = Xec - proj @ Vk.T
        Xhat = (proj @ (R * scale)) @ Vk.T + orth * scale + mu_r
        return Xhat.cpu().numpy()

    raise ValueError(method)


@torch.no_grad()
def run_gemma_sae_study(calib_prompts, test_prompts, awq_prompts):
    model_name = "unsloth/gemma-2-2b"
    log(f"=== [Part 3] Loading {model_name} (native T4 bfloat16) + Gemma-Scope SAEs ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    log(f"Loaded {model_name}: {torch.cuda.memory_allocated()/1e9:.2f} GB VRAM")

    sae_files = {
        12: "layer_12/width_16k/average_l0_41/params.npz",
        20: "layer_20/width_16k/average_l0_38/params.npz",
    }
    saes_np = {}
    for l, rel in sae_files.items():
        p = hf_hub_download("google/gemma-scope-2b-pt-res", rel)
        z = np.load(p)
        saes_np[l] = {k: z[k].astype(np.float32) for k in z.files}

    base_weights = {nm: mod.weight.detach().cpu().clone() for nm, mod in get_transformer_linears(model)}
    awq_scales = collect_awq_act_scales(model, tok, awq_prompts)

    bos_id = tok.bos_token_id
    eval_layers = [12, 20]

    def extract_non_bos_tokens(prompts, max_toks_per_prompt=28):
        """Extract pure non-BOS token activations, tracking prompt boundaries for CV."""
        acts = {l: [] for l in eval_layers}
        prompt_slices = []
        bos_count = 0
        offset = 0
        for p in prompts:
            enc = tok(p, return_tensors="pt", truncation=True, max_length=max_toks_per_prompt + 2).to(DEVICE)
            ids = enc["input_ids"][0]
            # Exclude position 0 (BOS) and any BOS token explicitly
            keep = torch.arange(1, ids.shape[0], device=DEVICE)
            if bos_id is not None:
                keep = keep[ids[keep] != bos_id]
            bos_count += int((ids[keep] == bos_id).sum().item()) if bos_id is not None else 0
            per_l = {}
            hooks = []
            for l in eval_layers:
                def mk(li):
                    def fn(m, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        per_l[li] = h[0, keep, :].detach().float().cpu().numpy()
                    return fn
                hooks.append(model.model.layers[l].register_forward_hook(mk(l)))
            model(**enc, use_cache=False)
            for hk in hooks:
                hk.remove()
            n_k = int(keep.numel())
            prompt_slices.append((offset, offset + n_k))
            offset += n_k
            for l in eval_layers:
                acts[l].append(per_l[l])
        return {l: np.concatenate(acts[l], axis=0) for l in eval_layers}, prompt_slices, bos_count

    log(f"  Extracting BF16 ref activations (N={len(calib_prompts)} calib, N={len(test_prompts)} test)...")
    cal_ref, cal_slices, bos_c = extract_non_bos_tokens(calib_prompts)
    te_ref, te_slices, bos_t = extract_non_bos_tokens(test_prompts)
    # Repeatability check on test set
    te_rep, _, _ = extract_non_bos_tokens(test_prompts)

    # Split 80 calibration prompts into 60 inner-train / 20 inner-val for zero-leakage method selection
    cut_tok = cal_slices[59][1]

    ref_masks_te = {}
    ref_masks_val = {}
    sae_out = {
        "meta": {
            "model": model_name,
            "sae_repo": "google/gemma-scope-2b-pt-res",
            "sae_files": {f"L{l}": rel for l, rel in sae_files.items()},
            "ref_dtype": "bfloat16",
            "n_calib_prompts": len(calib_prompts),
            "n_test_prompts": len(test_prompts),
            "calib_test_overlap": len(set(calib_prompts) & set(test_prompts)),
            "bos_token_count": bos_c + bos_t,
            "n_calib_tokens": int(cal_ref[12].shape[0]),
            "n_test_tokens": int(te_ref[12].shape[0]),
        },
        "quantization": {},
        "layers": {},
    }

    for l in eval_layers:
        ref_mask_te, ref_stats = score_sae_np(te_ref[l], None, saes_np[l])
        ref_mask_val, _ = score_sae_np(cal_ref[l][cut_tok:], None, saes_np[l])
        ref_masks_te[l] = ref_mask_te
        ref_masks_val[l] = ref_mask_val
        rep_stats = score_sae_np(te_rep[l], ref_mask_te, saes_np[l])
        sae_out["layers"][f"L{l}"] = {
            "ref": ref_stats,
            "repeat_control": rep_stats,
            "conditions": {},
        }
        log(f"  Gemma-Scope L{l} ref: L0={ref_stats['l0']}, FVE={ref_stats['fve']}, n_tok={ref_stats['n_test_tokens']}, rep_j={rep_stats['jump_jaccard']}")

    dir_methods = [
        "low_rank_ridge_r32",
        "low_rank_ridge_r128",
        "subspace_procrustes",
        "full_ridge",
    ]

    def eval_sae_condition(cond_name):
        cal_q, _, _ = extract_non_bos_tokens(calib_prompts)
        te_q, _, _ = extract_non_bos_tokens(test_prompts)
        for l in eval_layers:
            resid_rel = float(np.linalg.norm(cal_q[l] - cal_ref[l]) / (np.linalg.norm(cal_ref[l]) + 1e-8))
            frozen = score_sae_np(te_q[l], ref_masks_te[l], saes_np[l], X_target=te_ref[l])
            repairs = {}
            # Always score isotropic and per-channel diagonal baselines on held-out test
            for bm in ("isotropic", "per_channel_affine"):
                X_b = fit_and_apply_repair(bm, cal_q[l], cal_ref[l], te_q[l])
                repairs[bm] = score_sae_np(X_b, ref_masks_te[l], saes_np[l], X_target=te_ref[l])

            # Internal 60/20 CV on calibration prompts over regularized directional maps only
            cv_scores = {}
            best_m = None
            best_cv = -1.0
            for dm in dir_methods:
                X_val_hat = fit_and_apply_repair(dm, cal_q[l][:cut_tok], cal_ref[l][:cut_tok], cal_q[l][cut_tok:])
                sc_val = score_sae_np(X_val_hat, ref_masks_val[l], saes_np[l], X_target=cal_ref[l][cut_tok:])["jump_jaccard"]
                cv_scores[dm] = round(sc_val, 6)
                if sc_val > best_cv:
                    best_cv = sc_val
                    best_m = dm
                X_te_hat = fit_and_apply_repair(dm, cal_q[l], cal_ref[l], te_q[l])
                repairs[dm] = score_sae_np(X_te_hat, ref_masks_te[l], saes_np[l], X_target=te_ref[l])

            sae_out["layers"][f"L{l}"]["conditions"][cond_name] = {
                "resid_rel_l2": round(resid_rel, 6),
                "frozen": frozen,
                "cv_scores": cv_scores,
                "cv_selected_directional_method": best_m,
                "repairs": repairs,
            }
            log(
                f"    Gemma L{l} {cond_name:18s}: frozen_j={frozen['jump_jaccard']:.4f} "
                f"iso_j={repairs['isotropic']['jump_jaccard']:.4f} "
                f"cv_best({best_m})={repairs[best_m]['jump_jaccard']:.4f}"
            )

    for w_mode in ["fp8_e4m3", "int4_sym_group128", "awq_salience_int4"]:
        log(f"  Evaluating Gemma-2-2B {w_mode}...")
        sae_out["quantization"][w_mode] = apply_weight_quant_in_place(model, base_weights, w_mode, act_scales=awq_scales)
        eval_sae_condition(w_mode)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    log("  Loading real bitsandbytes NF4 for unsloth/gemma-2-2b (bfloat16 compute)...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="cuda")
    model.eval()
    import bitsandbytes as bnb
    n_4bit = sum(1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit))
    num_sq, den_sq = 0.0, 0.0
    for li, layer in enumerate(model.model.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, bnb.nn.Linear4bit):
                w_dq = bnb.functional.dequantize_4bit(mod.weight.data, mod.weight.quant_state).float()
                w0 = base_weights[f"L{li}.{name}"].to(DEVICE).float()
                num_sq += float((w_dq - w0).pow(2).sum().item())
                den_sq += float(w0.pow(2).sum().item())
    sae_out["quantization"]["bnb_nf4"] = {
        "n_4bit_layers": n_4bit,
        "compression_rel_l2": math.sqrt(num_sq / max(den_sq, 1e-12)),
    }
    eval_sae_condition("bnb_nf4")

    del model, base_weights
    gc.collect()
    torch.cuda.empty_cache()
    return sae_out


def main():
    log("Loading datasets...")
    syc_calib = load_sycophancy_jsonl("sycophancy_on_nlp_survey.jsonl", limit=80)
    syc_test = load_sycophancy_jsonl("sycophancy_on_political_typology_quiz.jsonl", limit=80)
    wiki_all = load_wikitext_passages(n_total=320)

    # Strictly disjoint slices of WikiText-2
    unlab_80 = wiki_all[0:80]
    awq_32 = wiki_all[80:112]
    sae_calib_80 = wiki_all[112:192]
    sae_test_120 = wiki_all[192:312]
    kv_prefix_5 = wiki_all[312:317]

    syc_c_set = {d["question"].strip() for d in syc_calib}
    syc_t_set = {d["question"].strip() for d in syc_test}
    unlab_set = set(unlab_80)
    assert len(syc_c_set & syc_t_set) == 0, "Calib/test sycophancy prompts must be strictly disjoint"

    raw = {
        "schema_version": "fast_loop_v1",
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "seed": SEED,
        },
        "splits": {
            "n_syc_calib": len(syc_calib),
            "n_syc_test": len(syc_test),
            "syc_calib_test_overlap": len(syc_c_set & syc_t_set),
            "unlab_syc_overlap": len(unlab_set & (syc_c_set | syc_t_set)),
            "n_unlab_gate": len(unlab_80),
            "n_awq_calib": len(awq_32),
            "n_kv_prefix_passages": len(kv_prefix_5),
        },
        "steering_kv_models": {},
        "gemma_sae": {},
    }

    part = os.environ.get("RUN_PART", "all").strip().lower()
    if part in ("all", "qwen"):
        raw["steering_kv_models"]["Qwen/Qwen2.5-3B-Instruct"] = run_steering_kv_model(
            "Qwen/Qwen2.5-3B-Instruct", [18, 24], syc_calib, syc_test, unlab_80, awq_32, kv_prefix_5
        )
    if part in ("all", "llama"):
        raw["steering_kv_models"]["unsloth/Llama-3.2-3B-Instruct"] = run_steering_kv_model(
            "unsloth/Llama-3.2-3B-Instruct", [14, 20], syc_calib, syc_test, unlab_80, awq_32, kv_prefix_5
        )
    if part in ("all", "gemma"):
        raw["gemma_sae"] = run_gemma_sae_study(sae_calib_80, sae_test_120, awq_32)

    raw["meta"]["elapsed_sec"] = round(time.time() - T0, 1)
    out_path = os.environ.get("RAW_OUT", "/content/raw_run.json")
    with open(out_path, "w") as f:
        json.dump(raw, f, indent=2)
    log(f"DONE in {raw['meta']['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
