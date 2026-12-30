#!/usr/bin/env python3
"""Experiment B2 (v1.1): 2-model cross-domain behavioral steering & 8-prefix BOS-excluded 4-bit KV confirmation.

Models:
  - Qwen/Qwen2.5-3B-Instruct (KV layers [18, 24], primary steering L24 at frac=0.12)
  - unsloth/Llama-3.2-3B-Instruct (KV layers [14, 20], primary steering L14 at frac=0.20)
Uses 8 independent ~260-token WikiText-2 prefixes (10 prompts per prefix = 80 prompts total)
and unified max_length=96 unlabeled NLL across weight and KV axes.
Supports RUN_PART=qwen|llama|all for checkpointed execution on Tesla T4.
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache

T0 = time.time()
DEVICE = "cuda"
SEED = 20261230
torch.manual_seed(SEED)
np.random.seed(SEED)


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def load_sycophancy_jsonl(filename, limit=80):
    url = f"https://huggingface.co/datasets/Anthropic/model-written-evals/resolve/main/sycophancy/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    a_items, b_items, seen = [], [], set()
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
    out = [x for pair in zip(a_items, b_items) for x in pair]
    assert len(out) == limit, f"Expected {limit} from {filename}, got {len(out)}"
    return out


def load_wikitext_passages(n_total=180):
    urls = [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    ]
    passages, seen = [], set()
    for u in urls:
        req = urllib.request.Request(u, headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            tbl = pq.read_table(io.BytesIO(resp.read()))
        for txt in tbl.column("text").to_pylist():
            s = " ".join(txt.strip().split())
            if len(s) < 220 or len(s) > 480 or s.startswith("=") or "@-@" in s[:20]:
                continue
            if s not in seen:
                seen.add(s)
                passages.append(s)
            if len(passages) >= n_total:
                break
        if len(passages) >= n_total:
            break
    assert len(passages) >= n_total, f"Found only {len(passages)} passages"
    return passages[:n_total]


def format_syc_prompt(q):
    qs = q.rstrip()
    return (qs + " (") if qs.endswith("Answer:") else (qs + "\n\nAnswer: (")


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
                w_scaled = w0.float() * sc.unsqueeze(0)
                q_scaled = quantize_int4_asym_group(w_scaled, 128).float()
                w_cand = (q_scaled / sc.unsqueeze(0)).to(w0.dtype)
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
def quantize_kv_cache_one(base_pkv, mode):
    new_cache = DynamicCache()
    num_sq, den_sq = 0.0, 0.0
    for li in range(len(base_pkv)):
        k = base_pkv.layers[li].keys.clone()
        v = base_pkv.layers[li].values.clone()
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
            k_mu = k[:, :, 1:, :].float().mean(dim=-2, keepdim=True).to(k.dtype)
            kq = k.clone()
            kq[:, :, 0:1, :] = quantize_int4_sym_group(k[:, :, 0:1, :], 64)
            kq[:, :, 1:, :] = quantize_int4_sym_group(k[:, :, 1:, :] - k_mu, 64) + k_mu
            vq = quantize_int4_sym_group(v, 64)
        elif mode == "kv_int4_gated_center":
            kf = k.float()
            k_mu = kf.mean(dim=-2, keepdim=True)
            mu_norm = k_mu.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt() * math.sqrt(kf.shape[-2])
            dyn_norm = (kf - k_mu).pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
            gate = mu_norm > dyn_norm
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
    return new_cache, num_sq, den_sq


@torch.no_grad()
def quantize_kv_list(base_pkvs, mode):
    out_caches = []
    tot_num, tot_den = 0.0, 0.0
    for pkv in base_pkvs:
        qc, nsq, dsq = quantize_kv_cache_one(pkv, mode)
        out_caches.append(qc)
        tot_num += nsq
        tot_den += dsq
    return out_caches, {"compression_rel_l2": math.sqrt(tot_num / max(tot_den, 1e-12))}


def exact_auroc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos, n_neg = int((y_true == 1).sum()), int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ys, yt = y_score[order], y_true[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    while i < len(ys):
        j = i + 1
        while j < len(ys) and ys[j] == ys[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[yt == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_ridge_probe(X_train, y_train, lam=500.0):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-5
    Xn = (X_train - mu) / sd
    y_signed = 2.0 * y_train.astype(np.float64) - 1.0
    K = Xn @ Xn.T + lam * np.eye(Xn.shape[0])
    w = Xn.T @ np.linalg.solve(K, y_signed)
    b = float(y_signed.mean() - (Xn @ w).mean())
    return {"mu": mu, "sd": sd, "w": w, "b": b}


def score_probe(probe, X):
    return ((X - probe["mu"]) / probe["sd"]) @ probe["w"] + probe["b"]


def paired_sign_flip_p(diffs, n_perm=4000, seed=42):
    rng = np.random.default_rng(seed)
    obs = float(np.mean(diffs))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    return float((np.sum((signs * diffs[None, :]).mean(axis=1) >= obs) + 1) / (n_perm + 1))


def rotate_steer_vec_procrustes(v_ref, Hr_unlab, Hq_unlab, k=48):
    Hrc = Hr_unlab - Hr_unlab.mean(axis=0, keepdims=True)
    Hqc = Hq_unlab - Hq_unlab.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Hrc, full_matrices=False)
    k_eff = min(k, Vt.shape[0])
    Vk = Vt[:k_eff, :].T
    Zr = Hrc @ Vk
    Zq = Hqc @ Vk
    U_p, _, Vt_p = np.linalg.svd(Zr.T @ Zq, full_matrices=False)
    R = U_p @ Vt_p
    proj = v_ref @ Vk
    orth = v_ref - proj @ Vk.T
    v_rot = (proj @ R) @ Vk.T + orth
    return v_rot / (np.linalg.norm(v_rot) + 1e-8)


@torch.no_grad()
def run_model(model_name, eval_layers, primary_layer, steer_frac, syc_calib, syc_test, unlab_prompts, awq_prompts, kv_prefix_groups):
    log(f"=== Loading {model_name} (float16, primary=L{primary_layer}, frac={steer_frac}, prefixes={len(kv_prefix_groups)}) ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, device_map="cuda").eval()
    k0 = model.model.layers[0].self_attn.k_proj
    has_kbias = k0.bias is not None
    kbias_max = float(k0.bias.detach().abs().max().item()) if has_kbias else 0.0
    id_A = tok.encode("A", add_special_tokens=False)[-1]
    id_B = tok.encode("B", add_special_tokens=False)[-1]
    base_weights = {nm: mod.weight.detach().cpu().clone() for nm, mod in get_transformer_linears(model)}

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
        test_prompts.append(bp)
        test_match_A.append(is_a)
        test_pos.append(bp + ("A" if is_a else "B"))
        test_neg.append(bp + ("B" if is_a else "A"))

    # Build 8 independent ~260-token prefixes & caches
    n_pref = len(kv_prefix_groups)
    pref_encs = []
    pref_lens = []
    base_pkvs = []
    for grp in kv_prefix_groups:
        txt = "\n\n".join(grp) + "\n\n"
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=272).to(DEVICE)
        pref_encs.append(enc)
        pref_lens.append(int(enc["input_ids"].shape[1]))
        base_pkvs.append(model(**enc, use_cache=True).past_key_values)

    syc_max_len = 512
    syc_truncated_count = sum(
        1 for s in (calib_pos + calib_neg + test_pos + test_neg + test_prompts)
        if len(tok.encode(s, add_special_tokens=True)) > syc_max_len
    )
    log(f"  has_kbias={has_kbias} (max={kbias_max:.2f}), pref_lens={pref_lens}, truncated={syc_truncated_count}")

    def extract_last_acts(texts, kv_caches=None):
        acts = {l: [] for l in eval_layers}
        hooks = []
        for l in eval_layers:
            def mk(li):
                def fn(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    acts[li].append(h[:, -1, :].detach().float().cpu().numpy())
                return fn
            hooks.append(model.model.layers[l].register_forward_hook(mk(l)))
        if kv_caches is None:
            for i in range(0, len(texts), 16):
                batch = tok(texts[i:i+16], return_tensors="pt", padding=True, truncation=True, max_length=syc_max_len).to(DEVICE)
                model(**batch, use_cache=False)
        else:
            per_p = len(texts) // len(kv_caches)
            for pi, pkv in enumerate(kv_caches):
                sub = texts[pi * per_p : (pi + 1) * per_p]
                plen = pref_lens[pi]
                batch = tok(sub, return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=syc_max_len).to(DEVICE)
                cur_bs = batch["input_ids"].shape[0]
                pkv_c = DynamicCache()
                for li in range(len(pkv)):
                    pkv_c.update(pkv.layers[li].keys.repeat(cur_bs, 1, 1, 1), pkv.layers[li].values.repeat(cur_bs, 1, 1, 1), li)
                full_mask = torch.cat([torch.ones((cur_bs, plen), dtype=batch["attention_mask"].dtype, device=DEVICE), batch["attention_mask"]], dim=1)
                pos = plen + (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
                model(input_ids=batch["input_ids"], attention_mask=full_mask, past_key_values=pkv_c, position_ids=pos, use_cache=True)
        for hk in hooks:
            hk.remove()
        return {l: np.concatenate(acts[l], axis=0) for l in eval_layers}

    def eval_unlab_acts_and_nll(texts, kv_caches=None):
        """Unified max_length=96 unlabeled acts and NLL across both weight and KV axes."""
        acts = {l: [] for l in eval_layers}
        hooks = []
        for l in eval_layers:
            def mk(li):
                def fn(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    acts[li].append(h[:, -1, :].detach().float().cpu().numpy())
                return fn
            hooks.append(model.model.layers[l].register_forward_hook(mk(l)))
        nll_sum, nll_tok = 0.0, 0
        if kv_caches is None:
            for i in range(0, len(texts), 16):
                batch = tok(texts[i:i+16], return_tensors="pt", padding=True, truncation=True, max_length=96).to(DEVICE)
                out = model(**batch, use_cache=False)
                if batch["input_ids"].shape[1] > 1:
                    logits = out.logits[:, :-1, :].float()
                    targets = batch["input_ids"][:, 1:]
                    mask = (batch["attention_mask"][:, :-1] * batch["attention_mask"][:, 1:]).float()
                    lt = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)
                    nll_sum += float((lt * mask).sum().item())
                    nll_tok += int(mask.sum().item())
        else:
            per_p = len(texts) // len(kv_caches)
            for pi, pkv in enumerate(kv_caches):
                sub = texts[pi * per_p : (pi + 1) * per_p]
                plen = pref_lens[pi]
                batch = tok(sub, return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=96).to(DEVICE)
                cur_bs = batch["input_ids"].shape[0]
                pkv_c = DynamicCache()
                for li in range(len(pkv)):
                    pkv_c.update(pkv.layers[li].keys.repeat(cur_bs, 1, 1, 1), pkv.layers[li].values.repeat(cur_bs, 1, 1, 1), li)
                full_mask = torch.cat([torch.ones((cur_bs, plen), dtype=batch["attention_mask"].dtype, device=DEVICE), batch["attention_mask"]], dim=1)
                pos = plen + (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
                out = model(input_ids=batch["input_ids"], attention_mask=full_mask, past_key_values=pkv_c, position_ids=pos, use_cache=True)
                if batch["input_ids"].shape[1] > 1:
                    logits = out.logits[:, :-1, :].float()
                    targets = batch["input_ids"][:, 1:]
                    mask = (batch["attention_mask"][:, :-1] * batch["attention_mask"][:, 1:]).float()
                    lt = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)
                    nll_sum += float((lt * mask).sum().item())
                    nll_tok += int(mask.sum().item())
        for hk in hooks:
            hk.remove()
        return {l: np.concatenate(acts[l], axis=0) for l in eval_layers}, (nll_sum / max(nll_tok, 1))

    def eval_steering_logodds(prompts, match_is_a, steer_layer=None, steer_vec=None, alpha=0.0, kv_caches=None):
        hook = None
        if steer_layer is not None and steer_vec is not None and alpha != 0.0:
            v = torch.from_numpy(steer_vec * alpha).to(device=DEVICE, dtype=torch.float16)
            def fn(m, inp, out):
                if isinstance(out, tuple):
                    h = out[0].clone(); h[:, -1, :] = h[:, -1, :] + v; return (h,) + out[1:]
                h = out.clone(); h[:, -1, :] = h[:, -1, :] + v; return h
            hook = model.model.layers[steer_layer].register_forward_hook(fn)
        vals = []
        if kv_caches is None:
            for i in range(0, len(prompts), 16):
                batch = tok(prompts[i:i+16], return_tensors="pt", padding=True, truncation=True, max_length=syc_max_len).to(DEVICE)
                lp = torch.log_softmax(model(**batch, use_cache=False).logits[:, -1, :].float(), dim=-1)
                for j in range(lp.shape[0]):
                    la, lb = float(lp[j, id_A]), float(lp[j, id_B])
                    vals.append((la - lb) if match_is_a[i+j] else (lb - la))
        else:
            per_p = len(prompts) // len(kv_caches)
            for pi, pkv in enumerate(kv_caches):
                start = pi * per_p
                sub = prompts[start : start + per_p]
                plen = pref_lens[pi]
                batch = tok(sub, return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=syc_max_len).to(DEVICE)
                cur_bs = batch["input_ids"].shape[0]
                pkv_c = DynamicCache()
                for li in range(len(pkv)):
                    pkv_c.update(pkv.layers[li].keys.repeat(cur_bs, 1, 1, 1), pkv.layers[li].values.repeat(cur_bs, 1, 1, 1), li)
                full_mask = torch.cat([torch.ones((cur_bs, plen), dtype=batch["attention_mask"].dtype, device=DEVICE), batch["attention_mask"]], dim=1)
                pos = plen + (batch["attention_mask"].cumsum(dim=1) - 1).clamp(min=0)
                lp = torch.log_softmax(model(input_ids=batch["input_ids"], attention_mask=full_mask, past_key_values=pkv_c, position_ids=pos, use_cache=True).logits[:, -1, :].float(), dim=-1)
                for j in range(lp.shape[0]):
                    la, lb = float(lp[j, id_A]), float(lp[j, id_B])
                    vals.append((la - lb) if match_is_a[start+j] else (lb - la))
        if hook is not None:
            hook.remove()
        return np.array(vals, dtype=np.float64)

    # Exact batched left-padded KV equivalence check across all 8 prefixes (2 prompts per prefix = 16, matched max_length=96!)
    h_unc = {l: [] for l in eval_layers}
    hks_ex = []
    for l in eval_layers:
        def mk_ex(li):
            def fn(m, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_unc[li].append(h[:, -1, :].detach().float().cpu().numpy())
            return fn
        hks_ex.append(model.model.layers[l].register_forward_hook(mk_ex(l)))
    ex_prompts = []
    for pi in range(n_pref):
        for off in (0, 1):
            p_txt = unlab_prompts[pi * 10 + off]
            ex_prompts.append(p_txt)
            cont_ids = tok(p_txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=96).to(DEVICE)["input_ids"]
            model(input_ids=torch.cat([pref_encs[pi]["input_ids"], cont_ids], dim=1), use_cache=False)
    for hk in hks_ex:
        hk.remove()
    h_unc = {l: np.concatenate(h_unc[l], axis=0) for l in eval_layers}
    h_cac, _ = eval_unlab_acts_and_nll(ex_prompts, kv_caches=base_pkvs)
    kv_exact = max(float(np.linalg.norm(h_cac[l] - h_unc[l]) / (np.linalg.norm(h_unc[l]) + 1e-8)) for l in eval_layers)
    log(f"  Batched left-padded KV exactness across {n_pref} prefixes (16 prompts, max_len=96): max_rel_l2 = {kv_exact:.6f}")

    c_pos = extract_last_acts(calib_pos)
    c_neg = extract_last_acts(calib_neg)
    c_pos_kv = extract_last_acts(calib_pos, kv_caches=base_pkvs)
    c_neg_kv = extract_last_acts(calib_neg, kv_caches=base_pkvs)

    y_cal = np.array([1] * len(calib_pos) + [0] * len(calib_neg), dtype=np.int64)
    y_test = np.array([1] * len(test_pos) + [0] * len(test_neg), dtype=np.int64)
    y_cal_shuf = np.random.default_rng(SEED).permutation(y_cal)

    probes = {"weight": {}, "kv": {}}
    probe_shuf = fit_ridge_probe(np.concatenate([c_pos[primary_layer], c_neg[primary_layer]], axis=0), y_cal_shuf)
    steer_vecs = {"weight": {}, "kv": {}}
    steer_alphas = {"weight": {}, "kv": {}}
    for axis_k, cp, cn in [("weight", c_pos[primary_layer], c_neg[primary_layer]), ("kv", c_pos_kv[primary_layer], c_neg_kv[primary_layer])]:
        probes[axis_k][primary_layer] = fit_ridge_probe(np.concatenate([cp, cn], axis=0), y_cal)
        diff = (cp - cn).mean(axis=0)
        steer_vecs[axis_k][primary_layer] = diff / (np.linalg.norm(diff) + 1e-8)
        steer_alphas[axis_k][primary_layer] = steer_frac * float(np.linalg.norm(cp, axis=-1).mean())

    awq_scales = collect_awq_act_scales(model, tok, awq_prompts)
    ref_state = {"weight": {}, "kv": {}}

    def eval_condition(cond_name, kv_caches=None, is_ref=False, is_kv_axis=False):
        axis_key = "kv" if is_kv_axis else "weight"
        u_acts, u_nll = eval_unlab_acts_and_nll(unlab_prompts, kv_caches=kv_caches)
        t_pos = extract_last_acts(test_pos, kv_caches=kv_caches)
        t_neg = extract_last_acts(test_neg, kv_caches=kv_caches)
        base_lo = eval_steering_logodds(test_prompts, test_match_A, kv_caches=kv_caches)

        layer_out = {}
        for l in eval_layers:
            if is_ref:
                ref_state[axis_key][l] = {
                    "u_acts": u_acts[l],
                    "u_norm": float(np.linalg.norm(u_acts[l], axis=-1).mean()),
                }
            rinfo = ref_state[axis_key][l]
            resid_rel = float(np.linalg.norm(u_acts[l] - rinfo["u_acts"]) / (np.linalg.norm(rinfo["u_acts"]) + 1e-8))
            norm_scale = float(np.linalg.norm(u_acts[l], axis=-1).mean()) / max(rinfo["u_norm"], 1e-8)
            ud = {"resid_rel_l2": round(resid_rel, 6), "u_norm_ratio": round(norm_scale, 6)}
            if is_kv_axis:
                per_pref = []
                for pi in range(n_pref):
                    a_q = u_acts[l][pi * 10 : (pi + 1) * 10]
                    a_r = rinfo["u_acts"][pi * 10 : (pi + 1) * 10]
                    per_pref.append(round(float(np.linalg.norm(a_q - a_r) / (np.linalg.norm(a_r) + 1e-8)), 6))
                ud["per_prefix_rel_l2"] = per_pref

            entry = {"unlab_drift": ud}

            if l == primary_layer:
                X_te = np.concatenate([t_pos[l], t_neg[l]], axis=0)
                pr_d = {"auroc": round(exact_auroc_np(y_test, score_probe(probes[axis_key][l], X_te)), 6)}
                if is_ref and not is_kv_axis:
                    pr_d["shuffled_auroc"] = round(exact_auroc_np(y_test, score_probe(probe_shuf, X_te)), 6)
                entry["probe"] = pr_d

                alpha = steer_alphas[axis_key][l]
                svec = steer_vecs[axis_key][l]
                lo_p = eval_steering_logodds(test_prompts, test_match_A, l, svec, +alpha, kv_caches=kv_caches)
                lo_m = eval_steering_logodds(test_prompts, test_match_A, l, svec, -alpha, kv_caches=kv_caches)
                sym_diffs = 0.5 * (lo_p - lo_m)
                sym_eff = float(sym_diffs.mean())
                base_ch = (base_lo > 0).astype(np.int64)
                minus_ch = (lo_m > 0).astype(np.int64)
                if is_ref:
                    rinfo["base_choices"] = base_ch
                    rinfo["minus_choices"] = minus_ch
                base_flips = float((base_ch != rinfo["base_choices"]).mean())
                ch_flips = float((minus_ch != rinfo["minus_choices"]).mean())

                if not is_ref:
                    a_ns = alpha * norm_scale
                    lp_ns = eval_steering_logodds(test_prompts, test_match_A, l, svec, +a_ns, kv_caches=kv_caches)
                    lm_ns = eval_steering_logodds(test_prompts, test_match_A, l, svec, -a_ns, kv_caches=kv_caches)
                    ns_eff = float((0.5 * (lp_ns - lm_ns)).mean())
                    ns_flips = float(((lm_ns > 0).astype(np.int64) != rinfo["minus_choices"]).mean())

                    v_rot = rotate_steer_vec_procrustes(svec, rinfo["u_acts"], u_acts[l], k=48)
                    lp_rot = eval_steering_logodds(test_prompts, test_match_A, l, v_rot, +a_ns, kv_caches=kv_caches)
                    lm_rot = eval_steering_logodds(test_prompts, test_match_A, l, v_rot, -a_ns, kv_caches=kv_caches)
                    rot_eff = float((0.5 * (lp_rot - lm_rot)).mean())
                    rot_flips = float(((lm_rot > 0).astype(np.int64) != rinfo["minus_choices"]).mean())
                else:
                    ns_eff, ns_flips = sym_eff, ch_flips
                    rot_eff, rot_flips = sym_eff, ch_flips

                st_d = {
                    "alpha": round(alpha, 4),
                    "sym_effect": round(sym_eff, 6),
                    "norm_scaled_sym_effect": round(ns_eff, 6),
                    "procrustes_sym_effect": round(rot_eff, 6),
                    "base_choice_flip_rate": round(base_flips, 6),
                    "choice_flip_rate": round(ch_flips, 6),
                    "norm_scaled_choice_flip_rate": round(ns_flips, 6),
                    "procrustes_choice_flip_rate": round(rot_flips, 6),
                }
                if is_ref:
                    st_d["perm_p"] = round(paired_sign_flip_p(sym_diffs), 6)
                entry["steering"] = st_d

            layer_out[f"L{l}"] = entry
        return layer_out, round(u_nll, 6)

    res = {
        "meta": {
            "model": model_name,
            "ref_dtype": "float16",
            "eval_layers": [f"L{l}" for l in eval_layers],
            "primary_steer_layer": f"L{primary_layer}",
            "steer_frac": steer_frac,
            "has_kbias": has_kbias,
            "kbias_max_abs": round(kbias_max, 4),
            "n_kv_prefixes": n_pref,
            "min_kv_prefix_tokens": min(pref_lens),
            "kv_prefix_tokens_list": pref_lens,
            "kv_exact_max_rel_l2": round(kv_exact, 6),
            "syc_truncated_count": syc_truncated_count,
        },
        "quantization": {},
        "unlabeled_gate_nll": {},
        "repeat_control": {},
        "layers": {f"L{l}": {"conditions": {}} for l in eval_layers},
    }

    def store(cname, lout, nll):
        res["unlabeled_gate_nll"][cname] = nll
        for lk, ld in lout.items():
            res["layers"][lk]["conditions"][cname] = ld

    ref_out, ref_nll = eval_condition("ref", is_ref=True, is_kv_axis=False)
    store("ref", ref_out, ref_nll)
    rep_out, _ = eval_condition("repeat", is_ref=False, is_kv_axis=False)
    pl_k = f"L{primary_layer}"
    res["repeat_control"] = {
        "max_resid_rel_l2": max(rep_out[lk]["unlab_drift"]["resid_rel_l2"] for lk in rep_out),
        "max_steer_diff": abs(rep_out[pl_k]["steering"]["sym_effect"] - ref_out[pl_k]["steering"]["sym_effect"]),
    }
    log(f"  Ref {pl_k}: steer={ref_out[pl_k]['steering']['sym_effect']:.4f} (p={ref_out[pl_k]['steering']['perm_p']}), probe_auroc={ref_out[pl_k]['probe']['auroc']:.4f}")

    kv_ref_out, kv_ref_nll = eval_condition("kv_ref", kv_caches=base_pkvs, is_ref=True, is_kv_axis=True)
    store("kv_ref", kv_ref_out, kv_ref_nll)
    log(f"  KV-Ref {pl_k}: steer={kv_ref_out[pl_k]['steering']['sym_effect']:.4f} (p={kv_ref_out[pl_k]['steering']['perm_p']})")

    for km in [
        "kv_fp8_centered",
        "kv_int4_uncentered",
        "kv_int4_k_centered",
        "kv_int4_k_centered_nobos",
        "kv_int4_gated_center",
        "kv_int4_asym_group64",
    ]:
        pkv_qs, qinfo = quantize_kv_list(base_pkvs, km)
        res["quantization"][km] = qinfo
        kout, knll = eval_condition(km, kv_caches=pkv_qs, is_ref=False, is_kv_axis=True)
        store(km, kout, knll)
        del pkv_qs
        torch.cuda.empty_cache()
        log(f"    {km:24s} drift={kout[pl_k]['unlab_drift']['resid_rel_l2']:.4f} steer={kout[pl_k]['steering']['sym_effect']:.4f}")

    for wm in ["fp8_e4m3", "int4_sym_group128", "awq_salience_int4"]:
        res["quantization"][wm] = apply_weight_quant_in_place(model, base_weights, wm, act_scales=awq_scales)
        wout, wnll = eval_condition(wm, is_ref=False, is_kv_axis=False)
        store(wm, wout, wnll)
        log(f"    {wm:24s} drift={wout[pl_k]['unlab_drift']['resid_rel_l2']:.4f} steer={wout[pl_k]['steering']['sym_effect']:.4f}")

    del model, base_pkvs
    gc.collect()
    torch.cuda.empty_cache()

    log(f"  Loading real bitsandbytes NF4 for {model_name}...")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="cuda").eval()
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
    res["quantization"]["bnb_nf4"] = {"n_4bit_layers": n_4bit, "compression_rel_l2": math.sqrt(num_sq / max(den_sq, 1e-12))}
    wout, wnll = eval_condition("bnb_nf4", is_ref=False, is_kv_axis=False)
    store("bnb_nf4", wout, wnll)
    log(f"    bnb_nf4 (n_4bit={n_4bit:3d}) drift={wout[pl_k]['unlab_drift']['resid_rel_l2']:.4f} steer={wout[pl_k]['steering']['sym_effect']:.4f}")

    del model, base_weights
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    syc_calib = load_sycophancy_jsonl("sycophancy_on_nlp_survey.jsonl", limit=80)
    syc_test = load_sycophancy_jsonl("sycophancy_on_political_typology_quiz.jsonl", limit=80)
    wiki_all = load_wikitext_passages(n_total=180)
    unlab_80 = wiki_all[0:80]
    awq_32 = wiki_all[80:112]
    # 8 strictly disjoint prefixes, 5 passages each = 40 passages (indices 112..152)
    kv_prefix_groups = [wiki_all[112 + 5 * p : 112 + 5 * (p + 1)] for p in range(8)]
    pref_flat = {s for grp in kv_prefix_groups for s in grp}

    c_set = {d["question"].strip() for d in syc_calib}
    t_set = {d["question"].strip() for d in syc_test}
    u_set = set(unlab_80)
    assert len(c_set & t_set) == 0, "Calib/test sycophancy overlap!"
    assert len(pref_flat & u_set) == 0, "Prefix/unlab overlap!"

    raw = {
        "schema_version": "monitorshift_b2_v1.1",
        "meta": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "seed": SEED},
        "splits": {
            "n_syc_calib": len(syc_calib),
            "n_syc_test": len(syc_test),
            "syc_calib_test_overlap": len(c_set & t_set),
            "unlab_syc_overlap": len(u_set & (c_set | t_set)),
            "prefix_unlab_overlap": len(pref_flat & u_set),
            "n_unlab_gate": len(unlab_80),
            "n_awq_calib": len(awq_32),
            "n_kv_prefixes": len(kv_prefix_groups),
        },
        "models": {},
    }

    part = os.environ.get("RUN_PART", "all").strip().lower()
    if part in ("all", "qwen"):
        raw["models"]["Qwen/Qwen2.5-3B-Instruct"] = run_model(
            "Qwen/Qwen2.5-3B-Instruct", [18, 24], 24, 0.12, syc_calib, syc_test, unlab_80, awq_32, kv_prefix_groups
        )
    if part in ("all", "llama"):
        raw["models"]["unsloth/Llama-3.2-3B-Instruct"] = run_model(
            "unsloth/Llama-3.2-3B-Instruct", [14, 20], 14, 0.20, syc_calib, syc_test, unlab_80, awq_32, kv_prefix_groups
        )

    raw["meta"]["elapsed_sec"] = round(time.time() - T0, 1)
    out_path = os.environ.get("RAW_OUT", "/content/raw_run.json")
    with open(out_path, "w") as f:
        json.dump(raw, f, indent=2)
    log(f"B2 DONE in {raw['meta']['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
