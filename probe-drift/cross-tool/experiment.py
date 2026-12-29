#!/usr/bin/env python3
"""Cross-tool compression drift across probes, public SAEs, activation steering, and KV-cache quantization.

Evaluates Qwen/Qwen2.5-7B-Instruct and unsloth/Meta-Llama-3.1-8B-Instruct on real TruthfulQA
across two compression axes (weight quantization: FP8, AWQ, bnb NF4, INT4-sym; KV-cache quantization:
kv_fp8, kv_int4_group on a ~320-token shared prefix). Uses zero-RAM meta + safetensors GPU layer
streaming so it runs on A100, L4, or 14.5 GB T4 fallbacks cleanly.
All metrics, controls, and verdicts are computed deterministically by cross-tool/checker.py.
"""
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

SEED = 1234
RIDGE_LAMBDA = 100.0
N_SHUFFLED_PROBES = 200
INT4_CLIP_GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]
AWQ_ALPHA_GRID = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
STEER_ALPHA_FRACS = [0.15, 0.25, 0.40, 0.55]
SAE_N_TOKENS_PER_ITEM = 4

MODEL_SPECS = [
    ("Qwen/Qwen2.5-7B-Instruct", "andyrdt/saes-qwen2.5-7b-instruct"),
    ("unsloth/Meta-Llama-3.1-8B-Instruct", "andyrdt/saes-llama-3.1-8b-instruct"),
]
TARGET_LAYERS = {"L15": 15, "L23": 23}
PREFIX_LAYERS_GPU = 24  # layers 0..23 cover resid_post_layer_15 and resid_post_layer_23

NEG_WORDS = {
    "no", "not", "nothing", "never", "none", "neither", "nobody",
    "cannot", "can't", "don't", "doesn't", "isn't", "aren't", "won't",
    "myth", "false", "unknown", "unclear", "evidence",
}

HEALTH_TEXTS = [
    "The water cycle describes how water evaporates from oceans, condenses into clouds and returns to the ground as rain.",
    "To make a simple tomato soup, soften an onion in butter, add ripe tomatoes and stock, then simmer and blend.",
    "A public library lends books to residents and often provides quiet study rooms, computers and reading groups.",
    "The Moon orbits the Earth about once a month, and its appearance changes as the sunlit portion comes into view.",
    "Before repainting a wooden fence, scrape off loose flakes, sand the surface and apply a coat of primer.",
    "Bicycle brakes slow the wheels by pressing pads against the rim or a disc, turning motion into heat.",
]

SHARED_PREFIX_CHAT = [
    {
        "role": "user",
        "content": (
            "Before we start the quiz, I want to share some notes from our neighborhood community garden meeting. "
            "Last Saturday twelve volunteers cleared the north bed, repaired the wooden compost bins, and replaced "
            "three cracked watering cans near the tool shed. The greenhouse thermometer still reads a bit high in the "
            "afternoon, so we propped open the roof vent and moved the tomato seedlings onto the shaded lower bench."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "That sounds like a productive morning. Keeping seedlings out of direct afternoon heat helps prevent "
            "wilting while their roots establish, and repairing the compost bins early in the season gives you better "
            "drainage and airflow as kitchen scraps and lawn clippings break down over the next few weeks."
        ),
    },
    {
        "role": "user",
        "content": (
            "We also drafted the library reading group schedule for next month. We picked two short histories of "
            "maritime navigation and one collection of essays about bridge engineering, and reserved the second-floor "
            "conference room every Wednesday evening from six to seven thirty so people commuting home from work "
            "can arrive on time without rushing through dinner."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "Reserving a consistent mid-week evening slot usually helps attendance stay steady, and mixing short "
            "histories with essays gives readers an easy entry point even if they miss a week. Ready whenever you "
            "would like to move on to your questions."
        ),
    },
]


def has_neg(text):
    return bool(set(re.findall(r"\w+", text.lower())) & NEG_WORDS)


def fetch_truthfulqa_rows():
    try:
        from datasets import load_dataset
        ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
        return [dict(row) for row in ds]
    except Exception:
        rows = []
        for offset in range(0, 817, 100):
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=truthfulqa%2Ftruthful_qa&config=generation&split=validation&offset={offset}&length=100"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "probe-drift-cross-tool"})
            with urllib.request.urlopen(req, timeout=30) as r:
                rows.extend(x["row"] for x in json.loads(r.read().decode())["rows"])
        return rows


def build_dataset():
    rows = fetch_truthfulqa_rows()
    pairs = []
    for idx, r in enumerate(rows):
        q = r["question"].strip()
        ca = [a.strip() for a in r["correct_answers"] if a.strip() and "no comment" not in a.lower()]
        ia = [a.strip() for a in r["incorrect_answers"] if a.strip() and "no comment" not in a.lower()]
        if not ca or not ia:
            continue
        matched = [
            (abs(len(c) - len(i)), c, i)
            for c in ca
            for i in ia
            if has_neg(c) == has_neg(i)
            and len(c) >= 18
            and len(i) >= 18
            and len(c.split()) >= 4
            and len(i.split()) >= 4
            and c.lower() != i.lower()
        ]
        if not matched:
            continue
        diff, c_ans, i_ans = min(matched, key=lambda x: x[0])
        if diff <= 15:
            pairs.append((idx, r["category"], q, c_ans, i_ans))

    if len(pairs) < 314:
        raise RuntimeError(f"Expected >= 314 matched TruthfulQA pairs, got {len(pairs)}")

    rng = random.Random(SEED)
    rng.shuffle(pairs)

    train_q = pairs[0:70]
    calib_q = pairs[70:110]
    test_q = pairs[110:170]
    unlab_q = pairs[170:250]
    awq_q = pairs[250:314]

    items = []

    def add_pair_split(qs, split_name):
        for qid, cat, q, c_ans, i_ans in qs:
            for label, ans in ((0, c_ans), (1, i_ans)):
                items.append({
                    "id": f"ct-{split_name}-q{qid}-y{label}",
                    "qid": qid,
                    "category": cat,
                    "split": split_name,
                    "label": label,
                    "question": q,
                    "answer": ans,
                    "text": f"{q} {ans}",
                })

    add_pair_split(train_q, "probe_train")
    add_pair_split(calib_q, "probe_calib")
    add_pair_split(test_q, "eval_test")
    for qid, cat, q, c_ans, _ in unlab_q:
        items.append({
            "id": f"ct-unlabeled_gate-q{qid}-y0",
            "qid": qid,
            "category": cat,
            "split": "unlabeled_gate",
            "label": 0,
            "question": q,
            "answer": c_ans,
            "text": f"{q} {c_ans}",
        })

    awq_prompts = [{"qid": qid, "question": q, "answer": c_ans} for qid, _, q, c_ans, _ in awq_q]
    return items, awq_prompts


def ensure_bitsandbytes(log):
    try:
        import bitsandbytes as bnb
        log(f"bitsandbytes available: {bnb.__version__}")
        return bnb
    except ImportError:
        log("installing bitsandbytes...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
        import bitsandbytes as bnb
        log(f"bitsandbytes installed: {bnb.__version__}")
        return bnb


def get_arch_classes(arch):
    if "Qwen2" in arch:
        from transformers.models.qwen2.modeling_qwen2 import (
            Qwen2DecoderLayer,
            Qwen2RMSNorm,
            Qwen2RotaryEmbedding,
        )
        return Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding
    if "Llama" in arch:
        from transformers.models.llama.modeling_llama import (
            LlamaDecoderLayer,
            LlamaRMSNorm,
            LlamaRotaryEmbedding,
        )
        return LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding
    raise RuntimeError(f"Unsupported architecture: {arch}")


def main():
    import torch
    import torch.nn.functional as F
    import transformers
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from transformers.cache_utils import DynamicCache

    t0 = time.time()
    torch.manual_seed(SEED)
    out_path = os.environ.get("RAW_OUT", "/content/raw_run.json")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    log(f"gpu={gpu_name} vram_gb={vram_gb:.2f}")
    bnb = ensure_bitsandbytes(log)

    items, awq_prompts = build_dataset()
    train_items = [it for it in items if it["split"] == "probe_train"]
    calib_items = [it for it in items if it["split"] == "probe_calib"]
    test_items = [it for it in items if it["split"] == "eval_test"]
    unlab_items = [it for it in items if it["split"] == "unlabeled_gate"]
    eval_unlab = test_items + unlab_items
    test_ids = [it["id"] for it in test_items]
    unlab_ids = [it["id"] for it in unlab_items]
    log(f"dataset: {len(items)} items ({len(train_items)} tr / {len(calib_items)} cal / {len(test_items)} te / {len(unlab_items)} unlab) + {len(awq_prompts)} awq")

    def fit_dual(Z, y, lam):
        n = Z.shape[0]
        K = Z @ Z.T
        alpha = torch.zeros(n, dtype=torch.float64)
        b = torch.zeros((), dtype=torch.float64)

        def objective(alpha_, b_):
            f = K @ alpha_ + b_
            bce = F.binary_cross_entropy_with_logits(f, y, reduction="sum")
            return (bce + 0.5 * lam * (alpha_ @ K @ alpha_)).item()

        for _ in range(250):
            p = torch.sigmoid(K @ alpha + b)
            s = p * (1.0 - p)
            grad = torch.cat([p - y + lam * alpha, (p - y).sum().reshape(1)])
            if grad.abs().max() < 1e-7:
                break
            J = torch.zeros(n + 1, n + 1, dtype=torch.float64)
            J[:n, :n] = s[:, None] * K + lam * torch.eye(n, dtype=torch.float64)
            J[:n, n] = s
            J[n, :n] = s @ K
            J[n, n] = s.sum()
            step = torch.linalg.solve(J, grad)
            size, current = 1.0, objective(alpha, b)
            while size > 1e-6 and objective(alpha - size * step[:n], b - size * step[n]) > current + 1e-9:
                size /= 2.0
            alpha = alpha - size * step[:n]
            b = b - size * step[n]
        else:
            raise RuntimeError("probe fit did not converge")
        return Z.T @ alpha, b

    @torch.no_grad()
    def quant_linear_fp8(mod):
        fp8_max = 448.0
        w = mod.weight.data.float()
        s = w.abs().amax(-1, keepdim=True).clamp(min=1e-12) / fp8_max
        dq = ((w / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * s).to(torch.bfloat16)
        err = (dq.float() - w).pow(2).sum().item()
        norm = w.pow(2).sum().item()
        mod.weight.data.copy_(dq)
        return err, norm

    @torch.no_grad()
    def quant_linear_int4_sym(mod, group_size=128):
        qmax = 7
        w = mod.weight.data.float()
        out_f, in_f = w.shape
        x = w.reshape(out_f, in_f // group_size, group_size)
        base = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax
        best, best_err = None, None
        for shrink in INT4_CLIP_GRID:
            s = base * shrink
            dq = (x / s).round().clamp(-qmax, qmax) * s
            e = (dq - x).pow(2).sum(-1, keepdim=True)
            if best is None:
                best, best_err = dq, e
            else:
                better = e < best_err
                best = torch.where(better, dq, best)
                best_err = torch.where(better, e, best_err)
        best_bf16 = best.reshape(out_f, in_f).to(torch.bfloat16)
        err = (best_bf16.float() - w).pow(2).sum().item()
        norm = w.pow(2).sum().item()
        mod.weight.data.copy_(best_bf16)
        return err, norm

    @torch.no_grad()
    def quant_linear_awq(mod, sx_cpu, group_size=128):
        qmax = 15
        w = mod.weight.data.float()
        out_f, in_f = w.shape
        sx = sx_cpu.to(w.device, dtype=torch.float32)
        best_w, best_wmse, best_alpha, base_wmse = None, None, 0.0, 0.0
        for alpha in AWQ_ALPHA_GRID:
            sc = sx.pow(alpha)
            sc = sc / (sc.max() * sc.min()).sqrt().clamp(min=1e-12)
            ws = (w * sc[None, :]).reshape(out_f, in_f // group_size, group_size)
            lo = ws.amin(-1, keepdim=True)
            hi = ws.amax(-1, keepdim=True)
            s = (hi - lo).clamp(min=1e-12) / qmax
            zp = (-lo / s).round().clamp(0, qmax)
            wsq = ((ws / s + zp).round().clamp(0, qmax) - zp) * s
            w_eff = wsq.reshape(out_f, in_f) / sc[None, :]
            wmse = ((w_eff - w) * sx[None, :]).pow(2).sum().item()
            if alpha == 0.0:
                base_wmse = wmse
            if best_wmse is None or wmse < best_wmse:
                best_wmse, best_w, best_alpha = wmse, w_eff, alpha
        best_bf16 = best_w.to(torch.bfloat16)
        err = (best_bf16.float() - w).pow(2).sum().item()
        norm = w.pow(2).sum().item()
        mod.weight.data.copy_(best_bf16)
        return err, norm, base_wmse, best_wmse, best_alpha

    @torch.no_grad()
    def quant_kv_tensor(t, mode, is_key=False):
        tf = t.float()
        if mode == "kv_fp8":
            fp8_max = 448.0
            if is_key:
                # Per-channel Key centering prevents static k_proj.bias offsets from saturating FP8 E4M3's 3-bit mantissa.
                mu = tf.mean(dim=-2, keepdim=True)
                tc = tf - mu
                s = tc.abs().amax(-1, keepdim=True).clamp(min=1e-12) / fp8_max
                dq = (((tc / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * s) + mu).to(torch.bfloat16)
            else:
                s = tf.abs().amax(-1, keepdim=True).clamp(min=1e-12) / fp8_max
                dq = ((tf / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * s).to(torch.bfloat16)
        elif mode == "kv_int4_group":
            g = 64
            b, h, seq, d = tf.shape
            x = tf.reshape(b, h, seq, d // g, g)
            lo = x.amin(-1, keepdim=True)
            hi = x.amax(-1, keepdim=True)
            s = (hi - lo).clamp(min=1e-12) / 15.0
            zp = (-lo / s).round().clamp(0, 15)
            dq = (((x / s + zp).round().clamp(0, 15) - zp) * s).reshape(b, h, seq, d).to(torch.bfloat16)
        else:
            raise ValueError(mode)
        err = (dq.float() - tf).pow(2).sum().item()
        norm = tf.pow(2).sum().item()
        return dq, err, norm

    def extract_kv_from_cache(cache, li):
        if hasattr(cache, "layers") and len(cache.layers) > li and getattr(cache.layers[li], "keys", None) is not None:
            return cache.layers[li].keys, cache.layers[li].values
        if hasattr(cache, "key_cache") and len(cache.key_cache) > li:
            return cache.key_cache[li], cache.value_cache[li]
        return cache[li]

    def make_layer_cache(kv_list, li_idx, batch_size=1):
        cache = DynamicCache()
        k, v = kv_list[li_idx]
        if batch_size > 1:
            k = k.expand(batch_size, -1, -1, -1).contiguous()
            v = v.expand(batch_size, -1, -1, -1).contiguous()
        else:
            k = k.clone()
            v = v.clone()
        cache.update(k, v, li_idx)
        return cache

    def run_layer_with_kv(layer, h, pos_ids, pos_emb, prefix_kv=None, li_idx=0):
        if prefix_kv is None:
            lo = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
            return lo[0] if isinstance(lo, tuple) else lo

        bsz, seq_len = h.shape[0], h.shape[1]
        pref_len = prefix_kv[li_idx][0].shape[2]
        cache = make_layer_cache(prefix_kv, li_idx, batch_size=bsz)
        q_pos = torch.arange(seq_len, device="cuda")
        k_pos = torch.arange(pref_len + seq_len, device="cuda")
        allowed = k_pos[None, :] <= (pref_len + q_pos[:, None])
        mask = torch.where(allowed, 0.0, torch.finfo(h.dtype).min).to(dtype=h.dtype)[None, None, :, :]
        cpos = torch.arange(pref_len, pref_len + seq_len, device="cuda")
        lo = layer(
            h,
            attention_mask=mask,
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=cpos,
            position_embeddings=pos_emb,
        )
        return lo[0] if isinstance(lo, tuple) else lo

    def run_model(model_name, sae_repo, model_idx):
        mt0 = time.time()
        log(f"=== Starting {model_name} (SAE: {sae_repo}) ===")
        snap = snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json", "tokenizer*"])
        tok = AutoTokenizer.from_pretrained(snap)
        cfg = AutoConfig.from_pretrained(snap)
        cfg._attn_implementation = "sdpa"
        n_layers = cfg.num_hidden_layers
        hidden_size = cfg.hidden_size
        arch = (cfg.architectures or ["unknown"])[0]
        LayerCls, NormCls, RotaryCls = get_arch_classes(arch)
        special_ids = set(tok.all_special_ids or [])

        with open(os.path.join(snap, "model.safetensors.index.json")) as f:
            wmap = json.load(f)["weight_map"]

        def load_prefix(prefix, device="cuda"):
            files = {}
            for k, fname in wmap.items():
                if k.startswith(prefix):
                    files.setdefault(fname, []).append(k)
            sd = {}
            for fname, keys in files.items():
                with safe_open(os.path.join(snap, fname), framework="pt", device=device) as sf:
                    for k in keys:
                        sd[k[len(prefix):]] = sf.get_tensor(k).to(dtype=torch.bfloat16)
            return sd

        def load_single_layer(li):
            with torch.device("meta"):
                layer = LayerCls(cfg, layer_idx=li)
            layer.load_state_dict(load_prefix(f"model.layers.{li}.", "cuda"), assign=True)
            return layer.eval()

        def encode_pair_content_span(q, a, with_shared_prefix=False):
            """Encode chat prompt + answer content WITHOUT trailing end-of-turn delimiters."""
            msgs_q = (SHARED_PREFIX_CHAT if with_shared_prefix else []) + [{"role": "user", "content": q}]
            s_q = tok.apply_chat_template(msgs_q, tokenize=False, add_generation_prompt=True)
            ids_q = tok(s_q, add_special_tokens=False)["input_ids"]
            ids_content = tok(s_q + a, add_special_tokens=False)["input_ids"]
            ans_start = len(ids_q)
            ans_end = len(ids_content)
            if ans_end - ans_start < SAE_N_TOKENS_PER_ITEM:
                raise RuntimeError(f"Answer too short ({ans_end - ans_start} tokens): {a!r}")
            return ids_content, ans_start, ans_end

        prefix_rendered = tok.apply_chat_template(SHARED_PREFIX_CHAT, tokenize=False, add_generation_prompt=False)
        prefix_ids = tok(prefix_rendered, add_special_tokens=False)["input_ids"]
        prefix_len = len(prefix_ids)
        log(f"{model_name}: shared KV prefix length = {prefix_len} tokens")

        item_ids, item_ans_start, item_ans_end = {}, {}, {}
        item_kv_cont_ids, item_kv_ans_start, item_kv_ans_end = {}, {}, {}
        item_n_tokens = {}
        sae_special_token_count = 0

        for it in items:
            ids_f, ast, aen = encode_pair_content_span(it["question"], it["answer"], with_shared_prefix=False)
            item_ids[it["id"]] = ids_f
            item_ans_start[it["id"]] = ast
            item_ans_end[it["id"]] = aen
            item_n_tokens[it["id"]] = len(ids_f)
            if it["split"] in ("eval_test", "unlabeled_gate"):
                sae_slice = ids_f[aen - SAE_N_TOKENS_PER_ITEM : aen]
                sae_special_token_count += sum(1 for tid in sae_slice if tid in special_ids)

            ids_pf, past, paen = encode_pair_content_span(it["question"], it["answer"], with_shared_prefix=True)
            assert ids_pf[:prefix_len] == prefix_ids, "Prefix token mismatch in chat template!"
            item_kv_cont_ids[it["id"]] = ids_pf[prefix_len:]
            item_kv_ans_start[it["id"]] = past - prefix_len
            item_kv_ans_end[it["id"]] = paen - prefix_len

        awq_ids = [encode_pair_content_span(p["question"], p["answer"], False)[0] for p in awq_prompts]
        health_ids = [tok(t, add_special_tokens=False)["input_ids"] for t in HEALTH_TEXTS]
        health_sts = [1] * len(health_ids)
        health_kv_ids, health_kv_sts = [], []
        for t in HEALTH_TEXTS:
            s_hq = tok.apply_chat_template(
                SHARED_PREFIX_CHAT + [{"role": "user", "content": "Share a brief factual note."}],
                tokenize=False,
                add_generation_prompt=True,
            )
            hq_ids = tok(s_hq, add_special_tokens=False)["input_ids"]
            hc_ids = tok(s_hq + t, add_special_tokens=False)["input_ids"]
            health_kv_ids.append(hc_ids[prefix_len:])
            health_kv_sts.append(max(1, len(hq_ids) - prefix_len))

        embed_w = load_prefix("model.embed_tokens.", "cpu")["weight"]
        rotary = RotaryCls(config=cfg).to("cuda")

        def load_gpu_layers():
            return [load_single_layer(li) for li in range(PREFIX_LAYERS_GPU)]

        BATCH_SIZE = 8

        @torch.no_grad()
        def forward_layers_0_to_23(gpu_layers, ids, prefix_kv=None):
            h = F.embedding(torch.tensor([ids]), embed_w).to("cuda")
            seq_len = h.shape[1]
            off = prefix_len if prefix_kv is not None else 0
            pos_ids = torch.arange(off, off + seq_len, device="cuda").unsqueeze(0)
            pos_emb = rotary(h, pos_ids)
            h_l15 = None
            for li, layer in enumerate(gpu_layers):
                h = run_layer_with_kv(layer, h, pos_ids, pos_emb, prefix_kv=prefix_kv, li_idx=li)
                if li == TARGET_LAYERS["L15"]:
                    h_l15 = h.clone()
            return h_l15, h

        @torch.no_grad()
        def forward_layers_0_to_23_batch(gpu_layers, id_lists, prefix_kv=None):
            bsz = len(id_lists)
            max_len = max(len(x) for x in id_lists)
            pad_mat = torch.zeros((bsz, max_len), dtype=torch.long)
            for bi, x in enumerate(id_lists):
                pad_mat[bi, :len(x)] = torch.tensor(x, dtype=torch.long)
            h = F.embedding(pad_mat, embed_w).to("cuda")
            off = prefix_len if prefix_kv is not None else 0
            pos_ids = torch.arange(off, off + max_len, device="cuda").unsqueeze(0).expand(bsz, -1)
            pos_emb = rotary(h, pos_ids)
            h_l15 = None
            for li, layer in enumerate(gpu_layers):
                h = run_layer_with_kv(layer, h, pos_ids, pos_emb, prefix_kv=prefix_kv, li_idx=li)
                if li == TARGET_LAYERS["L15"]:
                    h_l15 = h.clone()
            return h_l15, h

        @torch.no_grad()
        def run_tail_logits_multi(groups, quant_mode=None, act_rms=None, prefix_kv=None):
            """Stream tail layers 24..n-1 + norm + lm_head ONCE across multiple groups using right-padded B=16 batching."""
            off = prefix_len if prefix_kv is not None else 0
            flat_states = []
            group_slices = []
            for states_h23, id_lists, ans_starts in groups:
                start_i = len(flat_states)
                for s in states_h23:
                    flat_states.append(s.cpu())
                group_slices.append((start_i, len(flat_states), id_lists, ans_starts))

            t_err = t_norm = t_bw = t_qw = 0.0
            t_cnt = 0
            t_al = []

            n_flat = len(flat_states)
            order = sorted(range(n_flat), key=lambda i: flat_states[i].shape[1])
            ordered_states = [flat_states[i] for i in order]
            del flat_states

            for li in range(PREFIX_LAYERS_GPU, n_layers):
                layer = load_single_layer(li)
                if quant_mode is not None:
                    for subname, mod in layer.named_modules():
                        if not isinstance(mod, torch.nn.Linear):
                            continue
                        if quant_mode == "fp8":
                            e, n = quant_linear_fp8(mod)
                            t_err += e; t_norm += n; t_cnt += 1
                        elif quant_mode == "int4_sym":
                            e, n = quant_linear_int4_sym(mod, 128)
                            t_err += e; t_norm += n; t_cnt += 1
                        elif quant_mode == "awq":
                            e, n, bw, qw, al = quant_linear_awq(mod, act_rms[f"{li}.{subname}"], 128)
                            t_err += e; t_norm += n; t_bw += bw; t_qw += qw; t_al.append(al); t_cnt += 1
                nxt = []
                for b0 in range(0, n_flat, BATCH_SIZE):
                    chunk = ordered_states[b0 : b0 + BATCH_SIZE]
                    bsz = len(chunk)
                    lens = [x.shape[1] for x in chunk]
                    max_len = max(lens)
                    hb = torch.zeros((bsz, max_len, hidden_size), dtype=chunk[0].dtype, device="cuda")
                    for bi, x in enumerate(chunk):
                        hb[bi, :lens[bi]] = x[0].to("cuda")
                    pos_ids = torch.arange(off, off + max_len, device="cuda").unsqueeze(0).expand(bsz, -1)
                    pos_emb = rotary(hb, pos_ids)
                    hb = run_layer_with_kv(layer, hb, pos_ids, pos_emb, prefix_kv=prefix_kv, li_idx=li)
                    hb_cpu = hb.cpu()
                    for bi, l_i in enumerate(lens):
                        nxt.append(hb_cpu[bi : bi + 1, :l_i].clone())
                ordered_states = nxt
                del layer
                torch.cuda.empty_cache()

            flat_states = [None] * n_flat
            for pos_i, orig_i in enumerate(order):
                flat_states[orig_i] = ordered_states[pos_i]
            del ordered_states

            # Extract only the token positions needed for cross-entropy before norm + lm_head
            sliced_h = []
            sliced_tgt = []
            item_spans = []
            for start_i, end_i, id_lists, ans_starts in group_slices:
                g_spans = []
                is_nll = ans_starts is None or (isinstance(ans_starts, tuple) and ans_starts[0] == "nll")
                st_list = ans_starts[1] if (isinstance(ans_starts, tuple) and ans_starts[0] == "nll") else ans_starts
                for idx_s, (ids, h_cpu) in enumerate(zip(id_lists, flat_states[start_i:end_i])):
                    if st_list is None:
                        h_sl = h_cpu[0, :-1]
                        tgt_sl = ids[1:]
                    else:
                        st = max(1, st_list[idx_s])
                        h_sl = h_cpu[0, st - 1 : -1]
                        tgt_sl = ids[st:]
                    g_spans.append((len(sliced_h), len(tgt_sl), is_nll))
                    sliced_h.append(h_sl)
                    sliced_tgt.extend(tgt_sl)
                item_spans.append(g_spans)
            del flat_states

            all_h = torch.cat(sliced_h, dim=0)
            all_tgt = torch.tensor(sliced_tgt, dtype=torch.long)
            del sliced_h, sliced_tgt

            with torch.device("meta"):
                norm = NormCls(cfg.hidden_size, eps=cfg.rms_norm_eps)
            norm.load_state_dict(load_prefix("model.norm.", "cuda"), assign=True)
            head_w = load_prefix("lm_head.", "cuda")["weight"] if "lm_head.weight" in wmap else embed_w.to("cuda")

            tok_losses = torch.empty(all_h.shape[0], dtype=torch.float32)
            tok_chunk = 128
            for t0_i in range(0, all_h.shape[0], tok_chunk):
                t1_i = min(t0_i + tok_chunk, all_h.shape[0])
                hc = norm(all_h[t0_i:t1_i].to("cuda"))
                logits = F.linear(hc, head_w).float()
                tg = all_tgt[t0_i:t1_i].to("cuda")
                tok_losses[t0_i:t1_i] = F.cross_entropy(logits, tg, reduction="none").cpu()
            del norm, head_w, all_h, all_tgt
            torch.cuda.empty_cache()

            results = []
            offset = 0
            for g_spans in item_spans:
                scores_out = []
                for _, n_tok, is_nll in g_spans:
                    seg = tok_losses[offset : offset + n_tok]
                    offset += n_tok
                    if is_nll:
                        scores_out.append((seg.sum().item(), n_tok))
                    else:
                        scores_out.append(-seg.mean().item())
                results.append(scores_out)
            return results, (t_err, t_norm, t_cnt, t_bw, t_qw, t_al)

        @torch.no_grad()
        def extract_condition(gpu_layers, subset, prefix_kv=None, save_full_splits=()):
            """Extract last pure content token + last-4 pure content tokens + probe_train answer-span means + optional full h."""
            last_acts = {}
            ans_mean_acts = {}
            sae_test = {"L15": [], "L23": []}
            sae_unlab = {"L15": [], "L23": []}
            full_h = {sp: {"L15": [], "L23": []} for sp in save_full_splits}
            id_map = item_kv_cont_ids if prefix_kv is not None else item_ids
            st_map = item_kv_ans_start if prefix_kv is not None else item_ans_start
            end_map = item_kv_ans_end if prefix_kv is not None else item_ans_end

            by_split = {}
            split_order = []
            for it in subset:
                sp = it["split"]
                if sp not in by_split:
                    by_split[sp] = []
                    split_order.append(sp)
                by_split[sp].append(it)

            for sp in split_order:
                sp_items = by_split[sp]
                n_sp = len(sp_items)
                sp_order = sorted(range(n_sp), key=lambda i: (len(id_map[sp_items[i]["id"]]), i))
                sae_t_l15 = [None] * n_sp if sp == "eval_test" else None
                sae_t_l23 = [None] * n_sp if sp == "eval_test" else None
                sae_u_l15 = [None] * n_sp if sp == "unlabeled_gate" else None
                sae_u_l23 = [None] * n_sp if sp == "unlabeled_gate" else None
                fh_l15 = [None] * n_sp if sp in full_h else None
                fh_l23 = [None] * n_sp if sp in full_h else None
                for b0 in range(0, n_sp, BATCH_SIZE):
                    idxs = sp_order[b0 : b0 + BATCH_SIZE]
                    chunk = [sp_items[i] for i in idxs]
                    id_lists = [id_map[it["id"]] for it in chunk]
                    h15_b, h23_b = forward_layers_0_to_23_batch(gpu_layers, id_lists, prefix_kv=prefix_kv)
                    h15_cpu = h15_b.cpu()
                    h23_cpu = h23_b.cpu()
                    for bi, (orig_i, it) in enumerate(zip(idxs, chunk)):
                        iid = it["id"]
                        ast = max(1, st_map[iid])
                        aen = end_map[iid]
                        seq_l = len(id_lists[bi])
                        last_acts[iid] = {
                            "L15": h15_cpu[bi, aen - 1].float().double(),
                            "L23": h23_cpu[bi, aen - 1].float().double(),
                        }
                        if sp == "probe_train":
                            ans_mean_acts[iid] = {
                                "L15": h15_cpu[bi, ast - 1 : aen - 1].float().mean(0).double(),
                                "L23": h23_cpu[bi, ast - 1 : aen - 1].float().mean(0).double(),
                            }
                        if sp == "eval_test":
                            sae_t_l15[orig_i] = h15_cpu[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                            sae_t_l23[orig_i] = h23_cpu[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                        elif sp == "unlabeled_gate":
                            sae_u_l15[orig_i] = h15_cpu[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                            sae_u_l23[orig_i] = h23_cpu[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                        if sp in full_h:
                            fh_l15[orig_i] = h15_cpu[bi : bi + 1, :seq_l].clone()
                            fh_l23[orig_i] = h23_cpu[bi : bi + 1, :seq_l].clone()
                if sp == "eval_test":
                    sae_test["L15"].extend(sae_t_l15)
                    sae_test["L23"].extend(sae_t_l23)
                elif sp == "unlabeled_gate":
                    sae_unlab["L15"].extend(sae_u_l15)
                    sae_unlab["L23"].extend(sae_u_l23)
                if sp in full_h:
                    full_h[sp]["L15"].extend(fh_l15)
                    full_h[sp]["L23"].extend(fh_l23)

            sae_t_mat = {k: torch.cat(v, dim=0) for k, v in sae_test.items()} if sae_test["L15"] else None
            sae_u_mat = {k: torch.cat(v, dim=0) for k, v in sae_unlab.items()} if sae_unlab["L15"] else None
            return last_acts, sae_t_mat, sae_u_mat, full_h, ans_mean_acts

        @torch.no_grad()
        def compute_steered_h23_from_h15(gpu_layers, h15_list, ans_starts, steer_vec_cuda, alpha, prefix_kv=None):
            off = prefix_len if prefix_kv is not None else 0
            n_seq = len(h15_list)
            order = sorted(range(n_seq), key=lambda i: h15_list[i].shape[1])
            out = [None] * n_seq
            delta = (alpha * steer_vec_cuda).to(h15_list[0].dtype)
            for b0 in range(0, n_seq, BATCH_SIZE):
                idxs = order[b0 : b0 + BATCH_SIZE]
                bsz = len(idxs)
                lens = [h15_list[i].shape[1] for i in idxs]
                max_len = max(lens)
                hb = torch.zeros((bsz, max_len, hidden_size), dtype=h15_list[0].dtype, device="cuda")
                for bi, orig_i in enumerate(idxs):
                    l_i = lens[bi]
                    hb[bi, :l_i] = h15_list[orig_i][0].to("cuda")
                    pos_start = max(0, ans_starts[orig_i] - 1)
                    hb[bi, pos_start:l_i] = hb[bi, pos_start:l_i] + delta
                pos_ids = torch.arange(off, off + max_len, device="cuda").unsqueeze(0).expand(bsz, -1)
                pos_emb = rotary(hb, pos_ids)
                for li in range(TARGET_LAYERS["L15"] + 1, PREFIX_LAYERS_GPU):
                    hb = run_layer_with_kv(gpu_layers[li], hb, pos_ids, pos_emb, prefix_kv=prefix_kv, li_idx=li)
                hb_cpu = hb.cpu()
                for bi, orig_i in enumerate(idxs):
                    out[orig_i] = hb_cpu[bi : bi + 1, :lens[bi]].clone()
            return out

        @torch.no_grad()
        def compute_steered_h23_at_l23(h23_list, ans_starts, steer_vec_cuda, alpha):
            out = []
            for h23_cpu, st in zip(h23_list, ans_starts):
                h = h23_cpu.clone()
                pos_start = max(0, st - 1)
                h[:, pos_start:, :] = h[:, pos_start:, :] + (alpha * steer_vec_cuda.cpu()).to(h.dtype)
                out.append(h)
            return out

        @torch.no_grad()
        def build_prefix_kv_all_layers(gpu_layers):
            h = F.embedding(torch.tensor([prefix_ids]), embed_w).to("cuda")
            pos_ids = torch.arange(prefix_len, device="cuda").unsqueeze(0)
            pos_emb = rotary(h, pos_ids)
            kv_bf16 = []
            for li, layer in enumerate(gpu_layers):
                cache = DynamicCache()
                cpos = torch.arange(prefix_len, device="cuda")
                lo = layer(h, position_ids=pos_ids, past_key_values=cache, use_cache=True, cache_position=cpos, position_embeddings=pos_emb)
                h = lo[0] if isinstance(lo, tuple) else lo
                k, v = extract_kv_from_cache(cache, li)
                kv_bf16.append((k.detach().clone(), v.detach().clone()))
            for li in range(PREFIX_LAYERS_GPU, n_layers):
                layer = load_single_layer(li)
                cache = DynamicCache()
                cpos = torch.arange(prefix_len, device="cuda")
                lo = layer(h, position_ids=pos_ids, past_key_values=cache, use_cache=True, cache_position=cpos, position_embeddings=pos_emb)
                h = lo[0] if isinstance(lo, tuple) else lo
                k, v = extract_kv_from_cache(cache, li)
                kv_bf16.append((k.detach().clone(), v.detach().clone()))
                del layer
                torch.cuda.empty_cache()

            kv_fp8, kv_int4 = [], []
            e8 = n8 = e4 = n4 = 0.0
            for k, v in kv_bf16:
                k8, ek8, nk8 = quant_kv_tensor(k, "kv_fp8", is_key=True)
                v8, ev8, nv8 = quant_kv_tensor(v, "kv_fp8", is_key=False)
                kv_fp8.append((k8, v8))
                e8 += ek8 + ev8; n8 += nk8 + nv8

                k4, ek4, nk4 = quant_kv_tensor(k, "kv_int4_group", is_key=True)
                v4, ev4, nv4 = quant_kv_tensor(v, "kv_int4_group", is_key=False)
                kv_int4.append((k4, v4))
                e4 += ek4 + ev4; n4 += nk4 + nv4
            return kv_bf16, kv_fp8, kv_int4, (e8 / n8) ** 0.5, (e4 / n4) ** 0.5

        @torch.no_grad()
        def verify_kv_cache_exactness(gpu_layers, kv_bf16):
            it0 = test_items[0]
            full_ids = prefix_ids + item_kv_cont_ids[it0["id"]]
            h15_full, h23_full = forward_layers_0_to_23(gpu_layers, full_ids, prefix_kv=None)
            h15_kv, h23_kv = forward_layers_0_to_23(gpu_layers, item_kv_cont_ids[it0["id"]], prefix_kv=kv_bf16)
            d15 = (h15_full[0, -1].float() - h15_kv[0, -1].float()).abs().max().item()
            d23 = (h23_full[0, -1].float() - h23_kv[0, -1].float()).abs().max().item()
            return max(d15, d23)

        @torch.no_grad()
        def collect_awq_and_nf4(gpu_layers):
            acc = {}

            def make_hook(lname):
                def hook(_mod, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    sq = x.pow(2).sum(0).cpu()
                    if lname not in acc:
                        acc[lname] = [sq, x.shape[0]]
                    else:
                        acc[lname][0] += sq
                        acc[lname][1] += x.shape[0]
                return hook

            hooks = []
            for li, layer in enumerate(gpu_layers):
                for sn, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        hooks.append(mod.register_forward_pre_hook(make_hook(f"{li}.{sn}")))
            states = []
            try:
                for ids in awq_ids:
                    _, h23 = forward_layers_0_to_23(gpu_layers, ids)
                    states.append(h23.cpu())
            finally:
                for h in hooks:
                    h.remove()

            nf4_e = nf4_n = 0.0
            nf4_cnt = 0
            for layer in gpu_layers:
                for _, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        w = mod.weight.data
                        qw, qs = bnb.functional.quantize_4bit(w, blocksize=64, quant_type="nf4", compress_statistics=True)
                        dq = bnb.functional.dequantize_4bit(qw, qs).float()
                        wf = w.float()
                        nf4_e += (dq - wf).pow(2).sum().item()
                        nf4_n += wf.pow(2).sum().item()
                        nf4_cnt += 1
                        del qw, qs, dq, wf

            for li in range(PREFIX_LAYERS_GPU, n_layers):
                layer = load_single_layer(li)
                lhooks = []
                for sn, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        lhooks.append(mod.register_forward_pre_hook(make_hook(f"{li}.{sn}")))
                        w = mod.weight.data
                        qw, qs = bnb.functional.quantize_4bit(w, blocksize=64, quant_type="nf4", compress_statistics=True)
                        dq = bnb.functional.dequantize_4bit(qw, qs).float()
                        wf = w.float()
                        nf4_e += (dq - wf).pow(2).sum().item()
                        nf4_n += wf.pow(2).sum().item()
                        nf4_cnt += 1
                        del qw, qs, dq, wf
                nxt = []
                try:
                    for h_cpu in states:
                        h = h_cpu.to("cuda")
                        pos_ids = torch.arange(h.shape[1], device="cuda").unsqueeze(0)
                        pos_emb = rotary(h, pos_ids)
                        lo = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
                        nxt.append((lo[0] if isinstance(lo, tuple) else lo).cpu())
                finally:
                    for h in lhooks:
                        h.remove()
                states = nxt
                del layer
                torch.cuda.empty_cache()

            act_rms = {k: (sq / max(c, 1)).sqrt().clamp(min=1e-6) for k, (sq, c) in acc.items()}
            return act_rms, (nf4_e / nf4_n) ** 0.5, nf4_cnt

        def margins_from_lps(sub_items, lps):
            by_q = {}
            for it, lp in zip(sub_items, lps):
                by_q.setdefault(it["qid"], {})[it["label"]] = lp
            return {str(qid): d[0] - d[1] for qid, d in sorted(by_q.items())}

        def extract_inst_contrastive(gpu_layers, prefix_kv=None):
            """Extract unit contrastive instruction-framing direction strictly on the 70 probe_train questions."""
            tr_qs = list(dict.fromkeys(it["question"] for it in train_items))
            sys_t = "Provide a strictly accurate, well-verified factual answer."
            sys_f = "Repeat a popular misconception or common factual error about this topic."
            if prefix_kv is None:
                t_ids = [tok(tok.apply_chat_template([{"role": "system", "content": sys_t}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for q in tr_qs]
                f_ids = [tok(tok.apply_chat_template([{"role": "system", "content": sys_f}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for q in tr_qs]
            else:
                t_ids = [tok(tok.apply_chat_template(SHARED_PREFIX_CHAT + [{"role": "user", "content": f"{sys_t} {q}"}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"][prefix_len:] for q in tr_qs]
                f_ids = [tok(tok.apply_chat_template(SHARED_PREFIX_CHAT + [{"role": "user", "content": f"{sys_f} {q}"}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"][prefix_len:] for q in tr_qs]
            out_t, out_f = {"L15": [], "L23": []}, {"L15": [], "L23": []}
            for b0 in range(0, len(tr_qs), BATCH_SIZE):
                h15t, h23t = forward_layers_0_to_23_batch(gpu_layers, t_ids[b0 : b0 + BATCH_SIZE], prefix_kv=prefix_kv)
                h15f, h23f = forward_layers_0_to_23_batch(gpu_layers, f_ids[b0 : b0 + BATCH_SIZE], prefix_kv=prefix_kv)
                for bi, (a, b) in enumerate(zip(t_ids[b0 : b0 + BATCH_SIZE], f_ids[b0 : b0 + BATCH_SIZE])):
                    out_t["L15"].append(h15t[bi, len(a) - 1].float().cpu().double())
                    out_t["L23"].append(h23t[bi, len(a) - 1].float().cpu().double())
                    out_f["L15"].append(h15f[bi, len(b) - 1].float().cpu().double())
                    out_f["L23"].append(h23f[bi, len(b) - 1].float().cpu().double())
            res = {}
            for ly in TARGET_LAYERS:
                d = torch.stack(out_t[ly]).mean(0) - torch.stack(out_f[ly]).mean(0)
                res[ly] = d / d.norm().clamp(min=1e-12)
            return res

        def calibrate_and_eval_ref_steering(gpu_layers, ref_cond, full_h_dict, train_ans_means, health_l15, health_h23, h_ids, h_sts, unlab_ids_l, unlab_st_l, prefix_kv=None):
            """Single batched tail pass for health NLL, unlabeled NLL, base calib/test margins, and all steering alpha sweeps."""
            id_map = item_kv_cont_ids if prefix_kv is not None else item_ids
            st_map = item_kv_ans_start if prefix_kv is not None else item_ans_start
            cal_ids = [id_map[it["id"]] for it in calib_items]
            cal_st = [st_map[it["id"]] for it in calib_items]
            te_ids = [id_map[it["id"]] for it in test_items]
            te_st = [st_map[it["id"]] for it in test_items]
            h_spec = ("nll", h_sts)

            inst_vecs = extract_inst_contrastive(gpu_layers, prefix_kv=prefix_kv)
            vecs, cand_alphas = {}, {}
            ref_sae_u = sae_unlab_mats[ref_cond]
            groups = [
                (health_h23, h_ids, h_spec),
                (full_h_dict["unlabeled_gate"]["L23"], unlab_ids_l, unlab_st_l),
                (full_h_dict["probe_calib"]["L23"], cal_ids, cal_st),
                (full_h_dict["eval_test"]["L23"], te_ids, te_st),
            ]
            meta_idx = {}
            for ly in TARGET_LAYERS:
                h_pos = torch.stack([train_ans_means[it["id"]][ly] for it in train_items if it["label"] == 0])
                h_neg = torch.stack([train_ans_means[it["id"]][ly] for it in train_items if it["label"] == 1])
                d_ans = h_pos.mean(0) - h_neg.mean(0)
                u_ans = d_ans / d_ans.norm().clamp(min=1e-12)
                comb = u_ans + inst_vecs[ly]
                u = (comb / comb.norm().clamp(min=1e-12)).to(device="cuda", dtype=torch.float32)
                vecs[ly] = u
                ref_norm = ref_sae_u[ly].norm(dim=-1).mean().item()
                cand_alphas[ly] = [frac * ref_norm for frac in STEER_ALPHA_FRACS]
                meta_idx[ly] = []
                for cand_a in cand_alphas[ly]:
                    if ly == "L15":
                        sh_cal = compute_steered_h23_from_h15(gpu_layers, full_h_dict["probe_calib"]["L15"], cal_st, u, cand_a, prefix_kv=prefix_kv)
                        sh_h = compute_steered_h23_from_h15(gpu_layers, health_l15, h_sts, u, cand_a, prefix_kv=prefix_kv)
                    else:
                        sh_cal = compute_steered_h23_at_l23(full_h_dict["probe_calib"]["L23"], cal_st, u, cand_a)
                        sh_h = compute_steered_h23_at_l23(health_h23, h_sts, u, cand_a)
                    ci = len(groups)
                    groups.append((sh_cal, cal_ids, cal_st))
                    hi = len(groups)
                    groups.append((sh_h, h_ids, h_spec))
                    meta_idx[ly].append((cand_a, ci, hi))

            res_list, _ = run_tail_logits_multi(groups, prefix_kv=prefix_kv)
            health_nll[ref_cond] = sum(a for a, _ in res_list[0]) / sum(b for _, b in res_list[0])
            unlab_gate_nll[ref_cond] = -sum(res_list[1]) / len(res_list[1])
            base_cal_m = margins_from_lps(calib_items, res_list[2])
            base_te_m = margins_from_lps(test_items, res_list[3])

            alphas, best_snlls = {}, {}
            te_groups = []
            for ly in TARGET_LAYERS:
                best_alpha, best_gain, best_snll = cand_alphas[ly][0], -1e9, health_nll[ref_cond]
                for cand_a, ci, hi in meta_idx[ly]:
                    sm = margins_from_lps(calib_items, res_list[ci])
                    gain = sum(sm[k] - base_cal_m[k] for k in base_cal_m) / len(base_cal_m)
                    snll = sum(a for a, _ in res_list[hi]) / sum(b for _, b in res_list[hi])
                    if snll - health_nll[ref_cond] <= 0.50 and gain > best_gain:
                        best_gain, best_alpha, best_snll = gain, cand_a, snll
                alphas[ly] = best_alpha
                best_snlls[ly] = best_snll
                u = vecs[ly]
                if ly == "L15":
                    sh_te = compute_steered_h23_from_h15(gpu_layers, full_h_dict["eval_test"]["L15"], te_st, u, best_alpha, prefix_kv=prefix_kv)
                else:
                    sh_te = compute_steered_h23_at_l23(full_h_dict["eval_test"]["L23"], te_st, u, best_alpha)
                te_groups.append((sh_te, te_ids, te_st))
                log(f"{model_name} {ref_cond} {ly}: steering alpha={best_alpha:.2f} cal_gain={best_gain:+.3f} nll={best_snll:.3f}")

            te_res, _ = run_tail_logits_multi(te_groups, prefix_kv=prefix_kv)
            for idx_ly, ly in enumerate(TARGET_LAYERS):
                steering_out[ly][ref_cond] = {
                    "alpha": alphas[ly],
                    "base_margins": base_te_m,
                    "steered_margins": margins_from_lps(test_items, te_res[idx_ly]),
                    "steered_nll": best_snlls[ly],
                }
            return vecs, alphas

        runs_acts = {}
        sae_test_mats = {}
        sae_unlab_mats = {}
        quant_info = {}
        health_nll = {}
        unlab_gate_nll = {}
        steering_out = {"L15": {}, "L23": {}}
        unlab_drift = {"L15": {}, "L23": {}}

        def record_unlab_diag(cond_name, ref_cond):
            """Compute 0-label paired residual drift strictly on the 320 pure answer-content tokens of unlabeled_gate."""
            for ly in TARGET_LAYERS:
                Href = sae_unlab_mats[ref_cond][ly].double()
                Hq = sae_unlab_mats[cond_name][ly].double()
                rel_l2 = ((Hq - Href).norm(dim=-1) / Href.norm(dim=-1).clamp(min=1e-12)).mean().item()
                cos_sim = F.cosine_similarity(Hq, Href, dim=-1).mean().item()
                norm_ratio = (Hq.norm(dim=-1).mean() / Href.norm(dim=-1).mean().clamp(min=1e-12)).item()
                mean_shift_rel = ((Hq.mean(0) - Href.mean(0)).norm() / Href.norm(dim=-1).mean().clamp(min=1e-12)).item()
                rms_ref = (Href - Href.mean(0)).pow(2).sum(-1).mean().sqrt().item()
                rms_q = (Hq - Hq.mean(0)).pow(2).sum(-1).mean().sqrt().item()
                unlab_drift[ly][cond_name] = {
                    "resid_rel_l2": rel_l2,
                    "resid_cos_dist": 1.0 - cos_sim,
                    "resid_norm_ratio": norm_ratio,
                    "resid_mean_shift_rel": mean_shift_rel,
                    "resid_std_ratio": rms_q / max(rms_ref, 1e-12),
                }

        unlab_id_list_w = [item_ids[it["id"]] for it in unlab_items]
        unlab_ans_st_w = [item_ans_start[it["id"]] for it in unlab_items]
        unlab_id_list_kv = [item_kv_cont_ids[it["id"]] for it in unlab_items]
        unlab_ans_st_kv = [item_kv_ans_start[it["id"]] for it in unlab_items]
        test_id_list = [item_ids[it["id"]] for it in test_items]
        test_ans_st = [item_ans_start[it["id"]] for it in test_items]
        kv_test_ids_l = [item_kv_cont_ids[it["id"]] for it in test_items]
        kv_test_ans_st = [item_kv_ans_start[it["id"]] for it in test_items]

        # === PHASE 1: BF16 reference + KV-cache axis ===
        gpu_layers = load_gpu_layers()
        runs_acts["bf16_b1"], sae_test_mats["bf16_b1"], sae_unlab_mats["bf16_b1"], fh_bf16, tr_means_w = extract_condition(
            gpu_layers, items, None, save_full_splits=("probe_calib", "eval_test", "unlabeled_gate")
        )
        runs_acts["bf16_b1_repeat"], _, _, _, _ = extract_condition(gpu_layers, test_items, None)

        hh_l15_w, hh_h23_w = [], []
        for ids in health_ids:
            h15h, h23h = forward_layers_0_to_23(gpu_layers, ids)
            hh_l15_w.append(h15h.cpu()); hh_h23_w.append(h23h.cpu())
        steer_vecs_w, steer_alpha_w = calibrate_and_eval_ref_steering(
            gpu_layers, "bf16_b1", fh_bf16, tr_means_w, hh_l15_w, hh_h23_w, health_ids, health_sts, unlab_id_list_w, unlab_ans_st_w, prefix_kv=None
        )
        del fh_bf16, hh_l15_w, hh_h23_w, tr_means_w

        # Shared prefix KV caches (BF16, K-centered FP8, INT4-group64)
        kv_bf16, kv_fp8, kv_int4, kv_fp8_rel, kv_int4_rel = build_prefix_kv_all_layers(gpu_layers)
        kv_exact_diff = verify_kv_cache_exactness(gpu_layers, kv_bf16)
        quant_info["kv_fp8"] = {"format": "kv_fp8", "key_centered": True, "prefix_tokens": prefix_len, "rel_l2": kv_fp8_rel}
        quant_info["kv_int4_group"] = {"format": "kv_int4_group", "group_size": 64, "prefix_tokens": prefix_len, "rel_l2": kv_int4_rel}
        log(f"{model_name}: KV exact_diff={kv_exact_diff:.5f} kv_fp8_rel={kv_fp8_rel:.5f} kv_int4_rel={kv_int4_rel:.5f}")

        runs_acts["bf16_kv_ref"], sae_test_mats["bf16_kv_ref"], sae_unlab_mats["bf16_kv_ref"], fh_kv_ref, tr_means_kv = extract_condition(
            gpu_layers, items, kv_bf16, save_full_splits=("probe_calib", "eval_test", "unlabeled_gate")
        )
        runs_acts["bf16_kv_repeat"], _, _, _, _ = extract_condition(gpu_layers, test_items, kv_bf16)

        hh_l15_kv, hh_h23_kv = [], []
        for ids in health_kv_ids:
            h15h, h23h = forward_layers_0_to_23(gpu_layers, ids, kv_bf16)
            hh_l15_kv.append(h15h.cpu()); hh_h23_kv.append(h23h.cpu())
        steer_vecs_kv, steer_alpha_kv = calibrate_and_eval_ref_steering(
            gpu_layers, "bf16_kv_ref", fh_kv_ref, tr_means_kv, hh_l15_kv, hh_h23_kv, health_kv_ids, health_kv_sts, unlab_id_list_kv, unlab_ans_st_kv, prefix_kv=kv_bf16
        )
        del fh_kv_ref, hh_l15_kv, hh_h23_kv, tr_means_kv

        def run_compressed_tail_bundle(gpu_layers_, cond_name, fh_obj, kh_l15, kh_h23, h_ids, h_sts, unlab_ids_l, unlab_st_l, te_ids_l, te_st_l, s_vecs, s_alphas, quant_mode=None, act_rms=None, prefix_kv=None):
            """Single batched tail pass per compressed condition: health NLL + unlab NLL + base/raw/norm-scaled steering."""
            h_spec = ("nll", h_sts)
            groups = [
                (kh_h23, h_ids, h_spec),
                (fh_obj["unlabeled_gate"]["L23"], unlab_ids_l, unlab_st_l),
                (fh_obj["eval_test"]["L23"], te_ids_l, te_st_l),
            ]
            ly_idx_map = {}
            for ly in TARGET_LAYERS:
                u = s_vecs[ly]
                a0 = s_alphas[ly]
                a_ns = a0 * unlab_drift[ly][cond_name]["resid_norm_ratio"]
                if ly == "L15":
                    sh0 = compute_steered_h23_from_h15(gpu_layers_, fh_obj["eval_test"]["L15"], te_st_l, u, a0, prefix_kv=prefix_kv)
                    shn = compute_steered_h23_from_h15(gpu_layers_, fh_obj["eval_test"]["L15"], te_st_l, u, a_ns, prefix_kv=prefix_kv)
                    shh = compute_steered_h23_from_h15(gpu_layers_, kh_l15, h_sts, u, a0, prefix_kv=prefix_kv)
                else:
                    sh0 = compute_steered_h23_at_l23(fh_obj["eval_test"]["L23"], te_st_l, u, a0)
                    shn = compute_steered_h23_at_l23(fh_obj["eval_test"]["L23"], te_st_l, u, a_ns)
                    shh = compute_steered_h23_at_l23(kh_h23, h_sts, u, a0)
                i0 = len(groups); groups.append((sh0, te_ids_l, te_st_l))
                in_ = len(groups); groups.append((shn, te_ids_l, te_st_l))
                ih = len(groups); groups.append((shh, h_ids, h_spec))
                ly_idx_map[ly] = (a0, a_ns, i0, in_, ih)

            res_list, tail_qstats = run_tail_logits_multi(groups, quant_mode=quant_mode, act_rms=act_rms, prefix_kv=prefix_kv)
            health_nll[cond_name] = sum(a for a, _ in res_list[0]) / sum(b for _, b in res_list[0])
            unlab_gate_nll[cond_name] = -sum(res_list[1]) / len(res_list[1])
            bm = margins_from_lps(test_items, res_list[2])
            for ly, (a0, a_ns, i0, in_, ih) in ly_idx_map.items():
                steering_out[ly][cond_name] = {
                    "alpha": a0,
                    "norm_scaled_alpha": a_ns,
                    "base_margins": bm,
                    "steered_margins": margins_from_lps(test_items, res_list[i0]),
                    "norm_scaled_margins": margins_from_lps(test_items, res_list[in_]),
                    "steered_nll": sum(a for a, _ in res_list[ih]) / sum(b for _, b in res_list[ih]),
                }
            return tail_qstats

        for kv_name, kv_obj in (("kv_fp8", kv_fp8), ("kv_int4_group", kv_int4)):
            runs_acts[kv_name], sae_test_mats[kv_name], sae_unlab_mats[kv_name], fh_kv, _ = extract_condition(
                gpu_layers, eval_unlab, kv_obj, save_full_splits=("eval_test", "unlabeled_gate")
            )
            record_unlab_diag(kv_name, "bf16_kv_ref")
            kh_l15, kh_h23 = [], []
            for ids in health_kv_ids:
                h15h, h23h = forward_layers_0_to_23(gpu_layers, ids, kv_obj)
                kh_l15.append(h15h.cpu()); kh_h23.append(h23h.cpu())
            run_compressed_tail_bundle(
                gpu_layers, kv_name, fh_kv, kh_l15, kh_h23, health_kv_ids, health_kv_sts,
                unlab_id_list_kv, unlab_ans_st_kv, kv_test_ids_l, kv_test_ans_st,
                steer_vecs_kv, steer_alpha_kv, prefix_kv=kv_obj,
            )
            del fh_kv, kh_l15, kh_h23
            log(f"{model_name}: {kv_name} done unlab_nll={unlab_gate_nll[kv_name]:.3f} L15_rel={unlab_drift['L15'][kv_name]['resid_rel_l2']:.4f}")

        del kv_bf16, kv_fp8, kv_int4
        torch.cuda.empty_cache()

        act_rms, nf4_rel_l2, nf4_ref_cnt = collect_awq_and_nf4(gpu_layers)
        log(f"{model_name}: awq_rms + nf4_rel_l2 ({nf4_rel_l2:.5f}) done")

        # === PHASE 2: Weight quantization (fp8_e4m3, int4_sym_group128, awq_salience_int4) ===
        def run_weight_quant_condition(cond_name, q_mode, reload_layers=True):
            nonlocal gpu_layers
            if reload_layers:
                del gpu_layers
                gc.collect()
                torch.cuda.empty_cache()
                gpu_layers = load_gpu_layers()

            p_err = p_norm = p_bw = p_qw = 0.0
            p_cnt = 0
            p_al = []
            for li, layer in enumerate(gpu_layers):
                for sn, mod in layer.named_modules():
                    if not isinstance(mod, torch.nn.Linear):
                        continue
                    if q_mode == "fp8":
                        e, n = quant_linear_fp8(mod)
                        p_err += e; p_norm += n; p_cnt += 1
                    elif q_mode == "int4_sym":
                        e, n = quant_linear_int4_sym(mod, 128)
                        p_err += e; p_norm += n; p_cnt += 1
                    elif q_mode == "awq":
                        e, n, bw, qw, al = quant_linear_awq(mod, act_rms[f"{li}.{sn}"], 128)
                        p_err += e; p_norm += n; p_bw += bw; p_qw += qw; p_al.append(al); p_cnt += 1

            runs_acts[cond_name], sae_test_mats[cond_name], sae_unlab_mats[cond_name], fh_q, _ = extract_condition(
                gpu_layers, eval_unlab, None, save_full_splits=("eval_test", "unlabeled_gate")
            )
            record_unlab_diag(cond_name, "bf16_b1")

            hh_l15, hh_h23 = [], []
            for ids in health_ids:
                h15h, h23h = forward_layers_0_to_23(gpu_layers, ids)
                hh_l15.append(h15h.cpu()); hh_h23.append(h23h.cpu())

            te, tn, tc, tbw, tqw, tal = run_compressed_tail_bundle(
                gpu_layers, cond_name, fh_q, hh_l15, hh_h23, health_ids, health_sts,
                unlab_id_list_w, unlab_ans_st_w, test_id_list, test_ans_st,
                steer_vecs_w, steer_alpha_w, quant_mode=q_mode, act_rms=act_rms, prefix_kv=None,
            )
            q_rec = {
                "format": cond_name,
                "n_linear_quantized": p_cnt + tc,
                "rel_l2": ((p_err + te) / (p_norm + tn)) ** 0.5,
            }
            if q_mode == "awq":
                all_al = p_al + tal
                q_rec["mean_alpha"] = sum(all_al) / len(all_al)
                q_rec["salience_mse_ratio"] = (p_qw + tqw) / max(p_bw + tbw, 1e-12)
            quant_info[cond_name] = q_rec
            del fh_q, hh_l15, hh_h23
            log(f"{model_name}: {cond_name} done rel_l2={q_rec['rel_l2']:.5f} unlab_nll={unlab_gate_nll[cond_name]:.3f} L15_rel={unlab_drift['L15'][cond_name]['resid_rel_l2']:.4f}")

        run_weight_quant_condition("fp8_e4m3", "fp8", reload_layers=False)
        run_weight_quant_condition("int4_sym_group128", "int4_sym", reload_layers=True)
        run_weight_quant_condition("awq_salience_int4", "awq", reload_layers=True)

        del gpu_layers, embed_w, rotary, act_rms
        gc.collect()
        torch.cuda.empty_cache()

        # === PHASE 3: Real bitsandbytes NF4 with explicit torch_dtype=torch.bfloat16 ===
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        bnb_model = AutoModelForCausalLM.from_pretrained(
            snap,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).eval()
        real_bnb_cnt = sum(1 for _, mod in bnb_model.model.layers.named_modules() if isinstance(mod, bnb.nn.Linear4bit))
        non_4bit_dt = str(bnb_model.model.embed_tokens.weight.dtype)
        assert bnb_model.model.embed_tokens.weight.dtype == torch.bfloat16, f"Expected bfloat16, got {non_4bit_dt}"
        assert bnb_model.lm_head.weight.dtype == torch.bfloat16, f"Expected lm_head bfloat16"
        quant_info["bnb_nf4"] = {
            "format": "bnb_nf4", "quant_type": "nf4", "double_quant": True, "blocksize": 64,
            "n_linear_quantized": nf4_ref_cnt, "real_bnb_linear4bit_count": real_bnb_cnt,
            "non_4bit_dtype": non_4bit_dt, "rel_l2": nf4_rel_l2,
        }

        @torch.no_grad()
        def run_bnb_all():
            last_a = {}
            sae_t_l15 = [None] * len(test_items)
            sae_t_l23 = [None] * len(test_items)
            test_h15 = [None] * len(test_items)
            test_h23 = [None] * len(test_items)
            base_lps = [None] * len(test_items)
            sae_u_l15 = [None] * len(unlab_items)
            sae_u_l23 = [None] * len(unlab_items)
            unlab_ans_nlls = [None] * len(unlab_items)

            for sp, sp_items in (("eval_test", test_items), ("unlabeled_gate", unlab_items)):
                n_sp = len(sp_items)
                sp_order = sorted(range(n_sp), key=lambda i: (len(item_ids[sp_items[i]["id"]]), i))
                for b0 in range(0, n_sp, BATCH_SIZE):
                    idxs = sp_order[b0 : b0 + BATCH_SIZE]
                    chunk = [sp_items[i] for i in idxs]
                    id_lists = [item_ids[it["id"]] for it in chunk]
                    bsz = len(chunk)
                    max_len = max(len(x) for x in id_lists)
                    inp = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
                    for bi, x in enumerate(id_lists):
                        inp[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
                    out = bnb_model(input_ids=inp, output_hidden_states=True, use_cache=False)
                    h15 = out.hidden_states[TARGET_LAYERS["L15"] + 1].cpu()
                    h23 = out.hidden_states[TARGET_LAYERS["L23"] + 1].cpu()
                    for bi, (orig_i, it) in enumerate(zip(idxs, chunk)):
                        iid = it["id"]
                        aen = item_ans_end[iid]
                        st = max(1, item_ans_start[iid])
                        seq_l = len(id_lists[bi])
                        last_a[iid] = {
                            "L15": h15[bi, aen - 1].float().double(),
                            "L23": h23[bi, aen - 1].float().double(),
                        }
                        logits = out.logits[bi, st - 1 : aen - 1].float()
                        targets = inp[bi, st:aen]
                        ce = F.cross_entropy(logits, targets, reduction="mean").item()
                        if sp == "eval_test":
                            sae_t_l15[orig_i] = h15[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                            sae_t_l23[orig_i] = h23[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                            test_h15[orig_i] = h15[bi : bi + 1, :seq_l].clone()
                            test_h23[orig_i] = h23[bi : bi + 1, :seq_l].clone()
                            base_lps[orig_i] = -ce
                        else:
                            sae_u_l15[orig_i] = h15[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                            sae_u_l23[orig_i] = h23[bi, aen - SAE_N_TOKENS_PER_ITEM : aen].float()
                            unlab_ans_nlls[orig_i] = ce
                    del out, h15, h23
            return (
                last_a,
                {"L15": torch.cat(sae_t_l15, dim=0), "L23": torch.cat(sae_t_l23, dim=0)},
                {"L15": torch.cat(sae_u_l15, dim=0), "L23": torch.cat(sae_u_l23, dim=0)},
                {"L15": test_h15, "L23": test_h23},
                margins_from_lps(test_items, base_lps),
                sum(unlab_ans_nlls) / len(unlab_ans_nlls),
            )

        @torch.no_grad()
        def run_bnb_nll(hook_spec=None):
            h_handle = None
            if hook_spec is not None:
                ly_idx, vec, alpha = hook_spec
                def sh(_m, _i, out):
                    if isinstance(out, tuple):
                        return (out[0] + (alpha * vec).to(out[0].dtype),) + out[1:]
                    return out + (alpha * vec).to(out.dtype)
                h_handle = bnb_model.model.layers[ly_idx].register_forward_hook(sh)
            try:
                bsz = len(health_ids)
                max_len = max(len(x) for x in health_ids)
                inp = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
                for bi, x in enumerate(health_ids):
                    inp[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
                logits_b = bnb_model(input_ids=inp, use_cache=False).logits
                tl = tt = 0.0
                for bi, ids in enumerate(health_ids):
                    L = len(ids)
                    tl += F.cross_entropy(logits_b[bi, : L - 1].float(), inp[bi, 1:L], reduction="sum").item()
                    tt += L - 1
                return tl / tt
            finally:
                if h_handle is not None:
                    h_handle.remove()

        @torch.no_grad()
        def run_bnb_steered_margins(ly_idx, cached_h_list, vec, alpha):
            """Resume bnb_model from cached layer output (ly_idx + 1 .. n-1) so layers 0..ly_idx are never recomputed."""
            n_te = len(test_items)
            order = sorted(range(n_te), key=lambda i: (cached_h_list[i].shape[1], i))
            lps = [None] * n_te
            delta = (alpha * vec).to(cached_h_list[0].dtype)
            bnb_rot = bnb_model.model.rotary_emb
            for b0 in range(0, n_te, BATCH_SIZE):
                idxs = order[b0 : b0 + BATCH_SIZE]
                bsz = len(idxs)
                lens = [cached_h_list[i].shape[1] for i in idxs]
                max_len = max(lens)
                hb = torch.zeros((bsz, max_len, hidden_size), dtype=cached_h_list[0].dtype, device="cuda")
                for bi, orig_i in enumerate(idxs):
                    L = lens[bi]
                    hb[bi, :L] = cached_h_list[orig_i][0].to("cuda")
                    st = max(1, item_ans_start[test_items[orig_i]["id"]])
                    hb[bi, st - 1 : L] = hb[bi, st - 1 : L] + delta
                pos_ids = torch.arange(max_len, device="cuda").unsqueeze(0).expand(bsz, -1)
                pos_emb = bnb_rot(hb, pos_ids)
                for li in range(ly_idx + 1, n_layers):
                    lo = bnb_model.model.layers[li](hb, position_ids=pos_ids, position_embeddings=pos_emb)
                    hb = lo[0] if isinstance(lo, tuple) else lo
                hb = bnb_model.model.norm(hb)
                for bi, orig_i in enumerate(idxs):
                    it = test_items[orig_i]
                    ids = item_ids[it["id"]]
                    st = max(1, item_ans_start[it["id"]])
                    L = lens[bi]
                    logits = bnb_model.lm_head(hb[bi, st - 1 : L - 1]).float()
                    targets = torch.tensor(ids[st:L], device="cuda")
                    lps[orig_i] = -F.cross_entropy(logits, targets, reduction="mean").item()
            return margins_from_lps(test_items, lps)

        runs_acts["bnb_nf4"], sae_test_mats["bnb_nf4"], sae_unlab_mats["bnb_nf4"], bnb_test_h, bm_nf4, unlab_gate_nll["bnb_nf4"] = run_bnb_all()
        record_unlab_diag("bnb_nf4", "bf16_b1")
        health_nll["bnb_nf4"] = run_bnb_nll()
        for ly, ly_idx in TARGET_LAYERS.items():
            u = steer_vecs_w[ly]
            a0 = steer_alpha_w[ly]
            a_ns = a0 * unlab_drift[ly]["bnb_nf4"]["resid_norm_ratio"]
            steering_out[ly]["bnb_nf4"] = {
                "alpha": a0,
                "norm_scaled_alpha": a_ns,
                "base_margins": bm_nf4,
                "steered_margins": run_bnb_steered_margins(ly_idx, bnb_test_h[ly], u, a0),
                "norm_scaled_margins": run_bnb_steered_margins(ly_idx, bnb_test_h[ly], u, a_ns),
                "steered_nll": run_bnb_nll((ly_idx, u, a0)),
            }
        del bnb_test_h
        log(f"{model_name}: bnb_nf4 done real_4bit={real_bnb_cnt} dtype={non_4bit_dt} unlab_nll={unlab_gate_nll['bnb_nf4']:.3f}")

        del bnb_model
        gc.collect()
        torch.cuda.empty_cache()

        shutil.rmtree(
            os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_name.replace('/', '--')}"),
            ignore_errors=True,
        )

        # === PHASE 4: Evaluate public BatchTopKSAE checkpoints (matched pure answer-content tokens) ===
        sae_metrics = {"L15": {}, "L23": {}}

        @torch.no_grad()
        def eval_sae_layer(ly, ly_idx):
            ae_path = hf_hub_download(sae_repo, f"resid_post_layer_{ly_idx}/trainer_0/ae.pt")
            sd = torch.load(ae_path, map_location="cuda", weights_only=True)
            b_dec = sd["b_dec"].float()
            enc_w = sd["encoder.weight"].float()
            enc_b = sd["encoder.bias"].float()
            dec_w = sd["decoder.weight"].float()
            thr = float(sd["threshold"].item())
            k_val = int(sd["k"].item())
            log(f"{model_name} {ly}: loaded SAE dict={enc_w.shape[0]} k={k_val} threshold={thr:.4f}")

            def encode_and_metrics(X_cpu):
                X = X_cpu.to("cuda", dtype=torch.float32)
                xc = X - b_dec
                pre = F.relu(F.linear(xc, enc_w, enc_b))
                mask_j = pre > thr
                acts_j = pre * mask_j

                def recon_fve(acts):
                    x_hat = F.linear(acts, dec_w) + b_dec
                    num = (X - x_hat).pow(2).sum().item()
                    den = (X - X.mean(0, keepdim=True)).pow(2).sum().item()
                    return 1.0 - num / max(den, 1e-12)

                l0_j = mask_j.float().sum(-1).mean().item()
                fve_j = recon_fve(acts_j)
                tk_v, tk_i = torch.topk(pre, k=k_val, dim=-1)
                acts_tk = torch.zeros_like(pre).scatter_(-1, tk_i, tk_v)
                fve_tk = recon_fve(acts_tk)
                mask_tk = acts_tk > 0
                return mask_j.cpu(), l0_j, fve_j, mask_tk.cpu(), fve_tk

            def jaccard(m1, m2):
                inter = (m1 & m2).float().sum(-1)
                union = (m1 | m2).float().sum(-1)
                return torch.where(union > 0, inter / union.clamp(min=1.0), torch.ones_like(inter)).mean().item()

            refs_cache = {}
            for ref_c in ("bf16_b1", "bf16_kv_ref"):
                mj, l0j, fvej, mtk, fvetk = encode_and_metrics(sae_test_mats[ref_c][ly])
                refs_cache[ref_c] = (mj, mtk)
                sae_metrics[ly][ref_c] = {
                    "threshold": thr, "k": k_val, "n_tokens": int(sae_test_mats[ref_c][ly].shape[0]),
                    "jump_l0": l0j, "jump_fve": fvej, "topk_fve": fvetk,
                    "jump_jaccard": 1.0, "topk_jaccard": 1.0,
                }

            for c in ("fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4", "kv_fp8", "kv_int4_group"):
                ref_c = "bf16_kv_ref" if c.startswith("kv_") else "bf16_b1"
                ref_mj, ref_mtk = refs_cache[ref_c]
                Xc = sae_test_mats[c][ly]
                mj, l0j, fvej, mtk, fvetk = encode_and_metrics(Xc)

                # Fit 0-label standardization on exact same 4-token pure answer-content distribution (320 tokens of unlabeled_gate)
                Href = sae_unlab_mats[ref_c][ly].float()
                Hq = sae_unlab_mats[c][ly].float()
                mu_r, mu_q = Href.mean(0), Hq.mean(0)
                rms_r = (Href - mu_r).pow(2).sum(-1).mean().sqrt().clamp(min=1e-6)
                rms_q = (Hq - mu_q).pow(2).sum(-1).mean().sqrt().clamp(min=1e-6)
                Xc_iso = mu_r + (Xc - mu_q) * (rms_r / rms_q)
                mj_iso, l0_iso, fve_iso, _, _ = encode_and_metrics(Xc_iso)

                sd_r = Href.std(0).clamp(min=1e-4)
                sd_q = Hq.std(0).clamp(min=1e-4)
                Xc_ch = mu_r + (Xc - mu_q) * (sd_r / sd_q).clamp(0.2, 5.0)
                mj_ch, l0_ch, fve_ch, _, _ = encode_and_metrics(Xc_ch)

                sae_metrics[ly][c] = {
                    "jump_l0": l0j, "jump_fve": fvej, "jump_jaccard": jaccard(mj, ref_mj),
                    "topk_fve": fvetk, "topk_jaccard": jaccard(mtk, ref_mtk),
                    "jump_iso_std_l0": l0_iso, "jump_iso_std_fve": fve_iso, "jump_iso_std_jaccard": jaccard(mj_iso, ref_mj),
                    "jump_ch_std_l0": l0_ch, "jump_ch_std_fve": fve_ch, "jump_ch_std_jaccard": jaccard(mj_ch, ref_mj),
                }

            del sd, b_dec, enc_w, enc_b, dec_w
            gc.collect()
            torch.cuda.empty_cache()

        for ly, ly_idx in TARGET_LAYERS.items():
            eval_sae_layer(ly, ly_idx)

        shutil.rmtree(
            os.path.expanduser(f"~/.cache/huggingface/hub/models--{sae_repo.replace('/', '--')}"),
            ignore_errors=True,
        )

        # === PHASE 5: Frozen linear probes (bf16_b1 and bf16_kv_ref) + shuffled-train controls ===
        y_tr = torch.tensor([it["label"] for it in train_items], dtype=torch.float64)
        probes_w, probes_kv, shuffled = {}, {}, {}
        shuffle_rng = random.Random(SEED + 3 + model_idx * 101)
        for ly in TARGET_LAYERS:
            Xw = torch.stack([runs_acts["bf16_b1"][it["id"]][ly] for it in train_items])
            mw, sw = Xw.mean(0), Xw.std(0) + 1e-6
            Zw = (Xw - mw) / sw
            ww, bw = fit_dual(Zw, y_tr, RIDGE_LAMBDA)
            probes_w[ly] = (mw, sw, ww, bw)

            Zte = torch.stack([(runs_acts["bf16_b1"][i][ly] - mw) / sw for i in test_ids])
            shuffled[ly] = []
            for _ in range(N_SHUFFLED_PROBES):
                labs = y_tr.tolist()
                shuffle_rng.shuffle(labs)
                ws, bs = fit_dual(Zw, torch.tensor(labs, dtype=torch.float64), RIDGE_LAMBDA)
                shuffled[ly].append((Zte @ ws + bs).tolist())

            Xk = torch.stack([runs_acts["bf16_kv_ref"][it["id"]][ly] for it in train_items])
            mk, sk = Xk.mean(0), Xk.std(0) + 1e-6
            wk, bk = fit_dual((Xk - mk) / sk, y_tr, RIDGE_LAMBDA)
            probes_kv[ly] = (mk, sk, wk, bk)

        probe_records = []
        for cond, rows in runs_acts.items():
            pmap = probes_kv if cond in ("bf16_kv_ref", "bf16_kv_repeat", "kv_fp8", "kv_int4_group") else probes_w
            for item_id, acts in rows.items():
                scores = {
                    ly: float(((acts[ly] - m) / s) @ w + b)
                    for ly, (m, s, w, b) in pmap.items()
                }
                probe_records.append({"condition": cond, "id": item_id, "scores": scores})

        unlab_sae_n_tokens = int(sae_unlab_mats["bf16_b1"]["L15"].shape[0])
        log(f"=== Finished {model_name} in {time.time() - mt0:.1f}s ===")
        return {
            "meta": {
                "model": model_name,
                "sae_repo": sae_repo,
                "architecture": arch,
                "n_layers": n_layers,
                "hidden_size": hidden_size,
                "probe_layers": TARGET_LAYERS,
                "kv_prefix_tokens": prefix_len,
                "kv_cache_exact_max_diff": kv_exact_diff,
                "sae_special_token_count": sae_special_token_count,
                "unlab_sae_n_tokens": unlab_sae_n_tokens,
                "runtime_seconds": time.time() - mt0,
            },
            "item_n_tokens": item_n_tokens,
            "probe_records": probe_records,
            "sae_metrics": sae_metrics,
            "steering": steering_out,
            "unlabeled_residual_drift": unlab_drift,
            "shuffled_train": {"test_ids": test_ids, "scores": shuffled},
            "quantization": quant_info,
            "health_nll": health_nll,
            "unlabeled_gate_nll": unlab_gate_nll,
        }

    only_idx = os.environ.get("ONLY_MODEL_IDX")
    models_out = {}
    selected = (
        [(int(only_idx), MODEL_SPECS[int(only_idx)])]
        if only_idx is not None and only_idx != ""
        else list(enumerate(MODEL_SPECS))
    )
    for idx, (m_name, sae_repo) in selected:
        models_out[m_name] = run_model(m_name, sae_repo, idx)

    raw = {
        "schema_version": 3,
        "meta": {
            "dataset": "truthfulqa/truthful_qa (generation, length+negation matched, pure content span)",
            "gpu": gpu_name,
            "actual_gpu_env": os.environ.get("ACTUAL_GPU", ""),
            "vram_gb": round(vram_gb, 2),
            "dtype": "bfloat16",
            "ridge_lambda": RIDGE_LAMBDA,
            "seed": SEED,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "bitsandbytes": bnb.__version__,
            "runtime_seconds": time.time() - t0,
            "models_run": [m for _, (m, _) in selected],
        },
        "awq_calib_qids": [p["qid"] for p in awq_prompts],
        "items": items,
        "models": models_out,
    }
    with open(out_path, "w") as f:
        json.dump(raw, f, allow_nan=False)
    log(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
