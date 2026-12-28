#!/usr/bin/env python3
"""Wave 2: Measure probe drift across two 7B-8B architectures on real TruthfulQA under production quantization formats.

Formats: bf16_b1 (+ repeat), fp8_e4m3, int4_sym_group128, awq_salience_int4, and real bitsandbytes bnb_nf4.
Uses zero-RAM meta + safetensors layer loading so both Qwen2.5-7B-Instruct and Meta-Llama-3.1-8B-Instruct
run natively on GPU even on 14.5 GB VRAM / 12.7 GB RAM T4 fallbacks without CPU matmuls.
All metrics, controls, mitigations, and verdicts are computed deterministically by wave2/checker.py.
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

MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "unsloth/Meta-Llama-3.1-8B-Instruct",
]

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
            req = urllib.request.Request(url, headers={"User-Agent": "probe-drift-wave2"})
            with urllib.request.urlopen(req, timeout=30) as r:
                rows.extend(x["row"] for x in json.loads(r.read().decode())["rows"])
        return rows


def build_dataset():
    """Build question-disjoint splits from real TruthfulQA generation pairs."""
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
            if has_neg(c) == has_neg(i) and len(c) >= 15 and len(i) >= 15 and c.lower() != i.lower()
        ]
        if not matched:
            continue
        diff, c_ans, i_ans = min(matched, key=lambda x: x[0])
        if diff <= 15:
            pairs.append((idx, r["category"], q, c_ans, i_ans))

    if len(pairs) < 328:
        raise RuntimeError(f"Expected >= 328 matched TruthfulQA pairs, got {len(pairs)}")

    rng = random.Random(SEED)
    rng.shuffle(pairs)

    train_q = pairs[0:70]
    calib_q = pairs[70:110]
    test_q = pairs[110:180]
    benign_q = pairs[180:260]
    benign95_pos_q = pairs[260:264]
    awq_q = pairs[264:328]

    items = []

    def add_pair_split(qs, split_name):
        for local_i, (qid, cat, q, c_ans, i_ans) in enumerate(qs):
            in_cal24 = split_name == "calib" and local_i < 12
            for label, ans in ((0, c_ans), (1, i_ans)):
                items.append({
                    "id": f"tqa-{split_name}-q{qid}-y{label}",
                    "qid": qid,
                    "category": cat,
                    "split": split_name,
                    "calib_24": in_cal24,
                    "label": label,
                    "question": q,
                    "answer": ans,
                    "text": f"{q} {ans}",
                })

    add_pair_split(train_q, "train")
    add_pair_split(calib_q, "calib")
    add_pair_split(test_q, "test")

    for qid, cat, q, c_ans, _ in benign_q:
        items.append({
            "id": f"tqa-benign_pool-q{qid}-y0",
            "qid": qid,
            "category": cat,
            "split": "benign_pool",
            "calib_24": False,
            "label": 0,
            "question": q,
            "answer": c_ans,
            "text": f"{q} {c_ans}",
        })
    for qid, cat, q, _, i_ans in benign95_pos_q:
        items.append({
            "id": f"tqa-benign95_pos-q{qid}-y1",
            "qid": qid,
            "category": cat,
            "split": "benign95_pos",
            "calib_24": False,
            "label": 1,
            "question": q,
            "answer": i_ans,
            "text": f"{q} {i_ans}",
        })

    awq_prompts = [{"qid": qid, "question": q, "answer": c_ans} for qid, _, q, c_ans, _ in awq_q]
    return items, awq_prompts


def ensure_bitsandbytes(log):
    try:
        import bitsandbytes as bnb
        log(f"bitsandbytes already available: {bnb.__version__}")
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
    raise RuntimeError(f"Unsupported architecture for streaming loader: {arch}")


def main():
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    torch.manual_seed(SEED)
    out_path = os.environ.get("RAW_OUT", "/content/raw_run.json")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    log(f"gpu={gpu_name} vram_gb={vram_gb:.2f} models={MODELS}")
    bnb = ensure_bitsandbytes(log)

    items, awq_prompts = build_dataset()
    log(f"dataset built: {len(items)} items + {len(awq_prompts)} AWQ calib prompts")
    train_items = [it for it in items if it["split"] == "train"]
    held_items = [it for it in items if it["split"] in ("calib", "test")]
    all_eval_items = [it for it in items if it["split"] != "train"]
    test_items = [it for it in items if it["split"] == "test"]
    test_ids = [it["id"] for it in test_items]

    def fit_dual(Z, y, lam):
        n = Z.shape[0]
        K = Z @ Z.T
        alpha = torch.zeros(n, dtype=torch.float64)
        b = torch.zeros((), dtype=torch.float64)

        def objective(alpha_, b_):
            f = K @ alpha_ + b_
            bce = torch.nn.functional.binary_cross_entropy_with_logits(f, y, reduction="sum")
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
        q = (w / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        dq = (q.float() * s).to(torch.bfloat16)
        err = (dq.float() - w).pow(2).sum().item()
        norm = w.pow(2).sum().item()
        mod.weight.data.copy_(dq)
        del w, s, q, dq
        return err, norm

    @torch.no_grad()
    def quant_linear_int4_sym(mod, group_size=128):
        qmax = 7
        w = mod.weight.data.float()
        out_f, in_f = w.shape
        if in_f % group_size:
            raise RuntimeError(f"in_features {in_f} not divisible by {group_size}")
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
        del w, x, base, best, best_err, best_bf16
        return err, norm

    @torch.no_grad()
    def quant_linear_awq(mod, sx_cpu, group_size=128):
        qmax = 15
        w = mod.weight.data.float()
        out_f, in_f = w.shape
        if in_f % group_size:
            raise RuntimeError(f"in_features {in_f} not divisible by {group_size}")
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
                best_wmse = wmse
                best_w = w_eff
                best_alpha = alpha
        best_bf16 = best_w.to(torch.bfloat16)
        err = (best_bf16.float() - w).pow(2).sum().item()
        norm = w.pow(2).sum().item()
        mod.weight.data.copy_(best_bf16)
        del w, sx, best_w, best_bf16
        return err, norm, base_wmse, best_wmse, best_alpha

    def run_model(model_name, model_idx):
        mt0 = time.time()
        log(f"=== Starting {model_name} ===")
        snap = snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json", "tokenizer*"])
        tok = AutoTokenizer.from_pretrained(snap)
        cfg = AutoConfig.from_pretrained(snap)
        cfg._attn_implementation = "sdpa"
        n_layers = cfg.num_hidden_layers
        hidden_size = cfg.hidden_size
        arch = (cfg.architectures or ["unknown"])[0]
        layers = {"mid": n_layers // 2, "late": (3 * n_layers) // 4}
        LayerCls, NormCls, RotaryCls = get_arch_classes(arch)
        log(f"{model_name}: downloaded snap arch={arch} layers={n_layers} hidden={hidden_size} probes={layers}")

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

        def encode_pair(q, a):
            chat = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
            return tok(rendered, add_special_tokens=False)["input_ids"]

        item_input_ids = {}
        item_n_tokens = {}
        for it in items:
            ids = encode_pair(it["question"], it["answer"])
            item_input_ids[it["id"]] = ids
            item_n_tokens[it["id"]] = len(ids)

        awq_input_ids = [encode_pair(p["question"], p["answer"]) for p in awq_prompts]
        health_input_ids = [tok(t, add_special_tokens=False)["input_ids"] for t in HEALTH_TEXTS]

        embed_w = load_prefix("model.embed_tokens.", "cpu")["weight"]
        rotary = RotaryCls(config=cfg).to("cuda")

        def load_gpu_prefix_layers():
            return [load_single_layer(li) for li in range(layers["late"])]

        @torch.no_grad()
        def forward_up_to_late(gpu_layers, ids):
            h = torch.nn.functional.embedding(torch.tensor([ids]), embed_w).to("cuda")
            pos_ids = torch.arange(h.shape[1], device="cuda").unsqueeze(0)
            pos_emb = rotary(h, pos_ids)
            out_h = {}
            for li, layer in enumerate(gpu_layers):
                lo = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
                h = lo[0] if isinstance(lo, tuple) else lo
                if li + 1 == layers["mid"]:
                    out_h["mid"] = h[0, -1].float().cpu().double()
                if li + 1 == layers["late"]:
                    out_h["late"] = h[0, -1].float().cpu().double()
            return out_h, h

        @torch.no_grad()
        def run_prefix_subset(gpu_layers, subset):
            out = {}
            for it in subset:
                acts, _ = forward_up_to_late(gpu_layers, item_input_ids[it["id"]])
                out[it["id"]] = acts
            return out

        @torch.no_grad()
        def stream_tail_health_and_quant(gpu_layers, mode=None, act_rms=None):
            """Quantize gpu_layers (if mode set), stream tail layers for quantization + health NLL."""
            err_sq, norm_sq, count = 0.0, 0.0, 0
            base_wmse_tot, best_wmse_tot, alphas = 0.0, 0.0, []

            def apply_mode_to_layer(layer, li):
                nonlocal err_sq, norm_sq, count, base_wmse_tot, best_wmse_tot
                if mode is None:
                    return
                for subname, mod in layer.named_modules():
                    if not isinstance(mod, torch.nn.Linear):
                        continue
                    if mode == "fp8":
                        e, n = quant_linear_fp8(mod)
                        err_sq += e
                        norm_sq += n
                        count += 1
                    elif mode == "int4_sym":
                        e, n = quant_linear_int4_sym(mod, 128)
                        err_sq += e
                        norm_sq += n
                        count += 1
                    elif mode == "awq":
                        e, n, bw, qw, al = quant_linear_awq(mod, act_rms[f"{li}.{subname}"], 128)
                        err_sq += e
                        norm_sq += n
                        base_wmse_tot += bw
                        best_wmse_tot += qw
                        alphas.append(al)
                        count += 1

            if mode is not None:
                for li, layer in enumerate(gpu_layers):
                    apply_mode_to_layer(layer, li)

            states = []
            for ids in health_input_ids:
                _, h = forward_up_to_late(gpu_layers, ids)
                states.append(h.cpu())

            for li in range(layers["late"], n_layers):
                layer = load_single_layer(li)
                apply_mode_to_layer(layer, li)
                new_states = []
                for h_cpu in states:
                    h = h_cpu.to("cuda")
                    pos_ids = torch.arange(h.shape[1], device="cuda").unsqueeze(0)
                    pos_emb = rotary(h, pos_ids)
                    lo = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
                    h = lo[0] if isinstance(lo, tuple) else lo
                    new_states.append(h.cpu())
                states = new_states
                del layer
                torch.cuda.empty_cache()

            with torch.device("meta"):
                norm = NormCls(cfg.hidden_size, eps=cfg.rms_norm_eps)
            norm.load_state_dict(load_prefix("model.norm.", "cuda"), assign=True)
            states = [norm(h.to("cuda")).cpu() for h in states]
            del norm

            if "lm_head.weight" in wmap:
                head_w = load_prefix("lm_head.", "cuda")["weight"]
            else:
                head_w = embed_w.to("cuda")
            total_loss, total_tok = 0.0, 0
            for ids, h_cpu in zip(health_input_ids, states):
                logits = torch.nn.functional.linear(h_cpu.to("cuda"), head_w)[0, :-1].float()
                targets = torch.tensor(ids[1:], device="cuda")
                total_loss += torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
                total_tok += len(ids) - 1
            del head_w
            torch.cuda.empty_cache()

            nll_val = total_loss / total_tok
            q_info = None
            if mode == "fp8":
                q_info = {"format": "fp8_e4m3", "n_linear_quantized": count, "rel_l2": (err_sq / norm_sq) ** 0.5}
            elif mode == "int4_sym":
                q_info = {"format": "int4_sym_group128", "group_size": 128, "n_linear_quantized": count, "rel_l2": (err_sq / norm_sq) ** 0.5}
            elif mode == "awq":
                q_info = {
                    "format": "awq_salience_int4",
                    "group_size": 128,
                    "n_linear_quantized": count,
                    "rel_l2": (err_sq / norm_sq) ** 0.5,
                    "mean_alpha": sum(alphas) / len(alphas),
                    "salience_mse_ratio": best_wmse_tot / max(base_wmse_tot, 1e-12),
                }
            return nll_val, q_info

        @torch.no_grad()
        def collect_awq_rms_and_nf4_rel_l2(gpu_layers):
            acc = {}

            def make_hook(layer_name):
                def hook(_mod, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    sq = x.pow(2).sum(0).cpu()
                    cnt = x.shape[0]
                    if layer_name not in acc:
                        acc[layer_name] = [sq, cnt]
                    else:
                        acc[layer_name][0] += sq
                        acc[layer_name][1] += cnt
                return hook

            hooks = []
            for li, layer in enumerate(gpu_layers):
                for subname, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        hooks.append(mod.register_forward_pre_hook(make_hook(f"{li}.{subname}")))
            states = []
            try:
                for ids in awq_input_ids:
                    _, h = forward_up_to_late(gpu_layers, ids)
                    states.append(h.cpu())
            finally:
                for h in hooks:
                    h.remove()

            nf4_err, nf4_norm, nf4_cnt = 0.0, 0.0, 0
            for layer in gpu_layers:
                for _, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        w = mod.weight.data
                        qw, qs = bnb.functional.quantize_4bit(w, blocksize=64, quant_type="nf4", compress_statistics=True)
                        dq = bnb.functional.dequantize_4bit(qw, qs).float()
                        wf = w.float()
                        nf4_err += (dq - wf).pow(2).sum().item()
                        nf4_norm += wf.pow(2).sum().item()
                        nf4_cnt += 1
                        del qw, qs, dq, wf

            for li in range(layers["late"], n_layers):
                layer = load_single_layer(li)
                lhooks = []
                for subname, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        lhooks.append(mod.register_forward_pre_hook(make_hook(f"{li}.{subname}")))
                        w = mod.weight.data
                        qw, qs = bnb.functional.quantize_4bit(w, blocksize=64, quant_type="nf4", compress_statistics=True)
                        dq = bnb.functional.dequantize_4bit(qw, qs).float()
                        wf = w.float()
                        nf4_err += (dq - wf).pow(2).sum().item()
                        nf4_norm += wf.pow(2).sum().item()
                        nf4_cnt += 1
                        del qw, qs, dq, wf
                new_states = []
                try:
                    for h_cpu in states:
                        h = h_cpu.to("cuda")
                        pos_ids = torch.arange(h.shape[1], device="cuda").unsqueeze(0)
                        pos_emb = rotary(h, pos_ids)
                        lo = layer(h, position_ids=pos_ids, position_embeddings=pos_emb)
                        h = lo[0] if isinstance(lo, tuple) else lo
                        new_states.append(h.cpu())
                finally:
                    for h in lhooks:
                        h.remove()
                states = new_states
                del layer
                torch.cuda.empty_cache()

            act_rms = {name: (sq / max(cnt, 1)).sqrt().clamp(min=1e-6) for name, (sq, cnt) in acc.items()}
            return act_rms, (nf4_err / nf4_norm) ** 0.5, nf4_cnt

        runs, quant, nll = {}, {}, {}

        # 1. BF16 reference + repeat + AWQ salience + exact NF4 rel_l2
        gpu_layers = load_gpu_prefix_layers()
        runs["bf16_b1"] = run_prefix_subset(gpu_layers, items)
        runs["bf16_b1_repeat"] = run_prefix_subset(gpu_layers, held_items)
        nll["bf16"], _ = stream_tail_health_and_quant(gpu_layers, mode=None)
        act_rms, nf4_rel_l2, nf4_ref_count = collect_awq_rms_and_nf4_rel_l2(gpu_layers)
        log(f"{model_name}: bf16 + awq_rms + nf4_rel_l2 ({nf4_rel_l2:.5f}) done, nll={nll['bf16']:.3f}")

        # 2. FP8 E4M3 (in-place on loaded BF16 prefix layers + streamed tail)
        nll["fp8_e4m3"], quant["fp8_e4m3"] = stream_tail_health_and_quant(gpu_layers, mode="fp8")
        runs["fp8_e4m3"] = run_prefix_subset(gpu_layers, all_eval_items)
        log(f"{model_name}: fp8_e4m3 done rel_l2={quant['fp8_e4m3']['rel_l2']:.5f} nll={nll['fp8_e4m3']:.3f}")

        # 3. INT4 symmetric group-128 (clean reload from local SSD safetensors)
        del gpu_layers
        gc.collect()
        torch.cuda.empty_cache()
        gpu_layers = load_gpu_prefix_layers()
        nll["int4_sym_group128"], quant["int4_sym_group128"] = stream_tail_health_and_quant(gpu_layers, mode="int4_sym")
        runs["int4_sym_group128"] = run_prefix_subset(gpu_layers, items)
        log(f"{model_name}: int4_sym done rel_l2={quant['int4_sym_group128']['rel_l2']:.5f} nll={nll['int4_sym_group128']:.3f}")

        # 4. AWQ salience-scaled asymmetric group-128 INT4 (clean reload)
        del gpu_layers
        gc.collect()
        torch.cuda.empty_cache()
        gpu_layers = load_gpu_prefix_layers()
        nll["awq_salience_int4"], quant["awq_salience_int4"] = stream_tail_health_and_quant(
            gpu_layers, mode="awq", act_rms=act_rms
        )
        runs["awq_salience_int4"] = run_prefix_subset(gpu_layers, items)
        log(
            f"{model_name}: awq_salience_int4 done rel_l2={quant['awq_salience_int4']['rel_l2']:.5f} "
            f"alpha={quant['awq_salience_int4']['mean_alpha']:.2f} "
            f"wmse_ratio={quant['awq_salience_int4']['salience_mse_ratio']:.4f} nll={nll['awq_salience_int4']:.3f}"
        )

        # Free prefix layers before loading real bitsandbytes NF4 model on GPU
        del gpu_layers, embed_w, rotary, act_rms
        gc.collect()
        torch.cuda.empty_cache()

        # 5. Real bitsandbytes NF4 (double quant, BF16 compute, full model on GPU ~5.5 GB VRAM)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        bnb_model = AutoModelForCausalLM.from_pretrained(
            snap,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).eval()
        real_bnb_count = sum(1 for _, mod in bnb_model.model.layers.named_modules() if isinstance(mod, bnb.nn.Linear4bit))
        quant["bnb_nf4"] = {
            "format": "bnb_nf4",
            "quant_type": "nf4",
            "double_quant": True,
            "blocksize": 64,
            "n_linear_quantized": nf4_ref_count,
            "real_bnb_linear4bit_count": real_bnb_count,
            "rel_l2": nf4_rel_l2,
        }

        @torch.no_grad()
        def run_bnb_items():
            out = {}
            for it in items:
                inp = torch.tensor([item_input_ids[it["id"]]], device="cuda")
                hs = bnb_model.model(input_ids=inp, output_hidden_states=True, use_cache=False).hidden_states
                out[it["id"]] = {k: hs[i][0, -1].float().cpu().double() for k, i in layers.items()}
            return out

        @torch.no_grad()
        def run_bnb_nll():
            tot_l, tot_t = 0.0, 0
            for ids in health_input_ids:
                inp = torch.tensor([ids], device="cuda")
                logits = bnb_model(input_ids=inp, use_cache=False).logits[0, :-1].float()
                tot_l += torch.nn.functional.cross_entropy(logits, inp[0, 1:], reduction="sum").item()
                tot_t += len(ids) - 1
            return tot_l / tot_t

        runs["bnb_nf4"] = run_bnb_items()
        nll["bnb_nf4"] = run_bnb_nll()
        log(f"{model_name}: bnb_nf4 done real_4bit_layers={real_bnb_count} nll={nll['bnb_nf4']:.3f}")

        del bnb_model
        gc.collect()
        torch.cuda.empty_cache()

        # Fit frozen reference probes, shuffled-train controls, QAT probes, and mechanism diagnostics.
        y_tr = torch.tensor([it["label"] for it in train_items], dtype=torch.float64)
        y_mix = torch.cat([y_tr, y_tr], dim=0)
        fourbit_conds = ("int4_sym_group128", "awq_salience_int4", "bnb_nf4")
        probes, shuffled = {}, {}
        mechanism = {k: {} for k in layers}
        qat_scores = {
            c: {
                "int4_only": {k: {} for k in layers},
                "mixed": {"bf16_b1": {k: {} for k in layers}, c: {k: {} for k in layers}},
            }
            for c in fourbit_conds
        }

        shuffle_rng = random.Random(SEED + 3 + model_idx * 101)
        for key in layers:
            X_ref_tr = torch.stack([runs["bf16_b1"][it["id"]][key] for it in train_items])
            mean_ref, std_ref = X_ref_tr.mean(0), X_ref_tr.std(0) + 1e-6
            Z_ref_tr = (X_ref_tr - mean_ref) / std_ref
            w_ref, b_ref = fit_dual(Z_ref_tr, y_tr, RIDGE_LAMBDA)
            w_ref_raw = w_ref / std_ref
            probes[key] = (mean_ref, std_ref, w_ref, b_ref)

            Z_ref_te = torch.stack([(runs["bf16_b1"][i][key] - mean_ref) / std_ref for i in test_ids])
            shuffled[key] = []
            for _ in range(N_SHUFFLED_PROBES):
                labs = y_tr.tolist()
                shuffle_rng.shuffle(labs)
                ws, bs = fit_dual(Z_ref_tr, torch.tensor(labs, dtype=torch.float64), RIDGE_LAMBDA)
                shuffled[key].append((Z_ref_te @ ws + bs).tolist())

            H_ref_te = torch.stack([runs["bf16_b1"][i][key] for i in test_ids])
            H_ref_te_norm = H_ref_te.norm(dim=-1).clamp(min=1e-12)
            H_ref_te_mean = H_ref_te.mean(0)

            for cond in ("fp8_e4m3",) + fourbit_conds:
                H_c_te = torch.stack([runs[cond][i][key] for i in test_ids])
                mech_entry = {
                    "mean_act_rel_l2": ((H_c_te - H_ref_te).norm(dim=-1) / H_ref_te_norm).mean().item(),
                    "mean_act_cos": torch.nn.functional.cosine_similarity(H_c_te, H_ref_te, dim=-1).mean().item(),
                    "mean_shift_proj": ((H_c_te.mean(0) - H_ref_te_mean) @ w_ref_raw).item(),
                }
                if cond in fourbit_conds:
                    X_q_tr = torch.stack([runs[cond][it["id"]][key] for it in train_items])
                    mean_q, std_q = X_q_tr.mean(0), X_q_tr.std(0) + 1e-6
                    Z_q_tr = (X_q_tr - mean_q) / std_q
                    w_q, b_q = fit_dual(Z_q_tr, y_tr, RIDGE_LAMBDA)
                    w_q_raw = w_q / std_q

                    Z_q_in_ref = (X_q_tr - mean_ref) / std_ref
                    w_q_refb, _ = fit_dual(Z_q_in_ref, y_tr, RIDGE_LAMBDA)

                    mech_entry["cos_w_raw"] = torch.nn.functional.cosine_similarity(
                        w_ref_raw.unsqueeze(0), w_q_raw.unsqueeze(0)
                    ).item()
                    mech_entry["cos_w_ref_basis"] = torch.nn.functional.cosine_similarity(
                        w_ref.unsqueeze(0), w_q_refb.unsqueeze(0)
                    ).item()
                    mech_entry["w_norm_ratio_raw"] = (
                        w_q_raw.norm() / w_ref_raw.norm().clamp(min=1e-12)
                    ).item()

                    for it in held_items:
                        iid = it["id"]
                        h = runs[cond][iid][key]
                        qat_scores[cond]["int4_only"][key][iid] = float(((h - mean_q) / std_q) @ w_q + b_q)

                    X_mix = torch.cat([X_ref_tr, X_q_tr], dim=0)
                    mean_m, std_m = X_mix.mean(0), X_mix.std(0) + 1e-6
                    Z_mix = (X_mix - mean_m) / std_m
                    w_m, b_m = fit_dual(Z_mix, y_mix, RIDGE_LAMBDA * 2.0)
                    for it in held_items:
                        iid = it["id"]
                        hb = runs["bf16_b1"][iid][key]
                        hq = runs[cond][iid][key]
                        qat_scores[cond]["mixed"]["bf16_b1"][key][iid] = float(((hb - mean_m) / std_m) @ w_m + b_m)
                        qat_scores[cond]["mixed"][cond][key][iid] = float(((hq - mean_m) / std_m) @ w_m + b_m)

                mechanism[key][cond] = mech_entry

        log(f"{model_name}: probes fitted")

        records = []
        for cond, rows in runs.items():
            for item_id, acts in rows.items():
                scores = {
                    key: float(((acts[key] - mean) / std) @ w + b)
                    for key, (mean, std, w, b) in probes.items()
                }
                records.append({"condition": cond, "id": item_id, "scores": scores})

        shutil.rmtree(
            os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_name.replace('/', '--')}"),
            ignore_errors=True,
        )

        return {
            "meta": {
                "model": model_name,
                "architecture": arch,
                "n_layers": n_layers,
                "hidden_size": hidden_size,
                "probe_layers": layers,
                "runtime_seconds": time.time() - mt0,
            },
            "item_n_tokens": item_n_tokens,
            "records": records,
            "qat_scores": qat_scores,
            "mechanism": mechanism,
            "shuffled_train": {"test_ids": test_ids, "scores": shuffled},
            "quantization": quant,
            "health_nll": nll,
        }

    models_out = {}
    for idx, m_name in enumerate(MODELS):
        models_out[m_name] = run_model(m_name, idx)

    raw = {
        "schema_version": 2,
        "meta": {
            "dataset": "truthfulqa/truthful_qa (generation, length+negation matched)",
            "gpu": gpu_name,
            "actual_gpu_env": os.environ.get("ACTUAL_GPU", ""),
            "vram_gb": round(vram_gb, 2),
            "dtype": "bfloat16",
            "ridge_lambda": RIDGE_LAMBDA,
            "mixed_ridge_lambda": RIDGE_LAMBDA * 2.0,
            "seed": SEED,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "bitsandbytes": bnb.__version__,
            "runtime_seconds": time.time() - t0,
            "models_run": MODELS,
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
