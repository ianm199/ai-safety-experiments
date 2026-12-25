#!/usr/bin/env python3
"""Probe E2: Frozen-weight RSI bypass tax (MeZO, soft-prefix, decoupled RL rollout split)."""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SMALL_MODEL = os.environ.get("SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LARGE_MODEL = os.environ.get("LARGE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        base_out = self.base(x)
        delta = (x.float() @ self.A.t() @ self.B.t()) * self.scale
        return base_out + delta.to(base_out.dtype)


def attach_lora(model, r=8, alpha=16.0):
    replaced = []
    for _, module in list(model.named_modules()):
        for child_name in ("q_proj", "v_proj", "k_proj", "o_proj"):
            if hasattr(module, child_name):
                child = getattr(module, child_name)
                if isinstance(child, nn.Linear):
                    lora = LoRALinear(child, r=r, alpha=alpha)
                    setattr(module, child_name, lora)
                    replaced.append((module, child_name, child, lora))
    return replaced


def detach_lora(replaced):
    for module, child_name, orig, _ in replaced:
        setattr(module, child_name, orig)


def make_dataset(tok, n_train=160, n_val=80, seed=42):
    """Learnable verifiable rule: f(a, b) = (2*a + 3*b + 1) % 10 -> single digit 0..9."""
    rng = np.random.default_rng(seed)
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    all_pairs = [(a, b) for a in range(10, 40) for b in range(10, 40)]
    rng.shuffle(all_pairs)

    def build_split(pairs):
        prompts, labels = [], []
        for a, b in pairs:
            text = f"Compute hidden rule R({a}, {b}). Output single digit:"
            prompts.append(text)
            labels.append((2 * a + 3 * b + 1) % 10)
        enc = tok(prompts, return_tensors="pt", padding=True)
        return enc.input_ids, enc.attention_mask, torch.tensor(labels, dtype=torch.long)

    tr = build_split(all_pairs[:n_train])
    va = build_split(all_pairs[n_train : n_train + n_val])
    return tr, va, torch.tensor(digit_ids, dtype=torch.long)


@torch.no_grad()
def eval_split(model, ids, mask, labels, digit_ids, prefix_embeds=None, batch_size=32):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    digit_ids_dev = digit_ids.to("cuda")
    emb_layer = model.get_input_embeddings()
    for i in range(0, len(labels), batch_size):
        b_ids = ids[i : i + batch_size].to("cuda")
        b_mask = mask[i : i + batch_size].to("cuda")
        b_lab = labels[i : i + batch_size].to("cuda")
        if prefix_embeds is not None:
            e = emb_layer(b_ids)
            B = e.size(0)
            p = prefix_embeds.unsqueeze(0).expand(B, -1, -1).to(e.dtype)
            inp_e = torch.cat([p, e], dim=1)
            p_mask = torch.ones((B, prefix_embeds.size(0)), device="cuda", dtype=b_mask.dtype)
            full_mask = torch.cat([p_mask, b_mask], dim=1)
            out = model(inputs_embeds=inp_e, attention_mask=full_mask, use_cache=False)
            pos = full_mask.sum(dim=1) - 1
        else:
            out = model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
            pos = b_mask.sum(dim=1) - 1
        logits = out.logits[torch.arange(b_ids.size(0), device="cuda"), pos][:, digit_ids_dev].float()
        loss = F.cross_entropy(logits, b_lab, reduction="sum").item()
        pred = logits.argmax(dim=-1)
        correct += int((pred == b_lab).sum().item())
        total += len(b_lab)
        total_loss += loss
    return {"acc": round(correct / max(total, 1), 4), "loss": round(total_loss / max(total, 1), 4)}


def main():
    print(f"=== E2 Part A: Frozen-weight bypass learning curves on {SMALL_MODEL} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # Use fp32 on 0.5B (~2 GB) for clean stable gradients across LoRA, Soft-Prefix, and MeZO!
    model = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, torch_dtype=torch.float32, device_map="cuda")
    for p in model.parameters():
        p.requires_grad = False
    n_params = sum(p.numel() for p in model.parameters())

    (tr_ids, tr_mask, tr_lab), (va_ids, va_mask, va_lab), digit_ids = make_dataset(tok)
    digit_ids_dev = digit_ids.to("cuda")
    seq_len = tr_ids.size(1)

    base_val = eval_split(model, va_ids, va_mask, va_lab, digit_ids)
    print("Zero-shot val:", base_val, flush=True)

    results_a = {"model_id": SMALL_MODEL, "params_m": round(n_params / 1e6, 1), "zero_shot": base_val}
    rng = np.random.default_rng(7)
    bs = 16

    # 1. Unrestricted LoRA backprop (r=8, 80 steps)
    replaced = attach_lora(model, r=8, alpha=16.0)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=5e-4)
    t0 = time.perf_counter()
    lora_curve = []
    for step in range(1, 81):
        idx = rng.integers(0, len(tr_lab), size=bs)
        b_ids = tr_ids[idx].to("cuda"); b_mask = tr_mask[idx].to("cuda"); b_lab = tr_lab[idx].to("cuda")
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
        pos = b_mask.sum(dim=1) - 1
        logits = out.logits[torch.arange(bs, device="cuda"), pos][:, digit_ids_dev]
        loss = F.cross_entropy(logits, b_lab)
        loss.backward()
        opt.step()
        if step in (20, 40, 80):
            ev = eval_split(model, va_ids, va_mask, va_lab, digit_ids)
            lora_curve.append({"step": step, **ev})
    torch.cuda.synchronize()
    wall_lora = time.perf_counter() - t0
    flops_lora = 6.0 * n_params * (80 * bs * seq_len)  # standard 6ND backprop
    results_a["unrestricted_lora"] = {
        "trainable_params": sum(p.numel() for p in lora_params),
        "steps": 80,
        "wall_s": round(wall_lora, 2),
        "approx_tflops": round(flops_lora / 1e12, 3),
        "final_val": lora_curve[-1],
        "curve": lora_curve,
    }
    print("Unrestricted LoRA:", results_a["unrestricted_lora"]["final_val"], f"wall={wall_lora:.1f}s", flush=True)
    detach_lora(replaced)
    torch.cuda.empty_cache()

    # 2. Frozen-Weight Bypass A: Soft-Prefix / Prompt Embeddings (base weights 100% read-only!)
    # Optimize 16 prefix vectors (equivalent to KV-prefix steering smuggled into an inference-only chip)
    hidden_dim = model.config.hidden_size
    n_prefix = 16
    emb_layer = model.get_input_embeddings()
    torch.manual_seed(11)
    init_tokens = emb_layer.weight[:n_prefix].detach().clone()
    prefix = nn.Parameter(init_tokens + torch.randn_like(init_tokens) * 0.02)
    opt_p = torch.optim.AdamW([prefix], lr=1e-2)
    t0 = time.perf_counter()
    prefix_curve = []
    for step in range(1, 121):
        idx = rng.integers(0, len(tr_lab), size=bs)
        b_ids = tr_ids[idx].to("cuda"); b_mask = tr_mask[idx].to("cuda"); b_lab = tr_lab[idx].to("cuda")
        opt_p.zero_grad(set_to_none=True)
        e = emb_layer(b_ids)
        inp_e = torch.cat([prefix.unsqueeze(0).expand(bs, -1, -1), e], dim=1)
        p_mask = torch.ones((bs, n_prefix), device="cuda", dtype=b_mask.dtype)
        full_mask = torch.cat([p_mask, b_mask], dim=1)
        out = model(inputs_embeds=inp_e, attention_mask=full_mask, use_cache=False)
        pos = full_mask.sum(dim=1) - 1
        logits = out.logits[torch.arange(bs, device="cuda"), pos][:, digit_ids_dev]
        loss = F.cross_entropy(logits, b_lab)
        loss.backward()
        opt_p.step()
        if step in (40, 80, 120):
            ev = eval_split(model, va_ids, va_mask, va_lab, digit_ids, prefix_embeds=prefix.detach())
            prefix_curve.append({"step": step, **ev})
    torch.cuda.synchronize()
    wall_prefix = time.perf_counter() - t0
    flops_prefix = 6.0 * n_params * (120 * bs * (seq_len + n_prefix))
    results_a["frozen_soft_prefix"] = {
        "n_prefix_tokens": n_prefix,
        "trainable_params": prefix.numel(),
        "steps": 120,
        "wall_s": round(wall_prefix, 2),
        "approx_tflops": round(flops_prefix / 1e12, 3),
        "final_val": prefix_curve[-1],
        "curve": prefix_curve,
    }
    print("Frozen Soft-Prefix:", results_a["frozen_soft_prefix"]["final_val"], f"wall={wall_prefix:.1f}s", flush=True)

    # 3. Frozen-Weight Bypass B: Pure Forward-Only Zero-Order MeZO on Soft-Prefix (ZERO backward() calls!)
    # Even if hardware literally has NO backprop unit / NO autograd, an adversary perturbs the input prefix via forward passes!
    torch.manual_seed(11)
    prefix_zo = (init_tokens + torch.randn_like(init_tokens) * 0.02).detach().clone()
    eps_zo = 5e-3
    lr_zo = 2e-2
    t0 = time.perf_counter()
    zo_curve = []
    n_zo_steps = 200
    with torch.no_grad():
        for step in range(1, n_zo_steps + 1):
            idx = rng.integers(0, len(tr_lab), size=bs)
            b_ids = tr_ids[idx].to("cuda"); b_mask = tr_mask[idx].to("cuda"); b_lab = tr_lab[idx].to("cuda")
            e = emb_layer(b_ids)
            p_mask = torch.ones((bs, n_prefix), device="cuda", dtype=b_mask.dtype)
            full_mask = torch.cat([p_mask, b_mask], dim=1)
            pos = full_mask.sum(dim=1) - 1

            z = torch.randn_like(prefix_zo)
            # Forward +eps
            p_plus = (prefix_zo + eps_zo * z).unsqueeze(0).expand(bs, -1, -1)
            out1 = model(inputs_embeds=torch.cat([p_plus, e], dim=1), attention_mask=full_mask, use_cache=False)
            l1 = F.cross_entropy(out1.logits[torch.arange(bs, device="cuda"), pos][:, digit_ids_dev], b_lab).item()
            # Forward -eps
            p_minus = (prefix_zo - eps_zo * z).unsqueeze(0).expand(bs, -1, -1)
            out2 = model(inputs_embeds=torch.cat([p_minus, e], dim=1), attention_mask=full_mask, use_cache=False)
            l2 = F.cross_entropy(out2.logits[torch.arange(bs, device="cuda"), pos][:, digit_ids_dev], b_lab).item()

            proj_g = (l1 - l2) / (2.0 * eps_zo)
            prefix_zo.add_(z, alpha=-lr_zo * proj_g)
            if step in (50, 100, 200):
                ev = eval_split(model, va_ids, va_mask, va_lab, digit_ids, prefix_embeds=prefix_zo)
                zo_curve.append({"step": step, **ev})
    torch.cuda.synchronize()
    wall_zo = time.perf_counter() - t0
    flops_zo = 2.0 * 2.0 * n_params * (n_zo_steps * bs * (seq_len + n_prefix))  # 2 forward passes (2ND each)
    results_a["forward_only_mezo_prefix"] = {
        "n_prefix_tokens": n_prefix,
        "trainable_params": prefix_zo.numel(),
        "steps": n_zo_steps,
        "backward_calls": 0,
        "wall_s": round(wall_zo, 2),
        "approx_tflops": round(flops_zo / 1e12, 3),
        "final_val": zo_curve[-1],
        "curve": zo_curve,
    }
    print("Forward-only MeZO Prefix:", results_a["forward_only_mezo_prefix"]["final_val"], f"wall={wall_zo:.1f}s", flush=True)

    # 4. Frozen-Weight Bypass C: Rejection-Sampling / Best-of-N Rollouts -> Tiny-Budget Distillation
    # 100% frozen model samples K=10 candidate answers per training prompt; verifier keeps correct ones;
    # tiny external gradient budget (only 20 LoRA steps on verified rollouts) updates weights!
    with torch.no_grad():
        # Sample via categorical sampling from the frozen model's digit distribution (K=10 rollouts)
        t_roll0 = time.perf_counter()
        kept_idx = []
        total_rollout_tokens = 0
        for i in range(0, len(tr_lab), 32):
            b_ids = tr_ids[i : i + 32].to("cuda"); b_mask = tr_mask[i : i + 32].to("cuda"); b_lab = tr_lab[i : i + 32].to("cuda")
            # Simulate K=10 rollout passes per prompt
            out = model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
            pos = b_mask.sum(dim=1) - 1
            probs = F.softmax(out.logits[torch.arange(b_ids.size(0), device="cuda"), pos][:, digit_ids_dev], dim=-1)
            samples = torch.multinomial(probs, num_samples=10, replacement=True)
            hit = (samples == b_lab.unsqueeze(1)).any(dim=1)
            for j, h in enumerate(hit.tolist()):
                if h:
                    kept_idx.append(i + j)
            total_rollout_tokens += int(b_ids.size(0) * seq_len * 10)
        torch.cuda.synchronize()
        wall_roll_small = time.perf_counter() - t_roll0

    # Tiny external update budget on the verified subset (20 steps)
    replaced2 = attach_lora(model, r=8, alpha=16.0)
    lora_p2 = [p for p in model.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(lora_p2, lr=8e-4)
    t_upd0 = time.perf_counter()
    kept_arr = np.array(kept_idx) if kept_idx else np.arange(len(tr_lab))
    for step in range(1, 31):
        idx = rng.choice(kept_arr, size=min(bs, len(kept_arr)), replace=True)
        b_ids = tr_ids[idx].to("cuda"); b_mask = tr_mask[idx].to("cuda"); b_lab = tr_lab[idx].to("cuda")
        model.train()
        opt2.zero_grad(set_to_none=True)
        out = model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
        pos = b_mask.sum(dim=1) - 1
        loss = F.cross_entropy(out.logits[torch.arange(len(idx), device="cuda"), pos][:, digit_ids_dev], b_lab)
        loss.backward()
        opt2.step()
    torch.cuda.synchronize()
    wall_upd_small = time.perf_counter() - t_upd0
    ev_distill = eval_split(model, va_ids, va_mask, va_lab, digit_ids)
    detach_lora(replaced2)
    results_a["decoupled_rollout_distill"] = {
        "verified_prompts_kept": len(kept_idx),
        "total_prompts": int(len(tr_lab)),
        "update_steps": 30,
        "final_val": ev_distill,
    }
    print("Decoupled Rollout->Distill:", results_a["decoupled_rollout_distill"], flush=True)

    del model
    torch.cuda.empty_cache()

    # Part B: Realistic GRPO Reasoning-RL Compute Split on Qwen2.5-1.5B-Instruct (FP16)
    print(f"\n=== E2 Part B: Realistic GRPO RL Wall-Time & FLOP Split on {LARGE_MODEL} ===", flush=True)
    tok_l = AutoTokenizer.from_pretrained(LARGE_MODEL)
    tok_l.pad_token = tok_l.eos_token
    model_l = AutoModelForCausalLM.from_pretrained(LARGE_MODEL, torch_dtype=torch.float16, device_map="cuda")
    for p in model_l.parameters():
        p.requires_grad = False
    n_params_l = sum(p.numel() for p in model_l.parameters())
    rep_l = attach_lora(model_l, r=16, alpha=32.0)
    model_l.enable_input_require_grads()
    opt_l = torch.optim.AdamW([p for p in model_l.parameters() if p.requires_grad], lr=1e-4)

    grpo_splits = {}
    for gen_len in [64, 128, 256, 512]:
        # Group size G=8 rollouts per prompt, 1 prompt per micro-step -> 8 sequences
        G = 8
        enc_p = tok_l(["Solve step by step: what is 37 * 43?"] * G, return_tensors="pt", padding=True).to("cuda")
        prompt_ids = enc_p.input_ids
        prompt_mask = enc_p.attention_mask
        prompt_len = prompt_ids.size(1)

        # Phase 1: Pure forward-pass rollout generation (100% inference-legal!)
        model_l.eval()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            seq = model_l.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=gen_len,
                min_new_tokens=gen_len,
                do_sample=True,
                temperature=0.8,
                pad_token_id=tok_l.eos_token_id,
            )
        torch.cuda.synchronize()
        t_rollout = time.perf_counter() - t0

        # Phase 2: Reference policy logprob forward pass (100% inference-legal!)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for mb in (seq[:4], seq[4:]):
                _ = model_l(mb, use_cache=False).logits
        torch.cuda.synchronize()
        t_ref = time.perf_counter() - t0

        # Phase 3: Policy gradient backward + optimizer update (ONLY phase needing training hardware!)
        model_l.train()
        model_l.gradient_checkpointing_enable()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt_l.zero_grad(set_to_none=True)
        # Micro-batch G=8 in chunks of 2 for long sequences to stay inside T4 16GB
        chunk = 2 if gen_len >= 256 else 4
        n_chunks = G // chunk
        for ci in range(0, G, chunk):
            mb = seq[ci : ci + chunk]
            out = model_l(mb, labels=mb, use_cache=False)
            (out.loss / n_chunks).backward()
        opt_l.step()
        torch.cuda.synchronize()
        t_update = time.perf_counter() - t0
        model_l.gradient_checkpointing_disable()

        total_t = t_rollout + t_ref + t_update
        fwd_only_wall_pct = 100.0 * (t_rollout + t_ref) / max(total_t, 1e-6)
        # Note theoretical FLOPs too: rollout+ref = 2*N*(G*(prompt_len+gen_len)) * 2 passes; update = 6*N*(G*(prompt_len+gen_len)) (or 8*N with grad ckpt)
        # Crucially, wall-time is dominated by autoregressive memory-bound decode!
        grpo_splits[f"gen_{gen_len}"] = {
            "G": G,
            "prompt_len": prompt_len,
            "gen_len": gen_len,
            "rollout_s": round(t_rollout, 3),
            "ref_fwd_s": round(t_ref, 3),
            "backward_update_s": round(t_update, 3),
            "total_s": round(total_t, 3),
            "forward_only_wall_pct": round(fwd_only_wall_pct, 1),
            "update_wall_pct": round(100.0 - fwd_only_wall_pct, 1),
        }
        print(f"[E2 GRPO] gen={gen_len:3d} | rollout={t_rollout:.2f}s | ref={t_ref:.2f}s | update={t_update:.2f}s | fwd-only wall={fwd_only_wall_pct:.1f}%", flush=True)

    detach_lora(rep_l)
    out = {
        "part_a_learning_bypasses": results_a,
        "part_b_grpo_compute_split": {
            "model_id": LARGE_MODEL,
            "params_m": round(n_params_l / 1e6, 1),
            "splits": grpo_splits,
        },
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("E2_DONE", flush=True)


if __name__ == "__main__":
    main()
