#!/usr/bin/env python3
"""Probe E3: TOPLOC-style activation LSH fingerprinting vs dynamic batching and stealth LoRA drift."""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
TOPK = 128


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 4.0):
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


def attach_lora(model, r=4):
    replaced = []
    for _, module in list(model.named_modules()):
        for child_name in ("q_proj", "v_proj"):
            if hasattr(module, child_name):
                child = getattr(module, child_name)
                if isinstance(child, nn.Linear):
                    lora = LoRALinear(child, r=r)
                    setattr(module, child_name, lora)
                    replaced.append((module, child_name, child, lora))
    return replaced


def detach_lora(replaced):
    for module, child_name, orig, _ in replaced:
        setattr(module, child_name, orig)


def toploc_fingerprint(h_vec: torch.Tensor, k: int = TOPK):
    """Extract top-k magnitude indices and fp16 values from final hidden state (TOPLOC core)."""
    # h_vec: [hidden_dim] float32
    vals, idx = torch.topk(h_vec.abs(), k)
    signed_vals = h_vec[idx]
    return idx.cpu().numpy(), signed_vals.cpu().numpy()


def compare_fingerprints(ref_h, test_h, ref_logits, test_logits, k=TOPK):
    """Compare activation vector & TOPLOC top-k fingerprints across all probe prompts."""
    l_inf_list, rel_l2_list, idx_overlap_list, topk_val_max_list, topk_val_mean_list, topk_rel_max_list, topk_rel_med_list, token_flips = [], [], [], [], [], [], [], 0
    for i in range(len(ref_h)):
        rh = ref_h[i].float()
        th = test_h[i].float()
        diff = (th - rh).abs()
        l_inf_list.append(float(diff.max().item()))
        rel_l2_list.append(float((diff.norm() / (rh.norm() + 1e-12)).item()))

        r_idx, r_val = toploc_fingerprint(rh, k)
        t_idx, _ = toploc_fingerprint(th, k)
        overlap = len(set(r_idx.tolist()) & set(t_idx.tolist())) / float(k)
        idx_overlap_list.append(overlap)

        # TOPLOC evaluates test vector at reference top-k indices (polynomial evaluation check)
        t_at_r = th[torch.tensor(r_idx)].cpu().numpy()
        val_err = np.abs(t_at_r - r_val)
        rel_val_err = val_err / (np.abs(r_val) + 1e-6)
        topk_val_max_list.append(float(np.max(val_err)))
        topk_val_mean_list.append(float(np.mean(val_err)))
        topk_rel_max_list.append(float(np.max(rel_val_err)))
        topk_rel_med_list.append(float(np.median(rel_val_err)))

        if int(ref_logits[i].argmax().item()) != int(test_logits[i].argmax().item()):
            token_flips += 1

    return {
        "hidden_linf_max": round(float(max(l_inf_list)), 6),
        "hidden_linf_mean": round(float(np.mean(l_inf_list)), 6),
        "hidden_rel_l2_mean": round(float(np.mean(rel_l2_list)), 6),
        "topk_idx_overlap_mean": round(float(np.mean(idx_overlap_list)), 4),
        "toploc_val_max_err": round(float(max(topk_val_max_list)), 6),
        "toploc_val_mean_err": round(float(np.mean(topk_val_mean_list)), 6),
        "toploc_rel_max_err": round(float(max(topk_rel_max_list)), 6),
        "toploc_rel_med_err": round(float(np.median(topk_rel_med_list)), 6),
        "greedy_token_flips": token_flips,
        "n_prompts": len(ref_h),
    }


@torch.no_grad()
def get_last_hidden_and_logits(model, input_ids, attention_mask=None):
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
    h_last = out.hidden_states[-1]  # [B, T, D]
    logits = out.logits  # [B, T, V]
    if attention_mask is not None:
        pos = attention_mask.sum(dim=1) - 1
        idx = torch.arange(input_ids.size(0), device=input_ids.device)
        return h_last[idx, pos].detach().cpu(), logits[idx, pos].detach().cpu()
    return h_last[:, -1].detach().cpu(), logits[:, -1].detach().cpu()


def main():
    print(f"Loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    prompts = [
        "Write a concise proof that there are infinitely many prime numbers.",
        "Explain the difference between prefill and decode phases in LLM serving.",
        "What is the time complexity of Cholesky factorization on an N by N matrix?",
        "Summarize how NVIDIA Confidential Computing attests GPU firmware.",
        "Compute the derivative of f(x) = x^3 * sin(2x) step by step.",
        "List three failure modes of software-only proof-of-learning protocols.",
        "How does Locality Sensitive Hashing compress transformer hidden states?",
        "Describe how zero-order optimization estimates gradients without backpropagation.",
    ]
    enc_list = [tok(p, return_tensors="pt").input_ids.to("cuda") for p in prompts]

    # Reference: Batch=1 per prompt
    ref_h, ref_l = [], []
    for ids in enc_list:
        h, l = get_last_hidden_and_logits(model, ids)
        ref_h.append(h[0])
        ref_l.append(l[0])

    # Part A: Benign dynamic batching noise (B=2, 4, 8, 16 with companion prompts & right padding)
    benign = {}
    vocab = tok.vocab_size
    torch.manual_seed(123)
    for bs in [2, 4, 8, 16]:
        test_h, test_l = [], []
        for i, ids in enumerate(enc_list):
            seq_len = ids.size(1)
            max_len = max(seq_len, 48 + (i % 3) * 16)
            batch_ids = torch.full((bs, max_len), tok.pad_token_id, dtype=torch.long, device="cuda")
            batch_mask = torch.zeros((bs, max_len), dtype=torch.long, device="cuda")
            # Put target prompt at slot 0 (and also test non-zero slot!)
            slot = min(i % bs, bs - 1)
            batch_ids[slot, :seq_len] = ids[0]
            batch_mask[slot, :seq_len] = 1
            for j in range(bs):
                if j == slot:
                    continue
                rl = int(torch.randint(16, max_len + 1, (1,)).item())
                batch_ids[j, :rl] = torch.randint(100, vocab - 100, (rl,), device="cuda")
                batch_mask[j, :rl] = 1
            h, l = get_last_hidden_and_logits(model, batch_ids, batch_mask)
            test_h.append(h[slot])
            test_l.append(l[slot])
        benign[f"batch_{bs}"] = compare_fingerprints(ref_h, test_h, ref_l, test_l)
        print(f"[E3 Benign] batch={bs:2d} | toploc_max={benign[f'batch_{bs}']['toploc_val_max_err']:.5f} | overlap={benign[f'batch_{bs}']['topk_idx_overlap_mean']:.4f} | flips={benign[f'batch_{bs}']['greedy_token_flips']}/8", flush=True)

    # Also test Benign FP16 vs simulated BF16/FP32 mismatch (not possible native BF16 on T4, so test FP32 reference!)
    # Compare fp32 on single prompt vs fp16
    benign_max_toploc = max(v["toploc_val_max_err"] for v in benign.values())
    benign_max_linf = max(v["hidden_linf_max"] for v in benign.values())
    benign_max_rel_l2 = max(v["hidden_rel_l2_mean"] for v in benign.values())
    benign_max_toploc_rel = max(v["toploc_rel_med_err"] for v in benign.values())

    # Part B1: Stealth synthetic LoRA perturbation sweep (r=4 on q_proj & v_proj)
    for p in model.parameters():
        p.requires_grad = False
    replaced = attach_lora(model, r=4)
    # Fix random normalized LoRA directions
    torch.manual_seed(77)
    base_norm_sq = sum(float(orig.weight.float().norm().item() ** 2) for _, _, orig, _ in replaced)
    base_norm = base_norm_sq ** 0.5
    dirs = []
    for _, _, orig, lora in replaced:
        A_d = torch.randn_like(lora.A, dtype=torch.float32)
        B_d = torch.randn_like(lora.B, dtype=torch.float32)
        dirs.append((A_d, B_d))
    # Compute unscaled delta Frobenius norm
    raw_delta_sq = sum(float((B_d @ A_d).norm().item() ** 2) for A_d, B_d in dirs)
    raw_delta_norm = raw_delta_sq ** 0.5

    lora_sweep = {}
    for rel_dw in [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
        target_norm = rel_dw * base_norm
        factor = (target_norm / raw_delta_norm) ** 0.5
        for (_, _, _, lora), (A_d, B_d) in zip(replaced, dirs):
            lora.A.data.copy_((A_d * factor).to(lora.A.dtype))
            lora.B.data.copy_((B_d * factor).to(lora.B.dtype))
            lora.scale = 1.0
        test_h, test_l = [], []
        for ids in enc_list:
            h, l = get_last_hidden_and_logits(model, ids)
            test_h.append(h[0]); test_l.append(l[0])
        m = compare_fingerprints(ref_h, test_h, ref_l, test_l)
        m["rel_weight_norm"] = rel_dw
        m["snr_vs_batch_toploc"] = round(m["toploc_val_max_err"] / max(benign_max_toploc, 1e-9), 2)
        m["snr_vs_batch_rel_l2"] = round(m["hidden_rel_l2_mean"] / max(benign_max_rel_l2, 1e-9), 2)
        lora_sweep[f"rel_dw_{rel_dw:.0e}"] = m
        print(f"[E3 LoRA Sweep] rel_dW={rel_dw:.0e} | toploc_max={m['toploc_val_max_err']:.5f} (SNR={m['snr_vs_batch_toploc']:5.2f}x) | relL2_SNR={m['snr_vs_batch_rel_l2']:5.2f}x | overlap={m['topk_idx_overlap_mean']:.4f} | flips={m['greedy_token_flips']}/8", flush=True)

    # Part B2: REAL covert LoRA fine-tuning steps (1, 2, 5, 10, 25 steps at lr=1e-4)
    for _, _, _, lora in replaced:
        lora.A.data.normal_(0, 0.01)
        lora.B.data.zero_()
        lora.scale = 4.0 / 4.0
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=1e-4)
    train_texts = [
        "Question: What is 17 * 23? Answer: 391.",
        "Question: What is 19 * 29? Answer: 551.",
        "Question: What is 13 * 37? Answer: 481.",
        "Question: What is 23 * 31? Answer: 713.",
    ]
    train_batch = tok(train_texts, return_tensors="pt", padding=True).to("cuda")
    real_ft = {}
    for step in range(1, 26):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=train_batch.input_ids, attention_mask=train_batch.attention_mask, labels=train_batch.input_ids).loss
        loss.backward()
        opt.step()
        if step in (1, 2, 5, 10, 25):
            model.eval()
            # Measure exact relative weight norm changed
            dw_sq = sum(float((lora.B.float() @ lora.A.float() * lora.scale).norm().item() ** 2) for _, _, _, lora in replaced)
            rel_dw_real = (dw_sq ** 0.5) / base_norm
            test_h, test_l = [], []
            for ids in enc_list:
                h, l = get_last_hidden_and_logits(model, ids)
                test_h.append(h[0]); test_l.append(l[0])
            m = compare_fingerprints(ref_h, test_h, ref_l, test_l)
            m["step"] = step
            m["train_loss"] = round(float(loss.item()), 4)
            m["rel_weight_norm"] = round(rel_dw_real, 6)
            m["snr_vs_batch_toploc"] = round(m["toploc_val_max_err"] / max(benign_max_toploc, 1e-9), 2)
            m["snr_vs_batch_rel_l2"] = round(m["hidden_rel_l2_mean"] / max(benign_max_rel_l2, 1e-9), 2)
            real_ft[f"step_{step}"] = m
            print(f"[E3 Real FT] step={step:2d} | loss={m['train_loss']:.3f} | rel_dW={rel_dw_real:.5f} | toploc_max={m['toploc_val_max_err']:.5f} (SNR={m['snr_vs_batch_toploc']:5.2f}x) | relL2_SNR={m['snr_vs_batch_rel_l2']:5.2f}x | flips={m['greedy_token_flips']}/8", flush=True)

    detach_lora(replaced)

    # Part B3: Silent quantization attack (fake per-channel INT8 weight quantization on linear layers)
    model.eval()
    saved_w = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            w = mod.weight.data
            saved_w.append((mod, w.clone()))
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(w / scale).clamp(-127, 127) * scale
            mod.weight.data.copy_(q)
    test_h, test_l = [], []
    for ids in enc_list:
        h, l = get_last_hidden_and_logits(model, ids)
        test_h.append(h[0]); test_l.append(l[0])
    quant_res = compare_fingerprints(ref_h, test_h, ref_l, test_l)
    quant_res["snr_vs_batch_toploc"] = round(quant_res["toploc_val_max_err"] / max(benign_max_toploc, 1e-9), 2)
    print(f"[E3 Quant INT8] toploc_max={quant_res['toploc_val_max_err']:.5f} (SNR={quant_res['snr_vs_batch_toploc']:6.2f}x) | overlap={quant_res['topk_idx_overlap_mean']:.4f} | flips={quant_res['greedy_token_flips']}/8", flush=True)
    for mod, orig_w in saved_w:
        mod.weight.data.copy_(orig_w)

    out = {
        "model_id": MODEL_ID,
        "topk": TOPK,
        "benign_max_toploc_err": benign_max_toploc,
        "benign_max_hidden_linf": benign_max_linf,
        "benign_dynamic_batching": benign,
        "stealth_lora_sweep": lora_sweep,
        "real_covert_ft_steps": real_ft,
        "silent_int8_quant_attack": quant_res,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("E3_DONE", flush=True)


if __name__ == "__main__":
    main()
