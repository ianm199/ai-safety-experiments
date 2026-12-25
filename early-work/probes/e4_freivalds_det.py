#!/usr/bin/env python3
"""Probe E4: Dynamic-batch greedy nondeterminism, deterministic-mode tax, and GPU Freivalds matmul verification."""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


@torch.no_grad()
def greedy_rollout_batch_test(model, tok, prompts, max_new_tokens=32):
    vocab = tok.vocab_size
    enc_list = [tok(p, return_tensors="pt").input_ids.to("cuda") for p in prompts]

    # Reference B=1
    t0 = time.perf_counter()
    refs = []
    for ids in enc_list:
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        refs.append(out[0, ids.size(1) :].tolist())
    torch.cuda.synchronize()
    ref_wall = time.perf_counter() - t0

    by_bs = {}
    torch.manual_seed(99)
    for bs in [2, 4, 8, 16]:
        divergent_prompts = 0
        first_div_positions = []
        t0 = time.perf_counter()
        for i, ids in enumerate(enc_list):
            seq_len = ids.size(1)
            max_len = max(seq_len, 40)
            # Left padding for batched generate!
            batch_ids = torch.full((bs, max_len), tok.pad_token_id, dtype=torch.long, device="cuda")
            batch_mask = torch.zeros((bs, max_len), dtype=torch.long, device="cuda")
            slot = i % bs
            batch_ids[slot, max_len - seq_len :] = ids[0]
            batch_mask[slot, max_len - seq_len :] = 1
            for j in range(bs):
                if j == slot:
                    continue
                rl = int(torch.randint(12, max_len + 1, (1,)).item())
                batch_ids[j, max_len - rl :] = torch.randint(100, vocab - 100, (rl,), device="cuda")
                batch_mask[j, max_len - rl :] = 1
            out = model.generate(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
            )
            gen = out[slot, max_len:].tolist()
            if gen != refs[i]:
                divergent_prompts += 1
                for pos, (a, b) in enumerate(zip(refs[i], gen)):
                    if a != b:
                        first_div_positions.append(pos)
                        break
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        by_bs[f"batch_{bs}"] = {
            "divergent_prompts": divergent_prompts,
            "n_prompts": len(prompts),
            "div_rate": round(divergent_prompts / len(prompts), 3),
            "mean_first_div_tok": round(float(np.mean(first_div_positions)), 1) if first_div_positions else None,
            "wall_s": round(wall, 3),
        }
    return {"ref_b1_wall_s": round(ref_wall, 3), "batches": by_bs}


@torch.no_grad()
def benchmark_freivalds(model, vocab):
    """Benchmark GPU Freivalds randomized check r^T (X W^T) == (r^T X) W^T on every linear layer."""
    # Collect all linear projections inside transformer blocks
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and "layers." in n]
    print(f"[E4] Hooking {len(linears)} linear projections for Freivalds benchmark", flush=True)

    # Test on prefill (B=4, T=128 -> M=512 rows) and decode-batch (B=16, T=1 -> M=16 rows)
    results = {}
    for regime, shape in [("prefill_b4_t128", (4, 128)), ("decode_b16_t1", (16, 1))]:
        x_in = torch.randint(100, vocab - 100, shape, device="cuda")

        # 1. Native forward pass timing (median of 10)
        for _ in range(3):
            _ = model(x_in, use_cache=False)
        torch.cuda.synchronize()
        native_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = model(x_in, use_cache=False)
            torch.cuda.synchronize()
            native_times.append((time.perf_counter() - t0) * 1000.0)
        native_ms = float(np.median(native_times))

        # 2. Freivalds check via forward hooks: check ALL layers (100%) and 10% sampled layers
        # For linear y = x @ W^T (+ b), Freivalds draws R of shape [k, M] (Rademacher +-1)
        # Left:  L = R @ (Y - b)         [k, N_out]
        # Right: R_x = R @ X;  R_x @ W^T [k, N_out]
        # Cost is O(k * (M*N_in + N_in*N_out + M*N_out)) vs O(M*N_in*N_out)!
        k_results = {}
        for k_vec in [1, 2, 4]:
            for frac, frac_name in [(1.0, "all_100pct"), (0.1, "sample_10pct")]:
                step_idx = max(1, int(round(1.0 / frac)))
                selected = set(n for idx, (n, _) in enumerate(linears) if idx % step_idx == 0)
                errs = []

                def make_hook(mod_ref, collect_err):
                    def hook(mod, inp, out):
                        X = inp[0].reshape(-1, inp[0].size(-1))
                        Y = out.reshape(-1, out.size(-1))
                        M = X.size(0)
                        # Rademacher +-1 in fp16
                        R = (torch.randint(0, 2, (k_vec, M), device=X.device, dtype=torch.int8) * 2 - 1).to(X.dtype)
                        Y_nb = Y - mod.bias if mod.bias is not None else Y
                        lhs = R @ Y_nb
                        rhs = (R @ X) @ mod.weight.t()
                        if collect_err:
                            rel = float((lhs.float() - rhs.float()).norm().item() / (lhs.float().norm().item() + 1e-12))
                            errs.append(rel)
                    return hook

                # Measure overhead (without per-layer CPU sync!)
                hooks = [m.register_forward_hook(make_hook(m, False)) for n, m in linears if n in selected]
                for _ in range(2):
                    _ = model(x_in, use_cache=False)
                torch.cuda.synchronize()
                times = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    _ = model(x_in, use_cache=False)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
                for h in hooks:
                    h.remove()

                # One pass collecting honest FP16 residual error
                hooks = [m.register_forward_hook(make_hook(m, True)) for n, m in linears if n in selected]
                _ = model(x_in, use_cache=False)
                torch.cuda.synchronize()
                for h in hooks:
                    h.remove()

                med_ms = float(np.median(times))
                overhead_pct = 100.0 * (med_ms - native_ms) / max(native_ms, 1e-6)
                key = f"k{k_vec}_{frac_name}"
                k_results[key] = {
                    "n_checked_layers": len(selected),
                    "total_ms": round(med_ms, 2),
                    "overhead_pct": round(overhead_pct, 1),
                    "honest_rel_err_max": round(float(max(errs)), 6),
                    "honest_rel_err_med": round(float(np.median(errs)), 6),
                }
                print(f"[E4 Freivalds {regime}] {key:16s} | native={native_ms:6.2f}ms -> {med_ms:6.2f}ms (+{overhead_pct:5.1f}%) | honest_err_max={max(errs):.5f}", flush=True)

        # 3. Single-layer weight-cheat detection SNR (corrupt ONE linear layer weight by rel_dw in output Y)
        target_name, target_mod = linears[len(linears) // 2]
        captured = {}
        def cap_hook(mod, inp, out):
            captured["X"] = inp[0].reshape(-1, inp[0].size(-1)).detach()
            captured["Y"] = out.reshape(-1, out.size(-1)).detach()
        h = target_mod.register_forward_hook(cap_hook)
        _ = model(x_in, use_cache=False)
        h.remove()
        X, Y = captured["X"], captured["Y"]
        W = target_mod.weight
        b = target_mod.bias
        M = X.size(0)
        torch.manual_seed(5)
        R = (torch.randint(0, 2, (2, M), device=X.device, dtype=torch.int8) * 2 - 1).to(X.dtype)
        honest_lhs = R @ (Y - b if b is not None else Y)
        honest_rhs = (R @ X) @ W.t()
        honest_err = float((honest_lhs.float() - honest_rhs.float()).norm().item() / (honest_lhs.float().norm().item() + 1e-12))

        cheat_snr = {}
        dW_dir = torch.randn_like(W)
        dW_dir = dW_dir * (W.float().norm() / dW_dir.float().norm()).to(W.dtype)
        for rel_dw in [1e-4, 1e-3, 5e-3, 1e-2, 5e-2]:
            Y_cheat = X @ (W + rel_dw * dW_dir).t()
            lhs_c = R @ Y_cheat
            err_c = float((lhs_c.float() - honest_rhs.float()).norm().item() / (honest_rhs.float().norm().item() + 1e-12))
            cheat_snr[f"dw_{rel_dw:.0e}"] = {
                "cheat_rel_err": round(err_c, 6),
                "honest_rel_err": round(honest_err, 6),
                "snr": round(err_c / max(honest_err, 1e-9), 2),
            }
        results[regime] = {
            "native_ms": round(native_ms, 2),
            "freivalds": k_results,
            "single_layer_cheat_snr_k2": cheat_snr,
        }
    return results


def main():
    print(f"Loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    prompts = [
        "Explain why floating-point addition is non-associative on GPUs:",
        "Write a Python function that computes the nth Fibonacci number iteratively:",
        "Summarize the main tradeoff between ZKML and Trusted Execution Environments:",
        "What is the capital of France and what river runs through it?",
        "Prove that the square root of 2 is irrational in four steps:",
        "Describe how KV caching reduces decode latency in transformer inference:",
        "List four differences between LoRA fine-tuning and full fine-tuning:",
        "What happens to GPU power draw during prefill versus autoregressive decode?",
    ]

    print("\n=== E4 Part A1: Standard cuBLAS Greedy Determinism ===", flush=True)
    det_std = greedy_rollout_batch_test(model, tok, prompts, max_new_tokens=32)
    print("Standard cuBLAS:", json.dumps(det_std), flush=True)

    print("\n=== E4 Part A2: Deterministic Algorithms Mode ===", flush=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    det_strict = greedy_rollout_batch_test(model, tok, prompts, max_new_tokens=32)
    det_tax_pct = round(100.0 * (det_strict["ref_b1_wall_s"] - det_std["ref_b1_wall_s"]) / max(det_std["ref_b1_wall_s"], 1e-6), 1)
    print("Deterministic mode:", json.dumps(det_strict), f"b1_tax={det_tax_pct}%", flush=True)
    torch.use_deterministic_algorithms(False)

    print("\n=== E4 Part B: GPU Freivalds Matmul Verification ===", flush=True)
    freiv = benchmark_freivalds(model, tok.vocab_size)

    out = {
        "model_id": MODEL_ID,
        "determinism_standard": det_std,
        "determinism_strict": det_strict,
        "deterministic_b1_tax_pct": det_tax_pct,
        "freivalds": freiv,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("E4_DONE", flush=True)


if __name__ == "__main__":
    main()
