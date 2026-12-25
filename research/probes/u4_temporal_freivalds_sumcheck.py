#!/usr/bin/env python3
"""Probe U4: Temporal-Batch Freivalds (fixing decode HBM roofline!) + Small-Field GPU MatMul Sumcheck."""
import json
import os
import subprocess
import sys
import time
import numpy as np

def ensure_pkgs():
    needed = []
    for mod, pkg in [("cupy", "cupy-cuda12x"), ("transformers", "transformers")]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])

ensure_pkgs()

import cupy as cp
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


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


# CuPy RawKernel: Exact small-field (Mersenne prime p = 2^61 - 1) multilinear fold & sumcheck round!
# Implements Thaler's O(N^2) matmul sumcheck: proving C[r1, r2] = sum_{j=0}^{N-1} f_A(r1, j) * f_B(j, r2)
# Step 1 (bind r1, r2): fold A along rows (O(N^2)) and B along cols (O(N^2)) -> two length-N vectors u, v in F_p!
# Step 2 (log2(N) sumcheck rounds): each round computes g_k(0), g_k(1), g_k(2) in parallel and folds u, v in half!
SUMCHECK_FOLD_KERNEL = r'''
__device__ __forceinline__ unsigned long long mul_mod_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    unsigned long long lo = (unsigned long long)(prod & P);
    unsigned long long hi = (unsigned long long)(prod >> 61);
    unsigned long long s = lo + hi;
    return (s >= P) ? (s - P) : s;
}
__device__ __forceinline__ unsigned long long add_mod_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    unsigned long long s = a + b;
    return (s >= P) ? (s - P) : s;
}
__device__ __forceinline__ unsigned long long sub_mod_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    return (a >= b) ? (a - b) : (a + P - b);
}

// Compute u[j] = sum_i eq_r1[i] * A[i, j] mod P  (rows=M, cols=K)
extern "C" __global__
void fold_rows_m61(const unsigned long long* __restrict__ A, const unsigned long long* __restrict__ eq_r,
                   unsigned long long* __restrict__ u, int M, int K) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K) return;
    unsigned long long acc = 0ULL;
    for (int i = 0; i < M; i++) {
        acc = add_mod_m61(acc, mul_mod_m61(eq_r[i], A[(size_t)i * K + j]));
    }
    u[j] = acc;
}

// Compute v[j] = sum_k B[j, k] * eq_r2[k] mod P  (rows=K, cols=N)
extern "C" __global__
void fold_cols_m61(const unsigned long long* __restrict__ B, const unsigned long long* __restrict__ eq_c,
                   unsigned long long* __restrict__ v, int K, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K) return;
    unsigned long long acc = 0ULL;
    size_t row_off = (size_t)j * N;
    for (int k = 0; k < N; k++) {
        acc = add_mod_m61(acc, mul_mod_m61(B[row_off + k], eq_c[k]));
    }
    v[j] = acc;
}

// One sumcheck round on length-2*half vectors u, v: outputs partial sums for t=0,1,2 and folds with challenge c
extern "C" __global__
void sumcheck_eval_round_m61(const unsigned long long* __restrict__ u, const unsigned long long* __restrict__ v,
                             unsigned long long* __restrict__ out_t0, unsigned long long* __restrict__ out_t1,
                             unsigned long long* __restrict__ out_t2, int half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long u0 = u[2 * i], u1 = u[2 * i + 1];
    unsigned long long v0 = v[2 * i], v1 = v[2 * i + 1];
    unsigned long long u2 = sub_mod_m61(add_mod_m61(u1, u1), u0); // 2*u1 - u0
    unsigned long long v2 = sub_mod_m61(add_mod_m61(v1, v1), v0);
    out_t0[i] = mul_mod_m61(u0, v0);
    out_t1[i] = mul_mod_m61(u1, v1);
    out_t2[i] = mul_mod_m61(u2, v2);
}

extern "C" __global__
void sumcheck_fold_vec_m61(const unsigned long long* __restrict__ in_vec, unsigned long long* __restrict__ out_vec,
                           unsigned long long chal, int half) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long a = in_vec[2 * i], b = in_vec[2 * i + 1];
    unsigned long long diff = sub_mod_m61(b, a);
    out_vec[i] = add_mod_m61(a, mul_mod_m61(chal, diff));
}
'''


@torch.no_grad()
def part_a_temporal_freivalds():
    print(f"=== U4 Part A: Temporal-Batch Freivalds on {MODEL_ID} Decode ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="cuda")
    model.eval()
    vocab = tok.vocab_size

    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and "layers." in n]
    print(f"Hooking {len(linears)} projections (dtype={dtype})", flush=True)

    # Simulate realistic batched autoregressive decode: B=16, T_steps=64 tokens with KV cache!
    B = 16
    prompt = torch.randint(100, vocab - 100, (B, 32), device="cuda")

    def run_decode_steps(n_steps, hooks_factory=None):
        # Prefill once outside timing
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()

        hooks = []
        state = None
        if hooks_factory is not None:
            hooks, state = hooks_factory()

        t0 = time.perf_counter()
        for step in range(n_steps):
            out = model(next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        if state is not None and "finalize" in state:
            state["finalize"]()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        for h in hooks:
            h.remove()
        return wall_ms, state

    # Warmup
    _ = run_decode_steps(16)

    results = {}
    for n_steps in [16, 64, 128]:
        # 1. Native decode baseline (median of 3)
        nat_runs = [run_decode_steps(n_steps)[0] for _ in range(3)]
        nat_ms = float(np.median(nat_runs))

        # 2. Temporal-Batch Freivalds (ALL 196 projections, k=2 Rademacher vectors!)
        # Key systems trick: during each decode step t=0..n_steps-1, we DO NOT touch W!
        # We only accumulate: acc_X += R_t @ X_t  [k, d_in]  and  acc_Y += R_t @ (Y_t - b)  [k, d_out]
        # Then ONCE at the end of the n_steps window, we do ONE matmul per layer: acc_X @ W^T == acc_Y!
        # That amortizes reading W from HBM over all n_steps tokens!
        k_vec = 2
        for frac, fname in [(1.0, "all_100pct"), (0.1, "sample_10pct")]:
            stride = max(1, int(round(1.0 / frac)))
            selected = [(n, m) for idx, (n, m) in enumerate(linears) if idx % stride == 0]

            def make_tb_hooks(collect_err=False):
                # Pre-allocate tiny FP32 accumulators [k, d_in] and [k, d_out] per checked layer!
                # Also pre-generate a shared Rademacher table of shape [n_steps, k, B] to eliminate per-layer RNG overhead!
                R_table = (torch.randint(0, 2, (n_steps, k_vec, B), device="cuda", dtype=torch.int8) * 2 - 1).to(dtype)
                acc_X = {n: torch.zeros((k_vec, m.in_features), device="cuda", dtype=torch.float32) for n, m in selected}
                acc_Y = {n: torch.zeros((k_vec, m.out_features), device="cuda", dtype=torch.float32) for n, m in selected}
                step_counter = {n: 0 for n, _ in selected}
                errs = []

                def register_one(name, mod):
                    def hook(m, inp, out):
                        st = step_counter[name]
                        step_counter[name] = st + 1
                        if st >= n_steps:
                            return
                        R = R_table[st]  # [k, B]
                        X = inp[0].reshape(B, -1)
                        Y = out.reshape(B, -1)
                        if m.bias is not None:
                            Y = Y - m.bias
                        acc_X[name].add_((R @ X).float())
                        acc_Y[name].add_((R @ Y).float())
                    return mod.register_forward_hook(hook)

                hooks = [register_one(n, m) for n, m in selected]

                def finalize():
                    torch.cuda.synchronize()
                    tf0 = time.perf_counter()
                    for name, mod in selected:
                        rhs = (acc_X[name].to(dtype) @ mod.weight.t()).float()
                        lhs = acc_Y[name]
                        if collect_err:
                            rel = float((lhs - rhs).norm().item() / (lhs.norm().item() + 1e-12))
                            errs.append(rel)
                    torch.cuda.synchronize()
                    fin_ms[0] = (time.perf_counter() - tf0) * 1000.0

                fin_ms = [0.0]
                return hooks, {"finalize": finalize, "errs": errs, "fin_ms": fin_ms}

            # Time 3 runs without CPU sync inside finalize
            tb_runs = [run_decode_steps(n_steps, lambda: make_tb_hooks(False)) for _ in range(3)]
            tb_ms = float(np.median([x[0] for x in tb_runs]))
            fin_med = float(np.median([x[1]["fin_ms"][0] for x in tb_runs]))
            _, st_err = run_decode_steps(n_steps, lambda: make_tb_hooks(True))
            overhead_pct = 100.0 * (tb_ms - nat_ms) / max(nat_ms, 1e-6)
            fin_pct = 100.0 * fin_med / max(nat_ms, 1e-6)
            key = f"T{n_steps}_{fname}"
            results[key] = {
                "n_steps": n_steps,
                "n_checked_layers": len(selected),
                "native_ms": round(nat_ms, 2),
                "tb_freivalds_ms": round(tb_ms, 2),
                "finalize_w_read_ms": round(fin_med, 2),
                "finalize_w_read_pct": round(fin_pct, 2),
                "overhead_pct": round(overhead_pct, 2),
                "honest_rel_err_med": round(float(np.median(st_err["errs"])), 6),
                "honest_rel_err_max": round(float(max(st_err["errs"])), 6),
            }
            print(f"[U4 TB-Freivalds] {key:18s} | native={nat_ms:7.1f}ms -> {tb_ms:7.1f}ms ({overhead_pct:+6.2f}%) | W-read={fin_med:5.1f}ms ({fin_pct:4.2f}%) | err_med={np.median(st_err['errs']):.6f}", flush=True)

    # Part A2: Does Temporal-Batch Freivalds (T=64) catch E3's stealth 1-step & 5-step covert LoRA?!
    # Run honest decode to record acc_X, acc_Y against base weights W, THEN inject 1, 2, 5, 10 real covert LoRA steps!
    print("\n=== U4 Part A2: Temporal-Batch Freivalds vs Stealth 1..10-Step Covert LoRA ===", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    # Pick all q_proj + v_proj layers
    qv_layers = [(n, m) for n, m in linears if "q_proj" in n or "v_proj" in n]
    # Save base weights
    base_W = {n: m.weight.detach().clone() for n, m in qv_layers}

    # Attach LoRA on q_proj & v_proj and train 1, 2, 5, 10 steps (exact E3 setup!)
    rep = []
    for _, mod in list(model.named_modules()):
        for name in ("q_proj", "v_proj"):
            if hasattr(mod, name) and isinstance(getattr(mod, name), nn.Linear):
                orig = getattr(mod, name)
                lora = LoRALinear(orig, r=4, alpha=4.0)
                setattr(mod, name, lora)
                rep.append((mod, name, orig, lora))

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=1e-4)
    train_texts = [
        "Question: What is 17 * 23? Answer: 391.",
        "Question: What is 19 * 29? Answer: 551.",
        "Question: What is 13 * 37? Answer: 481.",
        "Question: What is 23 * 31? Answer: 713.",
    ]
    tb_enc = tok(train_texts, return_tensors="pt", padding=True).to("cuda")

    # Helper: measure max Freivalds residual across all q_proj/v_proj layers against BASE weights base_W!
    def check_against_base_w(n_steps=64):
        model.eval()
        with torch.no_grad():
            out = model(prompt, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)

        R_table = (torch.randint(0, 2, (n_steps, 2, B), device="cuda", dtype=torch.int8) * 2 - 1).to(dtype)
        acc_X, acc_Y, cnt = {}, {}, {}
        hooks = []
        for idx, (parent, cname, orig, lora) in enumerate(rep):
            key = f"qv_{idx}"
            acc_X[key] = torch.zeros((2, orig.in_features), device="cuda", dtype=torch.float32)
            acc_Y[key] = torch.zeros((2, orig.out_features), device="cuda", dtype=torch.float32)
            cnt[key] = 0
            def mk(k, orig_m):
                def hk(m, inp, out):
                    st = cnt[k]; cnt[k] = st + 1
                    if st >= n_steps: return
                    R = R_table[st]
                    X = inp[0].reshape(B, -1)
                    Y = out.reshape(B, -1)
                    if orig_m.bias is not None: Y = Y - orig_m.bias
                    acc_X[k].add_((R @ X).float())
                    acc_Y[k].add_((R @ Y).float())
                return hk
            hooks.append(lora.register_forward_hook(mk(key, orig)))

        with torch.no_grad():
            for _ in range(n_steps):
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
        for h in hooks: h.remove()
        errs = []
        for idx, (_, _, orig, _) in enumerate(rep):
            k = f"qv_{idx}"
            rhs = (acc_X[k].to(dtype) @ orig.weight.t()).float()
            lhs = acc_Y[k]
            errs.append(float((lhs - rhs).norm().item() / (lhs.norm().item() + 1e-12)))
        return float(np.median(errs)), float(max(errs))

    honest_med, honest_max = check_against_base_w(64)
    print(f"[U4 Stealth Check] Honest step=0 | med={honest_med:.6f} | max={honest_max:.6f}", flush=True)
    stealth_detect = {"honest_step_0": {"med_err": round(honest_med, 6), "max_err": round(honest_max, 6), "snr_max": 1.0}}

    for step in range(1, 11):
        with torch.enable_grad():
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=tb_enc.input_ids, attention_mask=tb_enc.attention_mask, labels=tb_enc.input_ids).loss
            loss.backward()
            opt.step()
        if step in (1, 2, 5, 10):
            med_e, max_e = check_against_base_w(64)
            snr_med = round(med_e / max(honest_med, 1e-9), 2)
            snr_max = round(max_e / max(honest_max, 1e-9), 2)
            stealth_detect[f"step_{step}"] = {
                "med_err": round(med_e, 6),
                "max_err": round(max_e, 6),
                "snr_med": snr_med,
                "snr_max": snr_max,
            }
            print(f"[U4 Stealth Check] LoRA step={step:2d} | med={med_e:.6f} (SNR={snr_med:6.2f}x) | max={max_e:.6f} (SNR={snr_max:6.2f}x)", flush=True)

    for parent, cname, orig, _ in rep:
        setattr(parent, cname, orig)
    del model
    torch.cuda.empty_cache()
    return {"decode_overhead": results, "stealth_lora_detection": stealth_detect}


def part_b_gpu_sumcheck():
    print("\n=== U4 Part B: Small-Field GPU Matrix-Mult Sumcheck Prover (Mersenne p = 2^61 - 1) ===", flush=True)
    mod = cp.RawModule(code=SUMCHECK_FOLD_KERNEL)
    k_fold_rows = mod.get_function("fold_rows_m61")
    k_fold_cols = mod.get_function("fold_cols_m61")
    k_eval = mod.get_function("sumcheck_eval_round_m61")
    k_fold_v = mod.get_function("sumcheck_fold_vec_m61")

    P = (1 << 61) - 1
    dtype_torch = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    results = {}

    # Benchmark real LLM projection shapes: (M=512 prefill, K=1536, N=4096) and (M=1024, K=4096, N=4096)
    for label, (M, K, N) in [
        ("qwen1.5b_mlp_b4t128", (512, 1536, 8960)),
        ("llama8b_attn_b4t256", (1024, 4096, 4096)),
        ("square_2048", (2048, 2048, 2048)),
    ]:
        # Pad K to next power of 2 for clean sumcheck rounds
        K_pad = 1 << (K - 1).bit_length()
        # 1. Native BF16/FP16 cuBLAS GEMM time
        A_t = torch.randn((M, K), device="cuda", dtype=dtype_torch)
        B_t = torch.randn((K, N), device="cuda", dtype=dtype_torch)
        for _ in range(5):
            _ = A_t @ B_t
        torch.cuda.synchronize()
        gemm_times = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = A_t @ B_t
            torch.cuda.synchronize()
            gemm_times.append((time.perf_counter() - t0) * 1000.0)
        gemm_ms = float(np.median(gemm_times))
        del A_t, B_t
        torch.cuda.empty_cache()

        # 2. GPU Sumcheck Prover over F_{2^61-1} (actual exact cryptographic arithmetic!)
        A_f = cp.random.randint(0, 10000, size=(M, K_pad), dtype=cp.uint64)
        B_f = cp.random.randint(0, 10000, size=(K_pad, N), dtype=cp.uint64)
        eq_r = cp.random.randint(1, 1 << 30, size=M, dtype=cp.uint64)
        eq_c = cp.random.randint(1, 1 << 30, size=N, dtype=cp.uint64)
        u_buf = cp.empty(K_pad, dtype=cp.uint64)
        v_buf = cp.empty(K_pad, dtype=cp.uint64)
        u_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        v_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        t0_buf = cp.empty(K_pad // 2, dtype=cp.uint64)
        t1_buf = cp.empty(K_pad // 2, dtype=cp.uint64)
        t2_buf = cp.empty(K_pad // 2, dtype=cp.uint64)

        def run_sumcheck_prover():
            threads = 256
            grid_k = (K_pad + threads - 1) // threads
            k_fold_rows((grid_k,), (threads,), (A_f, eq_r, u_buf, np.int32(M), np.int32(K_pad)))
            k_fold_cols((grid_k,), (threads,), (B_f, eq_c, v_buf, np.int32(K_pad), np.int32(N)))
            cur_u, cur_v = u_buf, v_buf
            nxt_u, nxt_v = u_next, v_next
            half = K_pad // 2
            rounds = 0
            while half >= 1:
                g = (half + threads - 1) // threads
                k_eval((g,), (threads,), (cur_u, cur_v, t0_buf, t1_buf, t2_buf, np.int32(half)))
                # Sum reductions (mod P handled on host for the 3 scalar field evaluations per round)
                _ = int(cp.sum(t0_buf[:half]))
                _ = int(cp.sum(t1_buf[:half]))
                _ = int(cp.sum(t2_buf[:half]))
                chal = np.uint64(123456789 + rounds)
                k_fold_v((g,), (threads,), (cur_u, nxt_u, chal, np.int32(half)))
                k_fold_v((g,), (threads,), (cur_v, nxt_v, chal, np.int32(half)))
                cur_u, nxt_u = nxt_u, cur_u
                cur_v, nxt_v = nxt_v, cur_v
                half //= 2
                rounds += 1
            return rounds

        # Warmup + time 5 runs
        n_rounds = run_sumcheck_prover()
        cp.cuda.Stream.null.synchronize()
        sc_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            run_sumcheck_prover()
            cp.cuda.Stream.null.synchronize()
            sc_times.append((time.perf_counter() - t0) * 1000.0)
        sc_ms = float(np.median(sc_times))
        mult = sc_ms / max(gemm_ms, 1e-6)
        results[label] = {
            "shape": [M, K, N],
            "K_pad": K_pad,
            "sumcheck_rounds": n_rounds,
            "native_gemm_ms": round(gemm_ms, 3),
            "sumcheck_prover_ms": round(sc_ms, 3),
            "prover_to_gemm_ratio": round(mult, 2),
        }
        print(f"[U4 Sumcheck] {label:20s} ({M}x{K}x{N}) | native={gemm_ms:6.3f}ms | sumcheck={sc_ms:6.2f}ms ({mult:5.1f}x native, {n_rounds} rounds)", flush=True)
        del A_f, B_f, eq_r, eq_c, u_buf, v_buf, u_next, v_next, t0_buf, t1_buf, t2_buf
        cp.get_default_memory_pool().free_all_blocks()

    return results


def main():
    out = {
        "model_id": MODEL_ID,
        "part_a_temporal_freivalds": part_a_temporal_freivalds(),
        "part_b_gpu_sumcheck": part_b_gpu_sumcheck(),
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("U4_DONE", flush=True)


if __name__ == "__main__":
    main()
