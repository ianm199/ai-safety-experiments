#!/usr/bin/env python3
"""Probe U6a: Exact-Precision Fused Temporal-Batch Freivalds & INT8-Input GPU Sumcheck."""
import json
import os
import time
import cupy as cp
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")

INT8_SUMCHECK_KERNEL = r'''
__device__ __forceinline__ unsigned long long mul_mod_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    unsigned long long lo = a * b;
    unsigned long long hi = __umul64hi(a, b);
    unsigned long long part_lo = lo & P;
    unsigned long long part_hi = (hi << 3) | (lo >> 61);
    unsigned long long s = part_lo + (part_hi & P) + (part_hi >> 61);
    if (s >= P) s -= P;
    if (s >= P) s -= P;
    return s;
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
__device__ __forceinline__ unsigned long long i8_to_m61(signed char v) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    return (v >= 0) ? (unsigned long long)v : (P - (unsigned long long)(- (int)v));
}

// Coalesced int8 row-fold: one thread per column j in [0, K_pad)
extern "C" __global__
void fold_rows_i8_m61(const signed char* __restrict__ A, const unsigned long long* __restrict__ eq_r,
                      unsigned long long* __restrict__ u, int M, int K, int K_pad) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K_pad) return;
    if (j >= K) { u[j] = 0ULL; return; }
    unsigned long long acc = 0ULL;
    for (int i = 0; i < M; i++) {
        signed char a = A[(size_t)i * K + j];
        acc = add_mod_m61(acc, mul_mod_m61(eq_r[i], i8_to_m61(a)));
    }
    u[j] = acc;
}

// Coalesced int8 col-fold: one warp/block per row j? With N=4096..8192, use 1 block per row j, 256 threads stride N!
extern "C" __global__
void fold_cols_i8_m61_tiled(const signed char* __restrict__ B, const unsigned long long* __restrict__ eq_c,
                            unsigned long long* __restrict__ v, int K, int N) {
    __shared__ unsigned long long sh[256];
    int j = blockIdx.x;
    int tid = threadIdx.x;
    unsigned long long acc = 0ULL;
    if (j < K) {
        size_t row_off = (size_t)j * N;
        for (int k = tid; k < N; k += blockDim.x) {
            signed char b = B[row_off + k];
            acc = add_mod_m61(acc, mul_mod_m61(i8_to_m61(b), eq_c[k]));
        }
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] = add_mod_m61(sh[tid], sh[tid + step]);
        __syncthreads();
    }
    if (tid == 0) v[j] = sh[0];
}

extern "C" __global__
void sumcheck_eval_round_m61(const unsigned long long* __restrict__ u, const unsigned long long* __restrict__ v,
                             unsigned long long* __restrict__ out_t0, unsigned long long* __restrict__ out_t1,
                             unsigned long long* __restrict__ out_t2, int half) {
    __shared__ unsigned long long s0[256], s1[256], s2[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    if (i < half) {
        unsigned long long u0 = u[2 * i], u1 = u[2 * i + 1];
        unsigned long long v0 = v[2 * i], v1 = v[2 * i + 1];
        unsigned long long u2 = sub_mod_m61(add_mod_m61(u1, u1), u0);
        unsigned long long v2 = sub_mod_m61(add_mod_m61(v1, v1), v0);
        s0[tid] = mul_mod_m61(u0, v0);
        s1[tid] = mul_mod_m61(u1, v1);
        s2[tid] = mul_mod_m61(u2, v2);
    } else {
        s0[tid] = 0ULL; s1[tid] = 0ULL; s2[tid] = 0ULL;
    }
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            s0[tid] = add_mod_m61(s0[tid], s0[tid + step]);
            s1[tid] = add_mod_m61(s1[tid], s1[tid + step]);
            s2[tid] = add_mod_m61(s2[tid], s2[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_t0[blockIdx.x] = s0[0];
        out_t1[blockIdx.x] = s1[0];
        out_t2[blockIdx.x] = s2[0];
    }
}

extern "C" __global__
void sumcheck_fold_vec_m61(const unsigned long long* __restrict__ in_vec, unsigned long long* __restrict__ out_vec,
                           unsigned long long chal, int half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long a = in_vec[2 * i], b = in_vec[2 * i + 1];
    unsigned long long diff = sub_mod_m61(b, a);
    out_vec[i] = add_mod_m61(a, mul_mod_m61(chal, diff));
}

// Fused Temporal-Batch Freivalds accumulator kernel:
// Given a batch of B vectors x [B, D] and scalar weights w [B], accumulates sum_b w[b] * x[b, d] into acc[d] in FP32.
extern "C" __global__
void fused_sketch_accum_bf16_to_f32(const unsigned short* __restrict__ x_bf16,
                                    const float* __restrict__ v_chal,
                                    float* __restrict__ acc_f32,
                                    int B, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = acc_f32[d];
    for (int b = 0; b < B; b++) {
        unsigned int bits = ((unsigned int)x_bf16[(size_t)b * D + d]) << 16;
        float val = __uint_as_float(bits);
        s += v_chal[b] * val;
    }
    acc_f32[d] = s;
}
'''


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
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


def main():
    mod = cp.RawModule(code=INT8_SUMCHECK_KERNEL)
    k_fold_rows = mod.get_function("fold_rows_i8_m61")
    k_fold_cols = mod.get_function("fold_cols_i8_m61_tiled")
    k_eval = mod.get_function("sumcheck_eval_round_m61")
    k_fold_v = mod.get_function("sumcheck_fold_vec_m61")
    k_sketch = mod.get_function("fused_sketch_accum_bf16_to_f32")

    # =========================================================================
    # PART 1: INT8-Input Exact GPU MatMul Sumcheck (F_{2^61-1}) up to 8192^3
    # =========================================================================
    P = (1 << 61) - 1
    dtype_torch = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    sumcheck_i8 = {}

    for label, (M, K, N) in [
        ("qwen1.5b_mlp_b4t128", (512, 1536, 8960)),
        ("llama8b_attn_b4t256", (1024, 4096, 4096)),
        ("square_4096", (4096, 4096, 4096)),
        ("llama70b_ffn_2048x8192", (2048, 8192, 8192)),
        ("square_8192", (8192, 8192, 8192)),
    ]:
        K_pad = 1 << (K - 1).bit_length()
        A_t = torch.randn((M, K), device="cuda", dtype=dtype_torch)
        B_t = torch.randn((K, N), device="cuda", dtype=dtype_torch)
        for _ in range(3):
            _ = A_t @ B_t
        torch.cuda.synchronize()
        gt = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = A_t @ B_t
            torch.cuda.synchronize()
            gt.append((time.perf_counter() - t0) * 1000.0)
        gemm_ms = float(np.median(gt))
        del A_t, B_t
        torch.cuda.empty_cache()

        A_i8 = cp.random.randint(-64, 64, size=(M, K), dtype=cp.int8)
        B_i8 = cp.random.randint(-64, 64, size=(K, N), dtype=cp.int8)
        eq_r = cp.random.randint(1, 10000, size=M, dtype=cp.uint64)
        eq_c = cp.random.randint(1, 10000, size=N, dtype=cp.uint64)
        u_buf = cp.zeros(K_pad, dtype=cp.uint64)
        v_buf = cp.zeros(K_pad, dtype=cp.uint64)
        u_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        v_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        t0_buf = cp.empty(K_pad // 2, dtype=cp.uint64)
        t1_buf = cp.empty(K_pad // 2, dtype=cp.uint64)
        t2_buf = cp.empty(K_pad // 2, dtype=cp.uint64)

        def run_sc(verify=False):
            threads = 256
            grid_k = (K_pad + threads - 1) // threads
            k_fold_rows((grid_k,), (threads,), (A_i8, eq_r, u_buf, np.int32(M), np.int32(K), np.int32(K_pad)))
            k_fold_cols((K_pad,), (threads,), (B_i8, eq_c, v_buf, np.int32(K), np.int32(N)))
            cur_u, cur_v = u_buf, v_buf
            nxt_u, nxt_v = u_next, v_next
            half = K_pad // 2
            rounds = 0
            expected = None
            ok = True
            while half >= 1:
                g = (half + threads - 1) // threads
                k_eval((g,), (threads,), (cur_u, cur_v, t0_buf, t1_buf, t2_buf, np.int32(half)))
                s0 = sum(int(x) for x in t0_buf[:g].get()) % P
                s1 = sum(int(x) for x in t1_buf[:g].get()) % P
                s2 = sum(int(x) for x in t2_buf[:g].get()) % P
                if verify and expected is not None and (s0 + s1) % P != expected:
                    ok = False
                chal = 987654321 + rounds
                if verify:
                    inv2 = pow(2, P - 2, P)
                    c0 = s0
                    c2 = ((s2 - 2 * s1 + s0) % P) * inv2 % P
                    c1 = (s1 - s0 - c2) % P
                    expected = (c0 + c1 * chal + c2 * (chal * chal % P)) % P
                k_fold_v((g,), (threads,), (cur_u, nxt_u, np.uint64(chal), np.int32(half)))
                k_fold_v((g,), (threads,), (cur_v, nxt_v, np.uint64(chal), np.int32(half)))
                cur_u, nxt_u = nxt_u, cur_u
                cur_v, nxt_v = nxt_v, cur_v
                half //= 2
                rounds += 1
            if verify:
                if (int(cur_u[0]) * int(cur_v[0])) % P != expected:
                    ok = False
            return rounds, ok

        n_rounds, ok = run_sc(verify=True)
        cp.cuda.Stream.null.synchronize()
        assert ok, f"INT8 Sumcheck failed algebraic check on {label}"

        st = []
        for _ in range(5):
            t0 = time.perf_counter()
            run_sc(verify=False)
            cp.cuda.Stream.null.synchronize()
            st.append((time.perf_counter() - t0) * 1000.0)
        sc_ms = float(np.median(st))
        ratio = sc_ms / max(gemm_ms, 1e-6)
        sumcheck_i8[label] = {
            "shape": [M, K, N],
            "native_bf16_gemm_ms": round(gemm_ms, 3),
            "int8_sumcheck_prover_ms": round(sc_ms, 2),
            "prover_to_gemm_ratio": round(ratio, 3),
            "verified": ok,
        }
        print(f"[U6a INT8 Sumcheck] {label:22s} ({M}x{K}x{N}) | native={gemm_ms:6.3f}ms | sumcheck={sc_ms:6.2f}ms ({ratio:5.3f}x native) | ok={ok}", flush=True)
        del A_i8, B_i8, eq_r, eq_c, u_buf, v_buf, u_next, v_next, t0_buf, t1_buf, t2_buf
        cp.get_default_memory_pool().free_all_blocks()

    # =========================================================================
    # PART 2: Precision Sweep on Temporal-Batch Freivalds (BF16 vs FP32 vs Exact INT8)
    #         Against Step-1..10 Covert LoRA on Real Qwen2.5-1.5B
    # =========================================================================
    print(f"\nLoading {MODEL_ID} for U6a Precision Sweep + Fused Sketch Overhead...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype_torch, device_map="cuda")
    model.eval()

    # Collect target q_proj / v_proj linear layers for precision sweep (28 layers x 2 = 56 layers)
    # and all 196 linear layers for fused sketch timing
    all_linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and n != "lm_head"]
    qv_linears = [(n, m) for n, m in all_linears if n.endswith("q_proj") or n.endswith("v_proj")]
    print(f"[U6a] Found {len(all_linears)} total linears, {len(qv_linears)} q/v_proj linears", flush=True)

    # First measure fused CuPy sketch kernel overhead across all 196 layers for T=128, B=4!
    B, T_win = 4, 128
    # Simulate per-step activation dimensions of all 196 linears (in_features + out_features)
    in_dims = [m.in_features for _, m in all_linears]
    out_dims = [m.out_features for _, m in all_linears]
    # Preallocate dummy x, y (BF16 raw uint16 views) and FP32 accumulators on GPU
    x_bufs = [cp.zeros((B, d), dtype=cp.uint16) for d in in_dims]
    y_bufs = [cp.zeros((B, d), dtype=cp.uint16) for d in out_dims]
    acc_x = [cp.zeros(d, dtype=cp.float32) for d in in_dims]
    acc_y = [cp.zeros(d, dtype=cp.float32) for d in out_dims]
    v_chal = cp.ones(B, dtype=cp.float32)

    # Measure clean decode of T=128 steps on real Qwen2.5-1.5B
    vocab = tok.vocab_size
    prompt = torch.randint(100, vocab - 100, (B, 32), device="cuda")
    with torch.no_grad():
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(T_win):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    clean_decode_ms = (time.perf_counter() - t0) * 1000.0

    # Measure pure CUDA fused sketch kernel time for T=128 steps x 196 layers (using CUDA Graph replay to eliminate Python launch overhead!)
    def launch_one_step_sketches():
        threads = 256
        for i in range(len(all_linears)):
            di = in_dims[i]
            do = out_dims[i]
            k_sketch(((di + 255) // 256,), (threads,), (x_bufs[i], v_chal, acc_x[i], np.int32(B), np.int32(di)))
            k_sketch(((do + 255) // 256,), (threads,), (y_bufs[i], v_chal, acc_y[i], np.int32(B), np.int32(do)))

    # Warmup & capture CUDA graph for 1 step of 392 sketch kernels
    launch_one_step_sketches()
    cp.cuda.Stream.null.synchronize()
    cap_stream = cp.cuda.Stream(non_blocking=True)
    with cap_stream:
        cap_stream.begin_capture()
        launch_one_step_sketches()
        graph = cap_stream.end_capture()
    cap_stream.synchronize()

    t0 = time.perf_counter()
    with cap_stream:
        for _ in range(T_win):
            graph.launch(cap_stream)
    cap_stream.synchronize()
    fused_graph_128_ms = (time.perf_counter() - t0) * 1000.0

    # Measure once-per-window W-read check across all 196 layers in FP32 vs BF16
    with torch.no_grad():
        tx_bf16 = [torch.randn((1, m.in_features), device="cuda", dtype=dtype_torch) for _, m in all_linears]
        tx_f32 = [x.float() for x in tx_bf16]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for (_, m), x in zip(all_linears, tx_bf16):
            _ = x @ m.weight.t()
        torch.cuda.synchronize()
        w_check_bf16_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for (_, m), x in zip(all_linears, tx_f32):
            _ = x @ m.weight.float().t()
        torch.cuda.synchronize()
        w_check_f32_ms = (time.perf_counter() - t0) * 1000.0

    total_graph_bf16_pct = 100.0 * (fused_graph_128_ms + w_check_bf16_ms) / clean_decode_ms
    total_graph_f32_pct = 100.0 * (fused_graph_128_ms + w_check_f32_ms) / clean_decode_ms
    print(f"[U6a Fused Graph Overhead] clean_128={clean_decode_ms:.1f}ms | graph_sketch_128={fused_graph_128_ms:.2f}ms | W_bf16={w_check_bf16_ms:.2f}ms (total +{total_graph_bf16_pct:.2f}%) | W_f32={w_check_f32_ms:.2f}ms (total +{total_graph_f32_pct:.2f}%)", flush=True)

    del x_bufs, y_bufs, acc_x, acc_y, tx_bf16, tx_f32, graph
    cp.get_default_memory_pool().free_all_blocks()

    # Now run the Stealth Covert LoRA Step-1..10 Sensitivity Sweep on BF16 vs FP32-accum vs INT8-exact!
    # Capture frozen clean weights for q_proj and v_proj
    frozen_W = {name: m.weight.detach().clone() for name, m in qv_linears}
    # Also quantize frozen weights to symmetric per-channel INT8 (simulating an INT8 exact-integer serving model)
    frozen_W_i8 = {}
    frozen_W_scale = {}
    for name, w in frozen_W.items():
        sc = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        frozen_W_i8[name] = torch.clamp(torch.round(w.float() / sc), -127, 127).to(torch.int8)
        frozen_W_scale[name] = sc

    # Attach LoRA to q_proj and v_proj (r=8, alpha=16) and evaluate at step 0, 1, 2, 5, 10
    lora_mods = {}
    for name, mod in list(model.named_modules()):
        for child_name in ("q_proj", "v_proj"):
            if hasattr(mod, child_name) and isinstance(getattr(mod, child_name), nn.Linear):
                full_name = f"{name}.{child_name}"
                orig = getattr(mod, child_name)
                lora = LoRALinear(orig, r=8)
                setattr(mod, child_name, lora)
                lora_mods[full_name] = lora

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    train_x = torch.randint(100, vocab - 100, (2, 128), device="cuda")

    # Fixed 64-step decode activation sample on real prompt (deterministic seed)
    torch.manual_seed(42)
    v_rand = torch.randn((64, B), device="cuda", dtype=torch.float32)

    def measure_residuals_at_step(step_idx):
        model.eval()
        # Capture X and Y across 64 decode steps for all 56 q/v_proj layers
        acc_x_bf16 = {n: torch.zeros(m.base.in_features, device="cuda", dtype=dtype_torch) for n, m in lora_mods.items()}
        acc_y_bf16 = {n: torch.zeros(m.base.out_features, device="cuda", dtype=dtype_torch) for n, m in lora_mods.items()}
        acc_x_f32 = {n: torch.zeros(m.base.in_features, device="cuda", dtype=torch.float32) for n, m in lora_mods.items()}
        acc_y_f32 = {n: torch.zeros(m.base.out_features, device="cuda", dtype=torch.float32) for n, m in lora_mods.items()}
        # Also exact INT8 path: quantize X_t to int8, compute Y_int = X_int @ W_eff_int^T in int64!
        acc_x_i64 = {n: torch.zeros(m.base.in_features, device="cuda", dtype=torch.int64) for n, m in lora_mods.items()}
        acc_y_i64 = {n: torch.zeros(m.base.out_features, device="cuda", dtype=torch.int64) for n, m in lora_mods.items()}
        v_i64 = torch.randint(-1000, 1000, (64, B), device="cuda", dtype=torch.int64)

        # Compute effective INT8 weight after covert LoRA update (how an INT8 server with covert LoRA would drift)
        eff_W_i8 = {}
        changed_i8_entries = 0
        total_i8_entries = 0
        for n, m in lora_mods.items():
            delta_w = (m.B.detach() @ m.A.detach()) * m.scale
            w_eff = frozen_W[n].float() + delta_w
            w_i8 = torch.clamp(torch.round(w_eff / frozen_W_scale[n]), -127, 127).to(torch.int8)
            eff_W_i8[n] = w_i8
            changed_i8_entries += int((w_i8 != frozen_W_i8[n]).sum().item())
            total_i8_entries += int(w_i8.numel())

        step_box = [0]
        hooks = []
        for n, m in lora_mods.items():
            def make_hook(lname):
                def _hk(mod, inp, out):
                    t = step_box[0]
                    if t >= 64: return
                    x = inp[0].detach()[:, -1, :]  # [B, D_in]
                    y = out.detach()[:, -1, :]     # [B, D_out]
                    vt = v_rand[t]
                    acc_x_bf16[lname] += (vt.to(dtype_torch).unsqueeze(1) * x).sum(dim=0)
                    acc_y_bf16[lname] += (vt.to(dtype_torch).unsqueeze(1) * y).sum(dim=0)
                    acc_x_f32[lname] += (vt.unsqueeze(1) * x.float()).sum(dim=0)
                    acc_y_f32[lname] += (vt.unsqueeze(1) * y.float()).sum(dim=0)
                    # Exact integer path: quantize x to int8 per-row and compute exact matmul with eff_W_i8
                    # Max sum is 1536 * 127^2 = 2.47e7 << 2^53 (float64 exact integer range!)
                    sx = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                    xi8 = torch.clamp(torch.round(x.float() / sx), -127, 127).to(torch.int64)
                    yi64 = torch.round(xi8.double() @ eff_W_i8[lname].double().t()).to(torch.int64)
                    vi = v_i64[t]
                    acc_x_i64[lname] += (vi.unsqueeze(1) * xi8).sum(dim=0)
                    acc_y_i64[lname] += (vi.unsqueeze(1) * yi64).sum(dim=0)
                return _hk
            hooks.append(m.register_forward_hook(make_hook(n)))

        with torch.no_grad():
            # Prefill first (set step_box to 999 so hooks ignore prefill)
            step_box[0] = 999
            out = model(prompt, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            for t in range(64):
                step_box[0] = t
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
        for h in hooks:
            h.remove()

        # Check residuals against FROZEN base weights (including linear bias term!)
        v_sum_f32 = v_rand.sum()
        v_sum_bf16 = v_rand.to(dtype_torch).sum()
        res_bf16, res_f32, res_i64_nonzero = [], [], 0
        res_i64_rel = []
        for n in lora_mods:
            W_bf = frozen_W[n]
            W_f32 = W_bf.float()
            bias_bf = lora_mods[n].base.bias
            # 1. Pure BF16 Freivalds
            lhs_bf = acc_y_bf16[n].float()
            rhs_bf_t = acc_x_bf16[n] @ W_bf.t()
            if bias_bf is not None:
                rhs_bf_t = rhs_bf_t + v_sum_bf16 * bias_bf
            rhs_bf = rhs_bf_t.float()
            res_bf16.append(float((lhs_bf - rhs_bf).norm() / lhs_bf.norm().clamp(min=1e-8)))
            # 2. FP32-accumulated Freivalds on BF16 model outputs
            lhs_f32 = acc_y_f32[n]
            rhs_f32 = acc_x_f32[n] @ W_f32.t()
            if bias_bf is not None:
                rhs_f32 = rhs_f32 + v_sum_f32 * bias_bf.float()
            res_f32.append(float((lhs_f32 - rhs_f32).norm() / lhs_f32.norm().clamp(min=1e-8)))
            # 3. Exact INT64 Freivalds on INT8 quantized path (computed in float64 where |val| < 1e13 << 2^53 is bit-exact!)
            lhs_i64 = acc_y_i64[n]
            rhs_i64 = torch.round(acc_x_i64[n].double() @ frozen_W_i8[n].double().t()).to(torch.int64)
            diff_i64 = (lhs_i64 - rhs_i64).abs().max().item()
            if diff_i64 > 0:
                res_i64_nonzero += 1
            res_i64_rel.append(float(diff_i64))

        row = {
            "step": step_idx,
            "bf16_rel_med": round(float(np.median(res_bf16)), 6),
            "bf16_rel_max": round(float(np.max(res_bf16)), 6),
            "f32_accum_rel_med": round(float(np.median(res_f32)), 6),
            "f32_accum_rel_max": round(float(np.max(res_f32)), 6),
            "int8_exact_layers_flagged": res_i64_nonzero,
            "int8_exact_total_layers": len(lora_mods),
            "int8_max_abs_diff": int(max(res_i64_rel)),
            "int8_changed_weights": changed_i8_entries,
            "int8_changed_pct": round(100.0 * changed_i8_entries / max(total_i8_entries, 1), 4),
        }
        print(f"[U6a Precision step={step_idx:2d}] BF16_med={row['bf16_rel_med']:.5f} | F32acc_med={row['f32_accum_rel_med']:.5f} (max={row['f32_accum_rel_max']:.5f}) | INT8_exact_flagged={res_i64_nonzero}/{len(lora_mods)} (max_diff={row['int8_max_abs_diff']}, changed_w={changed_i8_entries})", flush=True)
        return row

    sweep = []
    cur_step = 0
    sweep.append(measure_residuals_at_step(0))
    for target in (1, 2, 5, 10):
        model.train()
        while cur_step < target:
            opt.zero_grad(set_to_none=True)
            loss = model(train_x, labels=train_x, use_cache=False).loss
            loss.backward()
            opt.step()
            cur_step += 1
        sweep.append(measure_residuals_at_step(cur_step))

    out = {
        "model": MODEL_ID,
        "int8_sumcheck_m61": sumcheck_i8,
        "fused_cuda_graph_freivalds_128": {
            "clean_decode_128_ms": round(clean_decode_ms, 2),
            "graph_sketch_128_ms": round(fused_graph_128_ms, 2),
            "w_check_bf16_ms": round(w_check_bf16_ms, 2),
            "w_check_f32_ms": round(w_check_f32_ms, 2),
            "total_overhead_bf16_pct": round(total_graph_bf16_pct, 2),
            "total_overhead_f32_pct": round(total_graph_f32_pct, 2),
        },
        "precision_sweep_lora": sweep,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("U6A_DONE", flush=True)


if __name__ == "__main__":
    main()
