#!/usr/bin/env python3
"""Probe U4b: Exact Small-Field (Mersenne p = 2^61 - 1) GPU Matrix-Mult Sumcheck Prover Benchmark."""
import json
import os
import time
import cupy as cp
import numpy as np
import torch

SUMCHECK_KERNEL = r'''
__device__ __forceinline__ unsigned long long mul_mod_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    unsigned long long lo = a * b;
    unsigned long long hi = __umul64hi(a, b);
    unsigned long long part_lo = lo & P;
    unsigned long long part_hi = (hi << 3) | (lo >> 61);
    // part_hi can be up to 2^61 - 1 + small carry; reduce cleanly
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

// Coalesced fold_rows: block per column tile, threads stride across M and reduce in shared mem?
// Simple parallel over K (for K=2048..4096, 4096 threads saturate L4 SMs cleanly!)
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
'''

def main():
    mod = cp.RawModule(code=SUMCHECK_KERNEL)
    k_fold_rows = mod.get_function("fold_rows_m61")
    k_fold_cols = mod.get_function("fold_cols_m61")
    k_eval = mod.get_function("sumcheck_eval_round_m61")
    k_fold_v = mod.get_function("sumcheck_fold_vec_m61")

    P = (1 << 61) - 1
    dtype_torch = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    results = {}

    for label, (M, K, N) in [
        ("qwen1.5b_mlp_b4t128", (512, 1536, 8960)),
        ("llama8b_attn_b4t256", (1024, 4096, 4096)),
        ("square_2048", (2048, 2048, 2048)),
        ("square_4096", (4096, 4096, 4096)),
    ]:
        K_pad = 1 << (K - 1).bit_length()
        # 1. Native BF16 cuBLAS GEMM time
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

        # 2. Exact GPU Sumcheck Prover over F_{2^61-1} + Algebraic Correctness Check!
        A_f = cp.random.randint(0, 1000, size=(M, K_pad), dtype=cp.uint64)
        B_f = cp.random.randint(0, 1000, size=(K_pad, N), dtype=cp.uint64)
        eq_r = cp.random.randint(1, 10000, size=M, dtype=cp.uint64)
        eq_c = cp.random.randint(1, 10000, size=N, dtype=cp.uint64)
        u_buf = cp.empty(K_pad, dtype=cp.uint64)
        v_buf = cp.empty(K_pad, dtype=cp.uint64)
        u_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        v_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        t0_buf = cp.empty(K_pad // 2, dtype=cp.uint64)
        t1_buf = cp.empty(K_pad // 2, dtype=cp.uint64)
        t2_buf = cp.empty(K_pad // 2, dtype=cp.uint64)

        def run_sumcheck_prover(verify=False):
            threads = 256
            grid_k = (K_pad + threads - 1) // threads
            k_fold_rows((grid_k,), (threads,), (A_f, eq_r, u_buf, np.int32(M), np.int32(K_pad)))
            k_fold_cols((grid_k,), (threads,), (B_f, eq_c, v_buf, np.int32(K_pad), np.int32(N)))
            cur_u, cur_v = u_buf, v_buf
            nxt_u, nxt_v = u_next, v_next
            half = K_pad // 2
            rounds = 0
            expected = None
            verified_ok = True
            while half >= 1:
                g = (half + threads - 1) // threads
                k_eval((g,), (threads,), (cur_u, cur_v, t0_buf, t1_buf, t2_buf, np.int32(half)))
                # g <= 16 blocks for K_pad <= 4096 -> tiny exact Python big-int sum mod P!
                s0 = sum(int(x) for x in t0_buf[:g].get()) % P
                s1 = sum(int(x) for x in t1_buf[:g].get()) % P
                s2 = sum(int(x) for x in t2_buf[:g].get()) % P
                if verify:
                    if expected is not None and (s0 + s1) % P != expected:
                        verified_ok = False
                chal = 123456789 + rounds
                if verify:
                    # Lagrange interpolation of degree-2 g(t) through (0,s0), (1,s1), (2,s2) at t=chal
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
                final_uv = (int(cur_u[0]) * int(cur_v[0])) % P
                if final_uv != expected:
                    verified_ok = False
            return rounds, verified_ok

        n_rounds, ok = run_sumcheck_prover(verify=True)
        cp.cuda.Stream.null.synchronize()
        assert ok, f"Sumcheck algebraic verification failed on {label}!"

        sc_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            run_sumcheck_prover(verify=False)
            cp.cuda.Stream.null.synchronize()
            sc_times.append((time.perf_counter() - t0) * 1000.0)
        sc_ms = float(np.median(sc_times))
        mult = sc_ms / max(gemm_ms, 1e-6)
        results[label] = {
            "shape": [M, K, N],
            "K_pad": K_pad,
            "sumcheck_rounds": n_rounds,
            "algebraic_verify_passed": ok,
            "native_gemm_ms": round(gemm_ms, 3),
            "sumcheck_prover_ms": round(sc_ms, 2),
            "prover_to_gemm_ratio": round(mult, 2),
        }
        print(f"[U4b Sumcheck F_m61] {label:20s} ({M}x{K}x{N}) | native={gemm_ms:6.3f}ms | sumcheck={sc_ms:6.2f}ms ({mult:5.2f}x native) | verified={ok}", flush=True)
        del A_f, B_f, eq_r, eq_c, u_buf, v_buf, u_next, v_next, t0_buf, t1_buf, t2_buf
        cp.get_default_memory_pool().free_all_blocks()

    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("U4B_DONE", flush=True)

if __name__ == "__main__":
    main()
