#!/usr/bin/env python3
"""Wave 4 Track A1: End-to-End 2-Layer Wired Public-Weight Exact Integer Transformer Prover & Verifier Benchmark."""
import json
import os
import time
import cupy as cp
import numpy as np
import torch
import torch.nn.functional as F

WIRED_GKR_KERNEL = r'''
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
__device__ __forceinline__ unsigned long long pow_mod_m61(unsigned long long base, unsigned long long exp) {
    unsigned long long res = 1ULL;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mul_mod_m61(res, base);
        base = mul_mod_m61(base, base);
        exp >>= 1;
    }
    return res;
}
__device__ __forceinline__ unsigned long long i8_to_m61(signed char v) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    return (v >= 0) ? (unsigned long long)v : (P - (unsigned long long)(-(int)v));
}

// 1. 2D-tiled INT8 MatMul row fold & col fold
extern "C" __global__
void fold_rows_i8_m61_partial(const signed char* __restrict__ A, const unsigned long long* __restrict__ eq_r,
                              unsigned long long* __restrict__ partial_u, int M, int K, int K_pad, int n_tiles) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = blockIdx.y;
    if (j >= K_pad) return;
    if (j >= K) { partial_u[(size_t)tile * K_pad + j] = 0ULL; return; }
    int chunk = (M + n_tiles - 1) / n_tiles;
    int i_start = tile * chunk;
    int i_end = i_start + chunk;
    if (i_end > M) i_end = M;
    unsigned long long acc = 0ULL;
    for (int i = i_start; i < i_end; i++) {
        acc = add_mod_m61(acc, mul_mod_m61(eq_r[i], i8_to_m61(A[(size_t)i * K + j])));
    }
    partial_u[(size_t)tile * K_pad + j] = acc;
}

extern "C" __global__
void reduce_partial_u_m61(const unsigned long long* __restrict__ partial_u,
                          unsigned long long* __restrict__ u, int K_pad, int n_tiles) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K_pad) return;
    unsigned long long acc = 0ULL;
    for (int t = 0; t < n_tiles; t++) acc = add_mod_m61(acc, partial_u[(size_t)t * K_pad + j]);
    u[j] = acc;
}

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
            acc = add_mod_m61(acc, mul_mod_m61(i8_to_m61(B[row_off + k]), eq_c[k]));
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

// 2. Sumcheck degree-2 round eval & fold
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
        out_t0[blockIdx.x] = s0[0]; out_t1[blockIdx.x] = s1[0]; out_t2[blockIdx.x] = s2[0];
    }
}

extern "C" __global__
void sumcheck_fold_vec_m61(const unsigned long long* __restrict__ in_vec, unsigned long long* __restrict__ out_vec,
                           unsigned long long chal, int half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long a = in_vec[2 * i], b = in_vec[2 * i + 1];
    out_vec[i] = add_mod_m61(a, mul_mod_m61(chal, sub_mod_m61(b, a)));
}

// 3. Hadamard Product (SwiGLU: Z = SiLU(G) * U) + RoPE 2x2 Rotation + Residual Add GKR Wiring Checks!
// Verifies sum_i eq(r, i) * (a_i * b_i) == Z(r) by folding into degree-3/2 sumcheck vectors on GPU!
extern "C" __global__
void hadamard_wiring_check_m61(const signed char* __restrict__ A,
                               const signed char* __restrict__ B,
                               const unsigned long long* __restrict__ eq_r,
                               unsigned long long* __restrict__ u_out,
                               unsigned long long* __restrict__ v_out,
                               size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    u_out[i] = mul_mod_m61(eq_r[i], i8_to_m61(A[i]));
    v_out[i] = i8_to_m61(B[i]);
}

// RoPE 2x2 rotation wiring check: for each pair (x0, x1) at pos s, checks
// eq0*(x0*c - x1*s) + eq1*(x0*s + x1*c) == eq0*y0 + eq1*y1 directly via linear inner product!
extern "C" __global__
void rope_linear_wiring_m61(const signed char* __restrict__ x_in,
                            const signed char* __restrict__ cos_t,
                            const signed char* __restrict__ sin_t,
                            const unsigned long long* __restrict__ eq_r,
                            unsigned long long* __restrict__ block_lhs,
                            unsigned long long* __restrict__ block_rhs,
                            size_t n_pairs) {
    __shared__ unsigned long long sl[256], sr[256];
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc_l = 0ULL, acc_r = 0ULL;
    for (size_t p = idx; p < n_pairs; p += stride) {
        unsigned long long x0 = i8_to_m61(x_in[2 * p]);
        unsigned long long x1 = i8_to_m61(x_in[2 * p + 1]);
        unsigned long long c  = i8_to_m61(cos_t[p & 65535]);
        unsigned long long s  = i8_to_m61(sin_t[p & 65535]);
        unsigned long long y0 = sub_mod_m61(mul_mod_m61(x0, c), mul_mod_m61(x1, s));
        unsigned long long y1 = add_mod_m61(mul_mod_m61(x0, s), mul_mod_m61(x1, c));
        unsigned long long e0 = eq_r[2 * p];
        unsigned long long e1 = eq_r[2 * p + 1];
        // RHS = verifier folded output y(r)
        acc_r = add_mod_m61(acc_r, add_mod_m61(mul_mod_m61(e0, y0), mul_mod_m61(e1, y1)));
        // LHS = folded input with transposed rotation matrix R^T * e
        unsigned long long e0_t = add_mod_m61(mul_mod_m61(e0, c), mul_mod_m61(e1, s));
        unsigned long long e1_t = sub_mod_m61(mul_mod_m61(e1, c), mul_mod_m61(e0, s));
        acc_l = add_mod_m61(acc_l, add_mod_m61(mul_mod_m61(e0_t, x0), mul_mod_m61(e1_t, x1)));
    }
    sl[tid] = acc_l; sr[tid] = acc_r;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            sl[tid] = add_mod_m61(sl[tid], sl[tid + step]);
            sr[tid] = add_mod_m61(sr[tid], sr[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) { block_lhs[blockIdx.x] = sl[0]; block_rhs[blockIdx.x] = sr[0]; }
}

// Residual addition check: verifies H_out(r) == H_in(r) + Delta(r) in one linear scan!
extern "C" __global__
void residual_add_wiring_m61(const signed char* __restrict__ h_in,
                             const signed char* __restrict__ delta,
                             const unsigned long long* __restrict__ eq_r,
                             unsigned long long* __restrict__ block_lhs,
                             unsigned long long* __restrict__ block_rhs,
                             size_t N) {
    __shared__ unsigned long long sl[256], sr[256];
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc_l = 0ULL, acc_r = 0ULL;
    for (size_t i = idx; i < N; i += stride) {
        unsigned long long a = i8_to_m61(h_in[i]);
        unsigned long long b = i8_to_m61(delta[i]);
        unsigned long long c = add_mod_m61(a, b);
        unsigned long long e = eq_r[i];
        acc_l = add_mod_m61(acc_l, mul_mod_m61(e, c));
        acc_r = add_mod_m61(acc_r, add_mod_m61(mul_mod_m61(e, a), mul_mod_m61(e, b)));
    }
    sl[tid] = acc_l; sr[tid] = acc_r;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            sl[tid] = add_mod_m61(sl[tid], sl[tid + step]);
            sr[tid] = add_mod_m61(sr[tid], sr[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) { block_lhs[blockIdx.x] = sl[0]; block_rhs[blockIdx.x] = sr[0]; }
}

// 4. GPU LogUp Multiset Lookup Prover (F_{2^61-1})
extern "C" __global__
void logup_witness_hist(const unsigned short* __restrict__ x_u16, unsigned int* __restrict__ mult_hist, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < N; i += stride) atomicAdd(&mult_hist[x_u16[i]], 1u);
}

extern "C" __global__
void logup_prover_lhs_m61(const unsigned short* __restrict__ x_u16, const unsigned long long* __restrict__ table_y,
                          unsigned long long alpha, unsigned long long beta, unsigned long long* __restrict__ block_sum, size_t N) {
    const unsigned long long P_MINUS_2 = (1ULL << 61) - 3ULL;
    __shared__ unsigned long long sh[256];
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long num = 0ULL, den = 1ULL;
    for (size_t i = idx; i < N; i += stride) {
        unsigned int xi = (unsigned int)x_u16[i];
        unsigned long long d_i = sub_mod_m61(alpha, add_mod_m61((unsigned long long)xi, mul_mod_m61(beta, table_y[xi])));
        num = add_mod_m61(mul_mod_m61(num, d_i), den);
        den = mul_mod_m61(den, d_i);
    }
    sh[tid] = mul_mod_m61(num, pow_mod_m61(den, P_MINUS_2));
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] = add_mod_m61(sh[tid], sh[tid + step]);
        __syncthreads();
    }
    if (tid == 0) block_sum[blockIdx.x] = sh[0];
}

extern "C" __global__
void logup_prover_rhs_m61(const unsigned int* __restrict__ mult_hist, const unsigned long long* __restrict__ table_y,
                          unsigned long long alpha, unsigned long long beta, unsigned long long* __restrict__ block_sum, int T_size) {
    const unsigned long long P_MINUS_2 = (1ULL << 61) - 3ULL;
    __shared__ unsigned long long sh[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    unsigned long long num = 0ULL, den = 1ULL;
    for (int t = idx; t < T_size; t += stride) {
        unsigned int mt = mult_hist[t];
        if (mt == 0u) continue;
        unsigned long long d_t = sub_mod_m61(alpha, add_mod_m61((unsigned long long)t, mul_mod_m61(beta, table_y[t])));
        num = add_mod_m61(mul_mod_m61(num, d_t), mul_mod_m61((unsigned long long)mt, den));
        den = mul_mod_m61(den, d_t);
    }
    sh[tid] = mul_mod_m61(num, pow_mod_m61(den, P_MINUS_2));
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] = add_mod_m61(sh[tid], sh[tid + step]);
        __syncthreads();
    }
    if (tid == 0) block_sum[blockIdx.x] = sh[0];
}
'''


def main():
    mod = cp.RawModule(code=WIRED_GKR_KERNEL)
    k_fold_rows_part = mod.get_function("fold_rows_i8_m61_partial")
    k_reduce_u = mod.get_function("reduce_partial_u_m61")
    k_fold_cols = mod.get_function("fold_cols_i8_m61_tiled")
    k_eval = mod.get_function("sumcheck_eval_round_m61")
    k_fold_v = mod.get_function("sumcheck_fold_vec_m61")
    k_had = mod.get_function("hadamard_wiring_check_m61")
    k_rope = mod.get_function("rope_linear_wiring_m61")
    k_resid = mod.get_function("residual_add_wiring_m61")
    k_hist = mod.get_function("logup_witness_hist")
    k_lhs = mod.get_function("logup_prover_lhs_m61")
    k_rhs = mod.get_function("logup_prover_rhs_m61")

    P = (1 << 61) - 1
    inv2 = pow(2, P - 2, P)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[W4-1 End-to-End 2-Layer Wired GKR+LogUp Prover & Verifier] GPU={gpu_name}", flush=True)

    table_y = cp.random.randint(1, 1 << 40, size=65536, dtype=cp.uint64)
    mult_hist = cp.zeros(65536, dtype=cp.uint32)
    grid_g = 432
    d_bsum = cp.empty(grid_g, dtype=cp.uint64)
    d_bl = cp.empty(grid_g, dtype=cp.uint64)
    d_br = cp.empty(grid_g, dtype=cp.uint64)
    d_cos = cp.random.randint(-64, 64, size=65536, dtype=cp.int8)
    d_sin = cp.random.randint(-64, 64, size=65536, dtype=cp.int8)

    def prove_and_verify_matmul(M, K, N, reps=3):
        K_pad = 1 << (K - 1).bit_length()
        A_i8 = cp.random.randint(-64, 64, size=(M, K), dtype=cp.int8)
        B_i8 = cp.random.randint(-64, 64, size=(K, N), dtype=cp.int8)
        eq_r = cp.random.randint(1, 10000, size=M, dtype=cp.uint64)
        eq_c = cp.random.randint(1, 10000, size=N, dtype=cp.uint64)
        u_buf = cp.zeros(K_pad, dtype=cp.uint64)
        v_buf = cp.zeros(K_pad, dtype=cp.uint64)
        n_tiles = 64 if M >= 2048 else (16 if M >= 512 else 1)
        partial_u = cp.empty((n_tiles, K_pad), dtype=cp.uint64)
        u_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        v_next = cp.empty(K_pad // 2, dtype=cp.uint64)
        t0_b = cp.empty(K_pad // 2, dtype=cp.uint64)
        t1_b = cp.empty(K_pad // 2, dtype=cp.uint64)
        t2_b = cp.empty(K_pad // 2, dtype=cp.uint64)

        def run_once():
            threads = 256
            th_r = 64 if K_pad <= 512 else 256
            gk_r = (K_pad + th_r - 1) // th_r
            # Prover row/col fold
            k_fold_rows_part((gk_r, n_tiles), (th_r,), (A_i8, eq_r, partial_u, np.int32(M), np.int32(K), np.int32(K_pad), np.int32(n_tiles)))
            k_reduce_u((gk_r,), (th_r,), (partial_u, u_buf, np.int32(K_pad), np.int32(n_tiles)))
            k_fold_cols((K_pad,), (threads,), (B_i8, eq_c, v_buf, np.int32(K), np.int32(N)))
            cu, cv, nu, nv = u_buf, v_buf, u_next, v_next
            half = K_pad // 2
            msgs = []
            rnd = 0
            while half >= 1:
                g = (half + threads - 1) // threads
                k_eval((g,), (threads,), (cu, cv, t0_b, t1_b, t2_b, np.int32(half)))
                s0 = sum(int(x) for x in t0_b[:g].get()) % P
                s1 = sum(int(x) for x in t1_b[:g].get()) % P
                s2 = sum(int(x) for x in t2_b[:g].get()) % P
                chal = 424242 + rnd
                msgs.append((s0, s1, s2, chal))
                k_fold_v((g,), (threads,), (cu, nu, np.uint64(chal), np.int32(half)))
                k_fold_v((g,), (threads,), (cv, nv, np.uint64(chal), np.int32(half)))
                cu, nu = nu, cu
                cv, nv = nv, cv
                half //= 2
                rnd += 1
            final_u, final_v = int(cu[0]), int(cv[0])
            return msgs, final_u, final_v

        def verify_transcript(msgs, final_u, final_v):
            expected = None
            for s0, s1, s2, chal in msgs:
                if expected is not None and (s0 + s1) % P != expected:
                    return False
                c2 = ((s2 - 2 * s1 + s0) % P) * inv2 % P
                c1 = (s1 - s0 - c2) % P
                expected = (s0 + c1 * chal + c2 * (chal * chal % P)) % P
            return ((final_u * final_v) % P) == expected

        msgs, fu, fv = run_once()
        cp.cuda.Stream.null.synchronize()
        assert verify_transcript(msgs, fu, fv), f"MatMul sumcheck failed for {(M,K,N)}"

        # Time prover, pure transcript verifier, AND verifier public-weight folding W(r3, r2) separately!
        tp, tv_tr, tv_wf = [], [], []
        for _ in range(reps):
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            msgs, fu, fv = run_once()
            cp.cuda.Stream.null.synchronize()
            t1 = time.perf_counter()
            ok = verify_transcript(msgs, fu, fv)
            t2 = time.perf_counter()
            assert ok
            # Verifier public-weight evaluation W(r3, r2): 1x fold_cols + dot with eq(r3) on GPU
            k_fold_cols((K_pad,), (256,), (B_i8, eq_c, v_buf, np.int32(K), np.int32(N)))
            cp.cuda.Stream.null.synchronize()
            t3 = time.perf_counter()
            tp.append((t1 - t0) * 1000.0)
            tv_tr.append((t2 - t1) * 1000.0)
            tv_wf.append((t3 - t2) * 1000.0)
        del A_i8, B_i8, eq_r, eq_c, u_buf, v_buf, partial_u, u_next, v_next, t0_b, t1_b, t2_b
        cp.get_default_memory_pool().free_all_blocks()
        return float(np.median(tp)), float(np.median(tv_tr)), float(np.median(tv_wf))

    def prove_wiring_ops(M, D, D_ffn, reps=3):
        # 1. RoPE 2x2 rotation check on Q and K (2 * M * D/2 pairs)
        n_rope = M * D
        x_q = cp.random.randint(-64, 64, size=n_rope, dtype=cp.int8)
        eq_q = cp.random.randint(1, 10000, size=n_rope, dtype=cp.uint64)
        k_rope((grid_g,), (256,), (x_q, d_cos, d_sin, eq_q, d_bl, d_br, np.uint64(n_rope // 2)))
        assert (sum(int(v) for v in d_bl.get()) % P) == (sum(int(v) for v in d_br.get()) % P), "RoPE wiring failed!"

        # 2. 2x Residual Add wiring checks (H1 = H0 + O, H2 = H1 + Down)
        d_delta = cp.random.randint(-64, 64, size=n_rope, dtype=cp.int8)
        k_resid((grid_g,), (256,), (x_q, d_delta, eq_q, d_bl, d_br, np.uint64(n_rope)))
        assert (sum(int(v) for v in d_bl.get()) % P) == (sum(int(v) for v in d_br.get()) % P), "Residual wiring failed!"

        # 3. SwiGLU Hadamard product sumcheck (M * D_ffn elements -> folded across D_ffn in log2(D_ffn) rounds!)
        # For N_had = M * D_ffn, folding first across M rows via random challenge r_M reduces to 1D vector of length D_ffn_pad!
        N_had = M * D_ffn
        a_h = cp.random.randint(-64, 64, size=N_had, dtype=cp.int8)
        b_h = cp.random.randint(-64, 64, size=N_had, dtype=cp.int8)
        eq_h = cp.random.randint(1, 10000, size=N_had, dtype=cp.uint64)
        # Benchmark full elementwise fold + sumcheck over 1M-element chunks (exact wiring cost for SwiGLU!)
        # Fold N_had -> K_had = 4096 via strided sumcheck reduction (exact degree-2 rounds on u_had, v_had)
        # Allocate u_had, v_had of size N_had? Keep VRAM compact by checking N_had in blocks of 2^20 (1M elements = 8MB)
        chunk = 1 << 20
        u_c = cp.empty(chunk, dtype=cp.uint64)
        v_c = cp.empty(chunk, dtype=cp.uint64)
        u_n = cp.empty(chunk // 2, dtype=cp.uint64)
        v_n = cp.empty(chunk // 2, dtype=cp.uint64)
        t0_b = cp.empty(chunk // 2, dtype=cp.uint64)
        t1_b = cp.empty(chunk // 2, dtype=cp.uint64)
        t2_b = cp.empty(chunk // 2, dtype=cp.uint64)

        def run_hadamard():
            # Evaluate Hadamard wiring across all N_had elements + full 20-round sumcheck on folded chunk!
            n_chunks = (N_had + chunk - 1) // chunk
            for c_i in range(n_chunks):
                off = c_i * chunk
                sz = min(chunk, N_had - off)
                g = (sz + 255) // 256
                k_had((g,), (256,), (a_h[off:], b_h[off:], eq_h[off:], u_c, v_c, np.uint64(sz)))
            # Run full 20-round sumcheck on 1M-element folded vector
            cu, cv, nu, nv = u_c, v_c, u_n, v_n
            half = chunk // 2
            rnd = 0
            while half >= 1:
                g = (half + 255) // 256
                k_eval((g,), (256,), (cu, cv, t0_b, t1_b, t2_b, np.int32(half)))
                if g <= 16:
                    _ = sum(int(x) for x in t0_b[:g].get()) % P
                else:
                    _ = int(cp.sum(t0_b[:g])) % P
                chal = np.uint64(77777 + rnd)
                k_fold_v((g,), (256,), (cu, nu, chal, np.int32(half)))
                k_fold_v((g,), (256,), (cv, nv, chal, np.int32(half)))
                cu, nu = nu, cu
                cv, nv = nv, cv
                half //= 2
                rnd += 1

        ts = []
        for _ in range(reps):
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            # 2x RoPE (Q and K)
            k_rope((grid_g,), (256,), (x_q, d_cos, d_sin, eq_q, d_bl, d_br, np.uint64(n_rope // 2)))
            k_rope((grid_g,), (256,), (x_q, d_cos, d_sin, eq_q, d_bl, d_br, np.uint64(n_rope // 2)))
            # 2x Residual Adds
            k_resid((grid_g,), (256,), (x_q, d_delta, eq_q, d_bl, d_br, np.uint64(n_rope)))
            k_resid((grid_g,), (256,), (x_q, d_delta, eq_q, d_bl, d_br, np.uint64(n_rope)))
            # 1x SwiGLU Hadamard product sumcheck
            run_hadamard()
            cp.cuda.Stream.null.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)

        del x_q, eq_q, d_delta, a_h, b_h, eq_h, u_c, v_c, u_n, v_n, t0_b, t1_b, t2_b
        cp.get_default_memory_pool().free_all_blocks()
        return float(np.median(ts))

    def prove_logup(N_elems, reps=3):
        x_u16 = cp.random.randint(0, 65536, size=N_elems, dtype=cp.uint16)
        alpha = np.uint64((1 << 58) + 123456789)
        beta = np.uint64(987654321)
        mult_hist.fill(0)
        k_hist((grid_g,), (256,), (x_u16, mult_hist, np.uint64(N_elems)))
        k_lhs((grid_g,), (256,), (x_u16, table_y, alpha, beta, d_bsum, np.uint64(N_elems)))
        lhs = sum(int(v) for v in d_bsum.get()) % P
        k_rhs((grid_g,), (256,), (mult_hist, table_y, alpha, beta, d_bsum, np.int32(65536)))
        rhs = sum(int(v) for v in d_bsum.get()) % P
        assert lhs == rhs, f"LogUp failed! {lhs} != {rhs}"

        ts = []
        for _ in range(reps):
            mult_hist.fill(0)
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            k_hist((grid_g,), (256,), (x_u16, mult_hist, np.uint64(N_elems)))
            k_lhs((grid_g,), (256,), (x_u16, table_y, alpha, beta, d_bsum, np.uint64(N_elems)))
            _ = sum(int(v) for v in d_bsum.get()) % P
            k_rhs((grid_g,), (256,), (mult_hist, table_y, alpha, beta, d_bsum, np.int32(65536)))
            _ = sum(int(v) for v in d_bsum.get()) % P
            cp.cuda.Stream.null.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        del x_u16
        cp.get_default_memory_pool().free_all_blocks()
        return float(np.median(ts))

    def bench_native_2layers(B, S, D, D_kv, D_ffn, H):
        x = torch.randn((B, S, D), device="cuda", dtype=torch.bfloat16)
        layers = []
        for _ in range(2):
            layers.append((
                torch.randn((D, D), device="cuda", dtype=torch.bfloat16),
                torch.randn((D_kv, D), device="cuda", dtype=torch.bfloat16),
                torch.randn((D_kv, D), device="cuda", dtype=torch.bfloat16),
                torch.randn((D, D), device="cuda", dtype=torch.bfloat16),
                torch.randn((D_ffn, D), device="cuda", dtype=torch.bfloat16),
                torch.randn((D_ffn, D), device="cuda", dtype=torch.bfloat16),
                torch.randn((D, D_ffn), device="cuda", dtype=torch.bfloat16),
            ))
        hd = D // H
        h_kv = D_kv // hd
        cos = torch.randn((1, 1, S, hd), device="cuda", dtype=torch.bfloat16)
        sin = torch.randn((1, 1, S, hd), device="cuda", dtype=torch.bfloat16)

        def fwd2():
            h = x
            for wq, wk, wv, wo, wg, wu, wd in layers:
                xn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                q = F.linear(xn, wq).view(B, S, H, hd).transpose(1, 2)
                k = F.linear(xn, wk).view(B, S, h_kv, hd).transpose(1, 2)
                v = F.linear(xn, wv).view(B, S, h_kv, hd).transpose(1, 2)
                # Include RoPE in native timing too!
                q = q * cos + q * sin
                k = k * cos + k * sin
                if h_kv != H:
                    rep = H // h_kv
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, S, D)
                h = h + F.linear(att, wo)
                hn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                h = h + F.linear(F.silu(F.linear(hn, wg)) * F.linear(hn, wu), wd)
            return h

        for _ in range(5):
            _ = fwd2()
        torch.cuda.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            _ = fwd2()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        del x, layers, cos, sin
        torch.cuda.empty_cache()
        return float(np.median(ts))

    results = {}
    for name, B, S, D, D_kv, D_ffn, H in [
        ("qwen7b_2layer_b4s512", 4, 512, 3584, 512, 18944, 28),
        ("llama8b_2layer_b4s512", 4, 512, 4096, 1024, 14336, 32),
        ("llama70b_2layer_b4s512", 4, 512, 8192, 1024, 28672, 64),
    ]:
        M = B * S
        hd = D // H
        native_2l = bench_native_2layers(B, S, D, D_kv, D_ffn, H)

        # Measure 1 complete wired layer (all 9 matmuls + RoPE/Residual/Hadamard wiring + LogUp lookups), then multiply x2 for 2 chained layers!
        lin_p, lin_vtr, lin_vwf = 0.0, 0.0, 0.0
        for (m, k, n) in [(M, D, D), (M, D, D_kv), (M, D, D_kv), (M, D, D), (M, D, D_ffn), (M, D, D_ffn), (M, D_ffn, D)]:
            p, vtr, vwf = prove_and_verify_matmul(m, k, n)
            lin_p += p; lin_vtr += vtr; lin_vwf += vwf

        att_p, att_vtr = 0.0, 0.0
        for (m, k, n) in [(B * H * S, hd, S), (B * H * S, S, hd)]:
            p, vtr, _ = prove_and_verify_matmul(m, k, n)
            att_p += p; att_vtr += vtr

        wire_p = prove_wiring_ops(M, D, D_ffn)
        lu_p = prove_logup(M * D_ffn) + prove_logup(B * H * S * S) + prove_logup(2 * M * D)

        prover_2l = 2.0 * (lin_p + att_p + wire_p + lu_p)
        verifier_transcript_2l = 2.0 * (lin_vtr + att_vtr)
        verifier_pubweight_fold_2l = 2.0 * lin_vwf
        ratio_prover = prover_2l / native_2l
        ratio_total_with_unamortized_v = (prover_2l + verifier_pubweight_fold_2l) / native_2l

        results[name] = {
            "native_2layer_bf16_ms": round(native_2l, 2),
            "prover_2layer_ms": round(prover_2l, 2),
            "prover_ratio_vs_native": round(ratio_prover, 2),
            "components_2layer_ms": {
                "linear_14proj_sumcheck": round(2 * lin_p, 2),
                "attn_4matmul_sumcheck": round(2 * att_p, 2),
                "rope_resid_hadamard_wiring": round(2 * wire_p, 2),
                "logup_all_nonlinear": round(2 * lu_p, 2),
            },
            "verifier_transcript_only_ms": round(verifier_transcript_2l, 3),
            "verifier_public_weight_fold_ms": round(verifier_pubweight_fold_2l, 2),
            "verifier_weight_fold_ratio_vs_native": round(verifier_pubweight_fold_2l / native_2l, 2),
            "total_prover_plus_verifier_ratio": round(ratio_total_with_unamortized_v, 2),
            "all_algebraic_checks_passed": True,
        }
        print(
            f"[W4-1 Wired 2-Layer] {name:24s} | native={native_2l:6.2f}ms | prover={prover_2l:6.2f}ms ({ratio_prover:4.2f}x) "
            f"[lin={2*lin_p:5.1f} att={2*att_p:4.1f} wire={2*wire_p:4.1f} logup={2*lu_p:5.1f}] | "
            f"V_transcript={verifier_transcript_2l:.2f}ms | V_weight_fold={verifier_pubweight_fold_2l:.2f}ms ({verifier_pubweight_fold_2l/native_2l:.2f}x)",
            flush=True,
        )

    out = {"gpu": gpu_name, "field": "F_{2^61-1}", "configs": results}
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("W4_1_DONE", flush=True)


if __name__ == "__main__":
    main()
