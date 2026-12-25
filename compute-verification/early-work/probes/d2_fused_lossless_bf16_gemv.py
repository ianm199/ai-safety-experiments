#!/usr/bin/env python3
"""
Wave 6 Deep Thread D2: Fused Register-Dequantizing Lossless BF16 Nibble-LUT GEMV Kernel
on real Qwen2.5-7B-Instruct weight matrices.

Tests whether reading 25%-smaller packed BF16 weights (4-bit exponent nibble + 8-bit low byte + 0.035% sparse escape patch)
directly into registers beats raw uncompressed cuBLAS BF16 and a matched raw-BF16 streaming GEMV on decode (B=1, 2, 4, 8).
"""
import json
import os
import time
import cupy as cp
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

FUSED_NIBBLE_CUDA = r'''
// Vectorized 8-weight inner loop: uint2 low_bytes (8B) + uint32 nib8 (4B) = 12 bytes/iter vs 16 bytes raw BF16 (-25% traffic).
// Compile-time B_CONST keeps accumulators strictly in registers with zero local-memory spills.
template<int B_CONST>
__device__ __forceinline__ void fused_nibble_gemv_impl(
    const uint2* __restrict__ low_u64,
    const unsigned int* __restrict__ nib_u32,
    const unsigned char* __restrict__ lut16,
    const float4* __restrict__ X_f4,
    float* __restrict__ Y_f32,
    int N, int K) {
    __shared__ unsigned char s_lut[16];
    int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = lut16[tid];
    __syncthreads();

    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int warps_per_blk = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_blk + warp_in_blk;
    if (row >= N) return;

    int k8 = K >> 3;
    int k4 = K >> 2;
    size_t row_off = (size_t)row * (size_t)k8;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; b++) acc[b] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint2 lo8 = __ldg(&low_u64[row_off + i]);
        unsigned int nb8 = __ldg(&nib_u32[row_off + i]);

        unsigned int lo_a = lo8.x;
        unsigned int lo_b = lo8.y;

        float w0 = __uint_as_float((((unsigned int)s_lut[ nb8        & 0xFu] << 8) | ( lo_a        & 0xFFu)) << 16);
        float w1 = __uint_as_float((((unsigned int)s_lut[(nb8 >>  4) & 0xFu] << 8) | ((lo_a >>  8) & 0xFFu)) << 16);
        float w2 = __uint_as_float((((unsigned int)s_lut[(nb8 >>  8) & 0xFu] << 8) | ((lo_a >> 16) & 0xFFu)) << 16);
        float w3 = __uint_as_float((((unsigned int)s_lut[(nb8 >> 12) & 0xFu] << 8) | ((lo_a >> 24) & 0xFFu)) << 16);
        float w4 = __uint_as_float((((unsigned int)s_lut[(nb8 >> 16) & 0xFu] << 8) | ( lo_b        & 0xFFu)) << 16);
        float w5 = __uint_as_float((((unsigned int)s_lut[(nb8 >> 20) & 0xFu] << 8) | ((lo_b >>  8) & 0xFFu)) << 16);
        float w6 = __uint_as_float((((unsigned int)s_lut[(nb8 >> 24) & 0xFu] << 8) | ((lo_b >> 16) & 0xFFu)) << 16);
        float w7 = __uint_as_float((((unsigned int)s_lut[(nb8 >> 28) & 0xFu] << 8) | ((lo_b >> 24) & 0xFFu)) << 16);

        int c4 = i << 1;
        #pragma unroll
        for (int b = 0; b < B_CONST; b++) {
            float4 xa = __ldg(&X_f4[(size_t)b * k4 + c4]);
            float4 xb = __ldg(&X_f4[(size_t)b * k4 + c4 + 1]);
            acc[b] = fmaf(w0, xa.x, acc[b]);
            acc[b] = fmaf(w1, xa.y, acc[b]);
            acc[b] = fmaf(w2, xa.z, acc[b]);
            acc[b] = fmaf(w3, xa.w, acc[b]);
            acc[b] = fmaf(w4, xb.x, acc[b]);
            acc[b] = fmaf(w5, xb.y, acc[b]);
            acc[b] = fmaf(w6, xb.z, acc[b]);
            acc[b] = fmaf(w7, xb.w, acc[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; b++) {
        float val = acc[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) Y_f32[(size_t)b * N + row] = val;
    }
}

// Matched raw-BF16 streaming GEMV (reads uint4 = 16 bytes = 8 BF16 weights per iter) to isolate pure -25% bandwidth gain.
template<int B_CONST>
__device__ __forceinline__ void raw_bf16_gemv_impl(
    const uint4* __restrict__ W_u128,
    const float4* __restrict__ X_f4,
    float* __restrict__ Y_f32,
    int N, int K) {
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;
    int lane = tid & 31;
    int warps_per_blk = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_blk + warp_in_blk;
    if (row >= N) return;

    int k8 = K >> 3;
    int k4 = K >> 2;
    size_t row_off = (size_t)row * (size_t)k8;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; b++) acc[b] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 v = __ldg(&W_u128[row_off + i]);
        float w0 = __uint_as_float((v.x & 0xFFFFu) << 16);
        float w1 = __uint_as_float(v.x & 0xFFFF0000u);
        float w2 = __uint_as_float((v.y & 0xFFFFu) << 16);
        float w3 = __uint_as_float(v.y & 0xFFFF0000u);
        float w4 = __uint_as_float((v.z & 0xFFFFu) << 16);
        float w5 = __uint_as_float(v.z & 0xFFFF0000u);
        float w6 = __uint_as_float((v.w & 0xFFFFu) << 16);
        float w7 = __uint_as_float(v.w & 0xFFFF0000u);

        int c4 = i << 1;
        #pragma unroll
        for (int b = 0; b < B_CONST; b++) {
            float4 xa = __ldg(&X_f4[(size_t)b * k4 + c4]);
            float4 xb = __ldg(&X_f4[(size_t)b * k4 + c4 + 1]);
            acc[b] = fmaf(w0, xa.x, acc[b]);
            acc[b] = fmaf(w1, xa.y, acc[b]);
            acc[b] = fmaf(w2, xa.z, acc[b]);
            acc[b] = fmaf(w3, xa.w, acc[b]);
            acc[b] = fmaf(w4, xb.x, acc[b]);
            acc[b] = fmaf(w5, xb.y, acc[b]);
            acc[b] = fmaf(w6, xb.z, acc[b]);
            acc[b] = fmaf(w7, xb.w, acc[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; b++) {
        float val = acc[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) Y_f32[(size_t)b * N + row] = val;
    }
}

extern "C" __global__ void fused_nibble_gemv_b1(const uint2* lo, const unsigned int* nb, const unsigned char* lut, const float4* X, float* Y, int N, int K) { fused_nibble_gemv_impl<1>(lo, nb, lut, X, Y, N, K); }
extern "C" __global__ void fused_nibble_gemv_b2(const uint2* lo, const unsigned int* nb, const unsigned char* lut, const float4* X, float* Y, int N, int K) { fused_nibble_gemv_impl<2>(lo, nb, lut, X, Y, N, K); }
extern "C" __global__ void fused_nibble_gemv_b4(const uint2* lo, const unsigned int* nb, const unsigned char* lut, const float4* X, float* Y, int N, int K) { fused_nibble_gemv_impl<4>(lo, nb, lut, X, Y, N, K); }
extern "C" __global__ void fused_nibble_gemv_b8(const uint2* lo, const unsigned int* nb, const unsigned char* lut, const float4* X, float* Y, int N, int K) { fused_nibble_gemv_impl<8>(lo, nb, lut, X, Y, N, K); }

extern "C" __global__ void raw_bf16_gemv_b1(const uint4* W, const float4* X, float* Y, int N, int K) { raw_bf16_gemv_impl<1>(W, X, Y, N, K); }
extern "C" __global__ void raw_bf16_gemv_b2(const uint4* W, const float4* X, float* Y, int N, int K) { raw_bf16_gemv_impl<2>(W, X, Y, N, K); }
extern "C" __global__ void raw_bf16_gemv_b4(const uint4* W, const float4* X, float* Y, int N, int K) { raw_bf16_gemv_impl<4>(W, X, Y, N, K); }
extern "C" __global__ void raw_bf16_gemv_b8(const uint4* W, const float4* X, float* Y, int N, int K) { raw_bf16_gemv_impl<8>(W, X, Y, N, K); }

extern "C" __global__
void sparse_escape_patch_gemv(const unsigned int* __restrict__ esc_row,
                              const unsigned int* __restrict__ esc_col,
                              const float* __restrict__ esc_delta_w,
                              const float* __restrict__ X_f32,
                              float* __restrict__ Y_f32,
                              int B, int N, int K, int n_esc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int e = idx; e < n_esc; e += stride) {
        int r = (int)esc_row[e];
        int c = (int)esc_col[e];
        float dw = esc_delta_w[e];
        for (int b = 0; b < B; b++) {
            atomicAdd(&Y_f32[(size_t)b * N + r], dw * X_f32[(size_t)b * K + c]);
        }
    }
}
'''


def pack_bf16_matrix(W_bf16: torch.Tensor):
    N, K = W_bf16.shape
    assert K % 8 == 0
    w_u16 = W_bf16.detach().contiguous().view(torch.uint16).cpu().numpy()
    w_f32 = W_bf16.detach().float().cpu().numpy()
    hi = (w_u16 >> 8).astype(np.uint8)
    lo = (w_u16 & 0xFF).astype(np.uint8)
    counts = np.bincount(hi.reshape(-1), minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)
    lut16 = np.append(top15, np.uint8(0))
    enc = np.full(256, 15, dtype=np.uint8)
    for code, bval in enumerate(top15):
        enc[bval] = code
    codes = enc[hi]  # [N, K]

    # Pack 8 nibbles per uint32 along K, and 8 low bytes per uint64 along K
    c8 = codes.reshape(N, K // 8, 8).astype(np.uint32)
    nib_u32 = (
        c8[:, :, 0]
        | (c8[:, :, 1] << 4)
        | (c8[:, :, 2] << 8)
        | (c8[:, :, 3] << 12)
        | (c8[:, :, 4] << 16)
        | (c8[:, :, 5] << 20)
        | (c8[:, :, 6] << 24)
        | (c8[:, :, 7] << 28)
    ).astype(np.uint32)
    low_u64 = np.ascontiguousarray(lo).view(np.uint64).copy()

    er, ec = np.nonzero(codes == 15)
    er = er.astype(np.uint32)
    ec = ec.astype(np.uint32)
    ph_u32 = (lo[er, ec].astype(np.uint32)) << 16
    ph_f32 = ph_u32.view(np.float32)
    delta_w = (w_f32[er, ec] - ph_f32).astype(np.float32)

    raw_bytes = N * K * 2
    packed_bytes = low_u64.nbytes + nib_u32.nbytes + lut16.nbytes + er.nbytes + ec.nbytes + delta_w.nbytes
    return {
        "N": N, "K": K,
        "d_low": cp.asarray(low_u64),
        "d_nib": cp.asarray(nib_u32),
        "d_lut": cp.asarray(lut16),
        "d_er": cp.asarray(er),
        "d_ec": cp.asarray(ec),
        "d_dw": cp.asarray(delta_w),
        "n_esc": int(er.size),
        "esc_pct": round(100.0 * er.size / (N * K), 4),
        "vram_saved_pct": round(100.0 * (1.0 - packed_bytes / raw_bytes), 2),
    }


def main():
    mod = cp.RawModule(code=FUSED_NIBBLE_CUDA)
    k_fused = {b: mod.get_function(f"fused_nibble_gemv_b{b}") for b in (1, 2, 4, 8)}
    k_raw = {b: mod.get_function(f"raw_bf16_gemv_b{b}") for b in (1, 2, 4, 8)}
    k_esc = mod.get_function("sparse_escape_patch_gemv")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[D2 Fused Lossless BF16 Nibble-LUT Register GEMV] GPU={gpu_name}", flush=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda")
    l0 = model.model.layers[0]
    targets = [
        ("qwen7b_q_proj_3584x3584", l0.self_attn.q_proj.weight.detach().contiguous().clone()),
        ("qwen7b_gate_proj_18944x3584", l0.mlp.gate_proj.weight.detach().contiguous().clone()),
        ("qwen7b_down_proj_3584x18944", l0.mlp.down_proj.weight.detach().contiguous().clone()),
    ]
    del model
    torch.cuda.empty_cache()

    results = {}
    for label, W_bf16 in targets:
        N, K = W_bf16.shape
        pk = pack_bf16_matrix(W_bf16)
        W_u16_cp = cp.asarray(W_bf16.view(torch.uint16))
        results[label] = {
            "shape": [N, K],
            "escape_pct": pk["esc_pct"],
            "vram_saved_pct": pk["vram_saved_pct"],
            "batches": {},
        }
        for B in (1, 2, 4, 8):
            X_bf16 = torch.randn((B, K), device="cuda", dtype=torch.bfloat16)
            X_f32_cp = cp.asarray(X_bf16.float().contiguous())
            Y_cp = cp.empty((B, N), dtype=cp.float32)
            Y_raw_cp = cp.empty((B, N), dtype=cp.float32)

            # 1. cuBLAS BF16 F.linear reference
            for _ in range(15):
                Y_ref = F.linear(X_bf16, W_bf16)
            torch.cuda.synchronize()
            tr = []
            for _ in range(50):
                t0 = time.perf_counter()
                Y_ref = F.linear(X_bf16, W_bf16)
                torch.cuda.synchronize()
                tr.append((time.perf_counter() - t0) * 1000.0)
            cublas_ms = float(np.median(tr))

            warps_per_blk = 8
            grid = (N + warps_per_blk - 1) // warps_per_blk
            g_esc = max(1, min(232, (pk["n_esc"] + 255) // 256))

            # 2. Matched Raw BF16 streaming GEMV
            def run_raw():
                k_raw[B]((grid,), (warps_per_blk * 32,), (W_u16_cp, X_f32_cp, Y_raw_cp, np.int32(N), np.int32(K)))

            for _ in range(15):
                run_raw()
            cp.cuda.Stream.null.synchronize()
            traw = []
            for _ in range(50):
                t0 = time.perf_counter()
                run_raw()
                cp.cuda.Stream.null.synchronize()
                traw.append((time.perf_counter() - t0) * 1000.0)
            raw_gemv_ms = float(np.median(traw))

            # 3. Fused Lossless Nibble-LUT GEMV + Sparse Escape Epilogue
            def run_fused():
                k_fused[B]((grid,), (warps_per_blk * 32,), (pk["d_low"], pk["d_nib"], pk["d_lut"], X_f32_cp, Y_cp, np.int32(N), np.int32(K)))
                if pk["n_esc"] > 0:
                    k_esc((g_esc,), (256,), (pk["d_er"], pk["d_ec"], pk["d_dw"], X_f32_cp, Y_cp, np.int32(B), np.int32(N), np.int32(K), np.int32(pk["n_esc"])))

            for _ in range(15):
                run_fused()
            cp.cuda.Stream.null.synchronize()
            tf = []
            for _ in range(50):
                t0 = time.perf_counter()
                run_fused()
                cp.cuda.Stream.null.synchronize()
                tf.append((time.perf_counter() - t0) * 1000.0)
            fused_ms = float(np.median(tf))

            Y_exact_f32 = F.linear(X_bf16.float(), W_bf16.float())
            Y_fused_t = torch.as_tensor(Y_cp, device="cuda")
            max_abs_diff = float((Y_fused_t - Y_exact_f32).abs().max().item())
            bf16_exact_match = bool(torch.equal(Y_fused_t.to(torch.bfloat16), Y_exact_f32.to(torch.bfloat16)))
            speedup_vs_cublas = cublas_ms / fused_ms
            speedup_vs_raw = raw_gemv_ms / fused_ms
            raw_gb = (N * K * 2) / 1e9
            packed_gb = (N * K * 1.5) / 1e9
            eff_bw_fused = raw_gb / (fused_ms / 1000.0)
            phys_bw_fused = packed_gb / (fused_ms / 1000.0)
            eff_bw_cublas = raw_gb / (cublas_ms / 1000.0)

            results[label]["batches"][f"B{B}"] = {
                "cublas_bf16_ms": round(cublas_ms, 4),
                "raw_gemv_bf16_ms": round(raw_gemv_ms, 4),
                "fused_nibble_ms": round(fused_ms, 4),
                "speedup_vs_cublas": round(speedup_vs_cublas, 3),
                "speedup_vs_raw_gemv": round(speedup_vs_raw, 3),
                "cublas_eff_bw_gbs": round(eff_bw_cublas, 1),
                "fused_eff_bw_gbs": round(eff_bw_fused, 1),
                "fused_phys_bw_gbs": round(phys_bw_fused, 1),
                "max_abs_diff_vs_f32": round(max_abs_diff, 6),
                "bf16_bit_exact_match": bf16_exact_match,
            }
            print(
                f"[D2] {label:28s} B={B} | cuBLAS={cublas_ms:.4f}ms ({eff_bw_cublas:5.1f}GB/s) | "
                f"RawGEMV={raw_gemv_ms:.4f}ms | Fused={fused_ms:.4f}ms ({eff_bw_fused:5.1f} eff / {phys_bw_fused:5.1f} phys GB/s) | "
                f"vs_cuBLAS={speedup_vs_cublas:.3f}x vs_Raw={speedup_vs_raw:.3f}x | diff={max_abs_diff:.2e} exact={bf16_exact_match}",
                flush=True,
            )

    out = {"gpu": gpu_name, "results": results}
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("D2_DONE", flush=True)


if __name__ == "__main__":
    main()
