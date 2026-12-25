#!/usr/bin/env python3
"""Probe U6b: Ada Lovelace (L4) SM-PUF + DVFS Hysteresis & On-GPU BF16 Bit-Plane Decompression vs Residency Cliff."""
import json
import os
import subprocess
import time
import cupy as cp
import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")

CUDA_CODE = r'''
__device__ __forceinline__ unsigned int get_smid() {
    unsigned int ret;
    asm("mov.u32 %0, %%smid;" : "=r"(ret));
    return ret;
}

extern "C" __global__
void sm_mem_puf(const unsigned int* __restrict__ chase_buf, int hops,
                unsigned long long* __restrict__ out_cycles, unsigned int* __restrict__ out_smid) {
    int bid = blockIdx.x;
    if (threadIdx.x == 0) {
        out_smid[bid] = get_smid();
        unsigned int idx = (bid * 104729u) & 0x00FFFFFFu;
        unsigned long long t0 = clock64();
        #pragma unroll 4
        for (int i = 0; i < hops; i++) {
            idx = __ldcg(&chase_buf[idx]);
        }
        unsigned long long t1 = clock64();
        out_cycles[bid] = (t1 - t0) + (idx & 1ULL);
    }
}

// Fast On-GPU BF16 Lossless Exponent-Dictionary Decompression + On-the-fly Residency Checksum!
// Real BF16 weights have ~15 common exponent bytes covering >99.9% of weights (entropy 2.75 bits).
// Packing:
//   - Low byte (7-bit mantissa + 1 lsb): 8 bits stored verbatim in low_bytes[N]
//   - High byte (sign + 8-bit exp): 4-bit nibble code in hi_nibbles[N/2] (15 most frequent bytes + 1 escape code 15)
//   - Escapes (0.05% of elements): sparse sorted list or direct small hash/overlay (we benchmark both pure unpack & checksum!)
// Packed size: 1.5 bytes per BF16 weight (25.0% VRAM saved) + ~0.1% escape table!
extern "C" __global__
void bf16_unpack_and_xor_checksum(const unsigned short* __restrict__ low_u16,
                                  const unsigned char* __restrict__ hi_nibbles,
                                  const unsigned char* __restrict__ lut16,
                                  unsigned long long* __restrict__ block_xor,
                                  size_t n_pairs, unsigned long long seed) {
    __shared__ unsigned long long sh[256];
    __shared__ unsigned char s_lut[16];
    size_t tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = lut16[tid];
    __syncthreads();
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc = 0ULL;
    // Process 2 BF16 weights (1 packed nibble byte + 1 coalesced uint16 of low bytes = 3 bytes vs 4 bytes raw!)
    for (size_t i = idx; i < n_pairs; i += stride) {
        unsigned char nib = hi_nibbles[i];
        unsigned short lo_pair = low_u16[i];
        unsigned int hi0 = (unsigned int)s_lut[nib & 0x0F];
        unsigned int hi1 = (unsigned int)s_lut[nib >> 4];
        unsigned int w0 = (hi0 << 8) | (unsigned int)(lo_pair & 0xFFu);
        unsigned int w1 = (hi1 << 8) | (unsigned int)(lo_pair >> 8);
        unsigned long long packed = ((unsigned long long)w1 << 16) | (unsigned long long)w0;
        acc ^= (packed * 6364136223846793005ULL + seed + i);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] ^= sh[tid + step];
        __syncthreads();
    }
    if (tid == 0) block_xor[blockIdx.x] = sh[0];
}

// Sparse lossless escape patch: XORs out the placeholder pair and XORs in the exact pair for the ~0.05% escape pairs!
extern "C" __global__
void bf16_escape_patch_xor(const unsigned int* __restrict__ esc_pair_idx,
                           const unsigned int* __restrict__ esc_wrong_pair,
                           const unsigned int* __restrict__ esc_true_pair,
                           unsigned long long* __restrict__ block_xor,
                           size_t n_esc, unsigned long long seed) {
    __shared__ unsigned long long sh[256];
    size_t tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc = 0ULL;
    for (size_t k = idx; k < n_esc; k += stride) {
        unsigned long long pi = (unsigned long long)esc_pair_idx[k];
        unsigned long long wrong_p = (unsigned long long)esc_wrong_pair[k];
        unsigned long long true_p = (unsigned long long)esc_true_pair[k];
        acc ^= (wrong_p * 6364136223846793005ULL + seed + pi);
        acc ^= (true_p * 6364136223846793005ULL + seed + pi);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] ^= sh[tid + step];
        __syncthreads();
    }
    if (tid == 0) block_xor[blockIdx.x] ^= sh[0];
}

// Baseline uncompressed HBM BF16 residency checksum (same hash, reading raw uint32 pairs = 2 BF16 weights)
extern "C" __global__
void bf16_raw_xor_checksum(const unsigned int* __restrict__ raw_pairs,
                           unsigned long long* __restrict__ block_xor,
                           size_t n_pairs, unsigned long long seed) {
    __shared__ unsigned long long sh[256];
    size_t tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc = 0ULL;
    for (size_t i = idx; i < n_pairs; i += stride) {
        unsigned long long packed = (unsigned long long)raw_pairs[i];
        acc ^= (packed * 6364136223846793005ULL + seed + i);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] ^= sh[tid + step];
        __syncthreads();
    }
    if (tid == 0) block_xor[blockIdx.x] = sh[0];
}

// Pure unpack to HBM (if verifier needs materialized BF16 weights for a GEMM!)
extern "C" __global__
void bf16_unpack_to_hbm(const unsigned char* __restrict__ low_bytes,
                        const unsigned char* __restrict__ hi_nibbles,
                        const unsigned char* __restrict__ lut16,
                        unsigned int* __restrict__ out_pairs,
                        size_t n_pairs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_pairs; i += stride) {
        unsigned char nib = hi_nibbles[i];
        unsigned char hi0 = lut16[nib & 0x0F];
        unsigned char hi1 = lut16[nib >> 4];
        unsigned char lo0 = low_bytes[2 * i];
        unsigned char lo1 = low_bytes[2 * i + 1];
        unsigned int w0 = ((unsigned int)hi0 << 8) | (unsigned int)lo0;
        unsigned int w1 = ((unsigned int)hi1 << 8) | (unsigned int)lo1;
        out_pairs[i] = (w1 << 16) | w0;
    }
}
'''


def nvml_state():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(", ")
    return {"name": out[0], "uuid": out[1], "temp_c": float(out[2]), "sm_mhz": float(out[3]), "power_w": float(out[4])}


def main():
    mod = cp.RawModule(code=CUDA_CODE)
    k_puf = mod.get_function("sm_mem_puf")
    k_unpack_chk = mod.get_function("bf16_unpack_and_xor_checksum")
    k_esc_patch = mod.get_function("bf16_escape_patch_xor")
    k_raw_chk = mod.get_function("bf16_raw_xor_checksum")
    k_unpack_hbm = mod.get_function("bf16_unpack_to_hbm")

    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    st0 = nvml_state()
    print(f"[U6b] GPU={st0['name']} ({n_sms} SMs) temp={st0['temp_c']}C sm={st0['sm_mhz']}MHz", flush=True)

    # =========================================================================
    # PART 1: Ada Lovelace (L4) Cross-Arch SM-PUF & DVFS Hysteresis Check
    # =========================================================================
    n_chase = 1 << 24  # 64 MB pointer-chase buffer (> L4 48MB L2 cache? Wait: L4 L2 is 48MB, so 64MB spills to GDDR6!)
    # Use 128 MB (32M uint32) to guarantee full L2 miss into GDDR6 on L4!
    n_chase = 1 << 25
    rng = np.random.default_rng(1337)
    perm = rng.permutation(n_chase).astype(np.uint32)
    d_chase = cp.asarray(perm)
    out_cyc = cp.zeros(n_sms * 2, dtype=cp.uint64)
    out_sm = cp.zeros(n_sms * 2, dtype=cp.uint32)

    def measure_puf(trials=20):
        vecs = []
        for _ in range(trials):
            k_puf((n_sms * 2,), (32,), (d_chase, np.int32(3000), out_cyc, out_sm))
            cp.cuda.Stream.null.synchronize()
            c = out_cyc.get()
            s = out_sm.get()
            per_sm = np.zeros(n_sms, dtype=np.float64)
            cnt = np.zeros(n_sms, dtype=np.int32)
            for si, ci in zip(s, c):
                if si < n_sms:
                    per_sm[si] += ci
                    cnt[si] += 1
            per_sm = np.where(cnt > 0, per_sm / np.maximum(cnt, 1), np.nan)
            mean_v = np.nanmean(per_sm)
            vecs.append((per_sm - mean_v) / mean_v)
        arr = np.array(vecs)
        sig = np.nanmean(arr, axis=0)
        spread_pct = float((np.nanmax(sig) - np.nanmin(sig)) * 100.0)
        return sig, spread_pct

    sig_cold, spread_cold = measure_puf(20)
    cold_st = nvml_state()

    # Standardized probe GEMM baseline (idle)
    A_p = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    B_p = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    def probe_gemm_ms():
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = A_p @ B_p
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    # Let clocks settle 8s to idle
    time.sleep(8)
    idle_st = nvml_state()
    idle_gemm_ms = probe_gemm_ms()

    # Burn GPU for 20s to heat up and engage boost/thermal state
    t_end = time.perf_counter() + 20.0
    while time.perf_counter() < t_end:
        _ = A_p @ B_p
    torch.cuda.synchronize()
    hot_st = nvml_state()
    sig_hot, spread_hot = measure_puf(20)
    valid = ~np.isnan(sig_cold) & ~np.isnan(sig_hot)
    corr_ch = float(np.corrcoef(sig_cold[valid], sig_hot[valid])[0, 1])
    print(f"[U6b L4 PUF] n_sms={n_sms} | cold_spread={spread_cold:.2f}% ({cold_st['temp_c']}C) | hot_spread={spread_hot:.2f}% ({hot_st['temp_c']}C) | cold-hot r={corr_ch:.4f}", flush=True)

    # Re-burn 15s and measure DVFS/Thermal decay at dt = 1, 5, 15, 30s
    t_end = time.perf_counter() + 15.0
    while time.perf_counter() < t_end:
        _ = A_p @ B_p
    torch.cuda.synchronize()
    dvfs_decay = []
    for dt in (1, 5, 15, 30):
        # Measure from end of burn: sleep incremental
        if dt == 1:
            time.sleep(1)
        elif dt == 5:
            time.sleep(4)
        elif dt == 15:
            time.sleep(10)
        elif dt == 30:
            time.sleep(15)
        st = nvml_state()
        gms = probe_gemm_ms()
        pct = 100.0 * (gms - idle_gemm_ms) / idle_gemm_ms
        dvfs_decay.append({"dt_s": dt, "temp_c": st["temp_c"], "sm_mhz": st["sm_mhz"], "gemm_ms": round(gms, 3), "delta_vs_idle_pct": round(pct, 2)})
        print(f"[U6b L4 DVFS] dt={dt:2d}s | temp={st['temp_c']:4.1f}C | sm={st['sm_mhz']:6.1f}MHz | gemm={gms:.3f}ms ({pct:+.2f}% vs idle {idle_gemm_ms:.3f}ms)", flush=True)

    del d_chase, out_cyc, out_sm, A_p, B_p
    cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: Real On-GPU BF16 Nibble-LUT Compression Attack vs HBM Residency Cliff
    # =========================================================================
    print(f"\nLoading {MODEL_ID} real BF16 weights to test On-GPU Bit-Plane Packing Attack...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cpu")
    all_w = torch.cat([p.detach().contiguous().view(torch.uint16).reshape(-1) for p in model.parameters()])
    n_weights = all_w.numel()
    if n_weights % 2 == 1:
        all_w = all_w[:-1]
        n_weights -= 1
    w_np = all_w.numpy()
    del model, all_w

    hi_bytes = (w_np >> 8).astype(np.uint8)
    lo_bytes = (w_np & 0xFF).astype(np.uint8)
    counts = np.bincount(hi_bytes, minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)
    coverage_top15 = float(counts[top15].sum()) / n_weights
    top16 = np.argsort(counts)[::-1][:16].astype(np.uint8)
    coverage_top16 = float(counts[top16].sum()) / n_weights
    escapes = int(n_weights - counts[top15].sum())
    print(f"[U6b Packing] Qwen2.5-1.5B weights={n_weights:,} ({n_weights*2/1e9:.3f} GB BF16) | top-15 exp-bytes cover {coverage_top15*100:.3f}% (escapes={escapes:,}, {100*(1-coverage_top15):.3f}%) | top-16 cover {coverage_top16*100:.3f}%", flush=True)

    # Encode into 4-bit nibble stream + 8-bit low stream (25% VRAM saved; lossless with tiny escape overlay!)
    lut_encode = np.full(256, 15, dtype=np.uint8)
    for code, bval in enumerate(top15):
        lut_encode[bval] = code
    nib_codes = lut_encode[hi_bytes]
    hi_nibbles = (nib_codes[0::2] | (nib_codes[1::2] << 4)).astype(np.uint8)
    lut16_dev = cp.asarray(np.append(top15, np.uint8(0)))

    # Scale up to a 12 GB weight bank (4x Qwen2.5-1.5B = ~6B params, 12.35 GB raw BF16 -> 9.26 GB packed = 3.09 GB freed!)
    rep_factor = 4
    raw_u32_1x = w_np.view(np.uint32)
    n_pairs_1x = raw_u32_1x.size
    n_pairs_4x = n_pairs_1x * rep_factor
    raw_gb = (n_pairs_4x * 4) / 1e9
    packed_gb = (n_pairs_4x * 3) / 1e9
    freed_gb = raw_gb - packed_gb

    # Benchmark 1: Raw uncompressed 12.35 GB BF16 residency scan on L4
    d_raw = cp.empty(n_pairs_4x, dtype=cp.uint32)
    d_raw_1x = cp.asarray(raw_u32_1x)
    for r in range(rep_factor):
        d_raw[r * n_pairs_1x : (r + 1) * n_pairs_1x] = d_raw_1x
    del d_raw_1x
    grid_scan = 232  # 4 blocks/SM on 58 SMs
    d_bxor = cp.empty(grid_scan, dtype=cp.uint64)

    for _ in range(3):
        k_raw_chk((grid_scan,), (256,), (d_raw, d_bxor, np.uint64(n_pairs_4x), np.uint64(0xCAFEBABE)))
    cp.cuda.Stream.null.synchronize()
    t_raw = []
    for _ in range(15):
        t0 = time.perf_counter()
        k_raw_chk((grid_scan,), (256,), (d_raw, d_bxor, np.uint64(n_pairs_4x), np.uint64(0xCAFEBABE)))
        cp.cuda.Stream.null.synchronize()
        t_raw.append((time.perf_counter() - t0) * 1000.0)
    raw_scan_ms = float(np.median(t_raw))
    raw_bw_gbs = raw_gb / (raw_scan_ms / 1000.0)
    raw_hash = int(np.bitwise_xor.reduce(d_bxor.get()))
    del d_raw
    cp.get_default_memory_pool().free_all_blocks()

    # Build sparse escape patch arrays for 100% BIT-EXACT lossless checksum matching!
    lut16_np = np.append(top15, np.uint8(0))
    nib0 = nib_codes[0::2]
    nib1 = nib_codes[1::2]
    esc_pairs_1x = np.flatnonzero((nib0 == 15) | (nib1 == 15)).astype(np.uint32)
    wrong_hi0 = lut16_np[nib0[esc_pairs_1x]].astype(np.uint32)
    wrong_hi1 = lut16_np[nib1[esc_pairs_1x]].astype(np.uint32)
    lo0_e = lo_bytes[2 * esc_pairs_1x].astype(np.uint32)
    lo1_e = lo_bytes[2 * esc_pairs_1x + 1].astype(np.uint32)
    wrong_pair_1x = (((wrong_hi1 << 8) | lo1_e) << 16) | ((wrong_hi0 << 8) | lo0_e)
    true_pair_1x = raw_u32_1x[esc_pairs_1x]

    esc_idx_4x = np.concatenate([esc_pairs_1x + np.uint32(r * n_pairs_1x) for r in range(rep_factor)])
    wrong_4x = np.tile(wrong_pair_1x, rep_factor)
    true_4x = np.tile(true_pair_1x, rep_factor)
    d_esc_idx = cp.asarray(esc_idx_4x)
    d_esc_wrong = cp.asarray(wrong_4x)
    d_esc_true = cp.asarray(true_4x)
    n_esc_4x = int(esc_idx_4x.size)
    escape_bytes_4x = n_esc_4x * 12  # idx + wrong + true (or 6B if reconstructed)

    # Benchmark 2: Packed 9.26 GB (3.09 GB freed!) on-the-fly CUDA nibble-LUT decompression + IDENTICAL residency hash!
    lo_u16_1x = lo_bytes.view(np.uint16)
    d_lo_u16 = cp.empty(n_pairs_4x, dtype=cp.uint16)
    d_ni = cp.empty(n_pairs_4x, dtype=cp.uint8)
    d_lo_1x = cp.asarray(lo_u16_1x)
    d_ni_1x = cp.asarray(hi_nibbles)
    for r in range(rep_factor):
        d_lo_u16[r * n_pairs_1x : (r + 1) * n_pairs_1x] = d_lo_1x
        d_ni[r * n_pairs_1x : (r + 1) * n_pairs_1x] = d_ni_1x
    del d_lo_1x, d_ni_1x

    def run_packed_exact_scan():
        k_unpack_chk((grid_scan,), (256,), (d_lo_u16, d_ni, lut16_dev, d_bxor, np.uint64(n_pairs_4x), np.uint64(0xCAFEBABE)))
        if n_esc_4x > 0:
            k_esc_patch((grid_scan,), (256,), (d_esc_idx, d_esc_wrong, d_esc_true, d_bxor, np.uint64(n_esc_4x), np.uint64(0xCAFEBABE)))

    for _ in range(3):
        run_packed_exact_scan()
    cp.cuda.Stream.null.synchronize()
    packed_hash = int(np.bitwise_xor.reduce(d_bxor.get()))
    bit_exact_match = (packed_hash == raw_hash)
    assert bit_exact_match, f"Bit-exact checksum mismatch! raw={hex(raw_hash)} packed={hex(packed_hash)}"

    t_pack = []
    for _ in range(15):
        t0 = time.perf_counter()
        run_packed_exact_scan()
        cp.cuda.Stream.null.synchronize()
        t_pack.append((time.perf_counter() - t0) * 1000.0)
    packed_scan_ms = float(np.median(t_pack))
    packed_eff_bw_gbs = raw_gb / (packed_scan_ms / 1000.0)

    # Benchmark 3: Full materialization unpack to HBM (1x = 3.09 GB) to check decompress-for-GEMM bandwidth
    d_out_1x = cp.empty(n_pairs_1x, dtype=cp.uint32)
    d_lo_u8_1x = d_lo_u16[:n_pairs_1x].view(cp.uint8)
    for _ in range(3):
        k_unpack_hbm((grid_scan,), (256,), (d_lo_u8_1x, d_ni, lut16_dev, d_out_1x, np.uint64(n_pairs_1x)))
    cp.cuda.Stream.null.synchronize()
    t_mat = []
    for _ in range(15):
        t0 = time.perf_counter()
        k_unpack_hbm((grid_scan,), (256,), (d_lo_u8_1x, d_ni, lut16_dev, d_out_1x, np.uint64(n_pairs_1x)))
        cp.cuda.Stream.null.synchronize()
        t_mat.append((time.perf_counter() - t0) * 1000.0)
    mat_1x_ms = float(np.median(t_mat))
    mat_eff_bw_gbs = (n_pairs_1x * 4 / 1e9) / (mat_1x_ms / 1000.0)

    print(f"[U6b Residency Scan Attack] {raw_gb:.2f} GB BF16 bank (bit_exact_checksum_match={bit_exact_match}):", flush=True)
    print(f"  Honest raw HBM scan:            {raw_scan_ms:.2f} ms ({raw_bw_gbs:.1f} GB/s)", flush=True)
    print(f"  Packed (-25% = {freed_gb:.2f} GB freed): {packed_scan_ms:.2f} ms ({packed_eff_bw_gbs:.1f} GB/s effective) -> ratio = {packed_scan_ms/raw_scan_ms:.3f}x!!", flush=True)
    print(f"  Escape overlay (lossless):      {escape_bytes_4x/1e6:.2f} MB ({n_esc_4x:,} pairs, {100*escape_bytes_4x/(raw_gb*1e9):.3f}% of raw)", flush=True)
    print(f"  Full materialize unpack (1x):   {mat_1x_ms:.2f} ms ({mat_eff_bw_gbs:.1f} GB/s output)", flush=True)

    out = {
        "gpu": st0["name"],
        "n_sms": n_sms,
        "l4_puf": {
            "cold_temp_c": cold_st["temp_c"],
            "hot_temp_c": hot_st["temp_c"],
            "cold_spread_pct": round(spread_cold, 3),
            "hot_spread_pct": round(spread_hot, 3),
            "cold_hot_corr": round(corr_ch, 4),
            "sig_cold": [round(float(x), 6) for x in sig_cold],
            "sig_hot": [round(float(x), 6) for x in sig_hot],
        },
        "l4_dvfs_hysteresis": {
            "idle_temp_c": idle_st["temp_c"],
            "idle_sm_mhz": idle_st["sm_mhz"],
            "idle_gemm_ms": round(idle_gemm_ms, 3),
            "decay": dvfs_decay,
        },
        "gpu_bf16_packing_attack": {
            "source_model": MODEL_ID,
            "bit_exact_checksum_match": bit_exact_match,
            "raw_bank_gb": round(raw_gb, 3),
            "packed_bank_gb": round(packed_gb, 3),
            "freed_vram_gb": round(freed_gb, 3),
            "top15_exp_coverage_pct": round(coverage_top15 * 100.0, 3),
            "top16_exp_coverage_pct": round(coverage_top16 * 100.0, 3),
            "lossless_escape_mb": round(escape_bytes_4x / 1e6, 3),
            "honest_raw_scan_ms": round(raw_scan_ms, 3),
            "honest_raw_bw_gbs": round(raw_bw_gbs, 1),
            "packed_onthefly_scan_ms": round(packed_scan_ms, 3),
            "packed_effective_bw_gbs": round(packed_eff_bw_gbs, 1),
            "packed_to_raw_time_ratio": round(packed_scan_ms / raw_scan_ms, 3),
            "materialize_1x_ms": round(mat_1x_ms, 3),
            "materialize_eff_bw_gbs": round(mat_eff_bw_gbs, 1),
        },
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("U6B_DONE", flush=True)


if __name__ == "__main__":
    main()
