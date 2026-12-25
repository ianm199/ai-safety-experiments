#!/usr/bin/env python3
"""Wave 3 Track 3: Full SM-to-Memory-Partition Latency Matrix PUF (Cold, Hot, & Under Live Load)."""
import json
import os
import subprocess
import threading
import time
import cupy as cp
import numpy as np
import torch

PUF_KERNEL = r'''
__device__ __forceinline__ unsigned int get_smid() {
    unsigned int ret;
    asm("mov.u32 %0, %%smid;" : "=r"(ret));
    return ret;
}

// Each block lands on an SM, records its physical %smid, and executes a dependent
// __ldcg pointer chase confined to one specific memory region (partition_id in [0, n_parts)).
// Stride across 128-byte cache lines ensures real L2/crossbar/DRAM partition traversal.
extern "C" __global__
void sm_partition_puf(const unsigned int* __restrict__ arena,
                      unsigned int part_elems,
                      int part_id,
                      int hops,
                      unsigned long long* __restrict__ out_cycles,
                      unsigned int* __restrict__ out_smid) {
    int bid = blockIdx.x;
    if (threadIdx.x == 0) {
        out_smid[bid] = get_smid();
        const unsigned int* base = arena + (size_t)part_id * (size_t)part_elems;
        unsigned int mask = part_elems - 1u;
        unsigned int idx = ((unsigned int)bid * 2654435761u + (unsigned int)part_id * 104729u) & mask;
        unsigned long long t0 = clock64();
        #pragma unroll 4
        for (int i = 0; i < hops; i++) {
            idx = __ldcg(&base[idx]);
        }
        unsigned long long t1 = clock64();
        out_cycles[bid] = (t1 - t0) + (idx & 1ULL);
    }
}
'''


def nvml_state():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(", ")
    return {
        "name": out[0],
        "uuid": out[1],
        "temp_c": float(out[2]),
        "sm_mhz": float(out[3]),
        "power_w": float(out[4]),
    }


def main():
    mod = cp.RawModule(code=PUF_KERNEL)
    k_puf = mod.get_function("sm_partition_puf")

    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    st0 = nvml_state()
    print(f"[W3-PUF] {st0['name']} | {n_sms} SMs | {props.total_memory/1e9:.2f} GB | {st0['uuid']} | {st0['temp_c']}C", flush=True)

    # 8 distinct memory regions x 64 MB each = 512 MB (each region > 48 MB L4 L2 and > 40 MB A100 L2!)
    n_parts = 8
    part_elems = 1 << 24  # 16,777,216 uint32 = 64 MB per region
    rng = np.random.default_rng(2026)
    # Build fast single-cycle linear congruential permutation per partition (zero-collision full cycle, <0.2s build!)
    # Using (i * a + c) & mask is a bijection iff a % 4 == 1 and c is odd; better yet, build 1 random permutation in C speed and shift!
    base_perm = rng.permutation(part_elems).astype(np.uint32)
    d_arena = cp.empty(n_parts * part_elems, dtype=cp.uint32)
    d_base = cp.asarray(base_perm)
    for p in range(n_parts):
        # Distinct rotated permutation per partition so different memory regions traverse distinct DRAM banks
        shift = (p * 1048573) % part_elems
        d_arena[p * part_elems : (p + 1) * part_elems] = cp.roll(d_base, shift)
    del d_base, base_perm
    cp.cuda.Stream.null.synchronize()

    n_blocks = n_sms * 2
    out_cyc = cp.zeros(n_blocks, dtype=cp.uint64)
    out_sm = cp.zeros(n_blocks, dtype=cp.uint32)

    def measure_matrix(n_trials=12, hops=2000):
        # Returns [n_trials, n_sms, n_parts] normalized per-trial matrix (relative to trial global mean)
        trials_mat = np.full((n_trials, n_sms, n_parts), np.nan, dtype=np.float64)
        for tr in range(n_trials):
            for p in range(n_parts):
                k_puf((n_blocks,), (32,), (d_arena, np.uint32(part_elems), np.int32(p), np.int32(hops), out_cyc, out_sm))
                cp.cuda.Stream.null.synchronize()
                c = out_cyc.get()
                s = out_sm.get()
                sums = np.zeros(n_sms, dtype=np.float64)
                cnts = np.zeros(n_sms, dtype=np.int32)
                for si, ci in zip(s, c):
                    if si < n_sms:
                        sums[si] += ci
                        cnts[si] += 1
                vals = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
                trials_mat[tr, :, p] = vals
            # Normalize each trial by its own mean to remove global clock scaling
            m = np.nanmean(trials_mat[tr])
            trials_mat[tr] = (trials_mat[tr] - m) / m
        mean_mat = np.nanmean(trials_mat, axis=0)  # [n_sms, n_parts]
        sm_vec = np.nanmean(mean_mat, axis=1)      # [n_sms]
        spread_sm_pct = float((np.nanmax(sm_vec) - np.nanmin(sm_vec)) * 100.0)
        spread_mat_pct = float((np.nanmax(mean_mat) - np.nanmin(mean_mat)) * 100.0)
        # Partition-specific variation after removing per-SM mean (tests 2D crossbar topology!)
        mat_centered = mean_mat - np.nanmean(mean_mat, axis=1, keepdims=True)
        part_spread_pct = float((np.nanmax(mat_centered) - np.nanmin(mat_centered)) * 100.0)
        return {
            "mean_mat": mean_mat,
            "sm_vec": sm_vec,
            "trials_sm": np.nanmean(trials_mat, axis=2),  # [n_trials, n_sms]
            "spread_sm_pct": round(spread_sm_pct, 3),
            "spread_mat_pct": round(spread_mat_pct, 3),
            "part_spread_pct": round(part_spread_pct, 3),
        }

    # 1. Cold measurement
    cold_st = nvml_state()
    m_cold = measure_matrix(n_trials=12, hops=2000)

    # 2. Burn 12s with 4096^2 GEMMs to heat up die, then Hot measurement
    A = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    t_end = time.perf_counter() + 12.0
    while time.perf_counter() < t_end:
        _ = A @ B
    torch.cuda.synchronize()
    hot_st = nvml_state()
    m_hot = measure_matrix(n_trials=12, hops=2000)

    # 3. Under-load measurement: concurrent serving-like GEMM stream (2048x2048 every 2ms) while PUF runs!
    stop_load = threading.Event()
    s_load = torch.cuda.Stream()
    A_s = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    B_s = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)

    def bg_load():
        with torch.cuda.stream(s_load):
            while not stop_load.is_set():
                _ = A_s @ B_s
                s_load.synchronize()
                time.sleep(0.002)

    th = threading.Thread(target=bg_load, daemon=True)
    th.start()
    time.sleep(0.2)
    load_st = nvml_state()
    m_load = measure_matrix(n_trials=12, hops=2000)
    stop_load.set()
    th.join()

    def safe_corr(a, b):
        fa, fb = a.reshape(-1), b.reshape(-1)
        ok = ~np.isnan(fa) & ~np.isnan(fb)
        return float(np.corrcoef(fa[ok], fb[ok])[0, 1])

    r_ch_sm = safe_corr(m_cold["sm_vec"], m_hot["sm_vec"])
    r_ch_mat = safe_corr(m_cold["mean_mat"], m_hot["mean_mat"])
    r_cl_sm = safe_corr(m_cold["sm_vec"], m_load["sm_vec"])
    r_cl_mat = safe_corr(m_cold["mean_mat"], m_load["mean_mat"])

    print(f"[W3-PUF Summary] {st0['uuid']} | cold={cold_st['temp_c']}C hot={hot_st['temp_c']}C | sm_spread={m_cold['spread_sm_pct']:.2f}% mat_spread={m_cold['spread_mat_pct']:.2f}% part_2d={m_cold['part_spread_pct']:.2f}% | r_ch(sm/mat)={r_ch_sm:.4f}/{r_ch_mat:.4f} | r_load(sm/mat)={r_cl_sm:.4f}/{r_cl_mat:.4f}", flush=True)

    out = {
        "gpu_name": st0["name"],
        "gpu_uuid": st0["uuid"],
        "n_sms": n_sms,
        "total_mem_gb": round(props.total_memory / 1e9, 2),
        "n_parts": n_parts,
        "cold_state": cold_st,
        "hot_state": hot_st,
        "load_state": load_st,
        "spread_sm_pct": {"cold": m_cold["spread_sm_pct"], "hot": m_hot["spread_sm_pct"], "load": m_load["spread_sm_pct"]},
        "spread_mat_pct": {"cold": m_cold["spread_mat_pct"], "hot": m_hot["spread_mat_pct"], "load": m_load["spread_mat_pct"]},
        "part_2d_spread_pct": {"cold": m_cold["part_spread_pct"], "hot": m_hot["part_spread_pct"], "load": m_load["part_spread_pct"]},
        "self_corr": {
            "cold_hot_sm": round(r_ch_sm, 4),
            "cold_hot_mat": round(r_ch_mat, 4),
            "cold_load_sm": round(r_cl_sm, 4),
            "cold_load_mat": round(r_cl_mat, 4),
        },
        "mean_mat_cold": np.round(np.nan_to_num(m_cold["mean_mat"]), 6).tolist(),
        "mean_mat_hot": np.round(np.nan_to_num(m_hot["mean_mat"]), 6).tolist(),
        "mean_mat_load": np.round(np.nan_to_num(m_load["mean_mat"]), 6).tolist(),
        "trials_sm_cold": np.round(np.nan_to_num(m_cold["trials_sm"]), 6).tolist(),
        "trials_sm_hot": np.round(np.nan_to_num(m_hot["trials_sm"]), 6).tolist(),
        "trials_sm_load": np.round(np.nan_to_num(m_load["trials_sm"]), 6).tolist(),
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    print("W3_PUF_DONE", flush=True)


if __name__ == "__main__":
    main()
