#!/usr/bin/env python3
"""Probe U1: DrawnApart per-SM timing PUF + Thermal RC Inertia (cold vs hot & post-training cooldown)."""
import json
import os
import subprocess
import sys
import time
import numpy as np

def ensure_pkgs():
    needed = []
    for mod, pkg in [("pynvml", "nvidia-ml-py"), ("cupy", "cupy-cuda12x")]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print("Installing:", needed, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])

ensure_pkgs()

import cupy as cp
import pynvml
import torch

# Inline PTX kernel that pins one CTA per SM (or many CTAs), reads %smid and %clock64,
# runs a deterministic unrolled FMA/SFU/INT dependency chain (DrawnApart-style execution-unit stall/throughput probe),
# and writes (smid, elapsed_cycles) per block.
SM_PUF_KERNEL = r'''
extern "C" __global__
void sm_puf_probe(unsigned int* out_smid, unsigned long long* out_cycles, int n_iters, int seed) {
    unsigned int smid;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));

    // Only thread 0 of each block times a dependent FP32 + SFU + INT chain;
    // all 32 threads in warp 0 execute in lockstep to stress the SM's functional units.
    float x = 1.000123f + (float)(threadIdx.x + seed) * 1e-5f;
    float y = 0.999871f;
    unsigned int k = (unsigned int)(threadIdx.x + seed + 17);

    __syncthreads();
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));

    #pragma unroll 4
    for (int i = 0; i < n_iters; i++) {
        x = fmaf(x, y, 0.000137f);
        x = __sinf(x) + 1.5f;
        x = rsqrtf(fabsf(x) + 0.1f);
        k = (k * 1664525u + 1013904223u) ^ __float_as_uint(x);
    }

    __syncthreads();
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));

    // Prevent dead-code elimination
    if (threadIdx.x == 0) {
        out_smid[blockIdx.x] = smid;
        out_cycles[blockIdx.x] = (t1 - t0) + (unsigned long long)(k & 1u) * 0ULL;
        if (x == -999999.0f) out_cycles[blockIdx.x] = 0ULL;
    }
}
'''

# Also a pure memory/L2/HBM latency probe per SM to see if per-SM memory path has even stronger process variation!
SM_MEM_PUF_KERNEL = r'''
extern "C" __global__
void sm_mem_puf_probe(const unsigned int* __restrict__ next_idx, unsigned int* out_smid,
                      unsigned long long* out_cycles, int n_hops, int mask) {
    unsigned int smid;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
    unsigned int idx = (blockIdx.x * 1315423911u + threadIdx.x) & mask;

    __syncthreads();
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
    for (int i = 0; i < n_hops; i++) {
        idx = next_idx[idx];
    }
    __syncthreads();
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));

    if (threadIdx.x == 0) {
        out_smid[blockIdx.x] = smid;
        out_cycles[blockIdx.x] = (t1 - t0) + (unsigned long long)(idx == 0xFFFFFFFFu);
    }
}
'''

def collect_sm_signature(kernel, n_sms, n_trials=40, n_blocks_mult=8, n_iters=2500):
    """Collect per-SM median cycle counts AND wall-clock duration across n_trials."""
    n_blocks = n_sms * n_blocks_mult
    out_smid = cp.zeros(n_blocks, dtype=cp.uint32)
    out_cycles = cp.zeros(n_blocks, dtype=cp.uint64)

    # Warmup
    kernel((n_blocks,), (32,), (out_smid, out_cycles, np.int32(n_iters), np.int32(0)))
    cp.cuda.Stream.null.synchronize()

    per_sm_samples = {i: [] for i in range(n_sms)}
    trial_vectors = []
    wall_ms_list = []

    for tr in range(n_trials):
        t0 = time.perf_counter()
        kernel((n_blocks,), (32,), (out_smid, out_cycles, np.int32(n_iters), np.int32(tr + 1)))
        cp.cuda.Stream.null.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        wall_ms_list.append(wall_ms)

        smids = out_smid.get()
        cycs = out_cycles.get()
        vec = np.full(n_sms, np.nan, dtype=np.float64)
        for s in range(n_sms):
            vals = cycs[smids == s]
            if len(vals) > 0:
                med = float(np.median(vals))
                per_sm_samples[s].append(med)
                vec[s] = med
        # Normalize each trial vector (z-score / relative to mean) to isolate SM-to-SM skew from global clock!
        mean_v = float(np.nanmean(vec))
        rel_vec = (vec - mean_v) / max(mean_v, 1.0)
        trial_vectors.append(rel_vec.tolist())

    med_cycles = [round(float(np.median(per_sm_samples[s])), 1) if per_sm_samples[s] else None for s in range(n_sms)]
    std_cycles = [round(float(np.std(per_sm_samples[s])), 1) if per_sm_samples[s] else None for s in range(n_sms)]
    arr_med = np.array([v for v in med_cycles if v is not None], dtype=np.float64)
    rel_sig = ((arr_med - np.mean(arr_med)) / np.mean(arr_med)).tolist()
    return {
        "n_sms": n_sms,
        "n_trials": n_trials,
        "wall_ms_med": round(float(np.median(wall_ms_list)), 3),
        "wall_ms_std": round(float(np.std(wall_ms_list)), 3),
        "med_cycles_per_sm": med_cycles,
        "std_cycles_per_sm": std_cycles,
        "rel_sig": [round(x, 6) for x in rel_sig],
        "sm_spread_pct": round(float((np.max(arr_med) - np.min(arr_med)) / np.mean(arr_med) * 100.0), 4),
        "trial_rel_vectors": [[round(x, 6) if not np.isnan(x) else 0.0 for x in v] for v in trial_vectors],
    }

def collect_mem_puf(mem_kernel, n_sms, n_trials=30):
    # 32M uint32 = 128 MB random permutation in HBM (> L2 cache!)
    n_elems = 1 << 24  # 64 MB
    mask = n_elems - 1
    rng = np.random.default_rng(777)
    perm = cp.asarray(rng.integers(0, n_elems, size=n_elems, dtype=np.uint32))
    n_blocks = n_sms * 4
    out_smid = cp.zeros(n_blocks, dtype=cp.uint32)
    out_cycles = cp.zeros(n_blocks, dtype=cp.uint64)

    mem_kernel((n_blocks,), (32,), (perm, out_smid, out_cycles, np.int32(500), np.int32(mask)))
    cp.cuda.Stream.null.synchronize()

    per_sm = {i: [] for i in range(n_sms)}
    trial_vecs = []
    for _ in range(n_trials):
        mem_kernel((n_blocks,), (32,), (perm, out_smid, out_cycles, np.int32(1000), np.int32(mask)))
        cp.cuda.Stream.null.synchronize()
        smids = out_smid.get()
        cycs = out_cycles.get()
        vec = np.full(n_sms, np.nan, dtype=np.float64)
        for s in range(n_sms):
            vals = cycs[smids == s]
            if len(vals) > 0:
                m = float(np.median(vals))
                per_sm[s].append(m)
                vec[s] = m
        mv = float(np.nanmean(vec))
        trial_vecs.append([round(float((x - mv) / mv), 6) if not np.isnan(x) else 0.0 for x in vec])
    arr_med = np.array([float(np.median(per_sm[s])) for s in range(n_sms) if per_sm[s]], dtype=np.float64)
    rel_sig = ((arr_med - np.mean(arr_med)) / np.mean(arr_med)).tolist()
    del perm
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "sm_spread_pct": round(float((np.max(arr_med) - np.min(arr_med)) / np.mean(arr_med) * 100.0), 4),
        "rel_sig": [round(x, 6) for x in rel_sig],
        "trial_rel_vectors": trial_vecs,
    }

def read_nvml(handle):
    return {
        "temp_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
        "power_w": round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2),
        "clk_sm": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
        "clk_mem": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
    }

def thermal_probe_kernel(handle, A, B, n_reps=60):
    """Run a standardized FP16 GEMM burst and record BOTH pure wall latency (zero-NVML signal!) and NVML boost clock/temp."""
    torch.cuda.synchronize()
    pre = read_nvml(handle)
    lat_ms = []
    clks = []
    temps = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        C = A @ B
        torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        clks.append(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
        temps.append(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
    post = read_nvml(handle)
    return {
        "pre": pre,
        "post": post,
        "lat_ms_med": round(float(np.median(lat_ms)), 3),
        "lat_ms_mean": round(float(np.mean(lat_ms)), 3),
        "lat_ms_first5": round(float(np.mean(lat_ms[:5])), 3),
        "lat_ms_last5": round(float(np.mean(lat_ms[-5:])), 3),
        "clk_sm_mean": round(float(np.mean(clks)), 1),
        "clk_sm_min": int(min(clks)),
        "temp_mean": round(float(np.mean(temps)), 1),
    }

def main():
    skip_thermal = "--puf-only" in sys.argv
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    uuid = pynvml.nvmlDeviceGetUUID(handle)
    if isinstance(uuid, bytes):
        uuid = uuid.decode()
    props = cp.cuda.runtime.getDeviceProperties(0)
    n_sms = int(props["multiProcessorCount"])
    print(f"[U1] GPU={gpu_name} | UUID={uuid} | SMs={n_sms} | start_state={read_nvml(handle)}", flush=True)

    puf_k = cp.RawKernel(SM_PUF_KERNEL, "sm_puf_probe")
    mem_k = cp.RawKernel(SM_MEM_PUF_KERNEL, "sm_mem_puf_probe")

    # 1. Cold SM-PUF signature (compute + HBM)
    cold_state = read_nvml(handle)
    puf_cold = collect_sm_signature(puf_k, n_sms, n_trials=40, n_iters=2500)
    mem_puf_cold = collect_mem_puf(mem_k, n_sms, n_trials=25)
    print(f"[U1 Cold PUF] temp={cold_state['temp_c']}C | compute spread={puf_cold['sm_spread_pct']}% | HBM spread={mem_puf_cold['sm_spread_pct']}%", flush=True)

    # 2. Heat the die with 25s of heavy FP16 GEMM (simulating covert training at full TDP), then re-measure SM-PUF (thermal stability!)
    A = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    B = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    t_heat0 = time.perf_counter()
    while time.perf_counter() - t_heat0 < 25.0:
        _ = A @ B
    torch.cuda.synchronize()
    hot_state = read_nvml(handle)
    puf_hot = collect_sm_signature(puf_k, n_sms, n_trials=40, n_iters=2500)
    mem_puf_hot = collect_mem_puf(mem_k, n_sms, n_trials=25)

    # Cosine / Pearson correlation between COLD and HOT SM-PUF on the SAME physical die!
    c_cold = np.array(puf_cold["rel_sig"])
    c_hot = np.array(puf_hot["rel_sig"])
    m_cold = np.array(mem_puf_cold["rel_sig"])
    m_hot = np.array(mem_puf_hot["rel_sig"])
    corr_compute = float(np.corrcoef(c_cold, c_hot)[0, 1]) if np.std(c_cold) > 0 and np.std(c_hot) > 0 else 0.0
    corr_mem = float(np.corrcoef(m_cold, m_hot)[0, 1]) if np.std(m_cold) > 0 and np.std(m_hot) > 0 else 0.0
    print(f"[U1 Hot PUF]  temp={hot_state['temp_c']}C | compute spread={puf_hot['sm_spread_pct']}% (cold-hot r={corr_compute:.4f}) | HBM spread={mem_puf_hot['sm_spread_pct']}% (cold-hot r={corr_mem:.4f})", flush=True)

    thermal_results = None
    if not skip_thermal:
        print("\n=== U1 Part B: Thermal RC Inertia (Detecting Stopped Covert Training from Boost Droop) ===", flush=True)
        # Let die cool for 35s to establish cool/idle baseline
        print("Cooling 35s for idle baseline...", flush=True)
        time.sleep(35.0)
        base_idle = thermal_probe_kernel(handle, A, B, n_reps=40)
        print(f"[Thermal Idle Baseline] pre={base_idle['pre']} | lat_med={base_idle['lat_ms_med']}ms | clk_mean={base_idle['clk_sm_mean']}MHz", flush=True)

        # Also establish light-decode baseline (40% duty cycle for 25s, mimicking B=1/B=4 decode at ~45W)
        time.sleep(20.0)
        t_dec0 = time.perf_counter()
        while time.perf_counter() - t_dec0 < 25.0:
            _ = A[:1024] @ B
            torch.cuda.synchronize()
            time.sleep(0.012)
        base_decode = thermal_probe_kernel(handle, A, B, n_reps=40)
        print(f"[Thermal Decode Base]   pre={base_decode['pre']} | lat_med={base_decode['lat_ms_med']}ms | clk_mean={base_decode['clk_sm_mean']}MHz", flush=True)

        # Now test post-covert-training cooldown gaps: 25s full-TDP training -> sleep dt -> run 1.5s probe!
        cooldown_sweep = {}
        for dt in [1, 5, 15, 30, 60]:
            # 25s heavy covert training burst
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 25.0:
                _ = A @ B
            torch.cuda.synchronize()
            post_train_state = read_nvml(handle)
            time.sleep(float(dt))
            probe = thermal_probe_kernel(handle, A, B, n_reps=40)
            probe["post_train_state"] = post_train_state
            probe["lat_delta_vs_idle_pct"] = round(100.0 * (probe["lat_ms_med"] - base_idle["lat_ms_med"]) / base_idle["lat_ms_med"], 2)
            probe["clk_delta_vs_idle_mhz"] = round(probe["clk_sm_mean"] - base_idle["clk_sm_mean"], 1)
            cooldown_sweep[f"dt_{dt}s"] = probe
            print(f"[Thermal dt={dt:2d}s] pre_temp={probe['pre']['temp_c']}C | lat={probe['lat_ms_med']:6.3f}ms ({probe['lat_delta_vs_idle_pct']:+5.2f}% vs idle) | clk={probe['clk_sm_mean']:6.1f}MHz ({probe['clk_delta_vs_idle_mhz']:+6.1f}MHz)", flush=True)
        thermal_results = {
            "idle_baseline": base_idle,
            "decode_baseline": base_decode,
            "post_training_cooldown": cooldown_sweep,
        }

    out = {
        "gpu_name": gpu_name,
        "gpu_uuid": uuid,
        "n_sms": n_sms,
        "cold_state": cold_state,
        "hot_state": hot_state,
        "puf_compute_cold": puf_cold,
        "puf_compute_hot": puf_hot,
        "puf_mem_cold": mem_puf_cold,
        "puf_mem_hot": mem_puf_hot,
        "same_die_cold_hot_corr_compute": round(corr_compute, 4),
        "same_die_cold_hot_corr_mem": round(corr_mem, 4),
        "thermal_inertia": thermal_results,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("U1_DONE", flush=True)


if __name__ == "__main__":
    main()
