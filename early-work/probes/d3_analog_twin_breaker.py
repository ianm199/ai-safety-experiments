#!/usr/bin/env python3
"""
Wave 6 Deep Thread D3: Analog & Microarchitectural Twin-Breaker Probe
(Tests 4 independent physical channels across multiple fresh GPU dies, with 2 full passes per die
to separate true die-level entropy from within-die measurement noise!)

Channels measured per die (Pass 1 & Pass 2):
  A. Crossbar SM latency topology (identifies harvest-bin silicon twins with r > 0.99)
  B. Per-SM microarchitectural pipeline ratio (FP32 FMA vs SFU rsqrt/sin vs INT32 IMAD vs shared-mem cycles)
  C. Die-level analog leakage wattage & thermal ramp curve via NVML:
     - Steady wattage at 0%, 25%, 50%, 75%, 100% deterministic workload duty
     - Clock-normalized power & temperature trajectory -> interpolated leakage wattage W(T) and thermal slope dT/dt
  D. Per-SM memory refresh & arbitration tail jitter (p99 - p50 cycle latency)
"""
import argparse
import json
import os
import subprocess
import time
import cupy as cp
import numpy as np
import torch

D3_CUDA = r'''
__device__ __forceinline__ unsigned int get_smid() {
    unsigned int ret;
    asm("mov.u32 %0, %%smid;" : "=r"(ret));
    return ret;
}

// Channel A & D: Per-SM strided global memory pointer chase (128 MB buffer -> bypasses L2 -> exposes crossbar & refresh tail)
extern "C" __global__
void sm_crossbar_and_tail(const unsigned int* __restrict__ next_idx,
                          unsigned int* __restrict__ out_smid,
                          unsigned long long* __restrict__ out_mean_cyc,
                          unsigned long long* __restrict__ out_p99_cyc,
                          unsigned long long* __restrict__ out_p50_cyc,
                          int samples_per_block, int steps_per_sample) {
    if (threadIdx.x != 0) return;
    unsigned int sm = get_smid();
    out_smid[blockIdx.x] = sm;
    unsigned int cur = (blockIdx.x * 131071u + 17u) & ((1u << 25) - 1u); // 32M uint32 = 128 MB

    // Store up to 128 latency samples in registers/local array and sort for exact p50 / p99
    unsigned long long samps[128];
    int n_s = samples_per_block < 128 ? samples_per_block : 128;
    unsigned long long total = 0ULL;
    for (int s = 0; s < n_s; s++) {
        unsigned long long t0 = clock64();
        #pragma unroll 4
        for (int k = 0; k < steps_per_sample; k++) {
            cur = __ldcg(&next_idx[cur]);
        }
        unsigned long long dt = clock64() - t0;
        samps[s] = dt;
        total += dt;
    }
    // Insertion sort n_s <= 128
    for (int i = 1; i < n_s; i++) {
        unsigned long long key = samps[i];
        int j = i - 1;
        while (j >= 0 && samps[j] > key) {
            samps[j + 1] = samps[j];
            j--;
        }
        samps[j + 1] = key;
    }
    out_mean_cyc[blockIdx.x] = total / (unsigned long long)n_s;
    out_p50_cyc[blockIdx.x] = samps[n_s / 2];
    out_p99_cyc[blockIdx.x] = samps[(n_s * 99) / 100];
    // Prevent dead-code elimination
    if (cur == 0xFFFFFFFFu) out_p50_cyc[blockIdx.x] = cur;
}

// Channel B: Per-SM pipeline ratio (FMA vs SFU vs IMAD vs Shared Memory)
extern "C" __global__
void sm_pipeline_skew(unsigned int* __restrict__ out_smid,
                      unsigned long long* __restrict__ out_fma,
                      unsigned long long* __restrict__ out_sfu,
                      unsigned long long* __restrict__ out_imad,
                      unsigned long long* __restrict__ out_smem,
                      int iters) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    smem[tid] = (float)(tid + 1) * 0.01f;
    __syncthreads();
    if (tid != 0) return;

    out_smid[blockIdx.x] = get_smid();

    // 1. FP32 FMA dependency chain
    float x = 1.0001f + (float)blockIdx.x * 1e-6f;
    unsigned long long t0 = clock64();
    for (int i = 0; i < iters; i++) { x = fmaf(x, 0.99999f, 0.00002f); }
    unsigned long long c_fma = clock64() - t0;

    // 2. SFU rsqrtf/sinf dependency chain
    float y = 1.5f + x * 1e-4f;
    t0 = clock64();
    for (int i = 0; i < iters; i++) { y = rsqrtf(y * y + 0.5f) + 0.5f; }
    unsigned long long c_sfu = clock64() - t0;

    // 3. INT32 IMAD dependency chain
    unsigned int z = 12345u + blockIdx.x;
    t0 = clock64();
    for (int i = 0; i < iters; i++) { z = z * 1664525u + 1013904223u; }
    unsigned long long c_imad = clock64() - t0;

    // 4. Shared memory pointer chase
    int idx = 0;
    t0 = clock64();
    for (int i = 0; i < iters; i++) { idx = (int)(smem[idx & 255] * 100.0f) ^ (i & 255); }
    unsigned long long c_smem = clock64() - t0;

    out_fma[blockIdx.x] = c_fma;
    out_sfu[blockIdx.x] = c_sfu;
    out_imad[blockIdx.x] = c_imad;
    out_smem[blockIdx.x] = c_smem;
    if (x == -999.0f || y == -999.0f || z == 0xFFFFFFFFu || idx == -999) out_fma[blockIdx.x] = 0ULL;
}
'''


_NVML_HANDLE = None
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    _NVML_HANDLE = None


def query_nvml():
    if _NVML_HANDLE is not None:
        uuid = pynvml.nvmlDeviceGetUUID(_NVML_HANDLE)
        if isinstance(uuid, bytes):
            uuid = uuid.decode()
        name = pynvml.nvmlDeviceGetName(_NVML_HANDLE)
        if isinstance(name, bytes):
            name = name.decode()
        return {
            "uuid": uuid,
            "name": name,
            "power_w": pynvml.nvmlDeviceGetPowerUsage(_NVML_HANDLE) / 1000.0,
            "temp_c": float(pynvml.nvmlDeviceGetTemperature(_NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU)),
            "sm_mhz": float(pynvml.nvmlDeviceGetClockInfo(_NVML_HANDLE, pynvml.NVML_CLOCK_SM)),
            "mem_mhz": float(pynvml.nvmlDeviceGetClockInfo(_NVML_HANDLE, pynvml.NVML_CLOCK_MEM)),
            "max_sm_mhz": float(pynvml.nvmlDeviceGetMaxClockInfo(_NVML_HANDLE, pynvml.NVML_CLOCK_SM)),
            "pstate": f"P{pynvml.nvmlDeviceGetPerformanceState(_NVML_HANDLE)}",
        }
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,power.draw,temperature.gpu,clocks.sm,clocks.mem,clocks.max.sm,pstate",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "uuid": parts[0],
        "name": parts[1],
        "power_w": float(parts[2]),
        "temp_c": float(parts[3]),
        "sm_mhz": float(parts[4]),
        "mem_mhz": float(parts[5]),
        "max_sm_mhz": float(parts[6]),
        "pstate": parts[7],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--die-label", default="die1")
    args = ap.parse_args()

    mod = cp.RawModule(code=D3_CUDA)
    k_cb = mod.get_function("sm_crossbar_and_tail")
    k_pp = mod.get_function("sm_pipeline_skew")

    props = torch.cuda.get_device_properties(0)
    n_sms = props.multi_processor_count
    nv0 = query_nvml()
    print(f"[D3 Analog Twin-Breaker] label={args.die_label} gpu={nv0['name']} sms={n_sms} uuid={nv0['uuid']}", flush=True)

    # Build deterministic 128 MB cyclic pointer-chase permutation (32M uint32)
    N_IDX = 1 << 25
    stride = 1048573  # prime stride -> full cycle modulo 2^25
    idx_np = ((np.arange(N_IDX, dtype=np.uint64) * stride + 1) & (N_IDX - 1)).astype(np.uint32)
    d_next = cp.asarray(idx_np)

    # Dense GEMM matrices for deterministic duty-cycle power/thermal sweep
    A = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)

    def run_single_pass(pass_id):
        # Channel A & D: launch 8 blocks per SM to ensure every physical SM is covered multiple times
        n_blk = n_sms * 16
        d_sm = cp.empty(n_blk, dtype=cp.uint32)
        d_mean = cp.empty(n_blk, dtype=cp.uint64)
        d_p99 = cp.empty(n_blk, dtype=cp.uint64)
        d_p50 = cp.empty(n_blk, dtype=cp.uint64)
        k_cb((n_blk,), (32,), (d_next, d_sm, d_mean, d_p99, d_p50, np.int32(96), np.int32(64)))
        cp.cuda.Stream.null.synchronize()
        sm_arr = d_sm.get()
        mean_arr = d_mean.get()
        p50_arr = d_p50.get()
        p99_arr = d_p99.get()

        cb_mean_by_sm = []
        tail_jitter_by_sm = []
        for s in range(n_sms):
            m = sm_arr == s
            cb_mean_by_sm.append(round(float(np.median(mean_arr[m])) if np.any(m) else 0.0, 2))
            tail_jitter_by_sm.append(round(float(np.median(p99_arr[m] - p50_arr[m])) if np.any(m) else 0.0, 2))

        # Channel B: per-SM pipeline skew
        d_fma = cp.empty(n_blk, dtype=cp.uint64)
        d_sfu = cp.empty(n_blk, dtype=cp.uint64)
        d_imad = cp.empty(n_blk, dtype=cp.uint64)
        d_smem = cp.empty(n_blk, dtype=cp.uint64)
        k_pp((n_blk,), (256,), (d_sm, d_fma, d_sfu, d_imad, d_smem, np.int32(40000)))
        cp.cuda.Stream.null.synchronize()
        sm_p = d_sm.get()
        fma_a, sfu_a, imad_a, smem_a = d_fma.get(), d_sfu.get(), d_imad.get(), d_smem.get()

        sfu_fma_ratio = []
        smem_fma_ratio = []
        for s in range(n_sms):
            m = sm_p == s
            if np.any(m):
                sfu_fma_ratio.append(round(float(np.median(sfu_a[m] / np.maximum(fma_a[m], 1))), 5))
                smem_fma_ratio.append(round(float(np.median(smem_a[m] / np.maximum(fma_a[m], 1))), 5))
            else:
                sfu_fma_ratio.append(0.0)
                smem_fma_ratio.append(0.0)

        # Channel C: Analog Leakage Power (sub-TDP) + TDP-Capped Clock Frequency f(72W) + Thermal Ramp
        # Uses synchronous GEMM counts per 50ms period so sub-TDP points (idle, 1-gemm, 3-gemm) stay strictly below 72W TDP,
        # while continuous (tdp_100) holds the GPU at its exact 72W TDP rail to expose silicon-corner f_max(72W)!
        duty_stats = {}
        for mode_name, n_gemms, dur_s in [("idle", 0, 6.0), ("sub_tdp_low", 1, 6.0), ("sub_tdp_mid", 3, 6.0), ("tdp_100", -1, 10.0)]:
            t_start = time.perf_counter()
            samples = []
            period = 0.05
            step_i = 0
            sample_every = 1 if _NVML_HANDLE is not None else 5
            while time.perf_counter() - t_start < dur_s:
                t_c = time.perf_counter()
                if n_gemms == -1:
                    for _ in range(12):
                        _ = torch.matmul(A, B)
                    torch.cuda.synchronize()
                elif n_gemms > 0:
                    for _ in range(n_gemms):
                        _ = torch.matmul(A, B)
                        torch.cuda.synchronize()
                if step_i % sample_every == 0:
                    nv = query_nvml()
                    samples.append((time.perf_counter() - t_start, nv["power_w"], nv["temp_c"], nv["sm_mhz"], nv["mem_mhz"]))
                if n_gemms >= 0:
                    rem = period - (time.perf_counter() - t_c)
                    if rem > 0.001:
                        time.sleep(rem)
                step_i += 1

            steady = [s for s in samples if s[0] >= 2.5]
            if not steady:
                steady = samples
            ts = np.array([s[0] for s in samples])
            temps = np.array([s[2] for s in samples])
            dt_dt = float(np.polyfit(ts, temps, 1)[0]) if len(ts) >= 4 else 0.0
            p_steady = [s[1] for s in steady]
            t_steady = [s[2] for s in steady]
            clk_steady = [s[3] for s in steady]
            w_per_ghz = [p / max(c / 1000.0, 0.1) for p, c in zip(p_steady, clk_steady)]
            duty_stats[mode_name] = {
                "power_w_mean": round(float(np.mean(p_steady)), 3),
                "power_w_std": round(float(np.std(p_steady)), 3),
                "temp_c_mean": round(float(np.mean(t_steady)), 2),
                "temp_c_end": round(float(temps[-1]), 2),
                "sm_mhz_mean": round(float(np.mean(clk_steady)), 1),
                "sm_mhz_std": round(float(np.std(clk_steady)), 1),
                "w_per_ghz_mean": round(float(np.mean(w_per_ghz)), 3),
                "dt_dt_c_per_s": round(dt_dt, 4),
            }

        print(
            f"[D3 {args.die_label} pass={pass_id}] "
            f"Idle={duty_stats['idle']['power_w_mean']:.2f}W (T={duty_stats['idle']['temp_c_mean']:.1f}C) | "
            f"Low={duty_stats['sub_tdp_low']['power_w_mean']:.2f}W ({duty_stats['sub_tdp_low']['sm_mhz_mean']:.0f}MHz) | "
            f"Mid={duty_stats['sub_tdp_mid']['power_w_mean']:.2f}W ({duty_stats['sub_tdp_mid']['sm_mhz_mean']:.0f}MHz) | "
            f"TDP100={duty_stats['tdp_100']['power_w_mean']:.2f}W clk={duty_stats['tdp_100']['sm_mhz_mean']:.1f}+/-{duty_stats['tdp_100']['sm_mhz_std']:.1f}MHz",
            flush=True,
        )
        return {
            "crossbar_mean_by_sm": cb_mean_by_sm,
            "tail_jitter_p99_m_p50_by_sm": tail_jitter_by_sm,
            "sfu_fma_ratio_by_sm": sfu_fma_ratio,
            "smem_fma_ratio_by_sm": smem_fma_ratio,
            "analog_power_thermal": duty_stats,
        }

    p1 = run_single_pass(1)
    # 8s idle cooldown between Pass 1 and Pass 2 for independent repeatability measurement
    time.sleep(8.0)
    p2 = run_single_pass(2)

    out = {
        "die_label": args.die_label,
        "gpu_name": nv0["name"],
        "gpu_uuid": nv0["uuid"],
        "n_sms": n_sms,
        "max_sm_mhz": nv0["max_sm_mhz"],
        "pass1": p1,
        "pass2": p2,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("D3_DONE", flush=True)


if __name__ == "__main__":
    main()
