#!/usr/bin/env python3
"""Probe P0: Inspect GPU SKU, NVML telemetry fidelity/rate, and baseline Qwen2.5 model load."""
import json
import os
import time
import threading
import subprocess
import sys

def ensure_pkgs():
    needed = []
    for mod, pkg in [("pynvml", "nvidia-ml-py"), ("transformers", "transformers"), ("sklearn", "scikit-learn")]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print("Installing:", needed, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])

ensure_pkgs()

import torch
import pynvml
from transformers import AutoTokenizer, AutoModelForCausalLM

def sample_nvml(stop_evt, samples, interval_s=0.05):
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    t0 = time.perf_counter()
    while not stop_evt.is_set():
        ts = time.perf_counter() - t0
        try:
            pwr = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except Exception:
            pwr = None
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        clk_sm = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
        clk_mem = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        samples.append({
            "t": round(ts, 4),
            "power_w": round(pwr, 2) if pwr is not None else None,
            "sm_util": util.gpu,
            "mem_util": util.memory,
            "mem_mb": round(mem.used / 1e6, 1),
            "clk_sm": clk_sm,
            "clk_mem": clk_mem,
            "temp_c": temp,
        })
        time.sleep(interval_s)

def main():
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
    total_mem_gb = pynvml.nvmlDeviceGetMemoryInfo(handle).total / 1e9
    print(f"GPU: {gpu_name} | VRAM: {total_mem_gb:.2f} GB | TDP Limit: {power_limit:.1f} W", flush=True)

    # Check NVML effective sampling rate & power update cadence
    t0 = time.perf_counter()
    pwrs = []
    for _ in range(100):
        pwrs.append((time.perf_counter() - t0, pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0))
        time.sleep(0.01)
    distinct_pwrs = len(set(round(p, 2) for _, p in pwrs))
    print(f"NVML 100Hz idle probe: {len(pwrs)} reads in {pwrs[-1][0]:.2f}s, {distinct_pwrs} distinct power readings", flush=True)

    # Load Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct
    models_info = {}
    for mid in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
        t_load = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, device_map="cuda")
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t_load
        n_params = sum(p.numel() for p in model.parameters())
        vram_mb = torch.cuda.memory_allocated() / 1e6

        # Quick inference vs backprop sanity with live power capture
        inp = tok("Explain why hardware attestation matters for AI safety in three concise sentences:", return_tensors="pt").to("cuda")
        samples_inf, samples_trn = [], []

        stop = threading.Event()
        th = threading.Thread(target=sample_nvml, args=(stop, samples_inf, 0.05))
        th.start()
        t_inf = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize()
        inf_s = time.perf_counter() - t_inf
        stop.set()
        th.join()

        # Quick forward+backward sanity (batch=2, seq=256)
        x = torch.randint(0, tok.vocab_size, (2, 256), device="cuda")
        stop = threading.Event()
        th = threading.Thread(target=sample_nvml, args=(stop, samples_trn, 0.05))
        th.start()
        t_trn = time.perf_counter()
        for _ in range(5):
            model.zero_grad(set_to_none=True)
            loss = model(x, labels=x).loss
            loss.backward()
        torch.cuda.synchronize()
        trn_s = time.perf_counter() - t_trn
        stop.set()
        th.join()

        inf_p = [s["power_w"] for s in samples_inf if s["power_w"] is not None]
        trn_p = [s["power_w"] for s in samples_trn if s["power_w"] is not None]
        models_info[mid] = {
            "params_m": round(n_params / 1e6, 1),
            "load_s": round(load_s, 2),
            "vram_alloc_mb": round(vram_mb, 1),
            "inf_64tok_s": round(inf_s, 3),
            "inf_tok_per_s": round(64.0 / max(inf_s, 1e-6), 1),
            "inf_power_mean_w": round(sum(inf_p)/max(len(inf_p),1), 2),
            "inf_power_max_w": round(max(inf_p), 2) if inf_p else None,
            "trn_5step_s": round(trn_s, 3),
            "trn_power_mean_w": round(sum(trn_p)/max(len(trn_p),1), 2),
            "trn_power_max_w": round(max(trn_p), 2) if trn_p else None,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        }
        print(f"MODEL {mid}:", json.dumps(models_info[mid]), flush=True)
        del model, x, out
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    res = {
        "gpu_name": gpu_name,
        "vram_gb": round(total_mem_gb, 2),
        "power_limit_w": round(power_limit, 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nvml_idle_distinct_power_in_1s": distinct_pwrs,
        "models": models_info,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("P0_DONE", flush=True)

if __name__ == "__main__":
    main()
