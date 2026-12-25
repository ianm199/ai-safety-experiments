"""Step time and power against clock speed, for different numbers of seats. Usage: scan.py <out file> <seats,seats,...> [MHz,MHz,...]"""
import json
import os
import pathlib
import random
import subprocess
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import pynvml as nv
import torch
from recorder import install, rec
from vllm import LLM, SamplingParams

install()
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=192)
rec.filler = torch.randint(1000, 100000, (16384,), device="cuda")
MEMORY = max(nv.nvmlDeviceGetSupportedMemoryClocks(gpu))
ALL = nv.nvmlDeviceGetSupportedGraphicsClocks(gpu, MEMORY)
# A T4 slows itself below 1100 MHz here. Other chips get even steps from half their top speed.
WANT = (690, 795, 840, 900, 945, 1005, 1590) if max(ALL) == 1590 else [max(ALL) * (0.5 + i / 16) for i in range(9)]
CLOCKS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else sorted({min(ALL, key=lambda c: abs(c - w)) for w in WANT})
SEATS = [int(x) for x in sys.argv[2].split(",")]
rows, at = [], []


def run(seats, tokens):
    at.clear()
    rec.sink = lambda r: at.append((time.perf_counter(), nv.nvmlDeviceGetTotalEnergyConsumption(gpu), nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM)))
    rec.begin()
    llm.generate([{"prompt_token_ids": [1000 + i * 7 + j for j in range(40)]} for i in range(seats)], SamplingParams(max_tokens=tokens, ignore_eos=True, temperature=0.0, detokenize=False), use_tqdm=False)
    steps = rec.end()
    a, b = at[20], at[tokens - 2]
    n = tokens - 22
    return {"seats": seats, "ms": round((b[0] - a[0]) / n * 1000, 3), "gpu ms": round(sorted(x["gpu_ms"] for x in steps[20:-2])[n // 2], 3), "W": round((b[1] - a[1]) / 1000 / (b[0] - a[0]), 1),
            "real MHz": round(sum(x[2] for x in at[20:tokens - 1]) / (tokens - 21)), "C": nv.nvmlDeviceGetTemperature(gpu, 0)}


end = time.time() + 45  # The chip is warm before anything is measured.
while time.time() < end:
    run(64, 100)
try:
    todo = [(mhz, seats) for mhz in CLOCKS for seats in SEATS]
    for turn in range(3):  # Shuffled, so that heat does not follow the clock.
        random.Random(turn).shuffle(todo)
        for mhz, seats in todo:
            subprocess.run(["nvidia-smi", "-ac", f"{MEMORY},{mhz}"], capture_output=True)
            run(seats, 60)
            rows.append({"MHz": mhz, **run(seats, 130 if seats < 32 else 90)})
        print("RESULT turn", turn, flush=True)
finally:
    subprocess.run(["nvidia-smi", "-rac"], capture_output=True)
pathlib.Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))
