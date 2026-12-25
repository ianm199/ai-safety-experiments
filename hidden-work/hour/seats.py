"""Step time with a few requests more than the batch should hold. Usage: seats.py <out file> <default|exact> [rounds]

`default` keeps vLLM's compiled graphs, which come in steps of 8 seats, so 65 seats are padded to 72. `exact` compiles one graph per size.
Every block is compared with blocks of the honest size run close to it in time.
"""
import gc
import json
import os
import pathlib
import random
import subprocess
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import pynvml as nv
from recorder import install, rec
from shared import SETTINGS
from vllm import LLM, SamplingParams

BASES = {64: (1, 2, 3, 4, 6, 8, 12, 16, 32), 128: (2, 4, 6, 8, 16)}
TOKENS, SKIP = 120, 15
exact, rounds = sys.argv[2] == "exact", int(sys.argv[3]) if len(sys.argv) > 3 else 8
install()
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
sizes = sorted({b + k for b, ks in BASES.items() for k in (0, *ks)})
more = {"compilation_config": {"cudagraph_capture_sizes": sizes}} if exact else {}
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=256, enable_prefix_caching=False, **more)
import torch

rec.filler = torch.randint(1000, 100000, (16384,), device="cuda")
MHZ = int(os.environ.get("MHZ", 1275))
subprocess.run(["nvidia-smi", "-ac", f"{max(nv.nvmlDeviceGetSupportedMemoryClocks(gpu))},{MHZ}"], capture_output=True)
at, rows, r = [], [], random.Random(5)


def block(base, extra, greedy):
    """Mean time of a step in which every seat makes one token."""
    at.clear()
    rec.sink = lambda s: at.append((time.perf_counter(), sum(s["n"]), s["size"], nv.nvmlDeviceGetTotalEnergyConsumption(gpu)))
    n = base + extra
    params = [SamplingParams(max_tokens=TOKENS, ignore_eos=True, detokenize=False, **({"temperature": 0.0} if greedy and i >= base else {"seed": r.randrange(2**32), **SETTINGS})) for i in range(n)]
    rec.begin()
    llm.generate([{"prompt_token_ids": [r.randrange(1000, 100000) for _ in range(40)]} for _ in range(n)], params, use_tqdm=False)
    rec.end()
    a, b = at[SKIP], at[TOKENS - 3]
    assert all(x[1] == n for x in at[SKIP:TOKENS - 3]), [x[1] for x in at]
    return {"base": base, "extra": extra, "greedy": greedy, "at": round(b[0], 2), "ms": (b[0] - a[0]) / (TOKENS - 3 - SKIP) * 1000, "size": at[SKIP][2], "W": round((b[3] - a[3]) / 1000 / (b[0] - a[0]), 1),
            "MHz": nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM), "C": nv.nvmlDeviceGetTemperature(gpu, 0)}


gc.collect()
gc.freeze()
gc.disable()
end = time.time() + 60  # The chip is warm before anything is measured.
while time.time() < end:
    block(64, 0, False)
try:
    for turn in range(rounds):
        for base in r.sample(list(BASES), len(BASES)):
            todo = [(k, g) for k in BASES[base] for g in ((False, True) if base == 64 else (True,))]
            r.shuffle(todo)
            for i in range(0, len(todo), 2):  # An honest block before every two others, and one at the end.
                rows.append({"turn": turn, **block(base, 0, False)})
                rows.extend({"turn": turn, **block(base, *t)} for t in todo[i:i + 2])
            rows.append({"turn": turn, **block(base, 0, False)})
        gc.collect()
        print("RESULT turn", turn, "blocks", len(rows), flush=True)
finally:
    subprocess.run(["nvidia-smi", "-rac"], capture_output=True)
pathlib.Path(sys.argv[1]).write_text(json.dumps({"gpu": str(torch.cuda.get_device_properties(0).uuid), "chip": torch.cuda.get_device_properties(0).name, "MHz": MHZ, "graphs": sys.argv[2], "rows": rows}))
