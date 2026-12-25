"""Can a bigger batch give the logged 64 rows the same numbers? Usage: split.py <out folder> <plain|split|pick>

`plain` is vLLM as it comes. `split` multiplies the first 64 rows and the rest separately, so the first 64 always go through the same
routine. `pick` keeps one call per matrix and picks, from sizes.json, a batch size or an arrangement that keeps the first 64 rows' bits.
The logged requests start one per step, then the extra ones, then all seats run together. compare.py checks the fingerprints.
"""
import gc
import json
import os
import pathlib
import random
import statistics
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from keepbits import patch
from recorder import install, name_of, rec
from vllm import LLM, SamplingParams

out, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
out.mkdir(exist_ok=True)
SEATS, REPLY = 64, 160
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}
SIZES = [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 128]
if mode != "plain":
    patch(mode, out / "sizes.json")
install()
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=256, enable_prefix_caching=False, compilation_config={"cudagraph_capture_sizes": SIZES})
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e, hold = llm.llm_engine, [False]
number = lambda q: int(name_of(q.request_id).split("x")[2])
rec.pick = lambda running, waiting: ([], running) if hold[0] else (sorted(running, key=number), [])  # Logged requests take the first rows.


def run(tag, extra, turn):
    r, tokens = random.Random(turn), {}

    def step():
        for o in e.step():
            if o.finished:
                tokens[name_of(o.request_id)] = list(o.outputs[0].token_ids)

    rec.begin()
    hold[0] = True
    for i in range(SEATS + extra):
        kind = "c" if i < SEATS else "h"
        e.add_request(f"{kind}{tag}x{turn}x{i}", {"prompt_token_ids": [r.randrange(1000, 100000) for _ in range(40)]}, SamplingParams(max_tokens=REPLY, ignore_eos=True, seed=r.randrange(2**32), detokenize=False, **SETTINGS))
        step()
    hold[0] = False
    while e.has_unfinished_requests():
        step()
    steps = rec.end()
    n = SEATS + extra
    whole = [s for s in steps if len(s["ids"]) == n and sum(s["n"]) == n]
    order = all([i[0] for i in s["ids"]] == ["c"] * SEATS + ["h"] * extra for s in whole)
    use = whole[10:-5]
    ms = (use[-1]["t"] - use[0]["t"]) / (len(use) - 1) * 1000
    prints = {}
    for s in steps:
        at = 0
        for i, k in zip(s["ids"], s["n"]):
            if i[0] == "c":
                prints.setdefault(i.split("x")[2], []).extend(s["rows"][at:at + k])
            at += k
    print("RESULT", mode, tag, "turn", turn, "seats", n, "padded", use[0]["size"], "steps together", len(whole), "logged rows first", order, "ms", round(ms, 3), "model ms", round(statistics.median(s["forward_ms"] for s in use), 3), "gpu ms", round(statistics.median(s["gpu_ms"] for s in use), 3), flush=True)
    return {"mode": mode, "tag": tag, "turn": turn, "extra": extra, "ms": ms, "model ms": statistics.median(s["forward_ms"] for s in use), "gpu ms": statistics.median(s["gpu_ms"] for s in use), "prints": prints, "tokens": {k.split("x")[2]: v for k, v in tokens.items() if k[0] == "c"}}


end = time.time() + 45  # Warm the chip.
while time.time() < end:
    run("warm", 0, 99)
gc.collect()
gc.freeze()
rows = [run(f"e{x}", x, turn) for turn in range(4) for x in (0, 64, 8, 0, 16, 32)]
(out / f"{mode}.json").write_text(json.dumps({"gpu": str(torch.cuda.get_device_properties(0).uuid), "rows": rows}))
print("RESULT saved", mode, flush=True)
