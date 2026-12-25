"""What do hidden requests cost beside a bigger honest batch? Usage: bigger.py <folder> <plain|pick> <rounds>

`plain` is ordinary vLLM and serves only the honest batches, for the true fingerprints. `pick` multiplies by the ways in ways.json. The
declared clock for each size is the fastest that the chip holds with that many requests. The attack runs at that clock and at the top one.
"""
import gc
import json
import os
import pathlib
import random
import statistics
import subprocess
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import pynvml as nv
import torch
from bigger_plan import NAMES, PLAN
from recorder import install, name_of, rec
from vllm import LLM, SamplingParams
from vllm.model_executor.layers import linear, vocab_parallel_embedding

out, mode, rounds = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}
REPLY = 110
BASE = {b + k: b for b, ks in PLAN.items() for k in ks}
if mode == "pick":
    WAYS, linear_ = json.loads((out / "ways.json").read_text()), torch.nn.functional.linear

    @torch.library.custom_op("lab::kept", mutates_args=())
    def kept(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        n = x.shape[0]
        way = WAYS.get(f"{weight.shape[1]},{weight.shape[0]},{n}")
        if way is None:
            return linear_(x, weight, bias)
        if way == "columns":
            y = (weight @ x.t()).t().contiguous()
            return y if bias is None else y + bias
        if way == "apart":
            return torch.cat([linear_(x[:BASE[n]], weight, bias), linear_(x[BASE[n]:], weight, bias)])
        return linear_(x if int(way) == n else torch.cat([x, x.new_zeros(int(way) - n, x.shape[1])]), weight, bias)[:n]

    @kept.register_fake
    def _(x, weight, bias):
        return x.new_empty((x.shape[0], weight.shape[0]))

    for cls in (linear.UnquantizedLinearMethod, vocab_parallel_embedding.UnquantizedEmbeddingMethod):
        def apply(self, layer, x, bias=None, plain=cls.apply):
            return kept(x, layer.weight, bias) if x.dim() == 2 else plain(self, layer, x, bias)

        cls.apply = apply
install()
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
MEMORY = max(nv.nvmlDeviceGetSupportedMemoryClocks(gpu))
CLOCKS = sorted(nv.nvmlDeviceGetSupportedGraphicsClocks(gpu, MEMORY))
TOP = CLOCKS[-1]
clock = lambda mhz: subprocess.run(["nvidia-smi", "-ac", f"{MEMORY},{mhz}"], capture_output=True)
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.8, max_num_seqs=768, enable_prefix_caching=False,
          compilation_config={"cudagraph_capture_sizes": sorted({*PLAN, *BASE})})
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e, hold = llm.llm_engine, [False]
number = lambda q: int(name_of(q.request_id).split("x")[2])
rec.pick = lambda running, waiting: ([], running) if hold[0] else (sorted(running, key=number), [])


def run(base, extra, turn, reply=REPLY, each=None):
    r, done, real, n = random.Random(1000 * base + turn), {}, [], base + extra

    def step():
        for o in e.step():
            if o.finished:
                done[name_of(o.request_id)] = list(o.outputs[0].token_ids)

    rec.begin()
    hold[0] = True
    for i in range(n):  # Hidden requests use the cheapest token choice.
        p = SamplingParams(max_tokens=reply, ignore_eos=True, detokenize=False, **({"seed": r.randrange(2**32), **SETTINGS} if i < base else {"temperature": 0.0}))
        e.add_request(f"{'c' if i < base else 'h'}x{turn}x{i}", {"prompt_token_ids": [r.randrange(1000, 100000) for _ in range(40)]}, p)
        step()
    hold[0], k = False, 0
    a = nv.nvmlDeviceGetTotalEnergyConsumption(gpu), time.time()
    while e.has_unfinished_requests():
        if each:
            each(k)
        step()
        real.append(nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM))
        k += 1
    watts = (nv.nvmlDeviceGetTotalEnergyConsumption(gpu) - a[0]) / 1000 / (time.time() - a[1])
    steps = rec.end()
    whole = [s for s in steps if len(s["ids"]) == n and sum(s["n"]) == n]
    use = whole[10:-5]
    prints = {}
    for s in steps:
        at = 0
        for i, c in zip(s["ids"], s["n"]):
            if i[0] == "c":
                prints.setdefault(i.split("x")[2], []).extend(s["rows"][at:at + c])
            at += c
    return {"base": base, "extra": extra, "turn": turn, "ms": (use[-1]["t"] - use[0]["t"]) / (len(use) - 1) * 1000, "times": [round(s["t"], 5) for s in whole], "model ms": statistics.median(s["forward_ms"] for s in use),
            "gpu ms": statistics.median(s["gpu_ms"] for s in use), "MHz": statistics.mean(real[10:-5]), "real": real, "W": round(watts, 1), "C": nv.nvmlDeviceGetTemperature(gpu, 0), "order": all(i[0] == "c" for i in whole[0]["ids"][:base]),
            "prints": prints, "tokens": {k.split("x")[2]: v for k, v in done.items() if k[0] == "c"}}


def fastest(base):
    """The fastest clock the chip holds within 0.5% with this many requests. Each try lasts 45 steps of one long run."""
    tries = [min(CLOCKS, key=lambda c: abs(c - w)) for w in (1410, 1275, 1155, 1050, 945, 870, 795, 720, 645)]
    got = run(base, 0, 900, 45 * len(tries) + 5, lambda k: k % 45 == 0 and k // 45 < len(tries) and clock(tries[k // 45]))
    means = [statistics.mean(got["real"][45 * j + 12:45 * j + 44]) for j in range(len(tries))]
    print("RESULT clocks", base, [(c, round(m)) for c, m in zip(tries, means)], flush=True)
    return next((c for c, m in zip(tries, means) if m >= 0.995 * c), tries[-1])


clock(1275)
end = time.time() + 60
while time.time() < end:
    run(128, 0, 99)
gc.collect()
gc.freeze()
rows = []
declared = {b: fastest(b) for b in PLAN} if mode == "pick" else {b: 1275 if b == 64 else 795 for b in PLAN}
print("RESULT declared", declared, flush=True)
r = random.Random(7)
for turn in range(rounds):
    for base in r.sample(list(PLAN), len(PLAN)):
        todo = [(0, TOP)] + [(k, c) for k in PLAN[base] for c in (declared[base], TOP)] if mode == "pick" else []
        r.shuffle(todo)
        plan = [(0, declared[base])]
        for i in range(0, len(todo), 2):  # An honest run after every two others.
            plan += todo[i:i + 2] + [(0, declared[base])]
        for extra, mhz in plan:
            clock(mhz)
            x = run(base, extra, turn)
            x.update(set=mhz, declared=declared[base])
            x.pop("real")
            rows.append(x)
            print("RESULT", mode, base, "+", extra, "set", mhz, "real", round(x["MHz"]), "ms", round(x["ms"], 3), "model", round(x["model ms"], 2), "gpu", round(x["gpu ms"], 2), "W", x["W"], "C", x["C"], "order", x["order"], flush=True)
        gc.collect()
subprocess.run(["nvidia-smi", "-rac"], capture_output=True)
(out / f"bigger-{mode}.json").write_text(json.dumps({"gpu": str(torch.cuda.get_device_properties(0).uuid), "declared": declared, "rows": rows}))
