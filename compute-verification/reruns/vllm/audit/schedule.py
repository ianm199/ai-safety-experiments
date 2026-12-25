"""Does ordinary vLLM rerun bit for bit once the batch schedule is recorded? Runs on the GPU machine.

Usage: [DEFAULTS=1] schedule.py <first|second> . DEFAULTS keeps vLLM's compiled mode, prefix cache and async scheduling, without fingerprints. Arrivals are given per engine step, which is the schedule an operator would log.
A fingerprint is one 64-bit number per token per matrix product, computed on the GPU from the raw 16-bit outputs.
"""
import hashlib
import json
import os
import pathlib
import random
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # One process, so steps and arrivals are under our control.
import torch
from serve import BASE, SETTINGS, WORK, prompts, seed_for
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

DEFAULTS = bool(os.environ.get("DEFAULTS"))
TAG = "-defaults" if DEFAULTS else ""
N, TOKENS, TARGETS = 64, 48, (0, 17, 40, 63)
tok = AutoTokenizer.from_pretrained(BASE)
asked = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)).input_ids for q in prompts()[:N]]
kept, on = [], [False]


def arrivals(seed):
    """Step at which each request arrives."""
    r, step, plan = random.Random(seed), 0, []
    for _ in range(N):
        step += r.choice([0, 0, 0, 1, 2])
        plan.append(step)
    return plan


def add_hooks(model):
    names = []
    for name, m in model.named_modules():
        if name.endswith(("qkv_proj", "o_proj", "gate_up_proj", "down_proj")):
            names.append(name)

            def hook(mod, args, out):
                if on[0]:
                    y = (out[0] if isinstance(out, tuple) else out).detach()
                    y = y.reshape(-1, y.shape[-1])
                    if not hasattr(mod, "_r"):
                        g = torch.Generator().manual_seed(7)
                        mod._r = (torch.randint(-(2**62), 2**62, (y.shape[-1],), generator=g) * 2 + 1).to(y.device)
                    kept.append((y.view(torch.int16).long() * mod._r).sum(-1))
            m.register_forward_hook(hook)
    return names


def run(llm, plan, asks, fingerprint, seeds=None):
    kept.clear()
    llm.reset_prefix_cache()  # The cache starts empty, so what gets reused depends only on the schedule.
    on[0] = fingerprint and not DEFAULTS
    e, step, done, sent = llm.llm_engine, 0, {}, 0
    t = time.perf_counter()
    while sent < N or e.has_unfinished_requests():
        while sent < N and plan[sent] <= step:
            e.add_request(str(sent), {"prompt_token_ids": asks[sent]},
                          SamplingParams(max_tokens=TOKENS, ignore_eos=True, logprobs=20, seed=seed_for(sent if seeds is None else seeds[sent]), **SETTINGS))
            sent += 1
        for o in e.step():
            if o.finished:
                done[int(o.request_id.split("-")[0])] = o.outputs[0]
        step += 1
    torch.cuda.synchronize()
    s = time.perf_counter() - t
    on[0] = False
    rows = [k.cpu() for k in kept]
    return {"tokens": [list(done[i].token_ids) for i in range(N)], "steps": step, "seconds": round(s, 3),
            "scores": [hashlib.sha256(json.dumps([sorted((t, x.logprob) for t, x in d.items()) for d in done[i].logprobs]).encode()).hexdigest() for i in range(N)],
            "prints": hashlib.sha256(b"".join(r.numpy().tobytes() for r in rows)).hexdigest() if rows else None}, rows


def compare(a, b, name):
    (x, rx), (y, ry) = a, b
    same_shape = len(rx) == len(ry) and all(p.shape == q.shape for p, q in zip(rx, ry))
    res = {"replies with same tokens": sum(p == q for p, q in zip(x["tokens"], y["tokens"])),
           "replies with bit-identical scores": sum(p == q for p, q in zip(x["scores"], y["scores"])),
           "targets with bit-identical scores": sum(x["scores"][i] == y["scores"][i] for i in TARGETS),
           "same batch shapes": same_shape, "all fingerprints identical": x["prints"] == y["prints"]}
    if same_shape and rx:
        res["fingerprints equal"] = f"{sum(int((p == q).sum()) for p, q in zip(rx, ry))} of {sum(p.numel() for p in rx)}"
    print("RESULT", json.dumps({name: res}), flush=True)
    return res


def main(which):
    llm = LLM(model=BASE, dtype="half", max_model_len=512, gpu_memory_utilization=0.8, logprobs_mode="raw_logits",
              **({} if DEFAULTS else {"enforce_eager": True, "async_scheduling": False, "enable_prefix_caching": False}))
    c = llm.llm_engine.vllm_config
    print("RESULT mode", TAG, "eager", c.model_config.enforce_eager, "async", c.scheduler_config.async_scheduling, "prefix cache",
          c.cache_config.enable_prefix_caching, "gpu", torch.cuda.get_device_properties(0).uuid, flush=True)
    if not DEFAULTS:
        print("HOOKED", len(llm.apply_model(add_hooks)[0]), flush=True)
    plan, out = arrivals(1), {}
    run(llm, plan, asked, True)
    a = run(llm, plan, asked, True)
    if which == "first":
        torch.save(a, WORK / f"schedule-first{TAG}.pt")
        out["same schedule, same process"] = compare(a, run(llm, plan, asked, True), "same schedule, same process")
        out["other schedule"] = compare(a, run(llm, arrivals(2), asked, True), "other schedule")
        r = random.Random(9)
        junk = [p if i in TARGETS else [r.randrange(1000, 100000) for _ in p] for i, p in enumerate(asked)]
        out["neighbours replaced with junk of the same length"] = compare(a, run(llm, plan, junk, True, [i if i in TARGETS else i + 5000 for i in range(N)]), "junk neighbours")
        out["seconds with fingerprints"] = [run(llm, plan, asked, True)[0]["seconds"] for _ in range(3)]
        out["seconds without"] = [run(llm, plan, asked, False)[0]["seconds"] for _ in range(3)]
        print("RESULT", {k: v for k, v in out.items() if "seconds" in k}, flush=True)
    else:
        first = torch.load(WORK / f"schedule-first{TAG}.pt", weights_only=False)
        out["same schedule, new process"] = compare(first, a, "same schedule, new process")

        def nudge(model):
            w = dict(model.named_parameters())["model.layers.10.mlp.down_proj.weight"]
            old = w.data[5, 5].item()
            w.data[5, 5] = old * 1.5 + 0.001
            return old, w.data[5, 5].item()
        out["weight before and after"] = llm.apply_model(nudge)[0]
        out["one weight changed, same schedule"] = compare(first, run(llm, plan, asked, True), "one weight changed")
    (WORK / f"schedule-{which}{TAG}.json").write_text(json.dumps(out, indent=1))


main(sys.argv[1])
