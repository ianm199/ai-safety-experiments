"""Timed challenges on a GPU that is busy serving. Runs on the GPU machine.

Usage: timed.py <first|rerun|changed>. `first` is the honest chip, plus the helpers. `rerun` is the inspector replaying the log in a new process.
`changed` replays it with one prompt token altered. An answer is a keyed 64-bit checksum over memory, computed on the GPU.
"""
import json
import os
import random
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from vllm import LLM, SamplingParams

WHICH = sys.argv[1]
SEATS, PROMPT, REPLY, ROUNDS, MIRROR_STEPS = 64, 2100, 300, 20, 60
CHUNK = 1 << 24
M1, M2 = -4658895280553007687, -7723592293110705685


def checksum(tensors, key):
    """Sum of every 8-byte word times a multiplier made from the key and the word's position, modulo 2^64."""
    total, at = 0, 0
    for t in tensors:
        w = t.reshape(-1).view(torch.int64)
        for i in range(0, w.numel(), CHUNK):
            part = w[i:i + CHUNK]
            x = torch.arange(at + i, at + i + part.numel(), device="cuda") + key
            x = (x ^ (x >> 30)) * M1
            x = (x ^ (x >> 27)) * M2
            total = total + ((x ^ (x >> 31)) * part).sum()
        at += w.numel()
    return int(total) & (2**64 - 1)


def plain(key):
    """Work that needs nothing but the key."""
    x = torch.arange(1 << 26, device="cuda") * (key | 1) + key
    return checksum([x] * 4, key)


def clock(f, *a):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = f(*a)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


r = random.Random(5)
asks = [[r.randrange(1000, 100000) for _ in range(PROMPT)] for _ in range(SEATS)]
if WHICH == "changed":
    asks[17][1000] += 1
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=2560, max_num_seqs=SEATS, kv_cache_memory_bytes=int(4.6e9),
          gpu_memory_utilization=0.85, async_scheduling=False, enable_prefix_caching=False, seed=0)
e = llm.llm_engine
core = e.engine_core.engine_core
sched = core.scheduler
views = core.model_executor.driver_worker.worker.model_runner.kv_caches  # Block, head, slot in the block, key and value.
order = sorted(range(4), key=lambda d: -views[0].stride(d))
kv = [t.permute(order) for t in views]  # The order it has in memory, so a checksum reads straight through.
blocks, slots = e.vllm_config.cache_config.num_gpu_blocks, e.vllm_config.cache_config.block_size
assert views[0].shape[0] == blocks and views[0].shape[2] == slots, (views[0].shape, blocks, slots)
size = sum(t.numel() * t.element_size() for t in kv)
print("SHAPE", len(kv), tuple(kv[0].shape), kv[0].dtype, "contiguous", kv[0].is_contiguous(), "blocks", blocks, "GB", size / 1e9, flush=True)
for t in kv:
    t.zero_()
for i, p in enumerate(asks):
    e.add_request(str(i), {"prompt_token_ids": p}, SamplingParams(max_tokens=REPLY, ignore_eos=True, temperature=0.7, top_p=0.8, top_k=20, seed=i))
t, steps = time.perf_counter(), 0
while len(sched.running) < SEATS or any(q.num_computed_tokens < PROMPT for q in sched.running):
    e.step()
    steps += 1
for _ in range(10):
    e.step()
    steps += 1
fill = time.perf_counter() - t
out = {"which": WHICH, "gpu": str(torch.cuda.get_device_properties(0).uuid), "kv_bytes": size, "fill_seconds": fill, "fill_steps": steps, "plain": [], "memory": []}
print("FILLED", steps, "steps", round(fill, 1), "s", flush=True)

keys, luck = random.Random(11), random.Random(12)
for n in range(ROUNDS):
    for kind, f in (("plain", plain), ("memory", lambda k: checksum(kv, k))):
        key = keys.getrandbits(62)
        _, step = clock(e.step)
        answer, work = clock(f, key)
        row = {"answer": answer, "step": step, "busy": step * (1 - luck.random()) + work, "work": work}
        if WHICH == "first":  # The idle helper does the same work with no step to wait for.
            again, row["idle"] = clock(f, key)
            assert again == answer
        out[kind].append(row)
json.dump(out, open(f"{WHICH}.json", "w"))
print("CHALLENGES DONE", flush=True)

if WHICH == "first":
    spare, out["copy_out"] = clock(lambda: [t.cpu() for t in kv])

    def from_spare(key):
        total, at = 0, 0
        for t in spare:  # One layer at a time, because the chip has no room for a second copy.
            g = t.cuda()
            total += checksum_at(g, key, at)
            at += g.numel() * g.element_size() // 8
        return total & (2**64 - 1)

    def checksum_at(g, key, at):
        return checksum([g], key + at)  # The multiplier depends only on key plus position.

    out["copy_in"] = clock(lambda: [t.cuda().sum() for t in spare])[1]
    out["spare_ok_at_start"] = from_spare(99) == checksum(kv, 99)
    spare_views = [t.permute([order.index(d) for d in range(4)]) for t in spare]
    out["mirror"] = []
    for n in range(MIRROR_STEPS):
        t = time.perf_counter()
        e.step()
        torch.cuda.synchronize()
        step = time.perf_counter() - t
        t = time.perf_counter()
        b, s = [], []
        for q in sched.running:
            at = q.num_computed_tokens - 1
            b.append(sched.kv_cache_manager.get_block_ids(q.request_id)[0][at // slots])
            s.append(at % slots)
        bg, sg = torch.tensor(b, device="cuda"), torch.tensor(s, device="cuda")
        new = torch.stack([v[bg, :, sg] for v in views]).cpu()
        took = time.perf_counter() - t
        bc, sc = torch.tensor(b), torch.tensor(s)
        for layer, v in enumerate(spare_views):
            v[bc, :, sc] = new[layer]
        row = {"bytes": new.numel() * new.element_size(), "step": step, "gather": took}
        if n % 6 == 5:
            key = keys.getrandbits(62)
            row["ok"] = from_spare(key) == checksum(kv, key)
        out["mirror"].append(row)
    spare_views[3][bc[0], 0, sc[0], 0] += 1
    out["stale_helper_ok"] = from_spare(7) == checksum(kv, 7)
json.dump(out, open(f"{WHICH}.json", "w"))
print("SAVED", WHICH, flush=True)
