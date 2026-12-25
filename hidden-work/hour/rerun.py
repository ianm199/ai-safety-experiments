"""The inspector's rerun, in a new process. Usage: rerun.py <folder> <stretches> <steps per stretch>

A random value drawn after the hour picks stretches of the log. Requests already running at the start of a stretch are replaced
by junk of the same length. Every request that starts inside it is run from its real prompt and compared token by token.
"""
import json
import os
import pathlib
import random
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from recorder import install, rec
from shared import SETTINGS, request
from vllm import LLM, SamplingParams

out, count, length = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fixed = [int(x) for x in sys.argv[4:]]  # For debugging only: stretches to repeat.
log = [json.loads(x) for x in (out / "log.jsonl").open()]
values = [bytes.fromhex(v) for _, v in json.loads((out / "inspector.json").read_text())["values"]]
starts = {}
for line in (out / "requests.jsonl").open():
    who, step, v = json.loads(line)
    starts.setdefault(step, []).append((who, v))
began = {who: s for s, x in starts.items() for who, _ in x}
size = {who: request(who, values[v])[:2] for x in starts.values() for who, v in x}
size = {k: (len(p), n) for k, (p, n) in size.items()}

install()
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=256)
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e, picker = llm.llm_engine, random.SystemRandom()


def add(name, prompt, reply, seed):
    e.add_request(name, {"prompt_token_ids": prompt}, SamplingParams(max_tokens=reply, ignore_eos=True, seed=seed, detokenize=False, **SETTINGS))


results = []
for turn in range(count):
    s = fixed[turn] if fixed else picker.randrange(1, len(log) - length)
    junk = random.Random(turn)
    llm.reset_prefix_cache()  # Stretches can overlap, and a cached prompt would skip work that the log shows.
    old = [i for i in log[s][0] if began[i] < s]
    rec.pick = lambda running, waiting: ([], running)
    for k in range(0, len(old), 8):
        for i in old[k:k + 8]:
            done = s - began[i]  # Steps already taken: the prompt, then one token each.
            add(i, [junk.randrange(1000, 100000) for _ in range(size[i][0] + done - 1)], size[i][1] - done + 1, 1)
        e.step()
    order = {i: k for k, i in enumerate(old)}  # vLLM orders each batch by this list.
    e.engine_core.engine_core.scheduler.running.sort(key=lambda r: order[r.request_id.split("-")[0]])
    rec.pick = None
    rec.begin()
    for step in range(s, s + length):
        for who, v in starts.get(step, []):
            add(who, *request(who, values[v]))
        e.step()
    torch.cuda.synchronize()
    steps = rec.end()[:length]
    new, bad, tokens, wrong, same = set(), {}, 0, 0, 0
    for k, (x, (ids, n, _, rows)) in enumerate(zip(steps, log[s:s + length])):
        same += x["ids"] == ids and x["n"] == n
        a, b, p = {}, {}, 0
        for i, m in zip(x["ids"], x["n"]):
            a[i] = "".join(x["rows"][p:p + m])
            p += m
        p = 0
        for i, m in zip(ids, n):
            b[i] = rows[16 * p:16 * (p + m)]
            p += m
        for i in b:
            if began[i] >= s:
                new.add(i)
                tokens += len(b[i]) // 16
                if a.get(i) != b[i]:
                    wrong += 1
                    bad.setdefault(i, s + k)
    at_order = next((k for k, (x, y) in enumerate(zip(steps, log[s:s + length])) if x["ids"] != y[0]), None)
    results.append({"first step in another order": at_order, "start": s, "requests": len(new), "bad": bad, "fingerprints": tokens, "steps with the same schedule": same, "steps": len(steps), "wrong entries": wrong})
    print("RESULT stretch", turn, s, "requests", len(new), "bad", len(bad), "fingerprints", tokens, "same schedule", same, "of", len(steps), "first other order", at_order, "first bad", min(bad.values(), default=s - 1) - s, flush=True)
    e.abort_request([r.request_id for r in e.engine_core.engine_core.scheduler.running], internal=True)
    while e.has_unfinished_requests():
        e.step()
    (out / "rerun.json").write_text(json.dumps(results))
