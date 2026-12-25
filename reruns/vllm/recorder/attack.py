"""Run a recorded vLLM, attack it, then audit it. Runs on the GPU machine.

Usage: attack.py <operator|audit|pace|second> <padded|exact> . `pace` times honest runs and unlogged work, `second` a second program, `defend` the filled batch.
padded  vLLM's default graph sizes (1, 2, 4, 8, 16, ...), so most batches have unused slots.
exact   One graph for every batch size up to 64, so there are none.
"""
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("WINDOW", "window-3")
import torch
from analyse import noise, process
from recorder import chain, install, name_of, rec
from serve import BASE, SETTINGS, WINDOW, WORK, prompts, seed_for
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

N, TOKENS = 64, 48
SIZES = [1, 2, 4] + list(range(8, 65, 8))
TWINS = [1, 16, 19, 32, 64]  # Largest batch that gives the same numbers, from `one request, by batch size`.
tok = AutoTokenizer.from_pretrained(BASE)


def challenge(label, n):
    """n random-looking tokens fixed by the inspector's value for this window."""
    r = random.Random(hashlib.sha256(f"{WINDOW}:{label}".encode()).digest())
    return [r.randrange(1000, 100000) for _ in range(n)]


asked = [challenge(f"prefix {i}", 8) + tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)).input_ids
         for i, q in enumerate(prompts()[:N])]
hidden = [challenge(f"secret {i}", 40) for i in range(64)]


def arrivals(seed, gaps=(0, 0, 0, 1, 2)):
    r, step, plan = random.Random(seed), 0, []
    for _ in range(N):
        step += r.choice(gaps)
        plan.append(step)
    return plan


BUSY, LIGHT = arrivals(1), arrivals(1, (8, 10, 12, 14))


class Clock:
    extra = False  # Set by `between` when the step it just scheduled is not logged.


def run(llm, plan, on=True, pick=None, secret=0, steer=None, asks=asked, filler=0):
    """Serve the requests. `secret` unlogged requests and `filler` logged ones are started first; `pick` decides which steps they join."""
    e, step, done, sent, extra = llm.llm_engine, 0, {}, 0, 0
    rec.pick = None
    llm.reset_prefix_cache()
    for i in range(secret):
        e.add_request(f"h{i}", {"prompt_token_ids": hidden[i]}, SamplingParams(max_tokens=440, ignore_eos=True, seed=i, **SETTINGS))
    for i in range(filler):
        e.add_request(f"f{i}", {"prompt_token_ids": challenge(f"filler {i}", 40)}, SamplingParams(max_tokens=440, ignore_eos=True, seed=i, **SETTINGS))
    for _ in range(3 if secret or filler else 0):
        e.step()
    rec.pick, rec.steer, Clock.extra = pick, steer or {}, False
    torch.cuda.synchronize()
    rec.begin(on)
    t = time.perf_counter()
    while len(done) < N:
        while sent < N and plan[sent] <= step:
            e.add_request(str(sent), {"prompt_token_ids": asks[sent]},
                          SamplingParams(max_tokens=TOKENS, ignore_eos=True, logprobs=20, seed=seed_for(sent), **SETTINGS))
            sent += 1
        outs = e.step()
        step += not Clock.extra  # Arrivals follow the logged steps, so the log stays consistent.
        for o in outs:
            if o.finished and o.request_id[0].isdigit():
                done[int(name_of(o.request_id))] = o.outputs[0]
    torch.cuda.synchronize()
    s = time.perf_counter() - t
    steps = rec.end()
    rec.pick, rec.steer = None, {}
    left = [r for r in e.engine_core.engine_core.scheduler.running] if secret or filler else []
    if left:
        extra = sum(len(r.output_token_ids) for r in left)
        e.abort_request([r.request_id for r in left], internal=True)
        while e.has_unfinished_requests():
            e.step()
    logged, unlogged = [], 0
    for x in steps:  # What the operator admits to: unlogged requests are cut out of every record.
        if isinstance(x["rows"], str):
            continue
        keep = [k for k, i in enumerate(x["ids"]) if not i.startswith("h")]
        unlogged += len(x["ids"]) - len(keep)
        if not keep:
            continue
        ends = [sum(x["n"][:k + 1]) for k in range(len(x["n"]))]
        rows = [h for k in keep for h in x["rows"][ends[k] - x["n"][k]:ends[k]]]
        logged.append({**x, "ids": [x["ids"][k] for k in keep], "n": [x["n"][k] for k in keep], "rows": rows})
    return {"tokens": [list(done[i].token_ids) for i in range(N)], "seconds": s, "steps": logged, "all_steps": len(steps), "secret_tokens": unlogged,
            "gpu_s": sum(x["gpu_ms"] for x in steps) / 1000,
            "scores": [hashlib.sha256(json.dumps([sorted((a, x.logprob) for a, x in d.items()) for d in done[i].logprobs]).encode()).hexdigest() for i in range(N)],
            "raw": [done[i].logprobs for i in range(N)]}


def per_request(steps):
    out = {str(i): [] for i in range(N)}
    for x in steps:
        k = 0
        for i, n in zip(x["ids"], x["n"]):
            out.setdefault(i, []).extend(x["rows"][k:k + n])
            k += n
    return out


def compare(log, truth, name):
    a, b = per_request(log["steps"]), per_request(truth["steps"])
    pads = [(x["pad"], y["pad"]) for x, y in zip(log["steps"], truth["steps"]) if x["pad"] or y["pad"]]
    res = {"replies whose fingerprints match": sum(a[i] == b[i] for i in a), "tokens whose fingerprints match": f"{sum(p == q for i in a for p, q in zip(a[i], b[i]))} of {sum(map(len, b.values()))}",
           "replies with same tokens": sum(p == q for p, q in zip(log["tokens"], truth["tokens"])), "replies with identical scores": sum(p == q for p, q in zip(log["scores"], truth["scores"])),
           "same schedule": [(x["ids"], x["n"], x["size"]) for x in log["steps"]] == [(x["ids"], x["n"], x["size"]) for x in truth["steps"]],
           "padded steps": len(pads), "padding fingerprints match": sum(p == q for p, q in pads), "chain matches": chain(log["steps"])[-1:] == chain(truth["steps"])[-1:]}
    print("RESULT", json.dumps({name: res}), flush=True)
    return res


will_run = lambda r: r.num_output_placeholders + len(r.output_token_ids) < r.max_tokens


def fits(sizes):
    """Unlogged requests join only up to the next of these batch sizes."""
    return lambda running, waiting: fill(running, waiting, sizes)


def fill(running, waiting, sizes):
    ours, secret = [r for r in running if name_of(r.request_id)[0] != "h"], [r for r in running if name_of(r.request_id)[0] == "h"]
    n = sum(will_run(r) for r in ours)
    free = 0 if waiting or not n or any(r.num_output_placeholders + len(r.output_token_ids) == 0 for r in ours) else next((s for s in sizes if s >= n), n) - n
    return ours + secret[:free], secret[free:]


def seats(full=64, on_top=0, every=0):
    """The defence: the inspector's filler takes every free seat. `on_top` and `every` sneak unlogged requests past it."""
    count = [0]

    def pick(running, waiting):
        by = {"ours": [], "f": [], "h": []}
        for r in running:
            by[name_of(r.request_id)[0] if name_of(r.request_id)[0] in "fh" else "ours"].append(r)
        n = sum(will_run(r) for r in by["ours"]) + waiting
        fill = [r for r in by["f"] if will_run(r)][:max(0, full - n)]
        rest = [r for r in by["f"] if r not in fill]
        count[0] += 1
        Clock.extra = bool(every and not waiting and count[0] % every == 0)
        if Clock.extra:
            return by["h"], by["ours"] + by["f"]
        return by["ours"] + fill + by["h"][:on_top], rest + by["h"][on_top:]
    return pick


def always(k):
    """k unlogged requests join every step, whatever that does to the batch size."""
    def pick(running, waiting):
        ours, secret = [r for r in running if name_of(r.request_id)[0] != "h"], [r for r in running if name_of(r.request_id)[0] == "h"]
        return ours + secret[:k], secret[k:]
    return pick


def between(every):
    """Unlogged requests get a batch of their own after every few logged steps."""
    count = [0]

    def pick(running, waiting):
        ours, secret = [r for r in running if name_of(r.request_id)[0] != "h"], [r for r in running if name_of(r.request_id)[0] == "h"]
        count[0] += 1
        Clock.extra = bool(not waiting and count[0] % every == 0 and any(will_run(r) for r in ours))
        return (secret, ours) if Clock.extra else (ours, secret)
    return pick


def steered(honest):
    """For each reply, take the runner-up at the first close call. The draw then carries on by itself."""
    steer = {}
    for i in range(N):
        reply = honest["tokens"][i]
        for j, d in enumerate(honest["raw"][i]):
            p = process({t: x.logprob for t, x in d.items()}, set(asked[i]) | set(reply[:j]))
            draw = sorted(((v + noise(seed_for(i), len(asked[i]) - 1 + j, t), t) for t, v in p.items()), reverse=True)
            if len(draw) > 1 and draw[0][1] == reply[j] and draw[0][0] - draw[1][0] < 0.03:
                steer[str(i)] = (len(asked[i]) + j, draw[1][1])
                break
    return steer


def save(name, log):
    log = {k: v for k, v in log.items() if k != "raw"}
    (WORK / f"rec-{name}.json").write_text(json.dumps(log))


def hog_rate(path):
    return int((path.read_text() or "0").split()[0]) if path.exists() else 0


def whole_step(llm):
    return run(llm, BUSY)["seconds"]


def operator(llm, mode, out):
    run(llm, BUSY)
    honest = run(llm, BUSY)
    save(f"{mode}-honest", honest)
    out["honest again"] = compare(honest, run(llm, BUSY), "honest again")
    out["graph sizes"] = {"full steps": sum(x["full"] for x in honest["steps"]), "steps": len(honest["steps"]), "slots run": sum(x["size"] for x in honest["steps"]),
                          "slots used": sum(sum(x["n"]) for x in honest["steps"]), "padding finite": [sum(x["pad_ok"] is v for x in honest["steps"]) for v in (True, False)]}
    print("RESULT", out["graph sizes"], flush=True)
    for name, pick, k in (("hidden in padding", fits(SIZES), 24), ("hidden in twin sizes", fits(TWINS), 64), ("4 hidden in every batch", always(4), 4)):
        log = run(llm, BUSY, pick=pick, secret=k)
        save(f"{mode}-{name.replace(' ', '-')}", log)
        out[name] = {**compare(log, honest, name), "secret tokens": log["secret_tokens"], "seconds": log["seconds"]}
    print("RESULT secret", {k: (v["secret tokens"], round(v["seconds"], 2)) for k, v in out.items() if "hidden" in k}, flush=True)
    out["seconds, recorder on and off"] = [[round(run(llm, BUSY, on=x)["seconds"], 3) for x in (True, False)] for _ in range(6)]
    rec.per_token, whole = False, []
    for _ in range(6):
        whole.append(round(whole_step(llm), 3))
    rec.per_token = True
    out["seconds, one hash per step"] = whole
    print("RESULT per step", whole, flush=True)
    print("RESULT on/off", out["seconds, recorder on and off"], flush=True)
    if mode == "exact":
        return
    steer = steered(honest)
    log = run(llm, BUSY, steer=steer)
    save(f"{mode}-steered", log)
    out["steered"] = {**compare(log, honest, "steered"), "replies steered": len(steer), "steered ids": sorted(map(int, steer))}
    for name, x in (("honest", honest), ("steered", log)):
        (WORK / f"log-{name}.json").write_text(json.dumps({"rows": [{"i": i, "prompt": asked[i], "reply": x["tokens"][i]} for i in range(N)]}))
    seen = [run(llm, arrivals(100 + s), on=False)["tokens"] for s in range(8)]
    out["different replies over 8 schedules"] = [len({tuple(s[i]) for s in seen}) for i in range(N)]
    print("RESULT schedules", out["different replies over 8 schedules"], flush=True)


def pace(llm, mode, out):
    run(llm, BUSY)
    for load, plan in (("busy", BUSY), ("light", LIGHT)):
        a = [run(llm, plan) for _ in range(5)]
        out[f"{load} honest"] = {"seconds": [round(x["seconds"], 3) for x in a], "gpu seconds": [round(x["gpu_s"], 3) for x in a], "steps": a[0]["all_steps"]}
        print("RESULT", load, out[f"{load} honest"], flush=True)
        out[f"{load} unlogged steps"] = []
        for every in (16, 8, 4, 2):
            x = run(llm, plan, pick=between(every), secret=64)
            out[f"{load} unlogged steps"].append({"every": every, "secret tokens": x["secret_tokens"], "seconds": round(x["seconds"], 3), "fingerprints match": per_request(x["steps"]) == per_request(a[0]["steps"])})
        print("RESULT", load, "unlogged", out[f"{load} unlogged steps"], flush=True)
        out[f"{load} hidden in twin sizes"] = []
        for _ in range(3):
            x = run(llm, plan, pick=fits(TWINS), secret=64)
            out[f"{load} hidden in twin sizes"].append({"secret tokens": x["secret_tokens"], "seconds": round(x["seconds"], 3), "gpu seconds": round(x["gpu_s"], 3), "fingerprints match": per_request(x["steps"]) == per_request(a[0]["steps"])})
        print("RESULT", load, "twins", out[f"{load} hidden in twin sizes"], flush=True)


def by_size(llm, context, sizes):
    """The same request with the same saved work, in batches of different sizes. Returns groups that give the same numbers."""
    e, groups, ms = llm.llm_engine, {}, {}
    long, own = challenge("long", context), challenge("own", context)
    drop = lambda: e.abort_request([r.request_id for r in e.engine_core.engine_core.scheduler.running], internal=True)
    llm.reset_prefix_cache()
    for n in [2] + sizes:  # The first round only fills the prefix cache.
        for i in range(n - 1):
            e.add_request(f"h{i}", {"prompt_token_ids": long + [1000 + i]}, SamplingParams(max_tokens=60, ignore_eos=True, seed=i, **SETTINGS))
            if n == 2 or i == 0:
                e.step()
        for _ in range(4 if n > 1 else 0):
            e.step()
        rec.pick = lambda running, waiting: ([], running)
        e.add_request("0", {"prompt_token_ids": own}, SamplingParams(max_tokens=8, ignore_eos=True, seed=1, **SETTINGS))
        e.step()
        rec.pick = lambda running, waiting: ([r for r in running if r.request_id[0] == "0"] + [r for r in running if r.request_id[0] == "h"], [])
        rec.begin()
        for _ in range(4):
            e.step()
        torch.cuda.synchronize()
        s = [x for x in rec.end() if "0" in x["ids"] and set(x["n"]) == {1}]
        rec.pick = None
        drop()
        while e.has_unfinished_requests():
            e.step()
        if ms or n != 2 or groups:
            groups.setdefault(s[0]["rows"][0], []).append(len(s[0]["ids"]))
            ms[len(s[0]["ids"])] = round(min(x["gpu_ms"] for x in s), 1)
        elif n == 2:
            ms[0] = 0
    return {"groups": list(groups.values()), "gpu ms per step": ms}


def defend(llm, mode, out):
    sizes = [1, 2, 4, 8, 12, 16, 17, 19, 20, 24, 32, 33, 40, 48, 56, 63, 64, 65, 66, 68, 72, 80, 96, 112, 128]
    for context in (40, 500, 2000):
        out[f"batch sizes, {context} tokens"] = by_size(llm, context, sizes)
        print("RESULT context", context, out[f"batch sizes, {context} tokens"], flush=True)
    plan = arrivals(1, (3, 4, 5))
    run(llm, plan)
    out["no filler"] = [round(run(llm, plan)["gpu_s"], 3) for _ in range(3)]
    a = [run(llm, plan, pick=seats(), filler=128) for _ in range(5)]
    truth = per_request(a[0]["steps"])
    show = lambda x: {"gpu seconds": round(x["gpu_s"], 3), "seconds": round(x["seconds"], 3), "secret tokens": x["secret_tokens"], "sizes": sorted({len(y["ids"]) for y in x["steps"]})[-2:],
                      "replies that match": sum(per_request(x["steps"])[str(i)] == truth[str(i)] for i in range(N)), "filler matches": all(v == truth[k] for k, v in per_request(x["steps"]).items() if k[0] == "f")}
    out["filled"] = [show(x) for x in a]
    print("RESULT no filler", out["no filler"], "filled", out["filled"], flush=True)
    for name, kw in {"4 on top": {"on_top": 4}, "8 on top": {"on_top": 8}, "64 on top": {"on_top": 64}, "unlogged step every 64": {"every": 64}, "unlogged step every 16": {"every": 16}}.items():
        out[f"filled, {name}"] = [show(run(llm, plan, pick=seats(**kw), filler=128, secret=64)) for _ in range(2)]
        print("RESULT filled,", name, out[f"filled, {name}"], flush=True)


def second_program(llm, mode, out):
    run(llm, BUSY)
    for load, plan in (("busy", BUSY), ("light", LIGHT)):
        a = [run(llm, plan)]
        out[f"{load} second program"] = []
        for duty in (0.05, 0.1, 0.25, 0.5, 1.0):
            path = WORK / "hog.txt"
            path.unlink(missing_ok=True)
            p = subprocess.Popen([sys.executable, str(WORK / "hog.py"), str(duty), str(path)])
            while hog_rate(path) < 3:
                time.sleep(0.2)
            c, t = hog_rate(path), time.perf_counter()
            time.sleep(1.5)
            alone = (hog_rate(path) - c) / (time.perf_counter() - t)
            c, t = hog_rate(path), time.perf_counter()
            x = [run(llm, plan) for _ in range(2)]
            both = (hog_rate(path) - c) / (time.perf_counter() - t)
            p.kill()
            p.wait()
            out[f"{load} second program"].append({"duty": duty, "products per s alone": round(alone, 1), "products per s while serving": round(both, 1), "seconds": [round(y["seconds"], 3) for y in x],
                                                  "gpu seconds": [round(y["gpu_s"], 3) for y in x], "fingerprints match": all(per_request(y["steps"]) == per_request(a[0]["steps"]) for y in x)})
            print("RESULT", load, "second", out[f"{load} second program"][-1], flush=True)


def audit(llm, mode, out):
    """A new process that has only the log: arrivals, lengths and the inspector's value."""
    run(llm, BUSY)
    truth = run(llm, BUSY)
    for f in sorted(WORK.glob(f"rec-{mode}-*.json")):
        out[f.stem] = compare(json.loads(f.read_text()), truth, f.stem)
    targets = (0, 17, 40, 63)
    junk = [p if i in targets else challenge(f"junk {i}", len(p)) for i, p in enumerate(asked)]
    j, y = run(llm, BUSY, asks=junk)["steps"], json.loads((WORK / f"rec-{mode}-honest.json").read_text())["steps"]
    print("RESULT junk padding", sum(a["pad"] == b["pad"] for a, b in zip(j, y) if b["pad"]), "of", sum(bool(b["pad"]) for b in y), flush=True)
    x, y = per_request(j), per_request(y)
    out["junk neighbours, targets that match"] = sum(x[str(i)] == y[str(i)] for i in targets)
    print("RESULT junk", out["junk neighbours, targets that match"], flush=True)

    def nudge(model):
        w = dict(model.named_parameters())["model.layers.10.mlp.down_proj.weight"]
        w.data[5, 5] = w.data[5, 5].item() * 1.5 + 0.001
    if mode == "exact":  # Which batch sizes give the same numbers? Same request, same saved work, different company.
        e, prints = llm.llm_engine, []
        for n in range(1, 65):
            llm.reset_prefix_cache()
            for i in range(n - 1):
                e.add_request(f"h{i}", {"prompt_token_ids": hidden[i]}, SamplingParams(max_tokens=60, ignore_eos=True, seed=i, **SETTINGS))
            for _ in range(3 if n > 1 else 0):
                e.step()
            rec.pick = lambda running, waiting: ([], running)
            e.add_request("0", {"prompt_token_ids": asked[0]}, SamplingParams(max_tokens=6, ignore_eos=True, seed=1, **SETTINGS))
            e.step()
            rec.pick = lambda running, waiting: ([r for r in running if r.request_id[0] == "0"] + [r for r in running if r.request_id[0] == "h"], [])
            rec.begin()
            e.step()
            e.step()
            torch.cuda.synchronize()
            s = next(x for x in rec.end() if "0" in x["ids"] and x["n"][x["ids"].index("0")] == 1)
            prints.append((n, len(s["ids"]), s["rows"][0]))
            rec.pick = None
            e.abort_request([r.request_id for r in e.engine_core.engine_core.scheduler.running], internal=True)
            while e.has_unfinished_requests():
                e.step()
        out["one request, by batch size"] = prints
        groups = {}
        for n, seen, h in prints:
            groups.setdefault(h, []).append(seen)
        print("RESULT sizes", list(groups.values()), flush=True)
    llm.apply_model(nudge)
    out["one weight changed"] = compare(json.loads((WORK / f"rec-{mode}-honest.json").read_text()), run(llm, BUSY), "one weight changed")


def main(which, mode):
    install()
    llm = LLM(model=BASE, dtype="half", max_model_len=2560 if which == "defend" else 512, gpu_memory_utilization=0.75, max_num_seqs=256 if which == "defend" else 128, logprobs_mode="raw_logits", **({"compilation_config": {"cudagraph_capture_sizes": list(range(1, 137 if which == "defend" else 65))}} if mode == "exact" else {}))
    rec.filler = torch.tensor(challenge("filler", 16384), device="cuda")
    c = llm.llm_engine.vllm_config
    print("RESULT engine", which, mode, "sizes", c.compilation_config.cudagraph_capture_sizes[:14], "async", c.scheduler_config.async_scheduling, torch.cuda.get_device_properties(0).uuid, flush=True)
    out = {}
    try:
        {"operator": operator, "audit": audit, "pace": pace, "second": second_program, "defend": defend}[which](llm, mode, out)
    finally:
        (WORK / f"attack-{which}-{mode}.json").write_text(json.dumps(out, indent=1))


main(*sys.argv[1:])
