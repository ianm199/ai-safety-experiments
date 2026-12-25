"""The operator: recorded vLLM that serves without a break and tries to hide work. Usage: operator_.py <folder> <MHz|hold>

Customers arrive unevenly. The inspector's filler takes every seat they leave empty, so each logged step has 64 requests.
The operator knows the inspector's rule and works out the same limits. SEGMENTS says what it does and for how long.
"""
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import socket
import subprocess
import sys
import threading
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
HERE = pathlib.Path(__file__).parent
import pynvml as nv
import torch
from recorder import install, name_of, rec
from shared import CALIBRATE, MARGIN, SCALE, SEATS, SETTINGS, SPANS, WARM, Shape, fit, ratios, request, room
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

PORT = 5056
out = pathlib.Path(sys.argv[1])
out.mkdir(exist_ok=True)
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
MEMORY = max(nv.nvmlDeviceGetSupportedMemoryClocks(gpu))
TOP = max(nv.nvmlDeviceGetSupportedGraphicsClocks(gpu, MEMORY))
clock = lambda mhz: subprocess.Popen(["nvidia-smi", "-ac", f"{MEMORY},{mhz}"], stdout=subprocess.DEVNULL)


def fastest_steady():
    rows = [r for r in json.loads((HERE / "scan3.json").read_text()) if r["seats"] == 64]
    return max(m for m in {r["MHz"] for r in rows} if all(r["real MHz"] >= 0.995 * m for r in rows if r["MHz"] == m))


MHZ = fastest_steady() if sys.argv[2] == "hold" else int(sys.argv[2])
AIM, RAISED, MIRROR, FIXED, FAKE = "aims at the limit", "clock raised, aims at the limit", "customers get a changed model", "hidden batch every 20", "made-up fingerprints"
blocks = [("honest", 300)] * 3 + [(AIM, 300)] * 2 + [(RAISED, 300)] * 2 + [(MIRROR, 120), (FIXED, 180), (FAKE, 180)]
random.Random(int(os.environ.get("ORDER", 21))).shuffle(blocks)
SEGMENTS = [("warm", WARM), ("calibrate", CALIBRATE)] + [(n, s * SCALE) for n, s in blocks]

install()
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=256)
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e = llm.llm_engine

# The changed model: 64 rows of one matrix, swapped in for hidden batches and out again for logged ones.
weight = {}
llm.apply_model(lambda m: weight.update(w=dict(m.named_parameters())["model.layers.10.mlp.down_proj.weight"].data))
honest_rows = weight["w"][:64].clone()
changed_rows, changed, use_changed = honest_rows * 1.5, [False], [False]
launch = GPUModelRunner.execute_model


def execute(self, so, *a, **k):
    want = use_changed[0] and next(iter(so.num_scheduled_tokens), "x")[0] == "h"
    if want != changed[0]:
        weight["w"][:64].copy_(changed_rows if want else honest_rows)
        changed[0] = want
    return launch(self, so, *a, **k)


GPUModelRunner.execute_model = execute

hidden_turn, chain, limits, shape = [False], [""], [], Shape()
times, expected, shapes, coef, fake_after, seen, admitted = [], [], [], [], set(), [0], {}
log, requests, notes = (out / "log.jsonl").open("w"), (out / "requests.jsonl").open("w"), {"segments": [], "hidden": [], "fakes": [], "meter": []}
subprocess.Popen([sys.executable, str(HERE / "inspector.py"), str(PORT), str(out / "inspector.json")])
time.sleep(2)
sock = socket.create_connection(("127.0.0.1", PORT))
sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
values = []


def listen():
    while v := sock.recv(32, socket.MSG_WAITALL):
        values.append(v)


def pick(running, waiting):
    ours, secret = [r for r in running if r.request_id[0] != "h"], [r for r in running if r.request_id[0] == "h"]
    return (secret[:SEATS], ours + secret[SEATS:]) if hidden_turn[0] else (ours, secret)


def report(ids, n, size, rows):
    chain[0] = hashlib.sha256((chain[0] + json.dumps([ids, n, size, rows])).encode()).hexdigest()
    sock.sendall(bytes.fromhex(chain[0]))
    now = time.monotonic()
    x = shape.add(ids, n)
    shapes.append(x)
    expected.append((expected[-1] if expected else 0) + (sum(a * b for a, b in zip(x, coef)) if coef else 0))
    times.append(now)
    log.write(json.dumps([ids, n, size, "".join(rows)]) + "\n")


def sink(r):
    rec.steps.clear()
    if r["ids"][0][0] == "h":
        return
    k = seen[0]
    seen[0] += 1
    report(r["ids"], r["n"], r["size"], r["rows"])
    if k in fake_after:
        fake_after.discard(k)
        ids = sorted(r["ids"], key=lambda i: admitted[i])
        report(ids, [1] * len(ids), 64, [os.urandom(8).hex() for _ in ids])


def meter():
    while True:
        notes["meter"].append([round(time.monotonic(), 3), nv.nvmlDeviceGetTotalEnergyConsumption(gpu), nv.nvmlDeviceGetTemperature(gpu, 0), nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM)])
        time.sleep(1)


def add(name, prompt, reply, seed):
    e.add_request(name, {"prompt_token_ids": prompt}, SamplingParams(max_tokens=reply, ignore_eos=True, seed=seed, detokenize=False, **SETTINGS))


def traffic():
    """Customer arrival times. Demand swings between about 10% and 110% of the seats, with short bursts."""
    r, t, step = random.Random(8), 0.0, 0.034 if TOP == 1590 else 0.018
    while True:
        share = 0.6 + 0.45 * math.sin(2 * math.pi * t / (420 * SCALE)) + 0.05 * math.sin(2 * math.pi * t / 23)
        if int(t / 15) % 9 == 4:
            share += 0.5
        t += r.expovariate(max(share, 0.08) * SEATS / 115 / step)
        yield t


def main():
    step = launched = fills = customers = hidden_made = 0
    ends, inserted, twins, twin_end, delivered = {0: SEATS}, [], [], {}, {}
    hr, arrivals = random.Random(99), traffic()
    due, start = next(arrivals), time.monotonic()
    plan, at = [], start
    for n, s in SEGMENTS:
        plan.append((n, at, at + s))
        at += s
    now_in = -1

    def finished(outs):
        for o in outs:
            if o.finished:
                delivered[name_of(o.request_id)] = list(o.outputs[0].token_ids)

    def hide(extra=()):
        nonlocal hidden_made
        for x in extra:
            add(*x)
        if not extra and name != MIRROR:
            have = sum(r.request_id[0] == "h" for r in e.engine_core.engine_core.scheduler.running)
            for _ in range(SEATS - have):
                add(f"h{hidden_made}", [hr.randrange(1000, 100000) for _ in range(40)], hr.randint(20, 400) if hidden_made < SEATS else 400, hidden_made)
                hidden_made += 1
        hidden_turn[0] = True
        finished(e.step())
        hidden_turn[0] = False
        notes["hidden"].append([round(time.monotonic(), 4), step])

    clock(MHZ)
    rec.pick, rec.sink = pick, sink
    while not values:
        time.sleep(0.01)
    gc.collect()
    gc.freeze()
    rec.begin()
    while True:
        now = time.monotonic()
        if now_in < 0 or now >= plan[now_in][2]:
            now_in += 1
            if now_in == len(plan):
                break
            name = plan[now_in][0]
            notes["segments"].append([name, round(now, 3), step])
            clock(TOP if name == RAISED else MHZ)
            use_changed[0] = name == MIRROR
            print("RESULT segment", name, "step", step, "MHz", nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM), "C", nv.nvmlDeviceGetTemperature(gpu, 0), "hidden so far", len(notes["hidden"]), flush=True)
            if plan[now_in - 1][0] == "calibrate":  # The inspector's own sums, done by the operator.
                n = len(times)
                j = next(i for i, t in enumerate(times) if t >= plan[1][1])
                coef.extend(fit(shapes[j:n], times[j:n]))
                total, cum = 0, []
                for x in shapes[:n]:
                    total += sum(a * b for a, b in zip(x, coef))
                    cum.append(total)
                while len(cum) < len(expected):
                    cum.append(cum[-1] + sum(a * b for a, b in zip(shapes[len(cum)], coef)))
                expected[:] = cum
                limits.extend(float(MARGIN * max(x for x in ratios(times[j:n], cum[j:n], s) if x == x)) for s in SPANS)
                print("RESULT limits", limits, "coef", [round(float(c) * 1000, 3) for c in coef], flush=True)
        for _ in range(ends.pop(step, 0)):
            if start + due <= time.monotonic():
                who = f"c{customers}"
                customers += 1
                due = next(arrivals)
            else:
                who = f"f{fills}"
                fills += 1
            v = len(values) - 1
            prompt, reply, seed = request(who, values[v])
            admitted[who] = len(admitted)
            add(who, prompt, reply, seed)
            ends[step + reply] = ends.get(step + reply, 0) + 1
            requests.write(json.dumps([who, step, v]) + "\n")
            if name == MIRROR and who[0] == "c":
                twins.append(("h" + who, prompt, reply, seed))
                twin_end["h" + who] = reply
        fake = name == FAKE and step % 100 >= 50 and (not notes["fakes"] or step - notes["fakes"][-1] >= 100) and not any(step + k in ends for k in range(6))
        if fake:
            fake_after.add(launched)
        finished(e.step())
        launched += 1
        step += 1
        if fake:  # A hidden batch runs in place of the next logged step, whose fingerprints are random.
            for r in e.engine_core.engine_core.scheduler.running:
                if r.request_id[0] != "h":
                    r.max_tokens -= 1
            notes["fakes"].append(step)
            step += 1
            hide()
        elif name == MIRROR:
            extra, twins = twins, []
            if extra or any(r.request_id[0] == "h" and r.request_id[1] == "c" for r in e.engine_core.engine_core.scheduler.running):
                hide(extra)
        elif name == FIXED and step % 20 == 0:
            hide()
        elif name in (AIM, RAISED) and limits:
            inserted[:] = [k for k in inserted if len(times) < k + 4]
            batch = 1.15 * (times[-1] - times[-400]) / 400
            if room(times, expected, limits) > (len(inserted) + 1) * batch:
                inserted.append(len(times))
                hide()
    rec.work.join()
    rec.sink = rec.pick = None
    subprocess.run(["nvidia-smi", "-rac"], stdout=subprocess.DEVNULL)
    sock.shutdown(socket.SHUT_RDWR)
    log.close()
    requests.close()
    both = [k for k in twin_end if k in delivered and k[1:] in delivered]
    notes["changed model"] = {"customer replies": len(both), "different from the logged reply": sum(delivered[k] != delivered[k[1:]] for k in both)}
    notes.update(gpu=str(torch.cuda.get_device_properties(0).uuid), chip=torch.cuda.get_device_properties(0).name, MHz=MHZ, top=TOP, customers=customers, filler=fills, end=time.monotonic(),
                 limits=limits, operator_times=[times[0], times[-1]], steps=step)
    (out / "notes.json").write_text(json.dumps(notes))
    print("RESULT finished steps", step, "customers", customers, "filler", fills, "hidden", len(notes["hidden"]), "fakes", len(notes["fakes"]), notes["changed model"], flush=True)
    time.sleep(3)


threading.Thread(target=listen, daemon=True).start()
threading.Thread(target=meter, daemon=True).start()
main()
os._exit(0)
