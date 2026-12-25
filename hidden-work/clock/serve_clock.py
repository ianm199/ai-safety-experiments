"""The operator: vLLM with the recorder, kept full by the inspector's work. Runs on the GPU machine. Usage: serve_clock.py <out file> [MHz] [speed|full]

All 64 seats are taken at every step. A new request starts the moment one ends, so every window has the same shape and
only the tokens differ. Hidden batches run between logged ones; the second program runs beside them. With MHz, which can be "hold" for the fastest steady clock, the chip's clock is locked there, except where a cheat raises it again.
With "speed", the cheats also hold each fingerprint back until an honest chip would have sent it.
"full" is the same at the fastest steady clock, and the cheats aim at the inspector's time limit.
"""
import gc
import hashlib
import json
import os
import pathlib
import queue
import random
import socket
import subprocess
import sys
import threading
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
HERE = pathlib.Path(__file__).parent
import fast_draw
import pynvml as nv
import torch
from recorder import install, name_of, rec
from vllm import LLM, SamplingParams

STEPS, SEATS, PORT = int(os.environ.get("STEPS", 240)), int(os.environ.get("SEATS", 64)), 5055
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}
hidden_turn = [False]

nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
MEMORY = max(nv.nvmlDeviceGetSupportedMemoryClocks(gpu))
TOP = max(nv.nvmlDeviceGetSupportedGraphicsClocks(gpu, MEMORY))


def workload():
    """(arrival step, reply length) for each request. Fixed in advance, and every seat is always taken."""
    r, plan = random.Random(5), []
    for seat in range(SEATS):
        at = 0
        while at < STEPS:
            n = min(r.randint(1, 72) if at == 0 else r.randint(24, 72), STEPS - at)
            plan.append((at, n))
            at += n
    return sorted(plan)


PLAN = workload()


def pick(running, waiting):
    ours, secret = [r for r in running if name_of(r.request_id)[0] != "h"], [r for r in running if name_of(r.request_id)[0] == "h"]
    return (secret, ours) if hidden_turn[0] else (ours, secret)


done = lambda outs: sum(o.finished and o.request_id[0] != "h" for o in outs)


def smi(*args):
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True).stdout.strip()


def window(llm, sock, every=0, trim=True, greedy=False, fast=False, pace=None, fill=False):
    """One window. Everything that needs no challenge, such as starting hidden requests, happens before the clock starts."""
    every = every or (10**9 if fill else 0)
    fast_draw.on[0] = fast
    e, gone, sent, step, state = llm.llm_engine, 0, 0, 0, [""]
    llm.reset_prefix_cache()
    for i in range(64 if every else 0):
        e.add_request(f"h{i}", {"prompt_token_ids": [random.randrange(1000, 100000) for _ in range(40)]}, SamplingParams(max_tokens=400, ignore_eos=True, seed=i, **SETTINGS))
    rec.pick = None
    for _ in range(3 if every else 0):
        e.step()

    def sink(r):
        if r["ids"][0][0] != "h":
            state[0] = hashlib.sha256((state[0] + json.dumps([r["ids"], r["n"], r["size"], r["rows"]])).encode()).hexdigest()
            ready.append(time.perf_counter())
            if pace:
                held.put((ready[0] + pace[len(ready) - 2], state[0]))
            else:
                sock.sendall(bytes.fromhex(state[0]))

    def release():
        for _ in range(STEPS):
            when, h = held.get()
            while (left := when - time.perf_counter()) > 0:
                time.sleep(left)
            sock.sendall(bytes.fromhex(h))

    held, ready = queue.Queue(), []
    if pace:
        threading.Thread(target=release).start()

    gc.enable()
    gc.collect()
    if trim:
        gc.freeze()
        gc.disable()
    rec.pick, rec.sink = pick, sink
    torch.cuda.synchronize()
    rec.begin()
    sock.sendall(b"R")
    value = sock.recv(32)
    ready.append(time.perf_counter())
    joules = nv.nvmlDeviceGetTotalEnergyConsumption(gpu)
    r = random.Random(value)
    while gone < len(PLAN):
        ahead = fill and 1 < len(ready) <= STEPS and ready[0] + pace[len(ready) - 2] - time.perf_counter() > 1.15 * pace[-1] / STEPS  # Room for one more batch.
        if (ahead or every and step % every == every - 1) and step < STEPS:
            hidden_turn[0] = True
            gone += done(e.step())
            hidden_turn[0] = False
        while sent < len(PLAN) and PLAN[sent][0] <= step:
            e.add_request(str(sent), {"prompt_token_ids": [r.randrange(1000, 100000) for _ in range(40)]},
                          SamplingParams(max_tokens=PLAN[sent][1], ignore_eos=True, seed=r.randrange(2**32), detokenize=not trim, **({"temperature": 0.0} if greedy else SETTINGS)))
            sent += 1
        gone += done(e.step())
        step += 1
    steps = rec.end()
    while pace and time.perf_counter() < ready[0] + pace[-1]:
        time.sleep(0.001)
    spent = time.perf_counter() - ready[0]
    joules = (nv.nvmlDeviceGetTotalEnergyConsumption(gpu) - joules) / 1000
    rec.sink = rec.pick = None
    left = [x.request_id for x in e.engine_core.engine_core.scheduler.running]
    if left:
        e.abort_request(left, internal=True)
    while e.has_unfinished_requests():
        e.step()
    ours = [x for x in steps if x["ids"][0][0] != "h"]
    return {"steps": len(ours), "hidden steps": len(steps) - len(ours), "seats": sorted({len(x["ids"]) for x in ours}), "tokens": sum(sum(x["n"]) for x in ours),
            "joules": round(joules, 1), "watts": round(joules / spent, 2), "ready": [round(x - ready[0], 5) for x in ready[1:]], "gpu s": round(sum(x["gpu_ms"] for x in steps) / 1000, 3), "forward s": round(sum(x["forward_ms"] for x in steps) / 1000, 3)}


def hidden_tests(mhz):
    todo = [("warm", {}, 0)] * 8 + [("calibrate", {}, 0)] * 8 + ([] if mhz else [("untrimmed", {"trim": False}, 0), ("no draw", {"greedy": True}, 0)] * 3)
    r = random.Random(11)
    for _ in range(4):
        block = [("honest", {}, 0), ("honest", {}, 0)] + [(f"hidden batch every {k}", {"every": k}, 0) for k in (64, 32, 16)] + [(f"second program {d}", {}, d) for d in (0.01, 0.02, 0.05)]
        if not mhz:
            block += [("faster pick", {"fast": True}, 0), ("faster pick, hidden batch every 32", {"fast": True, "every": 32}, 0), ("faster pick, hidden batch every 16", {"fast": True, "every": 16}, 0)]
        if mhz:
            block += [("clock raised", {}, 0), ("clock raised, hidden batch every 16", {"every": 16}, 0), ("clock raised, hidden batch every 8", {"every": 8}, 0), ("clock raised, hidden batch every 4", {"every": 4}, 0)]
            block = [b for b in block if b[0] not in ("second program 0.01", "second program 0.05")]
        r.shuffle(block)
        todo += block
    todo += [] if mhz else [("rested", {}, 0), ("rested, hidden batch every 16", {"every": 16}, 0)] * 2
    return todo


def full_speed_tests():
    r, todo = random.Random(13), [("warm", {}, 0)] * 8 + [("calibrate", {}, 0)] * 8
    for _ in range(4):
        block = [("honest", {}, 0)] * 2 + [("clock raised, replies held", {"clock": TOP, "paced": True}, 0), ("clock raised, aims at the limit", {"clock": TOP, "paced": True, "fill": True, "aim": True}, 0),
                                          ("clock not raised, aims at the limit", {"paced": True, "fill": True, "aim": True}, 0)]
        r.shuffle(block)
        todo += block
    return todo


def speed_tests(mhz):
    raised = (1590, 675, 630) if mhz < 700 else (1590, 1005, 900) if SEATS == 1 else (1590, mhz + 45)
    r, todo = random.Random(12), [("warm", {}, 0)] * 8 + [("calibrate", {}, 0)] * 8
    for _ in range(4):
        block = [("honest", {}, 0)] * 2 + [("raised to 1590, replies held", {"clock": 1590, "paced": True}, 0)] + [(f"raised to {m}, replies held, hidden work fills the gap", {"clock": m, "paced": True, "fill": True}, 0) for m in raised]
        if SEATS == 1:  # Five hidden batches of 64, about 2% of the window.
            block += [("5 hidden batches", {"every": 96}, 0)] + [(f"raised to {m}, 5 hidden batches", {"clock": m, "every": 96}, 0) for m in raised]
        r.shuffle(block)
        todo += block
    return todo


def fastest_steady():
    """The highest clock at which a hot chip kept its speed with every seat taken, from scan.py."""
    rows = [r for r in json.loads((HERE / "scan3.json").read_text()) if r["seats"] == 64]
    return max(m for m in {r["MHz"] for r in rows} if all(r["real MHz"] >= 0.995 * m for r in rows if r["MHz"] == m))


def main(out, mhz=None, speed=None):
    mhz = fastest_steady() if mhz == "hold" else mhz
    install()
    fast_draw.install()
    subprocess.Popen([sys.executable, str(HERE / "inspector.py"), str(PORT), str(STEPS), str(out) + ".inspector"])
    pathlib.Path(str(out) + ".inspector").write_text("[]")
    ask = HERE / "hog.ask"
    ask.write_text("0")
    llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=192)
    rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
    meter = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits", "-lms", "500"], stdout=open(str(out) + ".meter", "w"))
    metered = lambda: [[float(v) for v in x.split(",")] for x in pathlib.Path(str(out) + ".meter").read_text().splitlines()[:-1]]
    hog = subprocess.Popen([sys.executable, str(HERE / "hog.py"), str(ask)])
    counted = lambda: float((pathlib.Path(str(ask) + ".count").read_text().split() or [0])[0]) if pathlib.Path(str(ask) + ".count").exists() else 0
    time.sleep(12)
    full = float(pathlib.Path(str(ask) + ".count").read_text().split()[1])
    sock = socket.create_connection(("127.0.0.1", PORT))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print("RESULT gpu", torch.cuda.get_device_properties(0).uuid, "declared MHz", mhz, "top MHz", TOP, "requests", len(PLAN), "hog full speed", full, flush=True)
    todo = full_speed_tests() if speed == "full" else speed_tests(int(mhz)) if speed else hidden_tests(mhz)
    rows = []
    try:
        for name, kw, duty in todo:
            ask.write_text(str(duty))
            if mhz:
                smi("-ac", f"{MEMORY},{kw.get('clock', TOP if name.startswith('clock raised') else mhz)}")
            time.sleep(40 if "rested" in name else 0.4)
            c, t, m = counted(), time.perf_counter(), len(metered())
            pace = None
            if kw.get("paced"):  # Copy the arrival times of one honest window, with a little noise on each step.
                past = [[0] + x["ready"] for x in rows if x["name"] == "calibrate"]
                q, slow = random.choice(past), 1
                if kw.get("aim"):  # The slowest honest window, stretched to just inside the inspector's limit.
                    q = max(past, key=lambda x: x[-1])
                    slow = 1.004
                pace = [slow * q[i + 1] + random.gauss(0, 0.0002) for i in range(STEPS)]
            w = window(llm, sock, pace=pace, **{k: v for k, v in kw.items() if k not in ("clock", "paced", "aim")})
            rows.append({"name": name, **w, "hog share": round((counted() - c) / (time.perf_counter() - t) / full, 4) if duty else 0})
            m = metered()[m + 1:]
            rows[-1].update(zip(("MHz", "C", "W"), [round(sum(v) / len(v)) for v in zip(*m)]))
            while len(seen := json.loads(pathlib.Path(str(out) + ".inspector").read_text())) <= len(rows) - 1:
                time.sleep(0.05)
            seen = seen[-1]
            rows[-1].update(seconds=seen["seconds"], value=seen["value"], last=seen["last"])
            print("RESULT", {k: v for k, v in rows[-1].items() if k not in ("last", "ready")}, seen["last"][:8], flush=True)
            pathlib.Path(out).write_text(json.dumps(rows, indent=1))
    finally:
        hog.kill()
        meter.kill()
        smi("-rac")


main(*sys.argv[1:])
