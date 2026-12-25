"""Replay against proof check, same process and threads, best of three. Usage: timing.py <weights> <work dir> <out file>"""
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
import torch
from safetensors import safe_open
from proof.proof import Key, verify
from replay import audit
from replay.log import Entry
from replay.weights import load

ROOT = "55703f856951a433d93c4811dc3498a56d622ad550f117e1169021c7c23c9225"
weights, work, out = map(pathlib.Path, sys.argv[1:4])
model, key, results = load(weights, ROOT), Key.load(work / "key.safetensors"), {"threads": torch.get_num_threads()}


def best(fn):
    times = []
    for _ in range(3):
        t = time.time()
        assert fn() is None
        times.append(time.time() - t)
    return round(min(times), 2)


for n in (128, 512, 1024):
    with safe_open(str(work / f"cost-{n}.proof"), "np") as f:
        proof, e = {k: f.get_tensor(k).copy() for k in f.keys()}, json.loads(f.metadata()["entry"])
    entry = Entry(**e | {"prompt": tuple(e["prompt"]), "reply": tuple(e["reply"])})
    results[n] = {"replay_s": best(lambda: audit.replay(model, entry)), "check_s": best(lambda: verify(key, entry, proof)),
                  "proof_MB": round(sum(v.nbytes for v in proof.values()) / 1e6)}
    print(n, results[n], flush=True)
out.write_text(json.dumps(results, indent=2))
