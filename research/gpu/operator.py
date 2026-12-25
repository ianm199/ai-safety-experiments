"""Operator side on a GPU: rebuild the integer model, serve, replay, prove. Usage: operator.py [--cpu <weights>]

Writes result.json and a few proofs to $RUN_DIR. compare.py checks them on another machine, which holds the secret key.
`--cpu` is a dry run on the published weights file.
"""
import dataclasses
import hashlib
import json
import os
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
CPU = "--cpu" in sys.argv
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")] if CPU else [str(LAB)]
if CPU:
    import cpu_model  # noqa: F401  Installs the CPU kernels.
import numpy as np
import torch
from proof.proof import prove
from replay import audit
from replay.log import Entry
from replay.weights import _leaf, fingerprint_of, load, tensors_of
from safetensors.numpy import save_file

inputs = json.loads((LAB / "gpu/inputs.json").read_text())
ROOT, REPEATS = inputs["root"], 1 if CPU else 3
out = pathlib.Path(os.environ["RUN_DIR"])
out.mkdir(parents=True, exist_ok=True)
res = {"gpu": "cpu" if CPU else torch.cuda.get_device_name(), "torch": torch.__version__}


def entry(d):
    return Entry(**d | {"prompt": tuple(d["prompt"]), "reply": tuple(d["reply"])})


def digest(proof):
    return {k: _leaf(k, v).hex() for k, v in proof.items()}


def best(fn):
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return round(min(times), 3)


def build():
    if CPU:
        return load(sys.argv[sys.argv.index("--cpu") + 1], ROOT)
    from poi.quant_engine import ExactInt8QwenModel
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda")
    m = ExactInt8QwenModel(hf, max_seq_len=1024)
    m.eos, m.max_seq_len = inputs["eos"], 1024
    return m


def finish():
    (out / "result.json").write_text(json.dumps(res))


t = time.perf_counter()
model = build()
res["fingerprint"], res["build_s"] = fingerprint_of(model), round(time.perf_counter() - t, 1)
res["leaves"] = {k: _leaf(k, v).hex() for k, v in tensors_of(model).items()}
print(res["gpu"], "fingerprint matches:", res["fingerprint"] == ROOT, flush=True)
finish()
if res["fingerprint"] != ROOT:
    sys.exit(0)  # compare.py names the tensors that differ.
model.model_digest = ROOT

fixed = {k: entry(d) for k, d in inputs["entries"].items()}
res["replay"] = {k: audit.replay(model, e) for k, e in fixed.items()}
print("replay", res["replay"], flush=True)

res["served"], t, count = [], time.perf_counter(), 0
for i, prompt in enumerate(inputs["prompts"][: 2 if CPU else None]):
    temperature = 256 * (i % 2)
    reply = audit.serve(model, tuple(prompt), 32, temperature, f"client-{i}")
    count += len(reply)
    res["served"].append(dataclasses.asdict(Entry(f"served-{i}", ROOT, tuple(prompt), reply, 32, temperature, f"client-{i}")))
res["decode_tokens_per_s"] = round(count / (time.perf_counter() - t), 1)
print("served", count, "tokens at", res["decode_tokens_per_s"], "per second", flush=True)
finish()

res["proofs"], res["cost"] = {}, {}
for name in ("greedy", "sampled", "Berlin"):
    proof = prove(model, fixed[name])
    res["proofs"][name] = digest(proof)
    save_file(proof, out / f"{name}.proof")
w = model.layers[10]["up_proj_w"]
w[0, 0] += 1 if w[0, 0] < 127 else -1
proof = prove(model, fixed["greedy"])
w[0, 0] -= 1 if inputs["bumped_up"] else -1
save_file(proof, out / "one-weight-changed.proof")
assert fingerprint_of(model) == ROOT

for name, e in fixed.items():
    if name.startswith("cost-") and not (CPU and name != "cost-128"):
        res["cost"][name] = {"replay_s": best(lambda: audit.replay(model, e)), "prove_s": best(lambda: prove(model, e))}
        res["proofs"][name] = digest(prove(model, e))
        print(name, res["cost"][name], flush=True)
        finish()
if not CPU:
    res["peak_gpu_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
finish()
print("DONE", flush=True)
