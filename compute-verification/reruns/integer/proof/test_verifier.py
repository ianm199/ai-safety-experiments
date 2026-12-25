"""Verifier side of the proof tests. Has the key and the proofs, never the weights. Usage: test_verifier.py <work dir> <out file>"""
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
import dataclasses
import numpy as np
from safetensors import safe_open
from proof.proof import Key, verify
from replay.log import Entry

work, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
key, results = Key.load(work / "key.safetensors"), {}


def read(path):
    with safe_open(str(path), "np") as f:
        meta, proof = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    e = json.loads(meta["entry"])
    return Entry(**e | {"prompt": tuple(e["prompt"]), "reply": tuple(e["reply"])}), proof, json.loads(meta["about"])


def check(name, entry, proof, accept, k=key):
    t = time.time()
    reason = verify(k, entry, proof)
    results[name] = {"result": reason or "accepted", "seconds": round(time.time() - t, 2)}
    print(name, results[name], flush=True)
    assert (reason is None) == accept, name


cases = {p.stem: read(p) for p in sorted(work.glob("*.proof")) if not p.stem.startswith("cost-")}
for name, (e, p, about) in cases.items():
    check(name, e, p, about["expect"] == "accept")
e, p, _ = cases["greedy"]
berlin, bp, _ = cases["Berlin"]

lie = bp | {"lm_head_w": bp["lm_head_w"].copy()}
for i, token in enumerate(berlin.reply):
    lie["lm_head_w"][i] = np.minimum(lie["lm_head_w"][i], 10**6)
    lie["lm_head_w"][i, token] = 2 * 10**6
check("Berlin, with final scores edited to match", berlin, lie, False)
blind = dataclasses.replace(key, folded={k: v * np.uint64(0) for k, v in key.folded.items()})
from proof import proof as module
real, module.random_vectors = module.random_vectors, lambda s, name, n, r: np.zeros((n, r), np.uint64)
check("same lie, matrix check switched off (control)", berlin, lie, True, blind)
module.random_vectors = real

# The operator rewrites the scores in shared memory right after they pass the check.
shared, real_inner = {k: v.copy() for k, v in bp.items()}, module.inner

def then_rewrite(m, v):
    y = real_inner(m, v)
    if m.shape == shared["lm_head_w"].shape:
        shared["lm_head_w"][:] = lie["lm_head_w"]
    return y

module.inner = then_rewrite
check("scores rewritten in memory after the check", berlin, shared, False)
module.inner = real_inner
assert np.array_equal(shared["lm_head_w"], lie["lm_head_w"])

s, sp, _ = cases["sampled"]
edit = lambda e, **new: dataclasses.replace(e, **new)
last = next(t for t in range(100) if t != s.reply[-1])
check("sampled reply, last token forged at the length limit", edit(s, reply=s.reply[:-1] + (last,), max_tokens=len(s.reply)), sp, False)
check("sampled reply, middle token forged", edit(s, reply=s.reply[:4] + (last,) + s.reply[5:]), sp, False)
check("seed changed", edit(s, seed="client-8"), sp, False)
check("temperature changed", edit(s, temperature_q8=0), sp, False)
check("reply cut short", edit(e, reply=e.reply[:-1]), p, False)
check("another model named", edit(e, model="0" * 64), p, False)
for name, new in {"token as 3.0": {"reply": e.reply[:-1] + (float(e.reply[-1]),)}, "temperature NaN": {"temperature_q8": float("nan")},
                  "temperature negative": {"temperature_q8": -1}, "limit as 8.0": {"max_tokens": 8.0}, "prompt as list": {"prompt": list(e.prompt)}}.items():
    check(name, edit(e, **new), p, False)
check("product as a list", e, p | {"lm_head_w": p["lm_head_w"].tolist()}, False)

check("proof for another request", dataclasses.replace(e, prompt=e.prompt[:-1] + (e.prompt[-1] + 1,)), p, False)
check("all products zero", berlin, {k: np.zeros_like(v) for k, v in bp.items()}, False)
check("one product missing", e, {k: v for k, v in p.items() if k != "layers.4.v_proj_w"}, False)
check("extra tensor", e, p | {"x": np.zeros((1, 1), np.int32)}, False)
check("wrong shape", e, p | {"lm_head_w": p["lm_head_w"][:, :-1]}, False)
check("wrong number type", e, p | {"lm_head_w": p["lm_head_w"].astype(np.int64)}, False)

rng, caught, names = np.random.default_rng(7), 0, sorted(p)
t = time.time()
for n in range(len(names)):
    name = names[n]
    y = p[name].copy()
    spot = tuple(rng.integers(0, y.shape))
    y[spot] += rng.choice([-1, 1])
    reason = verify(key, e, p | {name: y})
    caught += reason == f"{name}: wrong product"
results["one number off by one, in each product in turn"] = {"caught": caught, "tried": len(names), "seconds": round(time.time() - t, 1)}
print(results["one number off by one, in each product in turn"])
assert caught == len(names)

out.write_text(json.dumps(results, indent=2))
