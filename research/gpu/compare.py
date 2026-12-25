"""Check GPU runs on this CPU. Usage: compare.py <weights> <key> <reference proofs dir> <out file> <run dir>...

The verifier part uses the secret key, which never leaves this machine.
"""
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
from safetensors.numpy import load_file
from proof.proof import Key, verify
from replay import audit
from replay.log import Entry
from replay.weights import _leaf, load, tensors_of

weights, key_path, reference, out, *runs = map(pathlib.Path, sys.argv[1:])
inputs = json.loads((LAB / "gpu/inputs.json").read_text())
key, model = Key.load(key_path), load(weights, inputs["root"])
entry = lambda d: Entry(**d | {"prompt": tuple(d["prompt"]), "reply": tuple(d["reply"])})
runs = {r.name: (r, json.loads((r / "result.json").read_text())) for r in runs}
mine = {k: _leaf(k, v).hex() for k, v in tensors_of(model).items()}
ours, results = {}, {}

for name, (folder, r) in runs.items():
    s = results[name] = {"gpu": r["gpu"], "fingerprint_matches": r["fingerprint"] == inputs["root"],
                         "tensors_that_differ": [k for k in mine if r["leaves"][k] != mine[k]]}
    if not s["fingerprint_matches"]:
        continue
    s["replay_on_gpu"] = {k: v or "accepted" for k, v in r["replay"].items()}
    s["gpu_replies_accepted_by_cpu_replay"] = f"{sum(audit.replay(model, entry(d)) is None for d in r['served'])} of {len(r['served'])}"
    s["proofs_identical_to_cpu"] = {}
    for k, theirs in r["proofs"].items():
        if k not in ours:
            ours[k] = {n: _leaf(n, v).hex() for n, v in load_file(reference / f"{k}.proof").items()}
        s["proofs_identical_to_cpu"][k] = theirs == ours[k]
    s["gpu_proofs_checked_on_cpu"] = {}
    for path in sorted(folder.glob("*.proof")):
        e = entry(inputs["entries"]["greedy" if path.stem == "one-weight-changed" else path.stem])
        proof, t = load_file(path), time.time()
        s["gpu_proofs_checked_on_cpu"][path.stem] = {"result": verify(key, e, proof) or "accepted", "seconds": round(time.time() - t, 2)}
    s |= {k: r.get(k) for k in ("build_s", "decode_tokens_per_s", "peak_gpu_GB", "cost")}

served = [[d["reply"] for d in r["served"]] for _, r in runs.values() if "served" in r]
if len(served) > 1:
    results["same_replies_on_every_gpu"] = all(x == served[0] for x in served)
print(json.dumps(results, indent=1))
out.write_text(json.dumps(results, indent=1))
