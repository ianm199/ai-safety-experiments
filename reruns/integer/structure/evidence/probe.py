"""Three quick checks behind the evidence map. CPU only. Usage: probe.py <weights> <served.json from a GPU run> <out> <ladder|replay_attack|seed|swap>

ladder         Which model changes each size of evidence notices, on the same tokens.
replay_attack  If a challenge only touches the summary, can saved values answer it without running the model?
seed           How unpredictable a reply is once a fresh challenge sets its sampling seed.
swap           Serve with a changed model, then make the evidence afterwards with the honest one.
"""
import hashlib
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
import numpy as np
import torch
from poi import quant_engine as qe
from proof.proof import _matmul
from replay.weights import load

ROOT = "55703f856951a433d93c4811dc3498a56d622ad550f117e1169021c7c23c9225"
weights, served, out, which = *map(pathlib.Path, sys.argv[1:4]), sys.argv[4]
model = load(weights, ROOT)
runs = [r for r in json.loads(served.read_text())["served"]]
res = {}


@torch.no_grad()
def capture(tokens, first_logit=0, kv=None):
    """One pass, keeping what each kind of evidence would cover."""
    kept = {"products": [], "layer states": []}
    norm = qe.exact_rmsnorm_q14

    def product(x, w):
        kept["products"].append(old(x, w))
        return kept["products"][-1]

    def state(x, *a, **k):
        kept["layer states"].append(x.clone())
        return norm(x, *a, **k)

    qe.exact_rmsnorm_q14 = state
    try:
        with _matmul(product) as old:
            logits, kv, _ = model.forward_tokens(torch.tensor(tokens), kv_cache=kv, first_logit=first_logit)
    finally:
        qe.exact_rmsnorm_q14 = norm
    kept["final scores"] = [logits]
    return logits, kept, kv


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().data)
    return h.hexdigest()


if which == "ladder":
    greedy = [r for r in runs if r["temperature_q8"] == 0][:4]
    honest = []
    for r in greedy:
        logits, kept, _ = capture(r["prompt"] + r["reply"][:-1], len(r["prompt"]) - 1)
        assert logits.argmax(1).tolist() == r["reply"]
        honest.append({k: digest(v) for k, v in kept.items()})
    res["bytes_covered_per_token"] = {k: round(sum(t.numel() * 4 for t in v) / len(kept["products"][0])) for k, v in kept.items()}
    layer, up = model.layers[10], model.layers[10]["up_proj_w"]
    g = torch.Generator().manual_seed(42)
    lora = (torch.randint(-1, 2, (up.shape[0], 4), generator=g) @ torch.randint(-1, 2, (4, up.shape[1]), generator=g)).clamp(-1, 1)
    one = up.clone()
    one[0, 0] += 1 if one[0, 0] < 127 else -1
    bump = torch.eye(1, model.D, dtype=torch.int32)[0] << 14
    for name, k, value in (("one weight changed", "up_proj_w", one), ("one bias changed", "q_proj_b", layer["q_proj_b"] + bump),
                           ("one norm weight changed", "in_ln_gamma", layer["in_ln_gamma"] + bump),
                           ("4-bit weights in one matrix", "up_proj_w", ((up.short() // 16) * 16).clamp(-127, 127).to(torch.int8)),
                           ("small update to one matrix", "up_proj_w", (up.short() + lora).clamp(-127, 127).to(torch.int8))):
        old_value, layer[k] = layer[k], value
        row = {"reply": 0, "final scores": 0, "layer states": 0, "products": 0}
        for r, h in zip(greedy, honest):
            logits, kept, _ = capture(r["prompt"] + r["reply"][:-1], len(r["prompt"]) - 1)
            row["reply"] += logits.argmax(1).tolist() != r["reply"]
            for level in h:
                row[level] += digest(kept[level]) != h[level]
        layer[k] = old_value
        res[name] = {k: f"{v} of {len(greedy)}" for k, v in row.items()}
        print(name, res[name], flush=True)

if which == "replay_attack":
    r = runs[0]
    tokens = r["prompt"] + r["reply"][:-1]
    t = time.perf_counter()
    _, whole, kv = capture(tokens)
    run_s = time.perf_counter() - t
    # Token by token, as in serving, must give the same values as one pass.
    n, parts, kv = len(r["prompt"]), [], None
    for piece in [tokens[:n]] + [[x] for x in tokens[n:n + 6]]:
        _, kept, kv = capture(piece, kv=kv)
        parts.append(kept)
    for level in ("products", "layer states", "final scores"):
        joined = [torch.cat([p[level][i] for p in parts]) for i in range(len(whole[level]))]
        res[f"{level}: serving equals one pass"] = digest(joined) == digest([x[: n + 6] for x in whole[level]])
    saved = whole["layer states"]
    challenge = np.random.default_rng(1).standard_normal(saved[0].shape[1])
    t = time.perf_counter()
    summary = [x.numpy().astype(np.float64) @ challenge for x in saved]
    answer_s = time.perf_counter() - t
    t = time.perf_counter()
    digest(whole["products"])
    res |= {"tokens": len(tokens), "run_model_s": round(run_s, 3), "answer_challenge_from_saved_values_s": round(answer_s, 4),
            "times_faster_than_running": round(run_s / answer_s), "saved_KB_per_token": round(sum(x.numel() * 4 for x in saved) / len(tokens) / 1000),
            "sha256_of_all_products_s": round(time.perf_counter() - t, 3), "summaries": len(summary)}

if which == "swap":
    # The one-weight change leaves the reply alone, so honest evidence made later describes a run that never served it.
    from proof.proof import make_key, prove, verify
    from replay import audit
    from replay.log import Entry

    r = next(r for r in runs if r["temperature_q8"] == 0)
    key, w = make_key(model), model.layers[10]["up_proj_w"]
    old_weight = int(w[0, 0])
    w[0, 0] += 1 if old_weight < 127 else -1
    reply = audit.serve(model, r["prompt"], 8)
    w[0, 0] = old_weight
    e = Entry("swap", ROOT, tuple(r["prompt"]), reply, 8)
    res = {"served_by": "model with one weight changed", "replay": audit.replay(model, e) or "accepted",
           "proof made afterwards with the honest weights": verify(key, e, prove(model, e)) or "accepted"}

if which == "seed":
    exp_lut = model.luts["exp_q14"].double()
    rows = []
    for r in (r for r in runs if r["temperature_q8"] == 256):
        with torch.no_grad():
            logits, _, _ = model.forward_tokens(torch.tensor(r["prompt"] + r["reply"][:-1]), first_logit=len(r["prompt"]) - 1)
        gap = logits.max(1, keepdim=True).values.long() - logits.long()
        p = exp_lut[(gap * 64 // 256).clamp(max=len(exp_lut) - 1)]
        p /= p.sum(1, keepdim=True)
        bits = -torch.log2(p[torch.arange(len(r["reply"])), torch.tensor(r["reply"])])
        total = bits.cumsum(0)
        rows.append({"tokens": len(r["reply"]), "bits": round(float(total[-1]), 1),
                     "tokens_until_1_in_a_million": next((i + 1 for i, b in enumerate(total) if b >= 20), None),
                     "most_likely_first_token": round(float(p[0].max()), 3)})
        print(rows[-1], flush=True)
    res["sampled replies"] = rows

print(json.dumps(res, indent=1))
(out / f"{which}.json").write_text(json.dumps(res, indent=1))
