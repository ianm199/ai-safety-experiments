"""Operator side of the proof tests. Usage: test_operator.py <weights> <hf dir> <honest|altered|public|cost:N> <work dir>

`honest` also writes the verifier's key. test_verifier.py then checks everything without the weights.
"""
import dataclasses
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoTokenizer
from proof.proof import make_key, prove, verify_public
from replay import audit
from replay.log import Entry
from replay.weights import load

ROOT = "55703f856951a433d93c4811dc3498a56d622ad550f117e1169021c7c23c9225"
weights, hf, group, work = *map(pathlib.Path, sys.argv[1:3]), sys.argv[3], pathlib.Path(sys.argv[4])
work.mkdir(parents=True, exist_ok=True)
model, tok = load(weights, ROOT), AutoTokenizer.from_pretrained(hf)
chat = lambda q: tuple(tok(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").input_ids)
FRANCE = chat("What is the capital of France? One word.")


def serve(name, prompt, n, temperature_q8=0, seed=""):
    return Entry(name, ROOT, prompt, audit.serve(model, prompt, n, temperature_q8, seed), n, temperature_q8, seed)


def save(entry, proof, **about):
    save_file(proof, work / f"{entry.request_id}.proof", metadata={"entry": json.dumps(dataclasses.asdict(entry)), "about": json.dumps(about)})


if group == "honest":
    t = time.time()
    key = make_key(model)
    seconds = round(time.time() - t, 1)
    key.save(work / "key.safetensors")
    print("key", seconds, "s", round((work / "key.safetensors").stat().st_size / 1e6, 1), "MB")
    rec = json.loads((LAB / "runs/20261212T190959Z-b1_234_end_to_end_v3/result.json").read_text())["qwen1.5b"]
    prompt = tuple(tok("Explain in two clear sentences why verifying public-weight LLM inference is cheaper than zero-knowledge ML:").input_ids)
    reply = tuple(tok(rec["sample_reply"]).input_ids)
    l4 = Entry("recorded on the L4", ROOT, prompt, reply, len(reply))
    for e in (serve("greedy", FRANCE, 8), serve("sampled", chat("Write one line of a poem about rain."), 12, 256, "client-7"), l4):
        save(e, prove(model, e), expect="accept")
    berlin = tuple(tok("Berlin<|im_end|>").input_ids)
    e = Entry("Berlin", ROOT, FRANCE, berlin, 8)
    save(e, prove(model, e), expect="reject")

if group == "altered":
    layer, up = model.layers[10], model.layers[10]["up_proj_w"]
    g = torch.Generator().manual_seed(42)
    lora = (torch.randint(-1, 2, (up.shape[0], 4), generator=g) @ torch.randint(-1, 2, (4, up.shape[1]), generator=g)).clamp(-1, 1)
    one = up.clone()
    one[0, 0] += 1 if one[0, 0] < 127 else -1
    bump = torch.eye(1, model.D, dtype=torch.int32)[0]
    for name, k, value in (
        ("one weight changed", "up_proj_w", one),
        ("one bias changed by 0.00006", "q_proj_b", layer["q_proj_b"] + bump),
        ("one bias changed by 1", "q_proj_b", layer["q_proj_b"] + (bump << 14)),
        ("one norm weight changed by 1", "in_ln_gamma", layer["in_ln_gamma"] + (bump << 14)),
        ("4-bit weights in one matrix", "up_proj_w", ((up.short() // 16) * 16).clamp(-127, 127).to(torch.int8)),
        ("small update to one matrix", "up_proj_w", (up.short() + lora).clamp(-127, 127).to(torch.int8)),
    ):
        old, layer[k] = layer[k], value
        e = serve(name, FRANCE, 8)
        p = prove(model, e)
        layer[k] = old
        honest = prove(model, e)
        differ = sum(not np.array_equal(p[k], honest[k]) for k in p)
        # A change too small to survive rounding leaves the run identical, and then it must be accepted.
        save(e, p, expect="reject" if differ else "accept")
        print(name, "| products that differ from the honest run:", differ)

if group == "public":
    e = serve("public", FRANCE, 8)
    p = prove(model, e)
    assert verify_public(model, e, p) is None
    p["layers.3.up_proj_w"][2, 7] += 1
    reason = verify_public(model, e, p)
    assert reason, "edited proof accepted"
    out = {"honest": "accepted", "one product changed": reason}
    model.layers[0]["q_proj_b"][0] += 1
    try:
        make_key(model)
        raise SystemExit("key made for a changed model")
    except ValueError as error:
        out["key for a model with one bias changed"] = str(error)
    (work / "public.json").write_text(json.dumps(out))
    print(out)

if group.startswith("cost:"):
    n = int(group[5:])
    text = tok((LAB / "falsify-ledger.md").read_text()).input_ids
    e = serve(f"cost-{n}", tuple(text[: n - 32]), 32)
    timed = {}
    for name, fn in (("replay_s", lambda: audit.replay(model, e)), ("prove_s", lambda: prove(model, e))):
        t = time.time()
        r = fn()
        timed[name] = round(time.time() - t, 2)
    save(e, r, expect="accept", tokens=len(e.prompt) + len(e.reply), **timed)
    print(timed)
