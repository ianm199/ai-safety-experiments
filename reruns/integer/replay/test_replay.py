"""Replay audit on real Qwen2.5-1.5B integer weights. Usage: test_replay.py <weights> <hf dir> <replies|log|model:0..4> <out dir>"""
import dataclasses
import json
import pathlib
import random
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
import torch
from transformers import AutoTokenizer
from replay import audit
from replay.log import Entry, Log
from replay.weights import load, _leaf, fingerprint, tensors_of

ROOT = "55703f856951a433d93c4811dc3498a56d622ad550f117e1169021c7c23c9225"
weights, hf, group, out = *map(pathlib.Path, sys.argv[1:3]), sys.argv[3], pathlib.Path(sys.argv[4])
model = load(weights, ROOT)
tok = AutoTokenizer.from_pretrained(hf)
chat = lambda q: tuple(tok(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").input_ids)
results = {}


def expect(name, got, want_ok, **extra):
    results[name] = {"result": got or "accepted", **extra}
    print(name, results[name], flush=True)
    assert (got is None) == want_ok, name


def request(q, n, temperature_q8=0, seed=""):
    p = chat(q)
    return Entry(secrets_id(), ROOT, p, audit.serve(model, p, n, temperature_q8, seed), n, temperature_q8, seed)


secrets_id = iter(f"req-{i}" for i in range(10**6)).__next__

if group == "replies":
    rec = json.loads((LAB / "runs/20261212T190959Z-b1_234_end_to_end_v3/result.json").read_text())["qwen1.5b"]
    p = tuple(tok("Explain in two clear sentences why verifying public-weight LLM inference is cheaper than zero-knowledge ML:").input_ids)
    reply = tuple(tok(rec["sample_reply"]).input_ids)
    expect("reply recorded on the L4", audit.replay(model, Entry("l4", ROOT, p, reply, len(reply))), True, tokens=len(reply))
    greedy = request("Name three rivers in Europe.", 40)
    t = time.time()
    expect("greedy", audit.replay(model, greedy), True, text=tok.decode(greedy.reply), replay_s=round(time.time() - t, 2))
    sampled = request("Write one line of a poem about rain.", 24, 256, "client-7")
    expect("sampled, temperature 1", audit.replay(model, sampled), True, text=tok.decode(sampled.reply))
    edit = lambda e, **k: dataclasses.replace(e, **k)
    expect("end-of-reply token replaced", audit.replay(model, edit(greedy, reply=greedy.reply[:-1] + (11,))), False)
    middle = greedy.reply[:4] + (greedy.reply[4] + 1,) + greedy.reply[5:]
    expect("middle token edited", audit.replay(model, edit(greedy, reply=middle)), False)
    expect("reply cut short", audit.replay(model, edit(greedy, reply=greedy.reply[:5])), False)
    expect("seed changed by operator", audit.replay(model, edit(sampled, seed="operator-1")), False)
    expect("greedy reply sold as sampled", audit.replay(model, edit(greedy, temperature_q8=256, seed="x")), False)
    for name in ("forged_wrong_answer", "forged_nonsense"):
        text = {"forged_wrong_answer": "Berlin", "forged_nonsense": " purple 7 7 7 banana treaty"}[name]
        g = tuple(tok(text).input_ids)
        expect(name, audit.replay(model, Entry(name, ROOT, chat("What is the capital of France? One word."), g, len(g))), False)

if group.startswith("model:"):
    prompts = ["Name three rivers in Europe.", "What is 17 times 6?", "Give a synonym for quick.", "Who wrote Hamlet?"]
    l10, up = model.layers[10], model.layers[10]["up_proj_w"]

    def swap(tensors, key, value):
        old = tensors[key]
        tensors[key] = value
        served = [request(q, 16) for q in prompts]
        root = fingerprint(CONFIG, {k: _leaf(k, v) for k, v in tensors_of(model).items()})
        tensors[key] = old
        return served, root

    from safetensors import safe_open
    CONFIG = json.loads(safe_open(str(weights), "np").metadata()["config"])
    g = torch.Generator().manual_seed(42)
    lora = (torch.randint(-1, 2, (up.shape[0], 4), generator=g) @ torch.randint(-1, 2, (4, up.shape[1]), generator=g)).clamp(-1, 1)
    one = up.clone()
    one[0, 0] += 1 if one[0, 0] < 127 else -1
    cases = {
        "one weight changed": (l10, "up_proj_w", one),
        "one bias changed": (l10, "q_proj_b", l10["q_proj_b"] + torch.eye(1, model.D, dtype=torch.int32)[0]),
        "one norm weight changed": (l10, "in_ln_gamma", l10["in_ln_gamma"] + torch.eye(1, model.D, dtype=torch.int32)[0]),
        "4-bit weights in one matrix": (l10, "up_proj_w", ((up.short() // 16) * 16).clamp(-127, 127).to(torch.int8)),
        "small update to one matrix": (l10, "up_proj_w", (up.short() + lora).clamp(-127, 127).to(torch.int8)),
    }
    for name, (tensors, key, value) in [list(cases.items())[int(group[6:])]]:
        served, root = swap(tensors, key, value)
        bad = sum(audit.replay(model, e) is not None for e in served)
        results[name] = {"fingerprint_changes": root != ROOT, "replies_rejected": f"{bad} of {len(served)}"}
        print(name, results[name], flush=True)
        assert root != ROOT, name

if group == "log":
    base = [request(q, 8) for q in ("Who wrote Hamlet?", "What is 17 times 6?", "Give a synonym for quick.")]
    honest = Log([dataclasses.replace(base[i % 3], request_id=f"r{i}") for i in range(1000)])
    c = honest.commit()
    expect("honest log, 3 audits", next((r for i in audit.pick(c.count, 3) if (r := audit.check_opening(model, c, i, honest.open(i)))), None), True)
    fixed = Log(honest.entries)
    e, _, path = fixed.open(5)
    expect("entry rewritten after commitment", audit.check_opening(model, c, 5, (dataclasses.replace(e, reply=(1, 2)), fixed.salts[5], path)), False)
    expect("another entry shown instead", audit.check_opening(model, c, 5, honest.open(6)), False)
    expect("client receipt", audit.check_receipt(c, 5, honest.open(5), honest.entries[5], honest.entries[5].reply), True)
    secret = dataclasses.replace(base[0], request_id="unlogged")
    expect("reply left out of the log", audit.check_receipt(c, 5, honest.open(5), secret, secret.reply), False)
    rng, share, trials = random.Random(1), 0.01, 20000
    n = audit.samples_needed(share, 0.95)
    hit = sum(any(i < 100 for i in rng.sample(range(10000), n)) for _ in range(trials)) / trials
    results["1% of 10,000 entries bad"] = {"audits_for_95%": n, "simulated_detection": round(hit, 3)}
    print(results["1% of 10,000 entries bad"])
    assert hit >= 0.945

out.mkdir(parents=True, exist_ok=True)
(out / f"{group.replace(':', '-')}.json").write_text(json.dumps(results, indent=2))
