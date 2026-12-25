"""Controls and forgery against the unmodified poi/ prover and verifier. Usage: run.py <qwen dir> <out dir> <honest|tamper|forged>"""
import hashlib
import json
import pathlib
import sys
import time
from cpu_model import LAB, load
import torch
from cpu_engine import CpuM61Engine
from forge import forge
from poi.prover import prove_completion
from poi.verifier import verify_proof

src, out, which = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
tok, model = load(src)
eng = CpuM61Engine()
res = {"model_digest": model.model_digest, "verifier_sha256": hashlib.sha256((LAB / "poi/verifier.py").read_bytes()).hexdigest(), "cases": {}}
ids = lambda s: tok(s).input_ids
prompt = ids("<|im_start|>user\nWhat is the capital of France? One word.<|im_end|>\n<|im_start|>assistant\n")


def check(name, proof, p, g, note):
    t = time.time()
    v = verify_proof(model, proof, expected_prompt_tokens=p, expected_gen_tokens=g, engine=eng)
    res["cases"][name] = {"accepted": v["accepted"], "failed_check": v["failed_check"], "reply": tok.decode(g),
                          "proof_kb": round(len(proof) / 1024, 1), "verify_s": round(time.time() - t, 1), "note": note}
    print(name, json.dumps(res["cases"][name]), flush=True)
    (out / f"{name}.proof").write_bytes(proof)


if which in ("honest", "tamper"):
    honest, _ = model.generate_greedy(torch.tensor(prompt), max_new_tokens=4)
if which == "honest":
    proof, _ = prove_completion(model, prompt, honest, engine=eng)
    check("honest", proof, prompt, honest, "real run, real proof")
if which == "tamper":
    w = model.layers[17]["down_proj_w"]
    old = int(w[0, 0])
    w[0, 0] = old - 1 if old > 0 else old + 1
    proof, _ = prove_completion(model, prompt, honest, engine=eng)
    w[0, 0] = old
    check("one_weight_tamper", proof, prompt, honest, "lab cheat 4, repeated here")
if which == "forged":
    real_forward, runs = model.forward_tokens, []
    model.forward_tokens = lambda *a, **k: runs.append(1) or real_forward(*a, **k)
    for name, text in (("forged_wrong_answer", "Berlin"), ("forged_nonsense", " purple 7 7 7 banana treaty")):
        g = ids(text)
        t = time.time()
        proof = forge(model, prompt, g, eng)
        check(name, proof, prompt, g, f"forged in {time.time() - t:.0f}s on a CPU")
        res["cases"][name]["model_runs"] = len(runs)
        logits, _, _ = real_forward(torch.tensor(prompt + g[:-1]))
        res["cases"][name]["exact_replay_accepts"] = logits[len(prompt) - 1:].argmax(-1).tolist() == g
(out / f"result-{which}.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
