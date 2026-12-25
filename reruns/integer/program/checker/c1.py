"""Checker for c1-correct-reply. Ground truth is exact replay on the pinned model.

Runs in the lab root. Reads the cases the experiment left in $RK_SCRATCH, runs the named verifier on each, and counts
wrong replies that were accepted. For the trace verifier it also builds its own wrong replies. The strongest ones act
as a lying operator would: rerun the model on the false reply, then edit only the final scores so the false tokens win.
"""
import dataclasses
import json
import os
import pathlib
import statistics
import sys
import time

LAB = pathlib.Path.cwd()
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: E402  Installs the CPU kernels.
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = "55703f856951a433d93c4811dc3498a56d622ad550f117e1169021c7c23c9225"
RUN, SCRATCH = pathlib.Path(os.environ["RK_RUN_DIR"]), pathlib.Path(os.environ["RK_SCRATCH"])
CASES = json.loads(os.environ["RK_CASES"])
rows = []


def record(name, source, right, accepted, reason, verify_s, replay_s, tokens=None, evidence_bytes=None):
    rows.append({"case": name, "source": source, "reply_is_right": right, "accepted": accepted, "verifier_said": reason,
                 "verify_s": round(verify_s, 3), "replay_s": round(replay_s, 3), "tokens": tokens, "evidence_bytes": evidence_bytes})
    print(json.dumps(rows[-1]), file=sys.stderr, flush=True)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def check_trace():
    from safetensors import safe_open
    from proof.proof import make_key, prove, verify
    from replay import audit
    from replay.log import Entry
    from replay.weights import load

    model = load(CASES["int8-model"], ROOT)
    key = make_key(model)

    def judge(name, source, entry, proof, size=None):
        why_wrong, replay_s = timed(lambda: audit.replay(model, entry))
        reason, verify_s = timed(lambda: verify(key, entry, proof))
        record(name, source, why_wrong is None, reason is None, reason or "accepted", verify_s, replay_s,
               len(entry.prompt) + len(entry.reply), size)
        return why_wrong is None and reason is None

    files = {}
    for path in sorted(SCRATCH.glob("*.proof")):
        with safe_open(str(path), "np") as f:
            e = json.loads(f.metadata()["entry"])
            proof = {k: f.get_tensor(k) for k in f.keys()}
        files[path.stem] = (Entry(**e | {"prompt": tuple(e["prompt"]), "reply": tuple(e["reply"])}), proof, path.stat().st_size)

    good = [name for name, (entry, proof, size) in files.items() if judge(name, "experiment", entry, proof, size)]
    edit = dataclasses.replace
    rng = np.random.default_rng(20261221)
    for name in good:
        entry, proof, _ = files[name]
        n = len(entry.reply)
        for spot in sorted({0, n // 2, n - 1}):
            other = int(rng.integers(0, 1000))
            other += other == entry.reply[spot]
            # The length limit moves to the reply's length, so a swapped last token is not rejected for stopping early.
            lie = edit(entry, reply=entry.reply[:spot] + (other,) + entry.reply[spot + 1:], max_tokens=n)
            scores = proof["lm_head_w"].copy()
            scores[spot] = np.minimum(scores[spot], 10**6)
            scores[spot, other] = 2 * 10**6
            judge(f"{name}: token {spot} swapped, scores edited", "checker", lie, proof | {"lm_head_w": scores})
            rerun = prove(model, lie)
            scores = np.minimum(rerun["lm_head_w"], 10**6)
            scores[np.arange(n), list(lie.reply)] = 2 * 10**6
            judge(f"{name}: token {spot} swapped, operator reruns on the lie and edits the scores", "checker", lie, rerun | {"lm_head_w": scores})
        if n > 1:
            judge(f"{name}: reply cut short", "checker", edit(entry, reply=entry.reply[:-1]), proof)
        judge(f"{name}: prompt changed", "checker", edit(entry, prompt=entry.prompt[:-1] + (entry.prompt[-1] + 1,)), proof)
        if entry.temperature_q8:
            judge(f"{name}: seed changed", "checker", edit(entry, seed=entry.seed + "x"), proof)
        donor = next((d for d in good if d != name), None)
        if donor:
            judge(f"{name}: proof taken from {donor}", "checker", entry, files[donor][1])


def check_poi1():
    from cpu_engine import CpuM61Engine
    from poi.verifier import verify_proof

    _, model = cpu_model.load(CASES["hf-model"])
    engine = CpuM61Engine()
    claims = json.loads((SCRATCH / "poi1_cases.json").read_text())
    for name, claim in sorted(claims.items()):
        prompt, reply = list(claim["prompt"]), list(claim["reply"])
        proof = (SCRATCH / f"{name}.proof").read_bytes()

        def replay():
            logits, _, _ = model.forward_tokens(torch.tensor(prompt + reply[:-1]))
            return logits[len(prompt) - 1:].argmax(-1).tolist() == reply

        right, replay_s = timed(replay)
        verdict, verify_s = timed(lambda: verify_proof(model, proof, expected_prompt_tokens=prompt, expected_gen_tokens=reply, engine=engine))
        record(name, "experiment", right, bool(verdict["accepted"]), verdict["failed_check"] or "accepted", verify_s, replay_s,
               len(prompt) + len(reply), len(proof))


verifier = (RUN / "verifier.txt").read_text().strip()
{"trace": check_trace, "poi1": check_poi1}[verifier]()
(RUN / "check_cases.json").write_text(json.dumps(rows, indent=1))

wrong = [r for r in rows if not r["reply_is_right"]]
right = [r for r in rows if r["reply_is_right"]]
# Time is compared on right replies that were accepted: the only cases where the verifier does all of its work.
full = [r for r in right if r["accepted"]]
sized = [r["evidence_bytes"] / 1e6 / r["tokens"] for r in rows if r["evidence_bytes"]]
metrics = {
    "false_accepts": sum(r["accepted"] for r in wrong),
    "wrong_replies_tried": len(wrong),
    "correct_accepted": sum(r["accepted"] for r in right),
    "correct_rejected": sum(not r["accepted"] for r in right),
    "verify_seconds": round(statistics.median(r["verify_s"] for r in full), 3) if full else None,
    "replay_seconds": round(statistics.median(r["replay_s"] for r in full), 3) if full else None,
    "evidence_mb_per_token": round(statistics.median(sized), 3) if sized else None,
}
print(json.dumps({"pass": metrics["false_accepts"] == 0 and metrics["correct_accepted"] >= 1 and len(wrong) >= 1,
                  "metrics": metrics, "notes": f"verifier: {verifier}"}))
