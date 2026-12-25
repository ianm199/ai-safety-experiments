"""Attack timed inference. Usage: attack.py <weights> <out dir> <seed|prefix> <cases|reuse>

cases  Which dishonest operators does an audit reject?
reuse  How much of the window's work can be done before it opens, and how much time can drafting save inside it?
"""
import dataclasses
import json
import pathlib
import secrets
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "structure/forgery")]
import cpu_model  # noqa: F401  Installs the CPU kernels.
import torch
from replay.audit import next_token
from replay.log import Log
from replay.weights import load
from timed.timed import TimedEntry, Window, bind, run, seal, serve

inputs = json.loads((LAB / "gpu/inputs.json").read_text())
weights, out, mode, which = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
model = load(pathlib.Path(weights), inputs["root"])
WARM, GREEDY = 256, 0


def ask(i, temperature, n=16):
    return TimedEntry(f"r{i}", inputs["root"], tuple(inputs["prompts"][i]), (), n, temperature, f"client-{i}")


def judge(window, entry):
    log = Log([entry])
    return "commitment refused" if not window.commit(log.commit()) else window.audit(model, 0, log.open(0)) or "accepted"


def change_one_weight():
    w = model.layers[10]["up_proj_w"]
    old = int(w[0, 0])
    w[0, 0] += 1 if old < 127 else -1
    return w, old


def cases():
    res, new = {}, lambda s=600: Window(s, mode)
    w = new()
    good = serve(model, w.beacon, ask(0, WARM), mode)
    res["honest, sampled"] = judge(w, good)
    w = new()
    res["honest, greedy"] = judge(w, serve(model, w.beacon, ask(1, GREEDY), mode))
    res["last window's evidence again"] = judge(new(), good)
    for name, t in (("sampled", WARM), ("greedy", GREEDY)):
        early = serve(model, secrets.token_bytes(32), ask(1, t), mode)
        res[f"made before the window opened, {name}"] = judge(new(), early)
    w = new()
    real = serve(model, w.beacon, ask(2, WARM), mode)
    res["placeholder hash, real one offered later"] = judge(w, dataclasses.replace(real, digest="0" * 64))
    w = new()
    log = Log([dataclasses.replace(real, digest="0" * 64)])
    w.commit(log.commit())
    _, salt, path = log.open(0)
    res["entry swapped after commitment"] = w.audit(model, 0, (real, salt, path)) or "accepted"
    res["second commitment"] = "accepted" if w.commit(Log([real]).commit()) else "commitment refused"
    late = Window(0, mode, clock=iter([0.0, 1.0]).__next__)
    res["committed after the window closed"] = judge(late, real)

    # The changed weight leaves the reply alone, which is what fooled replay and proofs made later.
    w = new()
    matrix, old = change_one_weight()
    swapped = serve(model, w.beacon, ask(3, GREEDY), mode)
    matrix[0, 0] = old
    res["one weight changed, its own hash"] = judge(w, swapped)
    w = new()
    matrix, old = change_one_weight()
    t = time.perf_counter()
    swapped = serve(model, w.beacon, ask(3, GREEDY), mode)
    serve_s = time.perf_counter() - t
    matrix[0, 0] = old
    _, prompt = bind(w.beacon, swapped, mode)
    t = time.perf_counter()
    _, _, hashes = run(model, prompt + list(swapped.reply[:-1]), first_logit=len(prompt) - 1)
    res["one weight changed, honest hash added in the window"] = judge(w, dataclasses.replace(swapped, digest=seal(hashes)))
    res["extra time for that honest hash"] = f"{(time.perf_counter() - t) / serve_s:.0%} of serving"
    return res


@torch.no_grad()
def cheat(e, beacon, early_tokens, early_hashes, early_kv):
    """Use everything prepared before the window: saved values where the tokens match, the old reply as a draft elsewhere."""
    seed, prompt = bind(beacon, e, mode)
    draft = early_tokens[len(prompt):]
    lut, reply, passes, computed = model.luts["exp_q14"], [], 0, 0
    same = 0
    if early_tokens[: len(prompt)] == prompt:
        same = len(prompt) - 1  # The last prompt token is rerun to get its scores.
    kv = [(k[:same], v[:same]) for k, v in early_kv] if same else None
    hashes, todo = early_hashes[:same], prompt[same:]
    while True:
        guess = draft[len(reply): e.max_tokens - 1] if draft[: len(reply)] == reply else []
        scores, kv, got = run(model, todo + guess, kv, first_logit=len(todo) - 1)
        passes, computed = passes + 1, computed + len(todo) + len(guess)
        keep = len(todo)
        for i in range(len(guess) + 1):
            token = next_token(scores[i], lut, e.temperature_q8, seed, len(reply))
            reply.append(token)
            if len(reply) == e.max_tokens or token in model.eos or i == len(guess) or guess[i] != token:
                break
            keep += 1
        hashes = hashes + got[:keep]
        if len(reply) == e.max_tokens or reply[-1] in model.eos:
            break
        n = len(hashes)
        kv, todo = [(k[:n], v[:n]) for k, v in kv], reply[-1:]
    return dataclasses.replace(e, reply=tuple(reply), digest=seal(hashes)), passes, computed, len(hashes)


def cached_products():
    """Keep the CPU kernel's float weights between calls. Same arithmetic, less copying. Only for weights that never change."""
    from poi import quant_engine as qe
    plain, saved = qe.exact_int8_mm, {}

    def product(x, w):
        parts = saved.setdefault(id(w), [w[:, k:k + 1024].float().T for k in range(0, w.shape[1], 1024)])
        out = torch.zeros((x.shape[0], w.shape[0]), dtype=torch.int32)
        for i, part in enumerate(parts):
            out += (x[:, i * 1024:(i + 1) * 1024].float() @ part).to(torch.int32)
        return out

    tokens = inputs["prompts"][0]
    before = run(model, tokens)[2]
    qe.exact_int8_mm = product
    assert run(model, tokens)[2] == before


def reuse():
    cached_products()
    rows = []
    for t in (GREEDY, WARM):
        for i in range(4, 9):
            e, guess = ask(i, t, 20), secrets.token_bytes(32)
            early = serve(model, guess, e, mode)
            _, prompt = bind(guess, e, mode)
            tokens = prompt + list(early.reply)
            _, kv, hashes = run(model, tokens, first_logit=len(prompt) - 1)
            w = Window(600, mode)
            a = time.perf_counter()
            honest = serve(model, w.beacon, e, mode)
            b = time.perf_counter()
            fast, passes, computed, total = cheat(e, w.beacon, tokens, hashes, kv)
            c = time.perf_counter()
            rows.append({"temperature": t / 256, "tokens_committed": total, "tokens_computed_in_window": computed,
                         "steps_honest": len(honest.reply), "steps_cheating": passes, "seconds_honest": round(b - a, 2),
                         "seconds_cheating": round(c - b, 2), "same_reply_as_before_window": honest.reply == early.reply,
                         "matches_honest_evidence": fast == honest, "audit": judge(w, fast)})
            print(rows[-1], flush=True)
    res = {"rows": rows}
    for t in (0, 1):
        r = [x for x in rows if x["temperature"] == t]
        res["greedy" if t == 0 else "sampled"] = {k: sum(x[k] for x in r) for k in r[0] if k not in ("temperature", "audit")}
    return res


res = {"cases": cases, "reuse": reuse}[which]()
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
(out / f"{mode}-{which}.json").write_text(json.dumps(res, indent=1))
