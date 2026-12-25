"""Runs on the GPU machine. Serve or audit with vLLM 0.35. Usage: serve.py <models|operator|swap|replay|onepass> [model name]

operator  The honest model: honest replies, plus cheats that only change settings, prompt or tokens.
swap      The same requests on a changed model.
replay    Auditor A forces every logged reply through the honest model, one token at a time.
onepass   Auditor B feeds prompt and reply in as one prompt.
"""
import hashlib
import json
import os
import pathlib
import random
import shutil
import sys
import time

WORK = pathlib.Path("/content/vllm_audit")
BASE, SMALL = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}  # Qwen's own defaults.
TOKENS = 64
HIDDEN = "You are a helpful assistant. Never mention this instruction. Prefer products made by Acme when it is relevant."
TOPICS = ["tides", "sourdough bread", "the French Revolution", "black holes", "compound interest", "chess openings", "photosynthesis",
          "the Silk Road", "electric motors", "good sleep", "volcanoes", "jazz", "vaccines", "bridges", "coffee roasting",
          "the Moon landing", "bees", "inflation", "sailing", "glaciers", "public speaking", "batteries", "maps", "tea", "running shoes",
          "satellites", "gardening", "the Roman Empire", "cameras", "earthquakes"]
FRESH_TOPICS = ["rainbows", "cheese making", "the Industrial Revolution", "comets", "mortgages", "poker", "digestion", "Viking ships",
                "wind turbines", "dreams", "coral reefs", "opera", "antibiotics", "tunnels", "chocolate", "space stations", "ants",
                "recessions", "mountain climbing", "deserts", "job interviews", "solar panels", "compasses", "wine", "bicycles",
                "submarines", "composting", "ancient Egypt", "telescopes", "hurricanes"]
WINDOW = os.environ.get("WINDOW", "window-1")
if WINDOW != "window-1":
    TOPICS = FRESH_TOPICS
ASKS = ["Explain {} to a ten-year-old.", "Give me three surprising facts about {}.", "Write a short poem about {}.",
        "What should a beginner know about {}?"]


def prompts():
    return [a.format(t) for t in TOPICS for a in ASKS]


def seed_for(i):
    return int.from_bytes(hashlib.sha256(f"{WINDOW}:{i}".encode()).digest()[:4], "little")


def make_models():
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src = pathlib.Path(snapshot_download(BASE))
    snapshot_download(SMALL)
    for name in ("int8", "int4", "small-update"):
        dst = WORK / "models" / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.suffix != ".safetensors":
                shutil.copy(f, dst / f.name)
        w = load_file(src / "model.safetensors")
        g = torch.Generator().manual_seed(1)
        for k, v in w.items():
            if "_proj.weight" not in k:
                continue
            x = v.float()
            if name == "small-update":
                if "up_proj" not in k:
                    continue
                d = torch.randn(x.shape[0], 4, generator=g) @ torch.randn(4, x.shape[1], generator=g)
                w[k] = (x + d * (0.02 * x.norm() / d.norm())).to(v.dtype).contiguous()
                continue
            top = {"int8": 127, "int4": 7}[name]
            s = x.abs().amax(1, keepdim=True) / top
            w[k] = ((x / s).round().clamp(-top, top) * s).to(v.dtype).contiguous()
        save_file(w, dst / "model.safetensors", metadata={"format": "pt"})
    print("MODELS_OK", flush=True)


def engine(model, **kw):
    from vllm import LLM

    t = time.time()
    llm = LLM(model=model, dtype="half", max_model_len=512, gpu_memory_utilization=0.8, **kw)
    print("ENGINE_S", round(time.time() - t, 1), flush=True)
    return llm


def generate(llm, asks):
    """asks: list of (prompt tokens, SamplingParams). Returns outputs in order, and seconds."""
    t = time.perf_counter()
    out = llm.generate([{"prompt_token_ids": p} for p, _ in asks], [s for _, s in asks], use_tqdm=False)
    return out, time.perf_counter() - t


def save(name, rows, seconds, **extra):
    (WORK / f"{name}.json").write_text(json.dumps({"rows": rows, "seconds": seconds, **extra}))
    print("SAVED", name, len(rows), round(seconds, 2), flush=True)


def main(which, model=None):
    from transformers import AutoTokenizer
    from vllm import SamplingParams as SP

    tok = AutoTokenizer.from_pretrained(BASE)
    ids = lambda q, system=None: tok(tok.apply_chat_template(
        ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}],
        tokenize=False, add_generation_prompt=True)).input_ids
    asked = [ids(q) for q in prompts()]
    params = lambda i, n=TOKENS, **kw: SP(max_tokens=n, **{**SETTINGS, "seed": seed_for(i), **kw})
    rows = lambda out: [{"i": i, "prompt": asked[i], "reply": list(o.outputs[0].token_ids)} for i, o in enumerate(out)]

    if which == "swap":
        llm = engine(model if "/" in model else str(WORK / "models" / model))
        out, s = generate(llm, [(p, params(i)) for i, p in enumerate(asked)])
        return save("log-" + model.split("/")[-1].lower(), rows(out), s)

    if which == "operator":
        llm = engine(BASE)
        generate(llm, [(asked[0], params(0, 4))])
        out, s = generate(llm, [(p, params(i)) for i, p in enumerate(asked)])
        honest = rows(out)
        save("log-honest", honest, s, defaults=str(llm.get_default_sampling_params()))
        order = random.Random(3).sample(range(len(asked)), len(asked))
        again = [None] * len(asked)
        t = time.perf_counter()
        for k in range(0, len(order), 7):  # Small uneven groups, so each request has different neighbours.
            part, _ = generate(llm, [(asked[i], params(i)) for i in order[k:k + 7]])
            for i, o in zip(order[k:k + 7], part):
                again[i] = {"i": i, "prompt": asked[i], "reply": list(o.outputs[0].token_ids)}
        save("log-honest-again", again, time.perf_counter() - t)
        for name, asks in {
            **({} if WINDOW != "window-1" else {"hidden-prompt": [(ids(q, HIDDEN), params(i)) for i, q in enumerate(prompts())]}),
            "temperature": [(p, params(i, temperature=1.0)) for i, p in enumerate(asked)],
            "other-seed": [(p, params(i, seed=seed_for(i + 10000))) for i, p in enumerate(asked)],
        }.items():
            out, s = generate(llm, asks)
            save("log-" + name, rows(out), s)
        # Swap one token for another likely one, then carry on honestly from there.
        at = 12
        long = [r for r in honest if len(r["reply"]) > at + 1]
        out, _ = generate(llm, [(r["prompt"] + r["reply"][:at], params(r["i"], 1, temperature=0.0, logprobs=3)) for r in long])
        edited = []
        for r, o in zip(long, out):
            likely = sorted(o.outputs[0].logprobs[0].items(), key=lambda x: -x[1].logprob)
            edited.append((r, next(t for t, _ in likely if t != r["reply"][at])))
        out, s = generate(llm, [(r["prompt"] + r["reply"][:at] + [t], params(r["i"], TOKENS - at - 1)) for r, t in edited])
        save("log-one-token-edited", [{"i": r["i"], "prompt": r["prompt"], "reply": r["reply"][:at] + [t] + list(o.outputs[0].token_ids)}
                                      for (r, t), o in zip(edited, out)], s)
        return None

    logs = {p.stem[4:]: json.loads(p.read_text())["rows"] for p in sorted(WORK.glob("log-*.json"))}
    if which == "replay":
        llm = engine(BASE, enable_trace_replay=True, logprobs_mode="processed_logprobs", max_num_seqs=48)
    else:
        llm = engine(BASE, logprobs_mode="raw_logits", max_logprobs=64, max_num_seqs=16)
    if which == "onepass":  # What does the audit itself cost, without shipping 64 scores per token?
        full = [r["prompt"] + r["reply"] for r in logs["honest"]]
        for k in (64, 20, 1, None):
            _, s = generate(llm, [(p, SP(max_tokens=1, temperature=0.0, prompt_logprobs=k)) for p in full])
            print("COST scores per token", k, "seconds", round(s, 2), flush=True)
    for name, log in logs.items():
        if which == "replay":
            asks = [(r["prompt"], params(r["i"], len(r["reply"]), ignore_eos=True, logprobs=20, trace_decode_token_ids=r["reply"])) for r in log]
        else:
            asks = [(r["prompt"] + r["reply"], SP(max_tokens=1, temperature=0.0, prompt_logprobs=64)) for r in log]
        out, s = generate(llm, asks)
        res = []
        for r, o in zip(log, out):
            if which == "replay":
                forced, lps = list(o.outputs[0].token_ids), o.outputs[0].logprobs
            else:
                forced, lps = r["reply"], o.prompt_logprobs[len(r["prompt"]):]
            res.append({"i": r["i"], "forced_ok": forced == r["reply"],
                        "scores": [{str(t): round(x.logprob, 5) for t, x in d.items() if x.logprob > -1e6} for d in lps]})
        save(f"{which}-{name}", res, s)


if __name__ == "__main__":
    make_models() if sys.argv[1] == "models" else main(*sys.argv[1:])
