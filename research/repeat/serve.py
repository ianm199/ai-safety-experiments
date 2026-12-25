"""Ordinary vLLM serving the same requests under a chosen schedule. Every request, seed and reply length is fixed in advance."""
import hashlib
import os
import random

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from guess_prompts import ASK
from recorder import install, name_of, rec
from vllm import LLM, SamplingParams

REQUESTS, WINDOWS = 96, 10
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}
rng = lambda *key: random.Random(hashlib.sha256(repr(key).encode()).digest())
install()
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=256, enable_prefix_caching=False)
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e, tok = llm.llm_engine, llm.get_tokenizer()
FIRST = [f"c{i}" for i in range(REQUESTS)]  # First come, first served.


def request(who, window, other=False):
    """(prompt, reply length, seed). `other` swaps in unrelated text of the same length."""
    r = rng("repeat", window, who)
    if who[0] == "f":
        prompt, reply = [r.randrange(1000, 100000) for _ in range(40)], r.randint(32, 96)
    else:
        text = tok.apply_chat_template([{"role": "user", "content": r.choice(ASK) + f" Keep note {r.randrange(10**6)} in mind."}], add_generation_prompt=True, tokenize=False)
        prompt, reply = tok(text)["input_ids"], min(250, max(8, int(r.lognormvariate(4.6, 0.6))))
    if other:
        prompt = [rng("other", window, who, k).randrange(1000, 100000) for k in range(len(prompt))]
    return prompt, reply, r.randrange(2**32)


def serve(window, queue, seats=64, shuffle=(), others=(), log=None):
    """Runs a window and returns every reply. Filler holds all seats first and takes the seats left at the end."""
    replies, left, fills, queue, step, ends = {}, set(queue), 0, list(queue), 0, {0: seats}
    if log is not None:
        rec.begin()
    while left:
        for _ in range(ends.pop(step, 0)):
            if queue and step:
                who = queue.pop(0)
            else:
                who, fills = f"f{fills}", fills + 1
            prompt, reply, seed = request(who, window, who in others)
            e.add_request(who, {"prompt_token_ids": prompt}, SamplingParams(max_tokens=reply, ignore_eos=True, seed=seed, detokenize=False, **SETTINGS))
            ends[step + reply] = ends.get(step + reply, 0) + 1
        if step in shuffle:
            rng("rows", window, step).shuffle(e.engine_core.engine_core.scheduler.running)
        for o in e.step():
            if o.finished:
                who = name_of(o.request_id)
                replies[who] = list(o.outputs[0].token_ids)
                left.discard(who)
        step += 1
    e.abort_request([r.request_id for r in list(e.engine_core.engine_core.scheduler.running)], internal=True)
    while e.has_unfinished_requests():
        e.step()
    if log is not None:
        torch.cuda.synchronize()
        log.append([[s["ids"], s["n"], s["size"], s["rows"]] for s in rec.end()])
    return {k: v for k, v in replies.items() if k[0] == "c"}
