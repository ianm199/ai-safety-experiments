"""Ordinary vLLM with 64 seats, served one window at a time from a list that says who takes the next free seat."""
import hashlib
import os
import random

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from guess_prompts import ASK
from recorder import install, name_of, rec
from vllm import LLM, SamplingParams

SEATS, CUSTOMERS, CODES, WINDOWS, SWAPS = 64, 96, 16, 12, 48
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}
rng = lambda *key: random.Random(hashlib.sha256(repr(key).encode()).digest())
install()
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=256, enable_prefix_caching=False)
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e, tok = llm.llm_engine, llm.get_tokenizer()


def request(who, window, number=None):
    """(prompt, reply length, seed). Everything here is public: the inspector's value stands behind `window`."""
    r = rng("value", window, who, number)
    fresh = [r.randrange(1000, 100000) for _ in range(8)]
    if who[0] == "f":
        return fresh + [r.randrange(1000, 100000) for _ in range(32)], r.randint(32, 96), r.randrange(2**32)
    c = rng("customer", window, who)
    text = tok.apply_chat_template([{"role": "user", "content": c.choice(ASK) + f" Keep note {c.randrange(10**6)} in mind."}], add_generation_prompt=True, tokenize=False)
    return fresh + tok(text)["input_ids"], min(250, max(8, int(c.lognormvariate(4.6, 0.6)))), r.randrange(2**32)


def add(name, prompt, reply, seed):
    e.add_request(name, {"prompt_token_ids": prompt}, SamplingParams(max_tokens=reply, ignore_eos=True, seed=seed, detokenize=False, **SETTINGS))


def order(window, code, swaps=SWAPS):
    """The queue: customers in arrival order, with neighbours swapped as the code says. Code 0 is first come, first served."""
    q = [f"c{i}" for i in range(CUSTOMERS)]
    if code:
        for j in rng("code", window, code).sample(range(CUSTOMERS // 2), swaps // 2):
            q[2 * j], q[2 * j + 1] = q[2 * j + 1], q[2 * j]
    return q


def swap(window, at):
    q = order(window, 0)
    q[at], q[at + 1] = q[at + 1], q[at]
    return q


def serve(window, queue, shuffle=None, log=None, record=False):
    """Runs a window and returns each customer's reply. 64 filler requests are running first, and filler takes the seats left at the end."""
    replies, left, fills, queue, step, ends = {}, set(queue), 0, list(queue), 0, {0: SEATS}
    if record:
        rec.begin()
    while left:
        for _ in range(ends.pop(step, 0)):
            if queue and step:
                who = queue.pop(0)
            else:
                who = f"f{fills}"
                fills += 1
            prompt, reply, seed = request(who, window)
            add(who, prompt, reply, seed)
            ends[step + reply] = ends.get(step + reply, 0) + 1
        if shuffle and step in shuffle:
            rng("shuffle", window, step).shuffle(e.engine_core.engine_core.scheduler.running)
        for o in e.step():
            if o.finished:
                who = name_of(o.request_id)
                replies[who] = list(o.outputs[0].token_ids)
                left.discard(who)
        step += 1
    e.abort_request([r.request_id for r in list(e.engine_core.engine_core.scheduler.running)], internal=True)
    while e.has_unfinished_requests():
        e.step()
    if record:
        torch.cuda.synchronize()
        log.append([[s["ids"], s["n"], s["size"], s["rows"]] for s in rec.end()])
    return {k: v for k, v in replies.items() if k[0] == "c"}
