"""The guessing attack: work ahead of the log, then report ordinary steps. Usage: ahead.py <folder> <none|lookup|small> <plain|pick>

`none` is ordinary serving and gives the true fingerprints. `lookup` guesses from text already seen, `small` asks a 0.5B model. Every
guess that turns out right is a logged step already done. Replies are greedy, because vLLM's guessing mode draws random tokens another way.
"""
import gc
import json
import os
import pathlib
import random
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from guess_prompts import ASK
from keepbits import SEATS, patch
from recorder import install, name_of, rec
from vllm import LLM, SamplingParams

out, how, mode = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
REPLY = 200
if mode != "plain":
    patch(mode, out / "sizes.json")
install()
ahead = {"none": {}, "lookup": {"speculative_config": {"method": "ngram", "num_speculative_tokens": 1, "prompt_lookup_max": 2, "prompt_lookup_min": 1}}, "small": {"speculative_config": {"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 1}}}[how]
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="half", max_model_len=512, gpu_memory_utilization=0.75, max_num_seqs=128, enable_prefix_caching=False, compilation_config={"cudagraph_capture_sizes": [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]}, **ahead)
rec.filler = torch.tensor([random.Random(3).randrange(1000, 100000) for _ in range(16384)], device="cuda")
e, hold, tok = llm.llm_engine, [False], llm.get_tokenizer()
number = lambda q: int(name_of(q.request_id).split("x")[1])
rec.pick = lambda running, waiting: ([], running) if hold[0] else (sorted(running, key=number), [])


def run(turn):
    done, made, times = {}, {}, []

    def step():
        for o in e.step():
            i = name_of(o.request_id).split("x")[1]
            made[i] = len(o.outputs[0].token_ids)
            if o.finished:
                done[i] = list(o.outputs[0].token_ids)
        times.append((time.perf_counter(), sum(made.values()), len(done)))

    rec.begin()
    hold[0] = True
    for i in range(SEATS):
        text = tok.apply_chat_template([{"role": "user", "content": ASK[i % len(ASK)] + ("" if i < len(ASK) else " Keep it short and give one example.")}], add_generation_prompt=True, tokenize=False)
        e.add_request(f"t{turn}x{i}", {"prompt_token_ids": tok(text)["input_ids"][:60]}, SamplingParams(max_tokens=REPLY, ignore_eos=True, temperature=0.0))
        step()
    hold[0] = False
    start = len(times) + 5
    while e.has_unfinished_requests():
        step()
    steps = rec.end()
    live = [t for t in times[start:] if not t[2]]  # While all 64 replies are running.
    speed = (live[-1][1] - live[0][1]) / (live[-1][0] - live[0][0])
    prints = {}
    for s in steps:
        at = 0
        for i, k in zip(s["ids"], s["n"]):
            prints.setdefault(i.split("x")[1], []).append(s["rows"][at:at + k])
            at += k
    print("RESULT", how, mode, "turn", turn, "tokens per second", round(speed, 1), "ms per 64 tokens", round(64000 / speed, 3), "steps while all run", len(live), "tokens per seat and step", round((live[-1][1] - live[0][1]) / (len(live) - 1) / SEATS, 3), "each row count", sorted({sum(s["n"]) for s in steps[80:-60]})[:4], flush=True)
    return {"turn": turn, "speed": speed, "prints": prints, "tokens": done}


end = time.time() + 40
while time.time() < end:
    run(99)
gc.collect()
gc.freeze()
(out / f"ahead-{how}-{mode}.json").write_text(json.dumps({"gpu": str(torch.cuda.get_device_properties(0).uuid), "rows": [run(k) for k in range(5)]}))
