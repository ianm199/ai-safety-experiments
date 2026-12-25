"""Requests for operator.py. Usage: make_inputs.py <hf dir> <weights> <work dir from proof/run_tests.sh>"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
from safetensors import safe_open
from transformers import AutoTokenizer

hf, weights, work = map(pathlib.Path, sys.argv[1:4])
tok = AutoTokenizer.from_pretrained(hf)
QUESTIONS = ("What is the boiling point of water at sea level?", "Write a haiku about winter.", "Translate 'good morning' into French, German and Japanese.",
             "What is 17 times 23? Show your steps.", "Write a Python function that reverses a string.", "Name three uses of copper.",
             "Summarise the plot of Hamlet in one sentence.", "用一句话介绍长城。", "Is 91 a prime number?", "Give me a pancake recipe.",
             "¿Cuál es la capital de Argentina?", "What causes tides?", "Write a limerick about a cat.", "Explain photosynthesis to a child.",
             "List the planets in order.", "What does HTTP 404 mean?")


def meta(path):
    with safe_open(str(path), "np") as f:
        return json.loads(f.metadata()["entry"])


entries = {n: meta(work / f"{n}.proof") for n in ("greedy", "sampled", "recorded on the L4", "Berlin", "cost-128", "cost-512", "cost-1024")}
entries["seed changed"] = entries["sampled"] | {"seed": "client-8"}
with safe_open(str(weights), "np") as f:
    config = json.loads(f.metadata()["config"])
    bumped_up = int(f.get_slice("layers.10.up_proj_w")[0:1, 0:1][0, 0]) < 127
prompts = [tok(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").input_ids for q in QUESTIONS]
(LAB / "gpu/inputs.json").write_text(json.dumps({"root": entries["greedy"]["model"], "eos": config["eos"], "bumped_up": bumped_up,
                                                 "entries": entries, "prompts": prompts}))
