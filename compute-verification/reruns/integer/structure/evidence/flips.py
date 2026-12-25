"""How often ordinary bf16 rounding changes the top token when a reply is rechecked in one pass. Usage: flips.py <hf dir> <out file>"""
import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM

LAB = pathlib.Path(__file__).resolve().parents[2]
src, out = sys.argv[1], pathlib.Path(sys.argv[2])
model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).eval()
eos, rows = model.generation_config.eos_token_id, []
for prompt in json.loads((LAB / "gpu/inputs.json").read_text())["prompts"]:
    with torch.no_grad():
        past, new, reply = None, prompt, []
        while len(reply) < 32 and not (reply and reply[-1] in eos):
            o = model(torch.tensor([new]), past_key_values=past, use_cache=True)
            past, new = o.past_key_values, [int(o.logits[0, -1].argmax())]
            reply += new
        scores = model(torch.tensor([prompt + reply[:-1]])).logits[0, len(prompt) - 1:]
    rows.append({"tokens": len(reply), "flipped_at": [i for i, (a, b) in enumerate(zip(scores.argmax(1).tolist(), reply)) if a != b]})
res = {"replies": len(rows), "tokens": sum(r["tokens"] for r in rows), "tokens_flipped": sum(len(r["flipped_at"]) for r in rows),
       "replies_with_a_flip": sum(bool(r["flipped_at"]) for r in rows), "rows": rows}
out.write_text(json.dumps(res, indent=1))
print({k: v for k, v in res.items() if k != "rows"}, [r["flipped_at"] for r in rows])
