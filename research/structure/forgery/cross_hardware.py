"""Does a CPU reproduce the reply and model digest that an L4 GPU recorded? Usage: cross_hardware.py <qwen dir> <out dir>"""
import json
import pathlib
import sys
from cpu_model import LAB, load
import torch

rec = json.loads((LAB / "runs/20261212T190959Z-b1_234_end_to_end_v3/result.json").read_text())["qwen1.5b"]
prompt = "Explain in two clear sentences why verifying public-weight LLM inference is cheaper than zero-knowledge ML:"
tok, model = load(sys.argv[1])
digest_ok = model.model_digest == rec["model_digest"]
print("digest match", digest_ok, flush=True)
ids = tok(prompt, return_tensors="pt").input_ids[0]
gen, logits = model.generate_greedy(ids, max_new_tokens=rec["decode_tokens"])
text = tok.decode(gen, skip_special_tokens=True)
one_pass, _, _ = model.forward_tokens(torch.cat([ids, torch.tensor(gen[:-1])]))
out = {"digest_match": digest_ok, "reply_match": text == rec["sample_reply"], "tokens": len(gen),
       "cpu_decode_equals_cpu_replay": bool(torch.equal(one_pass[len(ids) - 1:], logits)),
       "cpu_reply": text, "l4_reply": rec["sample_reply"]}
pathlib.Path(sys.argv[2], "cross_hardware.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
