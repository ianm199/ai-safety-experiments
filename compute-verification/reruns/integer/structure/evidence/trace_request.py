"""Follow one chat request through Qwen2.5 in ordinary bf16 floating point. Usage: trace_request.py <hf dir> <out file>

Records the real tokens and probabilities, and how far the internal values move when only the batching changes.
"""
import json
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

src, out = sys.argv[1], pathlib.Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).eval()
QUESTION = "What is the capital of France?"
text = tok.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False, add_generation_prompt=True)
prompt = tok(text).input_ids
res = {"question": QUESTION, "template_text": text, "prompt_tokens": prompt, "pieces": [tok.decode([t]) for t in prompt], "steps": []}


@torch.no_grad()
def greedy(ids, n):
    past, new, reply, states = None, ids, [], []
    for _ in range(n):
        o = model(torch.tensor([new]), past_key_values=past, use_cache=True, output_hidden_states=True)
        past, states = o.past_key_values, states + [torch.stack([h[0] for h in o.hidden_states])]
        p = torch.softmax(o.logits[0, -1].float(), -1)
        top = p.topk(3)
        res["steps"].append([[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(top.values, top.indices)])
        new = [int(top.indices[0])]
        reply += new
        if new[0] in model.generation_config.eos_token_id:
            break
    return reply, torch.cat(states, 1), past


reply, stepwise, past = greedy(prompt, 24)
res["reply"], res["reply_tokens"] = tok.decode(reply), reply
ids = prompt + reply[:-1]
others = ["Write a haiku about winter.", "What is 17 times 23?", "List the planets in order."]
rows = [ids] + [(tok(q).input_ids * 40)[: len(ids)] for q in others]


def drift(a, b):
    """Relative change of the last token's values after the embedding and after each layer."""
    a, b = a[:, -1].double(), b[:, -1].double()
    return [round(float(x), 6) for x in (a - b).norm(dim=-1) / a.norm(dim=-1)]


with torch.no_grad():
    alone = model(torch.tensor([ids]), output_hidden_states=True)
    again = model(torch.tensor([ids]), output_hidden_states=True)
    crowd = model(torch.tensor(rows), output_hidden_states=True)
one = torch.stack([h[0] for h in alone.hidden_states])
res["drift"] = {"same run twice": drift(one, torch.stack([h[0] for h in again.hidden_states])),
                "token by token instead of one pass": drift(one, stepwise),
                "in a batch of 4 instead of alone": drift(one, torch.stack([h[0] for h in crowd.hidden_states]))}
res["final_score_max_change"] = {"batch of 4": round(float((alone.logits[0].float() - crowd.logits[0].float()).abs().max()), 4)}
out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, ensure_ascii=False)[:5000])
