"""How often can a cheap guess name the next token? Usage: guess.py <out file>

The 1.5B model writes replies with the hour's settings. A 0.5B model and a lookup in the text so far each guess every token. The draw uses
noise the operator can work out in advance from the seed, so the small model's guess uses the same noise. Two kinds of prompt: written
questions, and the random tokens that the hour used.
"""
import json
import random
import sys

import torch
from guess_prompts import ASK
from transformers import AutoModelForCausalLM, AutoTokenizer

BIG, SMALL = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(BIG)
big, small = (AutoModelForCausalLM.from_pretrained(n, dtype=torch.float16).cuda().eval() for n in (BIG, SMALL))
V, END = 151646, 151645  # Ordinary tokens and the end-of-reply token.


def choose(logits, seen, noise):
    """The hour's settings: repetition penalty 1.1, temperature 0.7, top 20, top 0.8, then the largest value after adding the noise."""
    logits = logits.float()[:, :V]
    s = torch.gather(logits, 1, seen)
    logits = logits.scatter(1, seen, torch.where(s > 0, s / 1.1, s * 1.1)) / 0.7
    v, i = logits.topk(20)
    p = v.softmax(-1)
    v = v.masked_fill(p.cumsum(-1) - p >= 0.8, -1e9)
    return i.gather(1, (v + noise.gather(1, i)).argmax(-1, keepdim=True))


def lookup(text):
    """The token that followed the last earlier copy of the last two tokens, or of the last one."""
    for n in (2, 1):
        for j in range(len(text) - n - 1, -1, -1):
            if text[j:j + n] == text[-n:]:
                return text[j + n]


@torch.inference_mode()
def test(prompts, new=192):
    n = len(prompts)
    ids = torch.tensor(prompts, device="cuda") if len({len(p) for p in prompts}) == 1 else None
    if ids is None:
        width = max(map(len, prompts))
        ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts], device="cuda")
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
    else:
        mask = torch.ones_like(ids)
    g, start = torch.Generator("cuda").manual_seed(1), ids.shape[1]
    pb = ps = None
    a = {"big": big, "small": small}
    feed, hits, live, looked, found = ids, [], [], [], []
    done = torch.zeros(n, dtype=torch.bool, device="cuda")
    for t in range(new):
        noise = -torch.log(-torch.log(torch.rand((n, V), generator=g, device="cuda").clamp(1e-9, 1 - 1e-7)))
        pos = (mask.cumsum(-1) - 1).clamp(min=0)[:, -feed.shape[1]:]
        b = big(feed, attention_mask=mask, position_ids=pos, past_key_values=pb, use_cache=True)
        s = small(feed, attention_mask=mask, position_ids=pos, past_key_values=ps, use_cache=True)
        pb, ps = b.past_key_values, s.past_key_values
        seen = ids.clamp(max=V - 1)
        real, guess = choose(b.logits[:, -1], seen, noise), choose(s.logits[:, -1], seen, noise)
        look = [lookup(x) for x in ids.tolist()]
        hits.append((real == guess)[:, 0].tolist())
        looked.append([x == y for x, y in zip(look, real[:, 0].tolist())])
        found.append([x is not None for x in look])
        live.append((~done).tolist())
        done |= real[:, 0] == END
        ids, mask, feed = torch.cat([ids, real], 1), torch.cat([mask, torch.ones_like(real)], 1), real
    f = lambda m: round(100 * sum(sum(h for h, l in zip(r, q) if l) for r, q in zip(m, live)) / sum(map(sum, live)), 1)
    k = sum(sum(f_ for f_, l in zip(r, q) if l) for r, q in zip(found, live))
    right = sum(sum(h for h, l in zip(r, q) if l) for r, q in zip(looked, live))
    return {"tokens": sum(map(sum, live)), "small model right %": f(hits), "lookup right %": f(looked), "lookup had a guess": k, "right when it had one %": round(100 * right / max(k, 1), 1), "sample": tok.decode(ids[0, start:start + 60])}


r = random.Random(4)
res = {"written questions": test([tok(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False))["input_ids"] for q in ASK]),
       "random tokens": test([[r.randrange(1000, 100000) for _ in range(48)] for _ in range(32)])}
for k, v in res.items():
    print("RESULT", k, v, flush=True)
open(sys.argv[1], "w").write(json.dumps(res, indent=1))
