"""Which batch sizes, and which ways of asking for the same product, keep the first 64 rows' bits? Usage: sizes.py <out file>"""
import json
import sys

import torch
import torch.nn.functional as F
from parts_clock import clock

out, dev = {}, "cuda"
torch.manual_seed(1)
with torch.inference_mode():
    for name, (i, o) in {"feed-forward in": (1536, 17920), "feed-forward out": (8960, 1536), "attention in": (1536, 2048), "attention out": (1536, 1536), "word scores": (1536, 151936)}.items():
        ws = [torch.randn(o, i, device=dev, dtype=torch.float16) * 0.02 for _ in range(1 if o > 99999 else 8)]
        w, x, n = ws[0], torch.randn(256, i, device=dev, dtype=torch.float16), [0]
        truth = F.linear(x[:64], w)
        keep = [k for k in range(65, 257) if torch.equal(F.linear(x[:k], w)[:64], truth)]
        small = [k for k in range(1, 65) if torch.equal(F.linear(x[:k], w), truth[:k])]
        ways = {"matrix stored the other way": lambda v, w: v @ w.t().contiguous(), "rows as columns": lambda v, w: (w @ v.t()).t(), "one batched call of two 64s": lambda v, w: torch.matmul(v.view(2, 64, -1), w.t().expand(2, -1, -1)).flatten(0, 1),
                "batched call, one shared matrix": lambda v, w: torch.bmm(v.view(2, 64, -1), w.t().unsqueeze(0).expand(2, -1, -1)).flatten(0, 1)}
        same = {k: bool(torch.equal(f(x[:128], w)[:64], truth) and torch.equal(f(x[:128], w)[64:], F.linear(x[64:128], w))) for k, f in ways.items()}

        def nxt():
            n[0] += 1
            return ws[n[0] % len(ws)]

        ms = {k: round(clock(lambda: f(x[:128], nxt()), 30), 4) for k, f in ways.items() if k != "matrix stored the other way"}
        out[name] = {"sizes over 64 that keep the bits": keep, "sizes under 64 that keep them": small, "ways that keep them": same, "ms": ms, "64 alone": round(clock(lambda: F.linear(x[:64], nxt()), 30), 4), "128": round(clock(lambda: F.linear(x[:128], nxt()), 30), 4)}
        s = out[name]
        print("RESULT", name, "over 64:", len(keep), "of 192", keep[:12], keep[-3:], "| under:", len(small), small[:4], "|", same, ms, "64", s["64 alone"], "128", s["128"], flush=True)
        del ws, w
json.dump(out, open(sys.argv[1], "w"), indent=1)
