"""Do rows 65 to 128 keep the bits of an ordinary batch of 64 too? Usage: rows.py <folder with sizes.json>"""
import json
import pathlib
import sys

import torch
import torch.nn.functional as F

KEEP = json.loads((pathlib.Path(sys.argv[1]) / "sizes.json").read_text())
torch.manual_seed(2)
with torch.inference_mode():
    for name, (i, o) in {"feed-forward in": (1536, 17920), "feed-forward out": (8960, 1536), "attention in": (1536, 2048), "attention out": (1536, 1536), "word scores": (1536, 151936)}.items():
        w, x = torch.randn(o, i, device="cuda", dtype=torch.float16) * 0.02, torch.randn(128, i, device="cuda", dtype=torch.float16)
        size = next(k for k in KEEP[name]["sizes over 64 that keep the bits"] if k >= 128)
        got = (w @ x.t()).t() if name == "feed-forward out" else F.linear(torch.cat([x, x.new_zeros(size - 128, i)]), w)[:128]
        want = torch.cat([F.linear(x[:64], w), F.linear(x[64:], w)])
        moved = F.linear(x[torch.arange(63, -1, -1)], w).flip(0)
        print("RESULT", name, "| rows 1-64 same:", torch.equal(got[:64], want[:64]), "| rows 65-128 same:", int((got[64:] == want[64:]).all(1).sum()), "of 64 | a row keeps its bits when it moves inside a batch of 64:", torch.equal(moved, want[:64]), flush=True)
