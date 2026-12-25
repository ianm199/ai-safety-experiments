"""For each honest batch size and each larger one, finds the quickest way to multiply that keeps the honest rows' bits. Usage: ways.py <folder>"""
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from bigger_plan import NAMES, PLAN
from parts_clock import clock

table = {}
torch.manual_seed(1)
with torch.inference_mode():
    for name, (i, o) in NAMES.items():
        ws = [torch.randn(o, i, device="cuda", dtype=torch.float16) * 0.02 for _ in range(1 if o > 99999 else 6)]
        x, turn = torch.randn(1024, i, device="cuda", dtype=torch.float16), [0]

        def w():
            turn[0] += 1
            return ws[turn[0] % len(ws)]

        for base, extras in PLAN.items():
            truth = F.linear(x[:base], ws[0])
            for n in (base + k for k in extras):
                found = {"apart": clock(lambda: (m := w(), F.linear(x[:base], m), F.linear(x[base:n], m)), 20)}
                if torch.equal((ws[0] @ x[:n].t()).t()[:base], truth):
                    found["columns"] = clock(lambda: (w() @ x[:n].t()).t().contiguous(), 20)
                for size in range(n, n + 129):
                    if torch.equal(F.linear(x[:size], ws[0])[:base], truth):
                        found[str(size)] = clock(lambda: F.linear(x[:size], w()), 20)
                        break
                best = min(found, key=found.get)
                table[f"{i},{o},{n}"] = best
                print("RESULT", name, "honest", base, "with", n, "best", best, {k: round(v, 3) for k, v in found.items()}, "ordinary", round(clock(lambda: F.linear(x[:n], w()), 20), 3), flush=True)
(pathlib.Path(sys.argv[1]) / "ways.json").write_text(json.dumps(table, indent=1))
