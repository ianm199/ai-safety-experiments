"""Times the pieces an operator could speed up, one matrix shape and one sampling stage at a time. Usage: parts.py <out file>

For each matrix in the model: 64 rows, 128 rows, two calls of 64, and two calls of 64 that walk the matrix in pieces, so that both use a
piece while it is still in the chip's cache. The last kinds count only if the first 64 rows equal the ordinary 64-row result bit for bit.
"""
import json
import sys

import torch
import torch.nn.functional as F
from parts_clock import clock

out, dev = {}, "cuda"
torch.manual_seed(0)


def pieces(x, w, b, size):
    """Both halves of the batch, one piece of the matrix's output rows at a time."""
    a, c = [], []
    for i in range(0, w.shape[0], size):
        bias = None if b is None else b[i:i + size]
        a.append(F.linear(x[:64], w[i:i + size], bias))
        c.append(F.linear(x[64:], w[i:i + size], bias))
    return torch.cat([torch.cat(a, 1), torch.cat(c, 1)])


SHAPES = {"attention in": (1536, 2048, True, 28), "attention out": (1536, 1536, False, 28), "feed-forward in": (1536, 17920, False, 28), "feed-forward out": (8960, 1536, False, 28), "word scores": (1536, 151936, False, 1)}
total = {}
with torch.inference_mode():
    # Many copies of each matrix, so that nothing is left in the cache from the last call, as in a real step.
    for name, (i, o, bias, count) in SHAPES.items():
        copies = 1 if count == 1 else 12
        ws = [torch.randn(o, i, device=dev, dtype=torch.float16) * 0.02 for _ in range(copies)]
        b = torch.randn(o, device=dev, dtype=torch.float16) if bias else None
        x = torch.randn(128, i, device=dev, dtype=torch.float16)
        turn = [0]

        def w():
            turn[0] += 1
            return ws[turn[0] % copies]

        truth = F.linear(x[:64], ws[0], b)
        row = {"64": clock(lambda: F.linear(x[:64], w(), b)), "128": clock(lambda: F.linear(x, w(), b)), "two calls": clock(lambda: (m := w(), F.linear(x[:64], m, b), F.linear(x[64:], m, b)))}
        exact = {"128": torch.equal(F.linear(x, ws[0], b)[:64], truth)}
        for size in (256, 512, 1024, 2048, 4096, 8192):
            if size < o:
                row[f"pieces of {size}"] = clock(lambda: pieces(x, w(), b, size), 30)
                exact[f"pieces of {size}"] = torch.equal(pieces(x, ws[0], b, size)[:64], truth)
        out[name] = {"ms": {k: round(v, 4) for k, v in row.items()}, "same bits": exact, "per step": count}
        good = [k for k in row if k.startswith(("pieces", "two")) and exact.get(k, True)]
        best = min(good, key=row.get)
        for k, v in (("64", row["64"]), ("128", row["128"]), ("two calls", row["two calls"]), ("best exact", row[best])):
            total[k] = total.get(k, 0) + v * count
        print("RESULT", name, out[name], "best exact", best, flush=True)
        del ws
print("RESULT all matrices in one step, ms", {k: round(v, 2) for k, v in total.items()}, flush=True)
out["one step"] = total

from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.penalties import apply_penalties

with torch.inference_mode():
    for n in (64, 128, 256, 512):
        V = 151936
        logits = (torch.randn(n, V, device=dev) * 2.5).to(torch.float16)
        ids, pos0 = torch.arange(n, device=dev, dtype=torch.int32), torch.zeros(n, device=dev, dtype=torch.int32)
        pen = torch.full((n,), 1.1, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        mask, count = torch.zeros(n, (V + 31) // 32, device=dev, dtype=torch.int32), torch.zeros(n, V, device=dev, dtype=torch.int32)
        k, p = torch.full((n,), 20, device=dev, dtype=torch.int32), torch.full((n,), 0.8, device=dev)
        temp, seeds, pos = torch.full((n,), 0.7, device=dev), torch.arange(n, device=dev, dtype=torch.int64), torch.full((n,), 9, device=dev, dtype=torch.int32)
        big = logits.float()
        row = {"copy to 32 bits": clock(lambda: torch.empty_like(logits, dtype=torch.float32).copy_(logits)), "penalties": clock(lambda: apply_penalties(big, ids, ids, pos0, *pen, mask, count)),
               "top k and top p": clock(lambda: apply_top_k_top_p(big.clone(), k, p)) - clock(lambda: big.clone()),
               "draw": clock(lambda: gumbel_sample(big, ids, temp, seeds, pos, apply_temperature=False, is_drafting=False, use_fp64=False)), "best 20 of the raw scores": clock(lambda: logits.topk(20, dim=-1)), "best 64 of the raw scores": clock(lambda: logits.topk(64, dim=-1)), "largest raw score": clock(lambda: logits.max(-1))}
        out[f"sampling {n}"] = row
        print("RESULT sampling", n, "ms", {a: round(b, 3) for a, b in row.items()}, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
