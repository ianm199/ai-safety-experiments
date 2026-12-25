"""Test the frozen rules on a fresh run. Usage: WINDOW=window-2 confirm.py <dir> <out file> [--fit]

Both rules were fixed on the first run (`--fit` prints the pooled limit from there):
one reply    Flag it if any token needs more than 0.05 of slack to win.
ten replies  Flag the operator if the share of tokens not reproduced is above LIMIT.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from explore import needed

SLACK, LIMIT = 0.05, 0.0063


def main(src, out, fit):
    g, res = np.random.default_rng(1), {}
    for f in sorted(src.glob("log-*.json")):
        name = f.stem[4:]
        rows = json.loads(f.read_text())["rows"]
        need = [needed(r, a["scores"]) for r, a in zip(rows, json.loads((src / f"onepass-{name}.json").read_text())["rows"])]
        wrong, size = np.array([sum(m > 0 for m in x) for x in need]), np.array([len(x) for x in need])
        tens = np.array([g.choice(len(need), 10, replace=False) for _ in range(20000)])
        share = wrong[tens].sum(1) / size[tens].sum(1)
        if fit and name == "honest":
            print("99th percentile for ten honest replies", np.quantile(share, 0.99))
        res[name] = {"replies": len(need), "flagged alone": sum(max(x) > SLACK for x in need), "groups of ten flagged": round(float((share > LIMIT).mean()), 4),
                     "tokens not reproduced": f"{wrong.sum()} of {size.sum()}"}
        print(f"{name:24}", res[name])
    out.write_text(json.dumps(res, indent=1))


main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), "--fit" in sys.argv)
