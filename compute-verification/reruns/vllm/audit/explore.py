"""Second look, chosen AFTER seeing the first results, so treat it as a lead. Usage: explore.py <dir> <out file>

worst   A reply is flagged by its single worst token: how far raw scores or the top-p limit must move for that token to win.
pooled  Many replies from one operator are judged together by the share of tokens the auditor does not reproduce.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from analyse import SETTINGS, noise, seed_for

STEPS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]


def needed(row, scores):
    """Per token: smallest slack at which it could have won. Slack loosens top-p, top-k and the winning gap together."""
    res, n, seed = [], len(row["prompt"]), seed_for(row["i"])
    for j, (token, d) in enumerate(zip(row["reply"], scores)):
        seen, pen = set(row["prompt"]) | set(row["reply"][:j]), SETTINGS["repetition_penalty"]
        s = {int(t): (v / pen if v > 0 else v * pen) if int(t) in seen else v for t, v in d.items()}
        order = sorted(s, key=lambda t: -s[t])
        v = np.array([s[t] for t in order]) / SETTINGS["temperature"]
        p = np.exp(v[:20] - v[0])
        cum = np.concatenate([[0], np.cumsum(p / p.sum())[:-1]])
        drawn = v + [noise(seed, n - 1 + j, t) for t in order]
        if token not in s:
            res.append(9.0)
            continue
        at = order.index(token)
        for slack in STEPS:
            inside = at < 20 and cum[at] < SETTINGS["top_p"] + slack or at >= 20 and v[19] - v[at] <= slack and slack > 0 and cum[-1] < SETTINGS["top_p"] + slack
            sure = [k for k in range(20) if cum[k] < SETTINGS["top_p"] - slack] or [0]
            if inside and max(drawn[k] for k in sure) - drawn[at] <= slack:
                res.append(slack)
                break
        else:
            res.append(1.0)
    return res


def main(src, out):
    logs = {p.stem[4:]: json.loads(p.read_text())["rows"] for p in src.glob("log-*.json")}
    per = {n: [needed(r, a["scores"]) for r, a in zip(rows, json.loads((src / f"onepass-{n}.json").read_text())["rows"])] for n, rows in logs.items()}
    res = {"worst": {n: {f"slack {s}": sum(max(x) > s for x in v) for s in STEPS} for n, v in per.items()}}
    wrong = {n: np.array([sum(m > 0 for m in x) for x in v]) for n, v in per.items()}
    size = {n: np.array([len(x) for x in v]) for n, v in per.items()}
    g, pool = np.random.default_rng(0), {}
    share = lambda n, idx: wrong[n][idx].sum(1) / size[n][idx].sum(1)
    for k in (5, 10, 20, 40):
        limit = np.quantile(share("honest", g.integers(0, 120, (4000, k))), 0.99)
        pool[f"{k} replies"] = {n: round(float((share(n, g.integers(0, 120, (4000, k))) > limit).mean()), 3) for n in per if n != "honest"}
    res["pooled detection at 1% false alarms"] = pool
    res["tokens not reproduced"] = {n: f"{wrong[n].sum()} of {size[n].sum()}" for n in per}
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print("==", k)
        for n, r in v.items():
            print(f"{n:24}", r)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
