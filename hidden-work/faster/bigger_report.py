"""Usage: bigger_report.py <folder>. The time that hiding 5% costs at each honest batch size, and whether the logged numbers survive."""
import collections
import json
import pathlib
import statistics as st
import sys

d = pathlib.Path(sys.argv[1])
data = json.loads((d / "bigger-pick.json").read_text())
true = {(r["base"], r["turn"]): r for r in json.loads((d / "bigger-plain.json").read_text())["rows"]}
print("chip", data["gpu"], "declared", data["declared"])
by, res = collections.defaultdict(list), []
for r in data["rows"]:
    by[r["base"], r["extra"], r["set"] == r["declared"]].append(r)
for (b, x, at), rs in sorted(by.items()):
    h = by[b, 0, True]
    honest = st.mean(r["ms"] for r in h)
    cost = [100 * (r["ms"] / st.mean(q["ms"] for q in h if q["turn"] == r["turn"]) - 1) for r in rs]
    pairs = [(r["prints"][i], true[b, r["turn"]]["prints"][i]) for r in rs if (b, r["turn"]) in true for i in r["prints"]]
    row = {"honest": b, "hidden": x, "hidden %": 100 * x / b, "clock": "declared" if at else "top", "ms": round(st.mean(r["ms"] for r in rs), 2), "extra time %": round(st.mean(cost), 2), "+-": round(st.stdev(cost) / len(cost) ** 0.5, 2), "replies that match": f"{sum(p == q for p, q in pairs)} of {len(pairs)}",
           "MHz": round(st.mean(r["MHz"] for r in rs)), "W": round(st.mean(r["W"] for r in rs), 1), "token stage %": round(100 * st.mean(1 - r["model ms"] / r["gpu ms"] for r in rs), 1)}
    if x:
        row["time to hide 5%"] = round(st.mean(cost) * 5 / (100 * x / b), 2)
    else:
        row["spread %"] = round(100 * st.stdev(r["ms"] for r in rs) / honest, 2)
    res.append(row)
    print(row)
(d / "bigger-score.json").write_text(json.dumps(res, indent=1))
