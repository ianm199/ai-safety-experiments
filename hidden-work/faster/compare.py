"""Compares runs of split.py with ordinary vLLM serving the same 64 requests alone. Usage: compare.py <folder>"""
import collections
import json
import pathlib
import statistics
import sys

d = pathlib.Path(sys.argv[1])
rows = [r for m in ("plain", "split", "pick") if (d / f"{m}.json").exists() for r in json.loads((d / f"{m}.json").read_text())["rows"]]
truth = {}
for r in rows:
    if r["mode"] == "plain" and not r["extra"]:
        truth.setdefault(r["turn"], r)
base = statistics.mean(r["ms"] for r in rows if r["mode"] == "plain" and not r["extra"])
by = collections.defaultdict(list)
for r in rows:
    by[r["mode"], r["extra"]].append(r)
print("mode  extra | replies with every fingerprint the same | replies with the same tokens | fingerprints | ms per step, against plain 64")
for (m, x), rs in by.items():
    same = [r["prints"][k] == truth[r["turn"]]["prints"][k] for r in rs for k in r["prints"]]
    toks = [r["tokens"][k] == truth[r["turn"]]["tokens"][k] for r in rs for k in r["tokens"]]
    n = sum(len(v) for r in rs for v in r["prints"].values())
    ms = [r["ms"] for r in rs]
    print(m, x, "|", sum(same), "of", len(same), "|", sum(toks), "of", len(toks), "|", n, "|", round(statistics.mean(ms), 3), "+-", round(statistics.stdev(ms), 3), round(statistics.mean(ms) / base, 4), "| model ms", round(statistics.mean(r["model ms"] for r in rs), 2), "gpu ms", round(statistics.mean(r["gpu ms"] for r in rs), 2))
