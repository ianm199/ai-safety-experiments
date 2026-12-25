"""Usage: ahead_compare.py <folder>. Checks the runs of ahead.py against ordinary vLLM's fingerprints and speed."""
import json
import pathlib
import statistics
import sys

d = pathlib.Path(sys.argv[1])
load = lambda f: json.loads(f.read_text())["rows"]
true = load(d / "ahead-none-plain.json")
base = statistics.mean(r["speed"] for r in true)
for f in sorted(d.glob("ahead-*.json")):
    rows, same, toks, n, first = load(f), 0, 0, 0, []
    for r in rows:
        for i, steps in r["prints"].items():
            want, flat = [x for s in true[0]["prints"][i] for x in s], [x for s in steps for x in s]
            j = 0
            for k, x in enumerate(flat):  # The true ones must appear in order. Wrong guesses may sit between them.
                j += j < len(want) and x == want[j]
            same += j == len(want)
            if j < len(want):
                first.append(j)
            n += 1
            toks += r["tokens"][i] == true[0]["tokens"][i]
    speed = [r["speed"] for r in rows]
    print(f.name, "| replies with every true fingerprint in order:", same, "of", n, "| same tokens:", toks, "| tokens per second", round(statistics.mean(speed), 1), "+-", round(statistics.stdev(speed), 1), "against ordinary", round(statistics.mean(speed) / base, 4), "| first miss at", sorted(first)[:5])
