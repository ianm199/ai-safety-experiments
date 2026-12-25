"""Prints what extra requests in a batch cost. Usage: seats_report.py <file> ..."""
import json
import sys

import numpy as np

LIMITS = {"1 minute": 0.71, "5 minutes": 0.51}  # Percent over the expected time, from the L4 hour.
for f in sys.argv[1:]:
    d = json.load(open(f))
    print(f, d["chip"], d["gpu"], d["MHz"], "MHz", d["graphs"], "graphs")
    got = {}
    for base in sorted({x["base"] for x in d["rows"]}):
        rows = [x for x in d["rows"] if x["base"] == base]
        for turn in sorted({x["turn"] for x in rows}):
            mine = [x for x in rows if x["turn"] == turn]
            honest = [x for x in mine if not x["extra"]]
            t, m = [x["at"] for x in honest], [x["ms"] for x in honest]
            for x in mine:
                if x["extra"]:
                    got.setdefault((base, x["greedy"], x["extra"]), []).append((100 * (x["ms"] / np.interp(x["at"], t, m) - 1), x["size"], x["W"]))
            for i in range(1, len(honest) - 1):  # Honest blocks judged the same way, as a check on the noise.
                got.setdefault((base, False, 0), []).append((100 * (m[i] / np.interp(t[i], [t[i - 1], t[i + 1]], [m[i - 1], m[i + 1]]) - 1), honest[i]["size"], honest[i]["W"]))
        print("honest", base, "seats: ms", round(float(np.mean([x["ms"] for x in rows if not x["extra"]])), 3))
    print("base greedy extra  extra%  time%  +-  padded  W")
    for (b, g, k), v in sorted(got.items()):
        a = np.array(v, dtype=float)
        print(f"{b:4} {g!s:5} {k:3}  {100 * k / b:5.1f}  {np.median(a[:, 0]):6.2f} {a[:, 0].std(ddof=1) / len(a) ** 0.5 * 1.25:5.2f}  {int(a[0, 1]):4}  {a[:, 2].mean():.1f}  n={len(a)}")
print("limits", LIMITS)
