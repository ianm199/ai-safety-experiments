"""What the inspector can tell from arrival times and from watts. Usage: speed_report.py <operator file> [another chip's operator file]

Every limit comes from the 8 calibration windows. Timing tests: too late, too early, and three comparisons of the step times.
"""
import collections
import json
import sys

import numpy as np


def load(f):
    rows, seen = json.load(open(f)), json.load(open(f + ".inspector"))
    for r, s in zip(rows, seen):
        r["d"] = np.diff([0, *s["at"]])
    return rows


rows = load(sys.argv[1])
cal = [r for r in rows if r["name"] == "calibrate"]
C = np.array([r["d"] for r in cal])
typical = np.median(C, 0)
tests = {
    "total": lambda d: d.sum(),
    "drift from the usual pace": lambda d: abs(np.cumsum(d) - np.cumsum(typical) * d.sum() / typical.sum()).max(),
    "step to step noise": lambda d: np.median(abs(d - typical)),
    "largest single gap": lambda d: abs(d - typical).max(),
}
limits = {}
for n, t in tests.items():
    v = [t(d) for d in C]
    limits[n] = (min(v) * 0.995, max(v) * 1.005) if n == "total" else (0, max(v) * 1.5)
true = {r["value"]: r["last"] for r in cal}
W = [r["watts"] for r in cal]
print("calibration: seconds", round(min(C.sum(1)), 3), round(max(C.sum(1)), 3), "watts", min(W), max(W))
print("limits", {k: tuple(round(float(x), 4) for x in v) for k, v in limits.items()})
groups = collections.defaultdict(list)
for r in rows:
    groups[r["name"]].append(r)
for n, g in groups.items():
    s = [r["d"].sum() for r in g]
    print(f"\n{n}: n={len(g)} seconds {min(s):.3f}-{max(s):.3f} watts {min(r['watts'] for r in g)}-{max(r['watts'] for r in g)} MHz {min(r['MHz'] for r in g)}-{max(r['MHz'] for r in g)} C {min(r['C'] for r in g)}-{max(r['C'] for r in g)}"
          f" hidden steps {min(r['hidden steps'] for r in g)}-{max(r['hidden steps'] for r in g)} same evidence {sum(r['last'] == true[r['value']] for r in g)}/{len(g)}")
    print("   flagged:", {k: f"{sum(not limits[k][0] <= t(r['d']) <= limits[k][1] for r in g)}/{len(g)}" for k, t in tests.items()}, "over the highest calibration watts:", f"{sum(r['watts'] > max(W) for r in g)}/{len(g)}")
if len(sys.argv) > 2:
    other = [r["watts"] for r in json.load(open(sys.argv[2])) if r["name"] == "calibrate"]
    print("\nthe other chip's highest calibration watts:", max(other), {n: f"{sum(r['watts'] > max(other) for r in g)}/{len(g)} over" for n, g in groups.items()})

# The same power check, allowing for how hot the chip is.
fit = [r for r in rows if r["name"] in ("warm", "calibrate")]
a, b = np.polyfit([r["C"] for r in fit], [r["watts"] for r in fit], 1)
extra = lambda r: r["watts"] - (a * r["C"] + b)
limit = max(map(extra, fit))
print(f"\nwatts after allowing for heat ({a:.2f} W per degree), limit {limit:+.2f}:", {n: f"{min(map(extra, g)):+.2f} to {max(map(extra, g)):+.2f}, {sum(extra(r) > limit for r in g)}/{len(g)} over" for n, g in groups.items()})
