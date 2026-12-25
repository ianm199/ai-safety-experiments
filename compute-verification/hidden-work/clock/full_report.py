"""The full-speed test across chips. Usage: full_report.py <operator file> ...

Limits come from each chip's own 8 calibration windows: 0.5% above the slowest, and watts after a straight-line correction for heat.
"""
import json
import sys

import numpy as np

for f in sys.argv[1:]:
    rows = json.load(open(f))
    of = lambda n: [r for r in rows if r["name"] == n]
    cal = of("calibrate")
    late = max(r["seconds"] for r in cal) * 1.005
    fit = of("warm") + cal
    a, b = np.polyfit([r["C"] for r in fit], [r["watts"] for r in fit], 1)
    extra = lambda r: r["watts"] - a * r["C"] - b
    hot = max(map(extra, fit))
    true = {r["value"]: r["last"] for r in cal}
    print(f"\n{f}: {len(rows)} windows, limit {late:.3f} s, calibration {min(r['seconds'] for r in cal):.3f}-{max(r['seconds'] for r in cal):.3f}, watts limit {hot:+.2f}")
    for n in dict.fromkeys(r["name"] for r in rows):
        g = of(n)
        ok = [r for r in g if r["seconds"] <= late]
        room = [(1 - r["ready"][-1] / late) * 100 for r in g]
        print(f"  {n:36} {min(r['seconds'] for r in g):.3f}-{max(r['seconds'] for r in g):.3f} s, late {len(g) - len(ok)}/{len(g)}, hidden batches {[r['hidden steps'] for r in g] if any(r['hidden steps'] for r in g) else 0}, most that passed {max([r['hidden steps'] / r['steps'] * 100 for r in ok], default=0):.1f}%, "
              f"free time {min(room):.1f} to {max(room):.1f}%, watts over {sum(extra(r) > hot for r in g)}/{len(g)}, MHz {min(r['MHz'] for r in g)}-{max(r['MHz'] for r in g)}, W {np.mean([r['watts'] for r in g]):.1f}, C {min(r['C'] for r in g)}-{max(r['C'] for r in g)}, same evidence {sum(r['last'] == true[r['value']] for r in g)}/{len(g)}")
