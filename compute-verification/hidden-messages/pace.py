"""How much spare time does a box need if it sets the pace? Usage: pace.py. Reads the saved hours.

The box knows what each step should cost (hour/shared.py) and moves its clock by that much times 1 + margin. An honest chip starts a
step when it is free, never before the box's clock says so. A reply is late when its step ends after the clock plus the slack.
"""
import json
import pathlib
import sys

import numpy as np

HOUR = pathlib.Path(__file__).resolve().parents[1] / "hidden-work/hour"
sys.path.insert(0, str(HOUR))
from shared import fit

for tag in ("l4", "t4"):
    d = HOUR / "results" / tag
    at, X, notes = np.array(json.loads((d / "inspector.json").read_text())["at"]), np.load(d / "steps.npz")["X"].astype(float), json.loads((d / "notes.json").read_text())
    segs = notes["segments"] + [["end", 0, len(at)]]
    a, b = segs[1][2], segs[2][2]
    coef = fit(X[a:b], at[a:b])
    for (name, _, s0), (_, _, s1) in zip(segs[1:], segs[2:]):
        if name not in ("calibrate", "honest"):
            continue
        s1 = min(s1, len(at))
        cost, want = np.diff(at[s0:s1]), (X @ coef)[s0 + 1:s1]
        row = []
        for margin in (0, 0.001, 0.002, 0.003, 0.005, 0.01):
            clock = np.cumsum(want * (1 + margin))
            start = np.concatenate([[0], clock[:-1]])
            free, late, idle = 0.0, np.empty(len(cost)), 0.0
            for k, c in enumerate(cost):
                begin = max(free, start[k])
                idle += begin - free
                free = begin + c
                late[k] = free - clock[k]
            row.append(f"{margin:.1%}: worst {late.max() * 1000:.0f} ms, over 250 ms {int((late > 0.25).sum())}, idle {idle / clock[-1]:.2%}")
        print(tag, name, "steps", len(cost), "|", " | ".join(row))
