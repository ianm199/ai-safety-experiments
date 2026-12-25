"""How often does an honest reply change when only the schedule changes?"""
import json
import time

from measure_orders import mixed
from serve import FIRST, WINDOWS, serve


def swapped(at):
    q = list(FIRST)
    q[at], q[at + 1] = q[at + 1], q[at]
    return q


def compare(a, b, keep):
    """For each kept request: the first word that differs, or None."""
    return [next((k for k, (x, y) in enumerate(zip(a[i], b[i])) if x != y), None) for i in keep]


serve("warm", FIRST)
out, logs, saved = [], [], []
for w in range(WINDOWS):
    t, half = time.time(), FIRST[1::2]
    base = serve(w, FIRST, log=logs)
    other_order = serve(w, mixed(w), log=logs)
    saved += [base, other_order]
    row = {"window": w, "lengths": [len(base[i]) for i in FIRST], "again": compare(base, serve(w, FIRST), FIRST), "mixed": compare(base, other_order, FIRST)}
    row["swap"] = [compare(base, serve(w, swapped(at)), FIRST) for at in range(2, 80, 20)]
    row["rows"] = [compare(base, serve(w, FIRST, shuffle={at}), FIRST) for at in (20, 60)]
    for seats in (32, 48):
        row[f"seats {seats}"] = compare(base, serve(w, FIRST, seats=seats), FIRST)
    row["same shapes, other text"] = compare(base, serve(w, FIRST, others=set(FIRST[::2])), half)
    out.append(row)
    n = lambda x: sum(v is not None for v in x)
    print("RESULT window", w, {k: ([n(x) for x in v] if isinstance(v[0], list) else n(v)) for k, v in row.items() if k not in ("window", "lengths")}, "s", round(time.time() - t, 1), flush=True)
    json.dump(out, open("changes.json", "w"))
json.dump(logs, open("log.json", "w"))
json.dump(saved, open("replies.json", "w"))
