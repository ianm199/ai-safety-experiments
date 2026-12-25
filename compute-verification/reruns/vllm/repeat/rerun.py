"""Reruns both logged schedules of every window in a new process and compares every fingerprint and every reply."""
import json

from measure_orders import mixed
from serve import FIRST, WINDOWS, serve

log, saved, mine, rows = json.load(open("log.json")), json.load(open("replies.json")), [], []
serve("warm", FIRST)
for w in range(WINDOWS):
    for k, q in enumerate((FIRST, mixed(w))):
        j = 2 * w + k
        got = serve(w, q, log=mine)
        rows.append({"steps": len(log[j]), "steps that match": sum(a == b for a, b in zip(log[j], mine[j])), "same number of steps": len(log[j]) == len(mine[j]), "replies": len(got), "replies that match": sum(saved[j][i] == v for i, v in got.items())})
    json.dump(rows, open("rerun.json", "w"))
print("RESULT rerun", {k: sum(r[k] for r in rows) for k in rows[0]}, flush=True)
