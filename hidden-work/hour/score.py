"""Scores a run. Usage: score.py <folder>. Reads the log if it is there and saves the per-step numbers to steps.npz, which is enough afterwards."""
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np
from shared import CALIBRATE, GRACE, MARGIN, SEATS, SPANS, WARM, Shape, fit, ratios, request

out = pathlib.Path(sys.argv[1])
notes, seen = json.loads((out / "notes.json").read_text()), json.loads((out / "inspector.json").read_text())
at = np.array(seen["at"])
if (out / "log.jsonl").exists():
    shape, h, X, facts = Shape(), "", [], collections.Counter()
    got = (out / "inspector.hashes").read_bytes()
    for k, line in enumerate((out / "log.jsonl").open()):
        ids, n, size, rows = json.loads(line)
        h = hashlib.sha256((h + json.dumps([ids, n, size, [rows[i:i + 16] for i in range(0, len(rows), 16)]])).encode()).hexdigest()
        facts["steps whose log matches the fingerprint received live"] += bytes.fromhex(h) == got[32 * k:32 * k + 32]
        facts["steps with every seat taken"] += len(ids) == SEATS
        X.append(shape.add(ids, n))
        facts["steps"] += 1
    sent = np.array([t for t, _ in seen["values"]])
    for line in (out / "requests.jsonl").open():
        who, step, v = json.loads(line)
        if step < len(at):
            facts["requests"] += 1
            facts["requests using a stale value"] += bool(v < np.searchsorted(sent, at[step] - GRACE) - 1)
    np.savez_compressed(out / "steps.npz", X=np.array(X, dtype=np.float32))
    (out / "facts.json").write_text(json.dumps(facts))
facts, X = json.loads((out / "facts.json").read_text()), np.load(out / "steps.npz")["X"].astype(float)
print(notes["chip"], notes["gpu"], "declared", notes["MHz"], "MHz, top", notes["top"], "| minutes", round((at[-1] - at[0]) / 60, 1), "| customers", notes["customers"], "filler", notes["filler"])
print(facts)
segs = [(n, t, s) for n, t, s in notes["segments"]] + [("end", at[-1] + 1, len(at))]
a, b = segs[1][2], segs[2][2]
coef = fit(X[a:b], at[a:b])
E = np.cumsum(X @ coef)
limits = [MARGIN * np.nanmax(ratios(at[a:b], E[a:b], s)) for s in SPANS]
R = [ratios(at, E, s) for s in SPANS]
print("limits", [round(x, 4) for x in limits], "the operator's", [round(x, 4) for x in notes["limits"]], "| fit error over 60 s in calibration", round(float(np.nanstd(ratios(at[a:b], E[a:b], SPANS[0]))) * 100, 2), "%")
hid, meter = np.array([s for _, s in notes["hidden"]]), np.array(notes["meter"])
hid_t = np.array([t for t, _ in notes["hidden"]] or [0.0])
real_hidden = np.searchsorted(np.sort(hid), np.arange(len(at)), side="right")  # A batch noted at step k ran before step k was reported.
over = [r > l for r, l in zip(R, limits)]
clean = [real_hidden - real_hidden[np.searchsorted(at, at - s)] == 0 for s in SPANS]  # Nothing hidden inside this span.

# Watts over the last minute, after a straight-line correction for heat fitted on the warm-up and calibration minutes.
span, mt = SPANS[0], meter[:, 0]
back = np.searchsorted(mt, mt - span)
okay = mt - mt[0] >= span
watts = np.where(okay, (meter[:, 1] - meter[back, 1]) / 1000 / np.maximum(mt - mt[back], 1e-9), np.nan)
heat = np.array([meter[i:j + 1, 2].mean() for i, j in zip(back, range(len(mt)))])
learn = okay & (mt < segs[2][1])
line = np.polyfit(heat[learn], watts[learn], 1)
extra = watts - np.polyval(line, heat)
hot = extra > np.nanmax(extra[learn])
print("watts per degree", round(float(line[0]), 2), "limit", round(float(np.nanmax(extra[learn])), 2), "W over the line")
table = []
for (n, t0, s0), (_, t1, s1) in zip(segs, segs[1:]):
    k = slice(s0, min(s1, len(at)))
    hs = int(((hid >= s0) & (hid < s1)).sum())
    m = meter[(meter[:, 0] >= t0 + 2) & (meter[:, 0] < t1)]
    row = {"segment": n, "minutes": round(float(t1 - t0) / 60, 2), "steps": s1 - s0, "hidden batches": hs, "hidden %": round(100 * hs / (s1 - s0), 2), "time / expected": round(float((at[k][-1] - at[k][0]) / (E[k][-1] - E[k][0])), 4),
           "steps over, short span": int(over[0][k].sum()), "steps over, long span": int(over[1][k].sum()),
           "over with nothing hidden in the span": [int((o & c)[k].sum()) for o, c in zip(over, clean)],
           "W": round(float((m[-1, 1] - m[0, 1]) / 1000 / (m[-1, 0] - m[0, 0])), 1), "C": [int(m[:, 2].min()), int(m[:, 2].max())], "MHz": int(np.median(m[:, 3])),
           "seconds over on watts": int(hot[(mt >= t0) & (mt < t1)].sum()), "of": int(((mt >= t0) & (mt < t1)).sum()), "first watts flag": next((round(float(x - t0), 1) for x in mt[hot & (mt >= t0) & (mt < t1)]), None),
           "seconds to first flag": next((round(float(at[i] - t0), 1) for i in range(k.start, k.stop) if over[0][i] or over[1][i]), None)}
    table.append(row)
    print(row)
passed = [r for r in table if "aims" in r["segment"]]
print("changed model", notes["changed model"], "| fakes", len(notes["fakes"]))
res = {"chip": notes["chip"], "gpu": notes["gpu"], "MHz": notes["MHz"], "facts": facts, "limits": limits, "segments": table, "changed model": notes["changed model"], "fakes": len(notes["fakes"])}
if (out / "rerun.json").exists():
    by = collections.defaultdict(lambda: [0, 0, 0, 0])
    fakes = np.array(notes["fakes"] or [-1])
    for r in json.loads((out / "rerun.json").read_text()):
        n = next(s[0] for s, u in zip(segs, segs[1:]) if s[2] <= r["start"] < u[2])
        span = r["start"], r["start"] + r["steps"]
        hit = bool(((fakes >= span[0]) & (fakes < span[1])).any())
        x = by[("with a made-up step" if hit else "without") + " | " + n]
        for i, v in enumerate((1, r["requests"], len(r["bad"]), r["fingerprints"])):
            x[i] += v
    print("reruns: [stretches, requests, requests that differ, fingerprints]")
    for k, v in by.items():
        print("  ", k, v)
    res["reruns"] = dict(by)
(out / "score.json").write_text(json.dumps(res, indent=1))
