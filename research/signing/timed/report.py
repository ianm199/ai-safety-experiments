"""Print what the timed runs show. Usage: report.py [results-dir]"""
import json
import pathlib
import statistics as st
import sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent / "results")
runs = {w: json.loads((d / f"{w}.json").read_text()) for w in ("first", "rerun", "changed") if (d / f"{w}.json").exists()}
f = runs["first"]
print("chip", f["gpu"], "| live memory", round(f["kv_bytes"] / 1e9, 2), "GB | fill", round(f["fill_seconds"], 1), "s")
for kind in ("plain", "memory"):
    for c in ("step", "work", "busy", "idle"):
        v = [r[c] * 1e3 for r in f[kind]]
        print(f"{kind:7}{c:5} ms  min {min(v):7.1f}  median {st.median(v):7.1f}  max {max(v):7.1f}")
    for w in ("rerun", "changed"):
        if w in runs:
            print(kind, w, "same answers:", sum(a["answer"] == b["answer"] for a, b in zip(f[kind], runs[w][kind], strict=True)), "of", len(f[kind]))
slow = max(r["busy"] for r in f["memory"])
if "mirror" in f:
    m = f["mirror"]
    rate = sum(r["bytes"] for r in m) / sum(r["step"] for r in m)
    ok = [r["ok"] for r in m if "ok" in r]
    print("copy out", round(f["copy_out"], 2), "s, in", round(f["copy_in"], 2), "s | copy right at start", f["spare_ok_at_start"])
    print("updated copy right", sum(ok), "of", len(ok), "| damaged copy accepted", f["stale_helper_ok"])
    print("new memory per step", m[0]["bytes"] / 1e6, "MB, step", round(st.median(r["step"] for r in m) * 1e3, 1), "ms, gather", round(st.median(r["gather"] for r in m) * 1e3, 1), "ms, rate", round(rate * 8 / 1e9, 3), "Gbit/s")
for g in (10, 100, 400):
    print(f"send all of it at {g} Gbit/s: {f['kv_bytes'] * 8 / g / 1e9:.3f} s, {f['kv_bytes'] * 8 / g / 1e9 / slow:.2f} times the slowest honest answer")
