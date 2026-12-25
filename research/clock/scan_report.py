"""Median step time, power and real clock for each asked clock. Usage: scan_report.py <scan file> ..."""
import json
import statistics as st
import sys

for f in sys.argv[1:]:
    rows = json.load(open(f))
    for seats in sorted({r["seats"] for r in rows}):
        got = {m: [r for r in rows if r["seats"] == seats and r["MHz"] == m] for m in sorted({r["MHz"] for r in rows})}
        t = {m: st.median(r["ms"] for r in g) for m, g in got.items()}
        print(f"{f} seats {seats}: " + " | ".join(f"{m}: {t[m]:.2f} ms ({min(r['ms'] for r in g):.2f}-{max(r['ms'] for r in g):.2f}) {st.median(r['W'] for r in g):.0f} W real {st.median(r['real MHz'] for r in g):.0f}" for m, g in got.items()),
              *(f"| gain over {m}: {(1 - min(t.values()) / t[m]) * 100:.1f}%" for m in (600, 795) if m in t))
