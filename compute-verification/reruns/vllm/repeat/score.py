"""Prints every count used in the README. Run: python3 -I repeat/score.py [folder]"""
import json
import pathlib
import sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent / "results/L4")
r, re, log = (json.loads((d / f).read_text()) for f in ("changes.json", "rerun.json", "log.json"))
n = lambda x: sum(v is not None for v in x)
for k in ("again", "mixed", "seats 32", "seats 48", "same shapes, other text"):
    print(k, sum(n(w[k]) for w in r), "of", sum(len(w[k]) for w in r), "per window", [n(w[k]) for w in r])
for k in ("swap", "rows"):
    x = [n(v) for w in r for v in w[k]]
    print(k, "that change a reply:", sum(v > 0 for v in x), "of", len(x), "replies changed", sum(x), x)
at = sorted(v for w in r for v in w["mixed"] if v is not None)
print("mixed: first differing word, median", at[len(at) // 2], "range", at[0], at[-1])
for lo, hi in ((0, 60), (60, 120), (120, 251)):
    got = [(m is not None) for w in r for m, L in zip(w["mixed"], w["lengths"]) if lo <= L < hi]
    print("mixed, replies of", lo, "to", hi - 1, "words:", sum(got), "of", len(got))
print("rerun", {k: sum(x[k] for x in re) for k in re[0]}, "windows", len(re), "fingerprints", sum(len(s[3]) for x in log for s in x))
