"""Fills page.html with the chart from hidden-messages/results/T4/result.json and writes index.html. Run: python3 -I writeups/exact-rerun/build.py"""
import json
import pathlib
from collections import Counter

here = pathlib.Path(__file__).resolve().parent
r = json.loads((here.parents[1] / "hidden-messages/results/T4/result.json").read_text())
LOW, HIGH = 70, 96
at = lambda v: round(100 * (v - LOW) / (HIGH - LOW), 2)
rows, nums = "", ""
for w, (same, true) in enumerate(zip(r["matches"], r["secret"]["codes"]), 1):
    wrong = [v for k, v in enumerate(same) if k != true]
    dots = ""
    for v, n in sorted(Counter(wrong).items()):  # Plans with equal counts sit side by side, a little apart.
        dots += "".join(f'<i style="left:calc({at(v)}% + {(k - (n - 1) / 2) * 5}px)" title="{v} of 96"></i>' for k in range(n))
    rows += f'<div class="r"><span>Window {w}</span><div class="t">{dots}<b style="left:{at(same[true])}%" title="{same[true]} of 96, the true plan"></b></div></div>'
    nums += f'<tr><td>{w}</td><td class="n">{same[true]}</td><td class="n">{min(wrong)}</td><td class="n">{max(wrong)}</td></tr>'
rows += '<div class="r ax"><span></span><div class="t">' + "".join(f'<span style="left:{at(v)}%">{v}</span>' for v in (70, 75, 80, 85, 90, 96)) + "</div></div>"
(here / "index.html").write_text((here / "page.html").read_text().replace("{{ROWS}}", rows).replace("{{NUMS}}", nums))
