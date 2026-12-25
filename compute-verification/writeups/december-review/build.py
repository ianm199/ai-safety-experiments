"""Builds index.html from LEDGER.md and page.html. Usage: build.py"""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
GROUPS = [
    ("Is the reply correct?", "E3 E4 U4 U4b U6a W3-1 W3-4 W4-1 W4-WebGPU Arena-3 D1 B1-1 B1-2/3/4 B1-5 S-1 S-2 S-3 S-4 S-5 S-11 S-12 S-13 S-14 S-15 S-40 S-46"),
    ("Was it computed on time?", "S-6 S-7 S-8 S-9 S-10"),
    ("Did the chip do hidden work?", "E1 E1b U2 U3 U5 W3-2a W3-2b W3-2c W4-2b Arena-1 Arena-2 D4 S-16 S-17 S-18 S-19 S-20 S-21 S-22 S-23 S-24 S-25 S-26 S-27 S-28 S-29 S-30 S-31 S-32 S-33 S-34 S-35 S-36 S-37 S-38 S-41 S-42 S-43 S-44 S-47 S-48 S-49 S-50 S-51 S-52 S-53 S-54 S-55 S-56 S-57 S-58 S-59 S-60"),
    ("Is the use allowed?", "E2 W4-2a D5"),
    ("Which chips, and how many?", "U1 U6b W3-3 D3"),
    ("Is it the named model?", "S-39 S-45"),
    ("Is every reply logged?", ""),
    ("Setup and speed work", "P0 D2"),
]
OVERTURNED = {"W3-1", "W4-1", "D1", "B1-2/3/4", "B1-5"}
ledger = {}
for line in (HERE.parents[1] / "LEDGER.md").read_text().splitlines():
    if re.match(r"\| \*\*[A-Z]", line):
        c = line.split(" | ")
        status = next(x for x in c if re.match(r"\*\*`", x.strip())).lower()
        verdict = "open" if "inconclusive" in status else "part" if "split" in status else "no" if "refuted" in status else "yes"
        ledger[re.sub(r"[*| ]", "", c[0]).replace("Arena", "Arena-")] = [re.sub(r"[`*$]", "", c[1]), "over" if re.sub(r"[*| ]", "", c[0]) in OVERTURNED else verdict]
# The page covers 11 to 22 December, which ends at S-60.
ledger = {k: v for k, v in ledger.items() if not (k.startswith("S-") and int(k[2:]) > 60)}
used = [i for _, ids in GROUPS for i in ids.split()]
assert sorted(used) == sorted(ledger), set(used) ^ set(ledger)
data = [[name, [[i, *ledger[i]] for i in ids.split()]] for name, ids in GROUPS]
count = {v: sum(x[1] == v for x in ledger.values()) for v in ("yes", "over", "part", "open", "no")}
print(len(ledger), count)
(HERE / "index.html").write_text((HERE / "page.html").read_text().replace("/*DATA*/[]", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
