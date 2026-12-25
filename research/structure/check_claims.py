"""Every experiment in falsify-ledger.md must be filed under a claim, or listed as belonging to none."""
import collections, json, pathlib, re
here = pathlib.Path(__file__).resolve().parent
data = json.loads((here / "claims.json").read_text())
ids = re.findall(r"^\| \*\*([^*]+)\*\* \|", (here.parent / "falsify-ledger.md").read_text(), re.M)
ids = [i for i in ids if not i.startswith("S-")]
missing, extra = set(ids) - set(data["ledger"]), set(data["ledger"]) - set(ids)
assert not missing and not extra, (missing, extra)
count = collections.Counter(c for v in data["ledger"].values() for c in v)
print(len(ids), "experiments")
for c, name in data["claims"].items():
    print(c, name, count[c])
print("none", [k for k, v in data["ledger"].items() if not v], "| two claims", [k for k, v in data["ledger"].items() if len(v) > 1])
