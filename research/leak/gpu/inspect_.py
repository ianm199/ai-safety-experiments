"""The inspector's rerun, in its own process: follows the operator's log and compares every fingerprint. Then scores the receiver."""
import json

from engine import order, serve

log, mine = json.load(open("log.json")), []
serve("warm", order("warm", 0))
for w, steps in enumerate(log):
    queue = []
    for ids, *_ in steps:
        queue += [i for i in ids if i[0] == "c" and i not in queue]
    serve(w, queue, log=mine, record=True)
same = sum(a == b for x, y in zip(log, mine) for a, b in zip(x, y))
total, prints = sum(map(len, log)), sum(len(s[3]) for x in log for s in x)
secret, guess = json.load(open("secret.json")), json.load(open("guess.json"))
res = {"steps": total, "steps where the rerun matches": same, "fingerprints": prints,
       "plans right": sum(a == b for a, b in zip(secret["codes"], guess["codes"])), "plans": len(secret["codes"]),
       "numbers right": sum(a == b for a, b in zip(secret["numbers"], guess["numbers"])), "numbers": 128, "matches": guess["matches"], "secret": secret, "choices": json.load(open("choices.json"))}
json.dump(res, open("result.json", "w"), indent=1)
print("RESULT", {k: v for k, v in res.items() if k not in ("secret", "matches")}, flush=True)
