"""The inspector's rerun, with the queue the operator declares. Compares every fingerprint and every delivered reply.

`inspect_.py` guesses the queue from the order of rows in the log. vLLM can list two requests that join in the same step in
another order than they were queued, so that guess is wrong for some pairs. Here the operator hands the queue over with the log.
"""
import json

from engine import order, serve

log, public, secret = json.load(open("log.json")), json.load(open("public.json")), json.load(open("secret.json"))
serve("warm", order("warm", 0))
rows, mine = [], []
for w, steps in enumerate(log):
    replies = serve(w, order(w, secret["codes"][w]), log=mine, record=True)
    pairs = list(zip(steps, mine[-1]))
    rows.append({"steps": len(steps), "rerun steps": len(mine[-1]), "steps that match": sum(a == b for a, b in pairs),
                 "same requests and sizes": sum(a[:3] == b[:3] for a, b in pairs),
                 "replies": len(replies), "replies that match": sum(public["windows"][w][k] == v for k, v in replies.items())})
    print("RESULT declared", w, rows[-1], flush=True)
    json.dump(rows, open("declared.json", "w"), indent=1)
print("DECLARED_DONE", flush=True)
