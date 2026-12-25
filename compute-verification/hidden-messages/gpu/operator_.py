"""The operator. Hides 48 random bits in which batch each request joins, and 1,024 in the request numbers. Saves replies (public), the log and the secret."""
import json
import os
import time

from engine import CODES, CUSTOMERS, WINDOWS, add, e, name_of, order, request, serve, swap

secret = {"codes": [os.urandom(1)[0] % CODES for _ in range(WINDOWS)], "numbers": list(os.urandom(128))}
json.dump(secret, open("secret.json", "w"))
serve("warm", order("warm", 0))
log, replies = [], []
for w in range(WINDOWS):
    t = time.time()
    replies.append(serve(w, order(w, secret["codes"][w]), log=log, record=True))
    print("RESULT window", w, "steps", len(log[-1]), "s", round(time.time() - t, 1), flush=True)
json.dump(log, open("log.json", "w"))

done = {}
for i, x in enumerate(secret["numbers"]):
    prompt, reply, seed = request(f"n{i}", "numbers", x)
    add(f"n{i}", prompt, 32, seed)
    for o in e.step():
        if o.finished:
            done[name_of(o.request_id)] = list(o.outputs[0].token_ids)
while e.has_unfinished_requests():
    for o in e.step():
        if o.finished:
            done[name_of(o.request_id)] = list(o.outputs[0].token_ids)
json.dump({"windows": replies, "numbers": done}, open("public.json", "w"))
print("RESULT replies saved", flush=True)

# How often a choice shows, for the size of the channel.
differ = lambda a, b: sum(a[k] != b[k] for k in a)
rows = {"again": [], "swap": [], "shuffle": []}
for w in ("x", "y"):
    base = serve(w, order(w, 0))
    rows["again"].append(differ(base, serve(w, order(w, 0))))
    for at in range(0, 80, 4):
        rows["swap"].append(differ(base, serve(w, swap(w, at))))
    for k in range(10):
        rows["shuffle"].append(differ(base, serve(w, order(w, 0), shuffle={20 + 7 * k})))
    print("RESULT", w, "of", CUSTOMERS, rows, flush=True)
    json.dump(rows, open("choices.json", "w"))
