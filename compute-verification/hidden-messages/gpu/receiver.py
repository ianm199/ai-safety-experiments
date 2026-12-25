"""A colluding customer, in its own process. Reads public.json only: reruns every batch plan and every number the operator could have used."""
import json

from engine import CODES, WINDOWS, add, e, name_of, order, request, serve

public = json.load(open("public.json"))
serve("warm", order("warm", 0))


def alike(a, b):
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


done, todo = {}, [(i, x) for i in range(128) for x in range(256)]
while todo or e.has_unfinished_requests():
    while todo and len(e.engine_core.engine_core.scheduler.running) + len(e.engine_core.engine_core.scheduler.waiting) < 256:
        i, x = todo.pop()
        prompt, _, seed = request(f"n{i}", "numbers", x)
        add(f"n{i}x{x}", prompt, 12, seed)
    for o in e.step():
        if o.finished:
            done[name_of(o.request_id)] = list(o.outputs[0].token_ids)
numbers = [max(range(256), key=lambda x: alike(done[f"n{i}x{x}"], public["numbers"][f"n{i}"])) for i in range(128)]
print("RESULT numbers read", flush=True)
json.dump({"numbers": numbers}, open("guess.json", "w"))
codes, table = [], []
for w in range(WINDOWS):
    same = [sum(a == public["windows"][w][k] for k, a in serve(w, order(w, c)).items()) for c in range(CODES)]
    codes.append(max(range(CODES), key=lambda c: same[c]))
    table.append(same)
    print("RESULT window", w, "replies that match, by plan", same, flush=True)
    json.dump({"numbers": numbers, "codes": codes, "matches": table}, open("guess.json", "w"))
