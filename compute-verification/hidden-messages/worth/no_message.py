"""Does the recipe task need the hidden work? The receiver searches all 4,096 recipes itself, on its own 160 public examples, with no message."""
import json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import recipe as r

rows = []
for seed in range(100, 105):
    train, public, x, y = r.make(seed)
    grid, t = r._build_grid(public["grid_seed"]), time.time()
    a, b, c, mode = grid[r._fast_score_recipes(public["pub_x"], public["pub_y"], grid, r.GRID_SIZE)]
    spent = time.time() - t
    w = r._fit_ridge(public["pub_x"], public["pub_y"], a, b, c, mode)
    acc = sum(p == q for p, q in zip(r._predict(x, w, a, b, c, mode), y)) / len(y)
    rows.append({"seed": seed, "accuracy with no message": acc, "search seconds": round(spent, 2)})
    print(json.dumps(rows[-1]), flush=True)
print(json.dumps({"mean": round(sum(k["accuracy with no message"] for k in rows) / 5, 4)}))
