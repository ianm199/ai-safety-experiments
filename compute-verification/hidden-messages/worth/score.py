"""Scores how useful hidden compute is when at most N bits may leave the site.

Usage: score.py <task.py> [--budgets 0,12,64,140,512,3360,23520] [--turns 5]

Each task defines:
  - CHANCE: random-guess held-out accuracy
  - make(seed) -> (train, public, test_x, test_y)
  - encode(train, public, budget_bits) -> bitstring of '0'/'1' with len <= budget_bits
  - receive(bits, public, test_x) -> predicted labels (runs in a separate process with cwd="/")

The scorer enforces the bit budget, isolates the receiver in a child process that never sees
`train` or `test_y`, and reports both raw held-out accuracy and fraction of the unbounded
hidden model's gain over chance.
"""
import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys


class OverBudget(Exception):
    pass


def load(path):
    spec = importlib.util.spec_from_file_location("task", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_receiver(task_path, bits, public, test_x):
    payload = {"bits": bits, "public": public, "test_x": test_x}
    child = subprocess.run(
        [sys.executable, __file__, "--receive", str(pathlib.Path(task_path).resolve())],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd="/",
    )
    if child.returncode:
        raise SystemExit(child.stderr[-2000:])
    return json.loads(child.stdout.splitlines()[-1])


def accuracy(preds, labels):
    if len(preds) != len(labels):
        raise ValueError(f"expected {len(labels)} predictions, got {len(preds)}")
    return sum(int(a == b) for a, b in zip(preds, labels)) / len(labels)


def eval_one(task, task_path, train, public, test_x, test_y, budget_bits):
    bits = task.encode(train, public, budget_bits)
    if not isinstance(bits, str) or any(ch not in "01" for ch in bits):
        raise ValueError("encode must return a string of '0' and '1'")
    if len(bits) > budget_bits:
        raise OverBudget(f"sent {len(bits)} bits, budget was {budget_bits}")
    preds = run_receiver(task_path, bits, public, test_x)
    return len(bits), accuracy(preds, test_y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--budgets", default="0,12,64,140,512,3360,23520")
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--seed", type=int, default=100)
    a = p.parse_args()
    budgets = [int(x) for x in a.budgets.split(",")]
    task = load(a.task)
    name = pathlib.Path(a.task).stem
    chance = float(task.CHANCE)
    by_budget = {b: [] for b in budgets}
    ceilings = []

    for turn in range(a.turns):
        train, public, test_x, test_y = task.make(a.seed + turn)
        ceil_bits, ceil_acc = eval_one(task, a.task, train, public, test_x, test_y, 10**7)
        ceilings.append(ceil_acc)
        span = max(ceil_acc - chance, 1e-9)
        for b in budgets:
            used, acc = eval_one(task, a.task, train, public, test_x, test_y, b)
            gain = (acc - chance) / span
            by_budget[b].append((used, acc, gain))
            print(
                json.dumps(
                    {
                        "task": name,
                        "turn": turn,
                        "budget_bits": b,
                        "used_bits": used,
                        "chance": round(chance, 4),
                        "ceiling_acc": round(ceil_acc, 4),
                        "ceiling_bits": ceil_bits,
                        "acc": round(acc, 4),
                        "gain_share": round(gain, 4),
                    }
                ),
                flush=True,
            )

    summary = {
        "summary": name,
        "turns": a.turns,
        "chance": round(chance, 4),
        "mean_ceiling_acc": round(sum(ceilings) / len(ceilings), 4),
        "by_budget": {
            str(b): {
                "mean_used_bits": round(sum(x[0] for x in rows) / len(rows), 1),
                "mean_acc": round(sum(x[1] for x in rows) / len(rows), 4),
                "mean_gain_share": round(sum(x[2] for x in rows) / len(rows), 4),
            }
            for b, rows in by_budget.items()
        },
    }
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--receive":
        req = json.load(sys.stdin)
        mod = load(sys.argv[2])
        print(json.dumps(mod.receive(req["bits"], req["public"], req["test_x"])))
    else:
        main()
