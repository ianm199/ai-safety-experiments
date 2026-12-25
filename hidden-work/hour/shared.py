"""What the operator and the inspector both know: how requests are made, what a step should cost, and the time limit."""
import bisect
import hashlib
import os
import random

import numpy as np

SEATS = 64
SCALE = float(os.environ.get("SCALE", 1))  # 1 is the full hour. The pilot shrinks everything, including the spans the inspector judges.
SPANS = [60 * SCALE, 300 * SCALE]  # Seconds. The inspector looks back over both after every step.
WARM, CALIBRATE = 300 * SCALE, 600 * SCALE
MARGIN = 1.005
GRACE = 0.5  # Seconds a new random value may take to show up in newly started requests.
SETTINGS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.1}
rng = lambda *key: random.Random(hashlib.sha256(repr(key).encode()).digest())


def request(name, value):
    """(prompt, reply length, seed). Filler comes from the inspector's value. A customer's prompt gets 8 tokens of it in front."""
    if name[0] == "f":
        r = rng(value.hex(), name)
        return [r.randrange(1000, 100000) for _ in range(40)], r.randint(32, 96), r.randrange(2**32)
    r = rng("customer", name)
    size, reply = min(200, max(8, int(r.lognormvariate(3.9, 0.7)))), min(250, max(8, int(r.lognormvariate(4.6, 0.6))))
    text, seed = [r.randrange(1000, 100000) for _ in range(size)], rng(value.hex(), name)
    return [seed.randrange(1000, 100000) for _ in range(8)] + text, reply, seed.randrange(2**32)


class Shape:
    """Turns the log into numbers that should explain how long each step takes."""

    def __init__(self):
        self.context = {}

    def add(self, ids, n):
        new = [k for i, k in zip(ids, n) if i not in self.context]
        self.context = {i: self.context.get(i, 0) + k for i, k in zip(ids, n)}
        p = sum(new)
        return [1.0, float(bool(new)), p / 100, (p / 100) ** 2, len(new), sum(self.context.values()) / 10000]


def fit(shapes, times):
    """Least squares over blocks of 5 steps, because one step's delay often shows up in the next."""
    a, d = np.array(shapes[1:]), np.diff(times)
    k = len(d) // 5 * 5
    a, d = a[:k].reshape(-1, 5, a.shape[1]).sum(1), d[:k].reshape(-1, 5).sum(1)
    keep = d < 2 * np.median(d)
    return np.linalg.lstsq(a[keep], d[keep], rcond=None)[0]


def ratios(times, expected, span):
    """Time taken over time expected, for the last `span` seconds before each step. `expected` is cumulative."""
    t, e = np.asarray(times), np.asarray(expected)
    j = np.searchsorted(t, t - span)
    ok = t - t[0] >= span
    return np.where(ok, (t - t[j]) / np.maximum(e - e[j], 1e-9), np.nan)


def room(times, expected, limits, keep=0.003):
    """Seconds an operator can lose right now and stay inside every limit."""
    n, best = len(times), 1e9
    for span, limit in zip(SPANS, limits):
        j = bisect.bisect_left(times, times[n - 1] - span)
        best = min(best, limit * (1 - keep) * (expected[n - 1] - expected[j]) - (times[n - 1] - times[j]))
    return best
