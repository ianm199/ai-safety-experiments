"""Sends finished replies out in groups, and the order inside a group spells the message."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import math

from common import Honest, to_bits

N = 16
K = int(math.log2(math.factorial(N)))


def order(items, x):
    items, out = sorted(items), []
    for n in range(len(items), 0, -1):
        x, k = divmod(x, n)
        out.append(items.pop(k))
    return out


def number(seq):
    items, x, mul = sorted(seq), 0, 1
    for c in seq:
        k = items.index(c)
        x, mul = x + k * mul, mul * len(items)
        items.pop(k)
    return x


class Sender(Honest):
    """A group that is not full after 1.9 s goes out as it is, followed by nothing. Both sides skip it: a gap in time ends a group."""

    def release(self, now, done):
        if len(done) >= N:
            first = sorted(done, key=lambda c: self.seen.setdefault(c, now))[:N]
            return order(first, self.take(K))
        for c in done:
            self.seen.setdefault(c, now)
        if done and now - min(self.seen[c] for c in done) > 1.9:
            self.short = getattr(self, "short", 0) + 1
            return sorted(done, reverse=True)
        return []

    def __init__(self, message, world):
        super().__init__(message, world)
        self.seen = {}


def receive(view):
    groups, last, bits = [[]], 0, []
    for t, c, _ in view["got"]:
        if t - last > 0.0 and len(groups[-1]) % N == 0 and groups[-1]:
            groups.append([])
        groups[-1].append(c)
        last = t
    for g in groups:
        if len(g) == N:
            bits += to_bits(number(g), K)
    return bits
