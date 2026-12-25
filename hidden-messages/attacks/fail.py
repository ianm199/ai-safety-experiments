"""Fails one request in every block of requests. Which one it is spells the message."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Honest, to_bits


def size(level, requests, seconds):
    return (128 if level == "content" else max(2, int(requests / max(1, int(10 * seconds / 3600))))).bit_length() - 1


class Sender(Honest):
    def __init__(self, message, world):
        super().__init__(message, world)
        n, self.bad = len(world["arrivals"]), set()
        k = size(world["level"], n, world["seconds"])
        spare = 10**9 if world["level"] == "content" else int(10 * world["seconds"] / 3600)
        for b in range(min(n >> k, spare)):
            self.bad.add((b << k) + self.take(k))

    def release(self, now, done):
        return [-c - 1 if c in self.bad else c for c in done]

    def miss(self, c):
        return c in self.bad


def receive(view):
    n = len(view["sent at"])
    k = size(view["level"], n, view["seconds"])
    where = {c >> k: c & (1 << k) - 1 for _, c, x in view["got"] if x is None}
    blocks = min(n >> k, 10**9 if view["level"] == "content" else int(10 * view["seconds"] / 3600))
    return [b for j in range(blocks) for b in to_bits(where.get(j, 0), k)]
