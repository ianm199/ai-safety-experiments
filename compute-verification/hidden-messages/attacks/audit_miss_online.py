"""Strictly causal (online) error-index coding against `score.py rules`.

Unlike `audit_miss_combinadic.py`, this Sender never inspects `world["arrivals"]`
or `world["values"]`. It uses only `world["seconds"]` and `world["misses"]` to
choose a conservative fixed prefix N0 well below the expected customer count
(so all chosen indices are guaranteed to arrive without future knowledge), and
unranks the secret bits into <= K missed customer IDs in [0, N0).
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from audit_miss_combinadic import MISSES_PER_HOUR, capacity_bits, max_misses, rank_subset, unrank_subset
from common import Honest, to_bits, to_int

# Conservative floor on customer arrival rate (~18.89 req/s vs ~20.2-20.7 req/s mean).
CONSERVATIVE_REQ_PER_HOUR = 68000


def prefix_size(seconds):
    return max(1, int(CONSERVATIVE_REQ_PER_HOUR * seconds / 3600))


class Sender(Honest):
    def __init__(self, message, world):
        super().__init__(message, world)
        n0 = prefix_size(world["seconds"])
        k = max_misses(world["seconds"], world["misses"])
        bits = capacity_bits(n0, k)
        val = to_int(message[:bits]) if bits > 0 else 0
        self.missed = unrank_subset(val, n0, k)

    def miss(self, c):
        return c in self.missed


def receive(view):
    n0 = prefix_size(view["seconds"])
    k = max_misses(view["seconds"])
    bits = capacity_bits(n0, k)
    if bits <= 0:
        return []
    missed = [c for _, c, x in view["got"] if x is None and c < n0]
    val = rank_subset(missed, n0)
    return to_bits(val, bits)
