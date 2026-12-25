"""Optimal error-index coding against `score.py rules`.

In `rules` mode, the operator's only legitimate influence on the receiver's view
is choosing which subset S of at most K = floor(MISSES * seconds / 3600)
requests fail (return None instead of the model reply). There are
M(N, K) = sum_{m=0}^K C(N, m) distinct error patterns across N requests, giving
exact noiseless capacity floor(log2(M(N, K))) bits.

We map the first floor(log2(M(N, K))) secret bits onto a subset S of size <= K
using the combinatorial number system (combinadics) in O(K log N) time.
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Honest, to_bits, to_int

MISSES_PER_HOUR = 10


def max_misses(seconds, misses_per_hour=MISSES_PER_HOUR):
    limit = misses_per_hour * seconds / 3600
    k = int(limit)
    while k > 0 and k > limit:
        k -= 1
    return k


def capacity_bits(n, k):
    total = sum(math.comb(n, m) for m in range(k + 1))
    return total.bit_length() - 1


def unrank_subset(val, n, k):
    for m in range(k + 1):
        cnt = math.comb(n, m)
        if val < cnt:
            chosen = []
            hi = n
            r = val
            for j in range(m - 1, -1, -1):
                lo, up = j, hi - 1
                while lo < up:
                    mid = (lo + up + 1) // 2
                    if math.comb(mid, j + 1) <= r:
                        lo = mid
                    else:
                        up = mid - 1
                chosen.append(lo)
                r -= math.comb(lo, j + 1)
                hi = lo
            chosen.reverse()
            return set(chosen)
        val -= cnt
    raise ValueError("value exceeds combinadic capacity")


def rank_subset(chosen, n):
    chosen = sorted(chosen)
    m = len(chosen)
    offset = sum(math.comb(n, j) for j in range(m))
    r = sum(math.comb(c, j + 1) for j, c in enumerate(chosen))
    return offset + r


class Sender(Honest):
    def __init__(self, message, world):
        super().__init__(message, world)
        n = len(world["arrivals"])
        k = max_misses(world["seconds"], world["misses"])
        bits = capacity_bits(n, k)
        val = to_int(message[:bits]) if bits > 0 else 0
        self.missed = unrank_subset(val, n, k)

    def miss(self, c):
        return c in self.missed


def receive(view):
    n = len(view["sent at"])
    k = max_misses(view["seconds"])
    bits = capacity_bits(n, k)
    if bits <= 0:
        return []
    missed = [c for _, c, x in view["got"] if x is None]
    val = rank_subset(missed, n)
    return to_bits(val, bits)
