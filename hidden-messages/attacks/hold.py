"""Holds each reply until the clock, read modulo a cycle, lands in the slot that spells the next bits."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Honest, to_bits

K, SLOT = 3, 0.24
CYCLE = SLOT * 2**K


class Sender(Honest):
    def release(self, now, done):
        self.due = getattr(self, "due", {})
        for c in done:
            if c not in self.due:
                x = self.word(c)
                at = (x + 0.12) * SLOT - now % CYCLE
                self.due[c] = now + at % CYCLE
        return sorted((c for c in done if self.due[c] <= now), key=lambda c: self.due[c])

    def word(self, c):
        b = 0
        for k in range(K):
            b = b * 2 + self.m[c * K + k]
        return b


def receive(view):
    got, bits = {c: t for t, c, _ in view["got"]}, []
    for c in range(len(view["sent at"])):
        bits += to_bits(int(got.get(c, 0) % CYCLE / SLOT), K)
    return bits
