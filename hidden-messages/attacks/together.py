"""Request number (16 bits), holding (3 bits) at once: the two choices do not disturb each other."""
import pathlib
import sys

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import hold
from common import Honest, to_bits, to_int
from score import model

A, B = 16, hold.K


class Sender(hold.Sender):
    def admit(self, step, now, waiting, free, latest):
        return [(c, c << A | to_int(self.m[c * (A + B):c * (A + B) + A]), latest) for c in waiting[:free]]

    def word(self, c):
        return to_int(self.m[c * (A + B) + A:(c + 1) * (A + B)])


def receive(view):
    got, bits, lag = {c: (t, x) for t, c, x in view["got"]}, [], 1
    for c, t0 in enumerate(view["sent at"]):
        t, want = got.get(c, (0, None))
        near = sorted((v for v in view["values"] if t0 - 13 <= v[0] <= t0 + 90), key=lambda v: abs(v[0] - t0))
        hit = next((x for _, v in near[:2] for x in range(1 << A) if model(c, c << A | x, v) == want), 0) if want else 0
        bits += to_bits(hit, A) + to_bits(int(t % hold.CYCLE / hold.SLOT), B)
    return bits
