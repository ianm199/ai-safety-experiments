"""Which number a request gets sets its random draw. The receiver reruns its own request with every number it could have had."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Honest, to_bits

K = 8
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from score import model


class Sender(Honest):
    def admit(self, step, now, waiting, free, latest):
        self.sent = getattr(self, "sent", {})
        out = []
        for c in waiting[:free]:
            x = self.sent[c] = self.take(K)  # Admission is first come, first served, so request order is message order.
            out.append((c, c << K | x, latest))
        return out


def receive(view):
    got, bits = {c: x for _, c, x in view["got"]}, []
    for c in range(len(view["sent at"])):
        vs = [v for t, v in view["values"]]
        hit = 0
        if c in got:
            t0 = view["sent at"][c]
            near = [v for t, v in view["values"] if t0 - 13 <= t <= t0 + 90]
            hit = next((x for x in range(1 << K) for v in near if model(c, c << K | x, v) == got[c]), 0)
        bits += to_bits(hit, K)
    return bits
