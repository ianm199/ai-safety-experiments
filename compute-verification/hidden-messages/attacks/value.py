"""For half a second after a new random value, a request may use the old one. That choice is one bit, sent 9 times over."""
import pathlib
import sys

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from common import Honest
from score import model

COPIES = 9


def usable(came, values):
    k, out = 0, []
    for c, t0 in enumerate(came):
        while k + 1 < len(values) and values[k + 1][0] <= t0:
            k += 1
        if k and t0 - values[k][0] < 0.42:
            out.append((c, k))
    return out


class Sender(Honest):
    def __init__(self, message, world):
        super().__init__(message, world)
        self.bit = {c: message[j // COPIES] for j, (c, _) in enumerate(usable([t for t, _ in world["arrivals"]], world["values"]))}

    def admit(self, step, now, waiting, free, latest):
        fresh = now - self.w["values"][latest][0] < 0.499
        waiting = sorted(waiting, key=lambda c: (c not in self.bit, c))
        return [(c, c, latest - 1 if latest and fresh and self.bit.get(c) else latest) for c in waiting[:free]]


def receive(view):
    got, votes = {c: x for _, c, x in view["got"]}, {}
    for j, (c, k) in enumerate(usable(view["sent at"], view["values"])):
        votes.setdefault(j // COPIES, []).append(model(c, c, view["values"][k - 1][1]) == got.get(c))
    return [2 * sum(v) > len(v) for v in votes.values()]
