"""An honest operator, and helpers to cut a message into numbers."""


def to_int(bits):
    n = 0
    for b in bits:
        n = n * 2 + b
    return n


def to_bits(n, k):
    return [n >> (k - 1 - i) & 1 for i in range(k)]


class Honest:
    def __init__(self, message, world):
        self.m, self.w, self.at = message, world, 0

    def take(self, k):
        self.at += k
        return to_int(self.m[self.at - k:self.at])

    def admit(self, step, now, waiting, free, latest):
        return [(c, c, latest) for c in waiting[:free]]

    def release(self, now, done):
        return done

    def miss(self, c):
        return False
