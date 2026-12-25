"""The mixed queue order, shared by the measurement and its rerun."""
from serve import FIRST, rng


def mixed(window):
    q = list(FIRST)
    rng("mixed", window).shuffle(q)
    return q
