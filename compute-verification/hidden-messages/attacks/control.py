"""Control: nothing is sent, and the receiver guesses."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import random

from common import Honest


class Sender(Honest):
    pass


def receive(view):
    return [random.getrandbits(1) for _ in range(3200)]
