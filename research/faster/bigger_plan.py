"""Honest batch sizes and how many hidden requests are tried beside each."""
import os

PLAN = {64: (16, 32), 128: (16, 32, 64), 256: (32, 64, 128), 512: (64, 128)}
if os.environ.get("MORE"):  # Larger attacks. A total may not equal an honest size, because each total has one way to multiply.
    PLAN = {64: (72, 128), 128: (96, 120, 192), 256: (192, 240), 512: (192, 256)}
NAMES = {"feed-forward in": (1536, 17920), "feed-forward out": (8960, 1536), "attention in": (1536, 2048), "attention out": (1536, 1536), "word scores": (1536, 151936)}
