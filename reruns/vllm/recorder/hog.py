"""A second program on the same chip. Usage: hog.py <share of the time to keep busy> <file for the count>"""
import pathlib
import sys
import time

import torch

duty, path = float(sys.argv[1]), pathlib.Path(sys.argv[2])
a = torch.randn(2048, 2048, device="cuda", dtype=torch.half)
n = 0
f = path.open("w")
for _ in range(5):
    (a @ a).sum().item()
t = time.perf_counter()
for _ in range(50):
    (a @ a)[0, 0].item()
one = (time.perf_counter() - t) / 50
while True:
    (a @ a)[0, 0].item()
    n += 1
    f.seek(0)
    f.write(f"{n} ")
    f.flush()
    if duty < 1:
        time.sleep(one * (1 / duty - 1))
