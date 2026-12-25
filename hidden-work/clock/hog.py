"""A second program on the same chip. It reads its share of the time from <file> and writes its count to <file>.count"""
import pathlib
import sys
import time

import torch

ask = pathlib.Path(sys.argv[1])
count = pathlib.Path(sys.argv[1] + ".count").open("w")
a = torch.randn(2048, 2048, device="cuda", dtype=torch.half)
work = lambda: (a @ a)[0, 0].item()
for _ in range(20):
    work()
t = time.perf_counter()
for _ in range(300):
    work()
one, n = (time.perf_counter() - t) / 300, 0
while True:
    duty = float(ask.read_text() or 0)
    for _ in range(10 if duty else 0):
        work()
        n += 1
        if duty < 1:
            time.sleep(one * (1 / duty - 1))
    count.seek(0)
    count.write(f"{n} {1 / one:.1f} ")
    count.flush()
    if not duty:
        time.sleep(0.05)
