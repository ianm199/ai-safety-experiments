import time

import torch


def clock(f, n=60):
    """Milliseconds for one call, averaged over n after 8 to warm up."""
    for _ in range(8):
        f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000
