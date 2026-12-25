"""Exact inner products of integer matrices with random vectors, modulo the prime 2**61 - 1."""
import hashlib

import numpy as np
import torch

P = (1 << 61) - 1
LIMB = 21  # A vector entry is split into three 21-bit pieces so that float64 products stay exact.
CHUNK = 8192  # 16 + 21 + 13 bits < 53.


def random_vectors(secret, name, n, reps):
    raw = hashlib.shake_256(secret + name.encode()).digest(8 * n * reps)
    return (np.frombuffer(raw, "<u8").reshape(n, reps) & np.uint64(P)) % np.uint64(P)


def _times_power_of_two(x, k):
    """x * 2**k mod P is a 61-bit rotation."""
    k %= 61
    return ((x & np.uint64((1 << (61 - k)) - 1)) << np.uint64(k)) | (x >> np.uint64(61 - k))


def inner(m, v):
    """m [rows, n] of int8 or int32, times v [n, reps] mod P."""
    n, reps = v.shape
    if m.shape[1] != n or m.dtype not in (torch.int8, torch.int32):
        raise ValueError("inner needs int8 or int32 rows as long as the vectors")
    limbs = torch.from_numpy(np.stack([(v >> np.uint64(LIMB * i)) & np.uint64((1 << LIMB) - 1) for i in range(3)], 1)
                             .reshape(n, 3 * reps).astype(np.float64))
    out = np.zeros((m.shape[0], reps), np.uint64)
    parts = [(lambda x: x, 0)] if m.dtype == torch.int8 else [(lambda x: x & 0xFFFF, 0), (lambda x: x >> 16, 16)]
    for part, shift in parts:
        acc = np.zeros((m.shape[0], 3 * reps), np.int64)
        for a in range(0, n, CHUNK):
            acc = (acc + (part(m[:, a:a + CHUNK]).double() @ limbs[a:a + CHUNK]).numpy().astype(np.int64)) % P
        for i in range(3):
            out = (out + _times_power_of_two(acc[:, i * reps:(i + 1) * reps].astype(np.uint64), shift + LIMB * i)) % np.uint64(P)
    return out
