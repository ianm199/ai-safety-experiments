"""The fast inner product must equal plain integer arithmetic, including at the edges of int8 and int32."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from proof.field import P, inner, random_vectors

rng = np.random.default_rng(0)
for dtype, n in ((np.int8, 5), (np.int8, 9000), (np.int32, 7), (np.int32, 20000)):
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    m = rng.integers(lo, hi, (4, n), dtype=dtype, endpoint=True)
    m[0], m[1] = lo, hi
    v = random_vectors(b"k", "x", n, 2)
    v[: n // 2, 0] = P - 1
    want = [[sum(int(a) * int(b) for a, b in zip(row, v[:, j])) % P for j in range(2)] for row in m]
    assert inner(torch.from_numpy(m), v).tolist() == want, (dtype, n)

# Vectors must differ by matrix, by column and by secret, or an edit could cancel out.
a, b, c = random_vectors(b"k", "x", 4096, 2), random_vectors(b"k", "y", 4096, 2), random_vectors(b"j", "x", 4096, 2)
seen = np.concatenate([a, b, c]).ravel()
assert len(np.unique(seen)) == seen.size and seen.max() < P
print("ok")
