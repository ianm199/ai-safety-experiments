"""NumPy stand-in for the parts of CuPy that poi/ imports, so the lab's prover and verifier run on a CPU."""
import types
import numpy as np
from numpy import uint32, uint64  # noqa: F401


class Arr(np.ndarray):
    def get(self):
        return np.asarray(self)


def asarray(x):
    if hasattr(x, "detach"):
        x = x.detach().numpy()
    return np.asarray(x).view(Arr)


def empty(shape, dtype=float):
    return np.zeros(shape, dtype=dtype).view(Arr)


zeros = empty
ndarray = np.ndarray


def _batched_mm(_grid, _block, args):
    a, b, c, *_ = args
    if a.shape[-1] > 1024:
        raise ValueError("float32 is exact only up to 2**24, which is 1024 products of int8")
    c[...] = a.astype(np.float32) @ b.astype(np.float32).transpose(0, 2, 1)


def _rms(_grid, _block, args):
    ms, idx, shift, _ = args
    for t, v in enumerate(ms):
        v = max(int(v), 1)
        even = (v.bit_length() - 1) & ~1
        sh = even - 14
        mant = v >> sh if sh >= 0 else v << -sh
        idx[t] = min(max(mant, 1), 65535)
        shift[t] = 12 - (even >> 1)


class RawModule:
    """Only the two kernels the forward pass uses; field kernels live in cpu_engine.py."""

    def __init__(self, code):
        pass

    def get_function(self, name):
        return {"batched_exact_int8_bmm": _batched_mm, "rms_extract_exp_mant": _rms}[name]


cuda = types.SimpleNamespace(Stream=types.SimpleNamespace(null=types.SimpleNamespace(synchronize=lambda: None)))
