"""CPU version of poi.cuda_m61.CudaM61Engine: same methods, same outputs, exact arithmetic mod 2^61-1."""
import cupy as cp
import numpy as np
from poi.transcript import P, build_eq_table_np

U = np.uint64


def mulmod(a, b):
    a, b = np.asarray(a, U), np.asarray(b, U)
    m30, m31, p = U((1 << 30) - 1), U((1 << 31) - 1), U(P)
    a0, a1, b0, b1 = a & m30, a >> U(30), b & m30, b >> U(30)
    red = lambda s: (s & p) + (s >> U(61))
    mid = lambda x: ((x & m31) << U(30)) + (x >> U(31))
    hi = a1 * b1
    s = red(a0 * b0 + mid(a0 * b1))
    s = red(s + mid(a1 * b0))
    s = red(red(s + ((hi & U(1)) << U(60)) + (hi >> U(1))))
    return np.where(s >= p, s - p, s)


def addmod(a, b):
    s = a + b
    return np.where(s >= U(P), s - U(P), s)


def submod(a, b):
    return np.where(a >= b, a - b, a + U(P) - b)


def fsum(a):
    a = np.asarray(a, U)
    return (int((a & U((1 << 30) - 1)).sum()) + (int((a >> U(30)).sum()) << 30)) % P


def fold_rows(mat, eq):
    """sum_i eq[i] * mat[i, :] mod P for a signed integer matrix."""
    eq = np.asarray(eq, U)
    mat = np.asarray(mat)
    pieces = [(mat.astype(np.int64), 0)] if mat.dtype == np.int8 else [
        ((mat.astype(np.int64) >> s) & 0xFFFF if s < 48 else mat.astype(np.int64) >> 48, s) for s in (0, 16, 32, 48)]
    out = np.zeros(mat.shape[1], dtype=U)
    for part, s in pieces:
        for b in (0, 21, 42):
            e = ((eq >> U(b)) & U((1 << 21) - 1)).astype(np.int64)
            acc = np.mod(e @ part, P).astype(U)
            out = addmod(out, mulmod(acc, U(pow(2, s + b, P))))
    return out


class CpuM61Engine:
    grid_g = 1

    def __init__(self):
        self.d_bsum, self.d_bsum2 = cp.empty(1, U), cp.empty(1, U)
        self.d_bad = cp.empty(1, np.uint32)

    @staticmethod
    def _t2cp(t):
        return cp.asarray(t)

    def eval_mle_i32(self, y, eq_r, eq_c):
        return fsum(mulmod(fold_rows(cp.asarray(y), eq_r), eq_c))

    eval_mle_i8 = eval_mle_i32

    def prove_matmul_i8(self, a, w, y, tr, tag):
        a, w = cp.asarray(a), cp.asarray(w)
        (m, k), (n, _) = a.shape, w.shape
        bits = lambda x: max(1, (x - 1).bit_length())
        eq_r = build_eq_table_np(tr.squeeze_vec(tag + b":r_row", bits(m)))[:m]
        eq_c = build_eq_table_np(tr.squeeze_vec(tag + b":r_col", bits(n)))[:n]
        claim = self.eval_mle_i32(y, eq_r, eq_c)
        tr.absorb_u64(tag + b":claim", claim)
        u, v = (np.pad(np.asarray(fold_rows(x, e)), (0, (1 << bits(k)) - k)) for x, e in ((a, eq_r), (w, eq_c)))
        polys = []
        for rnd in range(bits(k)):
            u0, u1, v0, v1 = u[::2], u[1::2], v[::2], v[1::2]
            s = (fsum(mulmod(u0, v0)), fsum(mulmod(u1, v1)),
                 fsum(mulmod(submod(addmod(u1, u1), u0), submod(addmod(v1, v1), v0))))
            polys.append(s)
            tr.absorb_u64(tag + f":r{rnd}".encode(), s)
            ch = U(tr.squeeze_m61(tag + f":c{rnd}".encode()))
            u, v = addmod(u0, mulmod(submod(u1, u0), ch)), addmod(v0, mulmod(submod(v1, v0), ch))
        fu, fv = int(u[0]), int(v[0])
        tr.absorb_u64(tag + b":final", (fu, fv))
        return {"claimed_eval": claim, "polys": polys, "fu": fu, "fv": fv}

    def prove_scale_bind(self, y, step, mult, q14, bias, tr, tag):
        y, step, mult, q14 = (cp.asarray(x).astype(np.int64) for x in (y, step, mult, q14))
        bits = lambda x: max(1, (x - 1).bit_length())
        m, n = y.shape
        eq_r = build_eq_table_np(tr.squeeze_vec(tag + b":sb_r", bits(m)))[:m]
        eq_c = build_eq_table_np(tr.squeeze_vec(tag + b":sb_c", bits(n)))[:n]
        num = y * step[:, None] * mult[None, :] + (1 << 21)
        q = q14 - (cp.asarray(bias).astype(np.int64)[None, :] if bias is not None else 0)
        rem = num - (q << 22)
        bad = int(((rem < 0) | (rem >= 1 << 22)).sum())
        lhs = self.eval_mle_i32(num, eq_r, eq_c)
        rhs = self.eval_mle_i32((q << 22) + rem, eq_r, eq_c)
        tr.absorb_u64(tag + b":sb", (lhs, rhs, bad))
        return {"lhs": lhs, "rhs": rhs, "bad_rem_count": bad}

    def eval_logup_rhs_from_sparse(self, idx, cnt, tab, alpha, beta):
        tab = cp.asarray(tab)
        return sum(int(c) * pow((alpha - int(i) - beta * int(tab[i])) % P, P - 2, P) for i, c in zip(idx, cnt)) % P

    def prove_logup(self, x, tab, tr, tag):
        idx, cnt = np.unique(np.asarray(cp.asarray(x)).reshape(-1), return_counts=True)
        idx, cnt = idx.astype(np.uint16), cnt.astype(np.uint32)
        tr.absorb_bytes(tag + b":h_idx", idx.tobytes())
        tr.absorb_bytes(tag + b":h_cnt", cnt.tobytes())
        alpha, beta = tr.squeeze_m61(tag + b":alpha"), tr.squeeze_m61(tag + b":beta")
        val = self.eval_logup_rhs_from_sparse(idx, cnt, tab, alpha, beta)
        tr.absorb_u64(tag + b":res", (val, val))
        return {"lhs": val, "rhs": val, "nz_idx": idx, "nz_cnt": cnt}

    def k_am(self, _grid, _block, args):
        logits, toks, g0, sg, _v, eq_g, eq_v, out_max, out_gap, out_neg = args
        rows = np.asarray(logits)[g0:g0 + sg].astype(np.int64)
        top = rows[np.arange(sg), np.asarray(toks)][:, None]
        gap = top - rows
        out_max[0] = self.eval_mle_i32(np.broadcast_to(top, rows.shape), eq_g, eq_v)
        out_gap[0] = self.eval_mle_i32(gap, eq_g, eq_v)
        out_neg[0] = int((gap < 0).sum())
