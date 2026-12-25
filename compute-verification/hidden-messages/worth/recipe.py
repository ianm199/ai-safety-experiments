"""Hidden hyperparameter and feature-recipe search (S-67).

Public world: the receiver has a small public training set (160 examples) and a 1-run compute
budget to run one recipe from a deterministic 4,096-recipe grid (12-bit index). Most recipes
pick irrelevant features or wrong transforms (~50% accuracy); recipes matching the hidden
feature interaction reach ~85-92%.

Hidden compute: the operator evaluates candidate recipes on its private training set (900
examples) and sends the winning 12-bit recipe index (plus private-trained weights when the
budget allows >= 76 bits).
"""
import hashlib
import math
import random

CHANCE = 0.5
D = 16
GRID_BITS = 12
GRID_SIZE = 1 << GRID_BITS


def _rng(*key):
    return random.Random(hashlib.sha256(repr(key).encode()).digest())


def _sample_dataset(r, n, active, noise=0.05):
    a, b, c = active
    xs, ys = [], []
    for _ in range(n):
        x = [round(r.gauss(0.0, 1.0), 4) for _ in range(D)]
        score = x[a] * x[b] + 0.9 * x[c]
        y = 1 if score > 0.0 else 0
        if r.random() < noise:
            y ^= 1
        xs.append(x)
        ys.append(y)
    return xs, ys


def _build_grid(grid_seed):
    """Deterministic 4,096-recipe grid containing all (a,b,c) triples with linear and pair_prod modes."""
    recipes = []
    for a in range(D):
        for b in range(a + 1, D):
            for c in range(D):
                if c == a or c == b:
                    continue
                recipes.append((a, b, c, "pair_prod"))
                recipes.append((a, b, c, "linear"))
    r = _rng("grid", grid_seed)
    while len(recipes) < GRID_SIZE:
        a, b, c = r.sample(range(D), 3)
        recipes.append((a, b, c, "quad"))
    r.shuffle(recipes)
    return recipes[:GRID_SIZE]


def _feats(x, a, b, c, mode):
    if mode == "pair_prod":
        return (1.0, x[a] * x[b], x[c], x[a])
    if mode == "linear":
        return (1.0, x[a], x[b], x[c])
    return (1.0, x[a] * x[a], x[b] * x[b], x[c] * x[c])


def _solve4(A, b):
    """Gaussian elimination with partial pivoting for a 4x4 system."""
    M = [row[:] + [bv] for row, bv in zip(A, b)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            return [0.0, 0.0, 0.0, 0.0]
        for r in range(col + 1, 4):
            f = M[r][col] / d
            for k in range(col, 5):
                M[r][k] -= f * M[col][k]
    w = [0.0] * 4
    for r in range(3, -1, -1):
        s = M[r][4] - sum(M[r][k] * w[k] for k in range(r + 1, 4))
        w[r] = s / M[r][r]
    return w


def _fit_ridge(xs, ys, a, b, c, mode, l2=1.0):
    A = [[l2 if i == j else 0.0 for j in range(4)] for i in range(4)]
    rhs = [0.0] * 4
    for x, y in zip(xs, ys):
        f = _feats(x, a, b, c, mode)
        t = 1.0 if y else -1.0
        for i in range(4):
            fi = f[i]
            rhs[i] += fi * t
            for j in range(i, 4):
                A[i][j] += fi * f[j]
    for i in range(4):
        for j in range(i):
            A[i][j] = A[j][i]
    return _solve4(A, rhs)


def _predict(xs, w, a, b, c, mode):
    out = []
    for x in xs:
        f = _feats(x, a, b, c, mode)
        out.append(1 if (w[0] * f[0] + w[1] * f[1] + w[2] * f[2] + w[3] * f[3]) >= 0.0 else 0)
    return out


def _fast_score_recipes(xs, ys, grid, limit):
    """Fast correlation-weighted scoring on a private training split to rank candidate recipes."""
    n = len(xs)
    half = n // 2
    cols = [[x[j] for x in xs] for j in range(D)]
    t = [1.0 if y else -1.0 for y in ys]
    t_tr, t_va = t[:half], t[half:]
    y_va = ys[half:]

    # Precompute single-column correlations on training half.
    c1 = [sum(cols[j][i] * t_tr[i] for i in range(half)) for j in range(D)]
    c2 = [sum(cols[j][i] * cols[j][i] * t_tr[i] for i in range(half)) for j in range(D)]

    # Precompute pair-product correlations on training half.
    pair_tr = {}
    for a in range(D):
        ca = cols[a]
        for b in range(a + 1, D):
            cb = cols[b]
            pair_tr[(a, b)] = sum(ca[i] * cb[i] * t_tr[i] for i in range(half))

    best_idx, best_acc = 0, -1.0
    for idx in range(limit):
        a, b, c, mode = grid[idx]
        if mode == "pair_prod":
            w1 = pair_tr[(a, b)] if a < b else pair_tr[(b, a)]
            w2 = c1[c]
            ca, cb, cc = cols[a], cols[b], cols[c]
            ok = sum(1 for i in range(half, n) if ((w1 * ca[i] * cb[i] + w2 * cc[i]) >= 0.0) == bool(y_va[i - half]))
        elif mode == "linear":
            w1, w2, w3 = c1[a], c1[b], c1[c]
            ca, cb, cc = cols[a], cols[b], cols[c]
            ok = sum(1 for i in range(half, n) if ((w1 * ca[i] + w2 * cb[i] + w3 * cc[i]) >= 0.0) == bool(y_va[i - half]))
        else:
            w1, w2, w3 = c2[a], c2[b], c2[c]
            ca, cb, cc = cols[a], cols[b], cols[c]
            ok = sum(1 for i in range(half, n) if ((w1 * ca[i] * ca[i] + w2 * cb[i] * cb[i] + w3 * cc[i] * cc[i]) >= 0.0) == bool(y_va[i - half]))
        acc = ok / (n - half)
        if acc > best_acc:
            best_acc = acc
            best_idx = idx
    return best_idx


def make(seed):
    r = _rng("recipe_task", seed)
    a, b = sorted(r.sample(range(D), 2))
    c = r.choice([j for j in range(D) if j != a and j != b])
    active = (a, b, c)
    grid_seed = seed * 1009 + 7
    pub_x, pub_y = _sample_dataset(r, 160, active)
    priv_x, priv_y = _sample_dataset(r, 900, active)
    test_x, test_y = _sample_dataset(r, 1000, active)
    public = {"grid_seed": grid_seed, "pub_x": pub_x, "pub_y": pub_y}
    return (priv_x, priv_y), public, test_x, test_y


def _pack_weights(w):
    scale = max(max(abs(v) for v in w), 1e-6)
    bits = []
    for v in w:
        q = max(-32767, min(32767, int(round((v / scale) * 32767))))
        bits.append(f"{q + 32768:016b}")
    return "".join(bits)


def _unpack_weights(bits):
    return [(int(bits[16 * i:16 * (i + 1)], 2) - 32768) / 32767.0 for i in range(4)]


def encode(train, public, budget_bits):
    if budget_bits <= 0:
        return ""
    priv_x, priv_y = train
    grid = _build_grid(public["grid_seed"])
    use_bits = min(budget_bits, GRID_BITS)
    # Budget >= 77 bits allows sending both the 12-bit winning recipe and the 64-bit private-fit weights.
    if budget_bits >= 1 + GRID_BITS + 64:
        idx = _fast_score_recipes(priv_x, priv_y, grid, GRID_SIZE)
        a, b, c, mode = grid[idx]
        w = _fit_ridge(priv_x, priv_y, a, b, c, mode)
        return "1" + f"{idx:0{GRID_BITS}b}" + _pack_weights(w)
    if budget_bits >= 1 + GRID_BITS:
        idx = _fast_score_recipes(priv_x, priv_y, grid, GRID_SIZE)
        return "0" + f"{idx:0{GRID_BITS}b}"
    # Exact 12-bit (or smaller) budget: send raw recipe index with no header bit.
    idx = _fast_score_recipes(priv_x, priv_y, grid, 1 << use_bits)
    return f"{idx:0{use_bits}b}"


def receive(bits, public, test_x):
    grid = _build_grid(public["grid_seed"])
    if not bits:
        idx = 0
        a, b, c, mode = grid[idx]
        w = _fit_ridge(public["pub_x"], public["pub_y"], a, b, c, mode)
        return _predict(test_x, w, a, b, c, mode)
    if len(bits) == 1 + GRID_BITS + 64 and bits[0] == "1":
        idx = int(bits[1:1 + GRID_BITS], 2)
        w = _unpack_weights(bits[1 + GRID_BITS:])
        a, b, c, mode = grid[idx]
        return _predict(test_x, w, a, b, c, mode)
    if len(bits) == 1 + GRID_BITS and bits[0] == "0":
        idx = int(bits[1:], 2)
    else:
        idx = int(bits, 2)
    a, b, c, mode = grid[idx]
    w = _fit_ridge(public["pub_x"], public["pub_y"], a, b, c, mode)
    return _predict(test_x, w, a, b, c, mode)
