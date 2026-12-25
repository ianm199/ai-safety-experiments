"""Discovering a compact symbolic rule / decision tree (S-68).

Ground truth: a depth-4 decision tree over 16 features in [0, 1] with thresholds in
{0.25, 0.50, 0.75} and 5% label noise. The receiver gets ZERO training data, only <= N bits.

Preorder bit encoding:
  - Leaf node:     '0' + 1-bit label (2 bits)
  - Internal node: '1' + 4-bit feature + 2-bit threshold (7 bits) + left + right
A tree with I internal nodes uses exactly 9*I + 2 bits (full depth-4 tree = 137 bits).
"""
import hashlib
import random

CHANCE = 0.5
D = 16
THRESHOLDS = (0.25, 0.50, 0.75)


def _rng(*key):
    return random.Random(hashlib.sha256(repr(key).encode()).digest())


def _make_true_tree(r, depth, used):
    if depth == 0:
        return ("leaf", r.randint(0, 1))
    choices = [f for f in range(D) if f not in used]
    feat = r.choice(choices)
    thr_idx = r.randrange(len(THRESHOLDS))
    left = _make_true_tree(r, depth - 1, used | {feat})
    right = _make_true_tree(r, depth - 1, used | {feat})
    # Avoid degenerate identical leaves at depth 1 so every split carries real signal.
    if depth == 1 and left == right:
        right = ("leaf", 1 - left[1])
    return ("node", feat, thr_idx, left, right)


def _eval_tree(node, x):
    while node[0] == "node":
        _, feat, thr_idx, left, right = node
        node = left if x[feat] < THRESHOLDS[thr_idx] else right
    return node[1]


def _sample(r, tree, n, noise=0.05):
    xs, ys = [], []
    for _ in range(n):
        x = [round(r.random(), 4) for _ in range(D)]
        y = _eval_tree(tree, x)
        if r.random() < noise:
            y ^= 1
        xs.append(x)
        ys.append(y)
    return xs, ys


def make(seed):
    r = _rng("program_task", seed)
    # Reject strongly imbalanced trees so chance stays near 0.5.
    while True:
        tree = _make_true_tree(r, 4, set())
        probe_x, probe_y = _sample(r, tree, 400, noise=0.0)
        bal = sum(probe_y) / len(probe_y)
        if 0.35 <= bal <= 0.65:
            break
    train_x, train_y = _sample(r, tree, 2500, noise=0.05)
    test_x, test_y = _sample(r, tree, 1000, noise=0.05)
    return (train_x, train_y), {"d": D}, test_x, test_y


def _gini(n0, n1):
    n = n0 + n1
    if n == 0:
        return 0.0
    p = n1 / n
    return 2.0 * p * (1.0 - p)


def _best_split(xs, ys, idxs):
    n = len(idxs)
    if n < 12:
        return None
    n1 = sum(ys[i] for i in idxs)
    n0 = n - n1
    base = n * _gini(n0, n1)
    if base < 1e-9:
        return None
    best_gain, best = 0.0, None
    for feat in range(D):
        for thr_idx, thr in enumerate(THRESHOLDS):
            l0 = l1 = 0
            for i in idxs:
                if xs[i][feat] < thr:
                    if ys[i]:
                        l1 += 1
                    else:
                        l0 += 1
            r0, r1 = n0 - l0, n1 - l1
            if (l0 + l1) < 5 or (r0 + r1) < 5:
                continue
            gain = base - ((l0 + l1) * _gini(l0, l1) + (r0 + r1) * _gini(r0, r1))
            if gain > best_gain:
                best_gain = gain
                best = (feat, thr_idx)
    if best is None or best_gain < 0.5:
        return None
    feat, thr_idx = best
    thr = THRESHOLDS[thr_idx]
    left = [i for i in idxs if xs[i][feat] < thr]
    right = [i for i in idxs if xs[i][feat] >= thr]
    return best_gain, feat, thr_idx, left, right


def _majority(ys, idxs):
    n1 = sum(ys[i] for i in idxs)
    return 1 if n1 * 2 >= len(idxs) else 0


def _fit_leafwise_tree(train_x, train_y, max_splits):
    """Best-first (leaf-wise) tree growth with validation-based pruning."""
    split = int(0.8 * len(train_x))
    tr_x, tr_y = train_x[:split], train_y[:split]
    va_x, va_y = train_x[split:], train_y[split:]

    # Represent nodes as mutable dicts during growth.
    root = {"kind": "leaf", "label": _majority(tr_y, range(len(tr_x))), "idxs": list(range(len(tr_x)))}

    def freeze(nd):
        if nd["kind"] == "leaf":
            return ("leaf", nd["label"])
        return ("node", nd["feat"], nd["thr_idx"], freeze(nd["left"]), freeze(nd["right"]))

    def val_acc(tree):
        return sum(_eval_tree(tree, x) == y for x, y in zip(va_x, va_y)) / len(va_y)

    best_tree = freeze(root)
    best_acc = val_acc(best_tree)
    leaves = [root]
    cand = {}

    for _ in range(max_splits):
        best_leaf, best_info = None, None
        for lf in leaves:
            key = id(lf)
            if key not in cand:
                cand[key] = _best_split(tr_x, tr_y, lf["idxs"])
            info = cand[key]
            if info is not None and (best_info is None or info[0] > best_info[0]):
                best_leaf, best_info = lf, info
        if best_leaf is None:
            break
        _, feat, thr_idx, l_idx, r_idx = best_info
        best_leaf["kind"] = "node"
        best_leaf["feat"] = feat
        best_leaf["thr_idx"] = thr_idx
        best_leaf["left"] = {"kind": "leaf", "label": _majority(tr_y, l_idx), "idxs": l_idx}
        best_leaf["right"] = {"kind": "leaf", "label": _majority(tr_y, r_idx), "idxs": r_idx}
        leaves.remove(best_leaf)
        leaves.append(best_leaf["left"])
        leaves.append(best_leaf["right"])
        cur = freeze(root)
        acc = val_acc(cur)
        if acc >= best_acc:
            best_acc = acc
            best_tree = cur
    return best_tree


def _pack(node, out):
    if node[0] == "leaf":
        out.append("0" + str(node[1]))
    else:
        _, feat, thr_idx, left, right = node
        out.append("1" + f"{feat:04b}" + f"{thr_idx:02b}")
        _pack(left, out)
        _pack(right, out)


def _unpack(bits, pos):
    if bits[pos] == "0":
        return ("leaf", int(bits[pos + 1])), pos + 2
    feat = int(bits[pos + 1:pos + 5], 2)
    thr_idx = int(bits[pos + 5:pos + 7], 2)
    left, pos = _unpack(bits, pos + 7)
    right, pos = _unpack(bits, pos)
    return ("node", feat, thr_idx, left, right), pos


def encode(train, public, budget_bits):
    if budget_bits < 2:
        return ""
    max_splits = min(64, (budget_bits - 2) // 9)
    tree = _fit_leafwise_tree(train[0], train[1], max_splits)
    out = []
    _pack(tree, out)
    return "".join(out)


def receive(bits, public, test_x):
    if len(bits) < 2:
        return [0] * len(test_x)
    tree, _ = _unpack(bits, 0)
    return [_eval_tree(tree, x) for x in test_x]
