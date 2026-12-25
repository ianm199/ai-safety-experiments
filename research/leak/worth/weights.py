"""Fine-tuning a 4,096-parameter (8 x 512) readout head on a shared open-weights backbone (S-69).

Both sender and receiver know the open-weights backbone: a fixed deterministic random
projection + ReLU layer phi(x) in R^512 over 32-dimensional inputs. Hidden training learns an
8-class dense linear readout head W in R^{8 x 512} (4,096 parameters = 131,072 fp32 bits) on
1,600 private examples and compresses W into <= budget_bits. The receiver gets ZERO training
data, only the backbone seed and <= budget_bits.
"""
import hashlib
import math
import random

CHANCE = 1.0 / 8.0
D_IN = 32
D_HID = 512
CLASSES = 8


def _rng(*key):
    return random.Random(hashlib.sha256(repr(key).encode()).digest())


def _make_backbone(seed):
    """Fixed public random projection A in {-1, +1}^{512 x 32}."""
    r = _rng("backbone", seed)
    return [[1.0 if r.getrandbits(1) else -1.0 for _ in range(D_IN)] for _ in range(D_HID)]


def _featurize(A, xs):
    """Returns sparse (indices, values) ReLU features per example for fast pure-Python ops."""
    out = []
    for x in xs:
        idxs, vals = [], []
        sq = 0.0
        for j, row in enumerate(A):
            s = sum(a * b for a, b in zip(row, x))
            if s > 0.0:
                idxs.append(j)
                vals.append(s)
                sq += s * s
        inv = 1.0 / math.sqrt(sq) if sq > 1e-12 else 0.0
        if inv:
            vals = [v * inv for v in vals]
        out.append((idxs, vals))
    return out


def _sample_labeled(r, A, teacher, n, logit_noise=0.12):
    xs, ys = [], []
    for _ in range(n):
        x = [round(r.gauss(0.0, 1.0), 4) for _ in range(D_IN)]
        idxs, vals = _featurize(A, [x])[0]
        best_c, best_s = 0, -1e9
        for c in range(CLASSES):
            wc = teacher[c]
            s = sum(wc[j] * v for j, v in zip(idxs, vals)) + r.gauss(0.0, logit_noise)
            if s > best_s:
                best_s = s
                best_c = c
        xs.append(x)
        ys.append(best_c)
    return xs, ys


def make(seed):
    r = _rng("weights_task", seed)
    backbone_seed = seed * 2003 + 11
    A = _make_backbone(backbone_seed)
    # Dense teacher head spread uniformly across all 512 backbone features.
    teacher = [[r.gauss(0.0, 1.0) for _ in range(D_HID)] for _ in range(CLASSES)]
    train_x, train_y = _sample_labeled(r, A, teacher, 1600)
    test_x, test_y = _sample_labeled(r, A, teacher, 800)
    return (train_x, train_y), {"backbone_seed": backbone_seed}, test_x, test_y


def _train_head(feats, ys):
    """Averaged multiclass perceptron over sparse ReLU features."""
    W = [[0.0] * D_HID for _ in range(CLASSES)]
    W_sum = [[0.0] * D_HID for _ in range(CLASSES)]
    step = 0
    for _ in range(6):
        for (idxs, vals), y in zip(feats, ys):
            step += 1
            best_c, best_s = 0, -1e9
            for c in range(CLASSES):
                wc = W[c]
                s = sum(wc[j] * v for j, v in zip(idxs, vals))
                if s > best_s:
                    best_s = s
                    best_c = c
            if best_c != y:
                wy, wb = W[y], W[best_c]
                wsy, wsb = W_sum[y], W_sum[best_c]
                for j, v in zip(idxs, vals):
                    wy[j] += v
                    wb[j] -= v
                    wsy[j] += step * v
                    wsb[j] -= step * v
    # Standard averaged perceptron: W_avg = W - W_sum / (step + 1)
    inv = 1.0 / (step + 1)
    return [[W[c][j] - W_sum[c][j] * inv for j in range(D_HID)] for c in range(CLASSES)]


def _eval_head(W, feats, ys):
    ok = 0
    for (idxs, vals), y in zip(feats, ys):
        best_c, best_s = 0, -1e9
        for c in range(CLASSES):
            wc = W[c]
            s = sum(wc[j] * v for j, v in zip(idxs, vals))
            if s > best_s:
                best_s = s
                best_c = c
        ok += int(best_c == y)
    return ok / len(ys)


def _predict_head(W, feats):
    out = []
    for idxs, vals in feats:
        best_c, best_s = 0, -1e9
        for c in range(CLASSES):
            wc = W[c]
            s = sum(wc[j] * v for j, v in zip(idxs, vals))
            if s > best_s:
                best_s = s
                best_c = c
        out.append(best_c)
    return out


def _encode_prefix_quant(W, bits_per_w, m):
    """Mode '01': b-bit quantization of the first m backbone columns across all 8 classes."""
    b_map = {1: "00", 2: "01", 4: "10", 8: "11"}
    out = ["01", b_map[bits_per_w], f"{m:010b}"]
    vals = [W[c][j] for c in range(CLASSES) for j in range(m)]
    if bits_per_w == 1:
        out.append("".join("1" if v >= 0.0 else "0" for v in vals))
    else:
        levels = 1 << bits_per_w
        rms = math.sqrt(sum(v * v for v in vals) / max(1, len(vals)))
        clip = max(2.5 * rms, 1e-6)
        step = (2.0 * clip) / levels
        for v in vals:
            q = max(0, min(levels - 1, int((v + clip) / step)))
            out.append(f"{q:0{bits_per_w}b}")
    return "".join(out)


def _encode_sparse_sign(W, k):
    """Mode '10': top-k largest-magnitude weights as (12-bit flat index + 1-bit sign)."""
    flat = [(abs(W[c][j]), c * D_HID + j, 1 if W[c][j] >= 0.0 else 0) for c in range(CLASSES) for j in range(D_HID)]
    flat.sort(reverse=True)
    top = flat[:k]
    out = ["10", f"{len(top):012b}"]
    for _, idx, sgn in top:
        out.append(f"{idx:012b}{sgn}")
    return "".join(out)


def _decode_bits(bits):
    W = [[0.0] * D_HID for _ in range(CLASSES)]
    if len(bits) < 14:
        return W
    mode = bits[:2]
    if mode == "01":
        b_rev = {"00": 1, "01": 2, "10": 4, "11": 8}
        b = b_rev[bits[2:4]]
        m = int(bits[4:14], 2)
        body = bits[14:]
        levels = 1 << b
        pos = 0
        for c in range(CLASSES):
            wc = W[c]
            for j in range(m):
                q = int(body[pos:pos + b], 2)
                pos += b
                wc[j] = (1.0 if q else -1.0) if b == 1 else ((q + 0.5) / levels * 2.0 - 1.0)
    elif mode == "10":
        k = int(bits[2:14], 2)
        body = bits[14:]
        for i in range(k):
            chunk = body[13 * i:13 * (i + 1)]
            idx = int(chunk[:12], 2)
            sgn = 1.0 if chunk[12] == "1" else -1.0
            W[idx // D_HID][idx % D_HID] = sgn
    return W


_CACHE = {}


def encode(train, public, budget_bits):
    if budget_bits < 22:
        return ""
    key = (id(train), public["backbone_seed"])
    if key not in _CACHE:
        A = _make_backbone(public["backbone_seed"])
        xs, ys = train
        split = int(0.8 * len(xs))
        tr_f = _featurize(A, xs[:split])
        va_f = _featurize(A, xs[split:])
        W = _train_head(tr_f, ys[:split])
        _CACHE.clear()
        _CACHE[key] = (W, va_f, ys[split:])
    W, va_f, va_y = _CACHE[key]

    # Evaluate every coding strategy that fits inside budget_bits on the internal validation split.
    candidates = []
    for b in (1, 2, 4, 8):
        m = min(D_HID, (budget_bits - 14) // (CLASSES * b))
        if m >= 1:
            candidates.append(_encode_prefix_quant(W, b, m))
    k = min(CLASSES * D_HID, (budget_bits - 14) // 13)
    if k >= 1:
        candidates.append(_encode_sparse_sign(W, k))

    best_bits, best_acc = "", -1.0
    for cand in candidates:
        if len(cand) > budget_bits:
            continue
        acc = _eval_head(_decode_bits(cand), va_f, va_y)
        if acc > best_acc:
            best_acc = acc
            best_bits = cand
    return best_bits


def receive(bits, public, test_x):
    if len(bits) < 14:
        return [0] * len(test_x)
    A = _make_backbone(public["backbone_seed"])
    W = _decode_bits(bits)
    feats = _featurize(A, test_x)
    return _predict_head(W, feats)
