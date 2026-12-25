"""Proof that a logged reply came from the published integer model.

The proof is every large matrix product of the run. The verifier runs `replay` on a model whose weight matrices are
stand-ins: each product is taken from the proof and checked against the input the verifier computed itself. All other
steps are recomputed, so no step can be fed anything but the previous step's output.

The check is Freivalds': Y = X W' is accepted when Y r = X (W' r), for a random r the operator does not know. A wrong Y
passes with probability at most 2**-60 per vector.

Checks share one patched function, so run one `prove` or `verify` at a time in a process.
"""
import contextlib
import dataclasses
import hashlib
import json
import secrets
import threading

import numpy as np
import torch
from poi import quant_engine
from replay import audit
from replay.weights import CONFIG_KEYS, PROGRAM, assemble, fingerprint_of, tensors_of
from safetensors import safe_open
from safetensors.numpy import save_file
from .field import inner, random_vectors


class Rejected(Exception):
    pass


def _is_matrix(name):
    return name == "embed" or name.endswith("_w")


_patching = threading.Lock()


@contextlib.contextmanager
def _matmul(fn):
    with _patching:
        old, quant_engine.exact_int8_mm = quant_engine.exact_int8_mm, fn
        try:
            yield old
        finally:
            quant_engine.exact_int8_mm = old


@torch.no_grad()
def prove(model, entry):
    """Run the logged reply once and keep every matrix product."""
    tokens = torch.tensor(entry.prompt + entry.reply[:-1], device=model.device)
    names = {id(w): f"layers.{i}.{k}" for i, layer in enumerate(model.layers) for k, w in layer.items() if _is_matrix(k)}
    names[id(model.lm_head_w)] = "lm_head_w"
    out = {"embed": model.embed_q14[tokens].cpu().numpy()}

    def record(x, w):
        y = multiply(x, w)
        out[names[id(w)]] = y.cpu().numpy()
        return y

    with _matmul(record) as multiply:
        model.forward_tokens(tokens, first_logit=len(entry.prompt) - 1)
    return out


@dataclasses.dataclass(frozen=True, slots=True)
class Key:
    """What the verifier keeps. `secret` must never reach the operator. Holds no weight matrices."""

    secret: bytes
    reps: int
    config: dict
    digest: str
    small: dict
    folded: dict
    shapes: dict

    def save(self, path):
        meta = {"secret": self.secret.hex(), "reps": self.reps, "config": self.config, "digest": self.digest, "shapes": self.shapes,
                "program": PROGRAM}
        save_file({**{f"small.{k}": v for k, v in self.small.items()}, **{f"folded.{k}": v for k, v in self.folded.items()}},
                  path, metadata={"key": json.dumps(meta)})

    @staticmethod
    def load(path):
        with safe_open(str(path), "np") as f:
            meta = json.loads(f.metadata()["key"])
            if meta["program"] != PROGRAM:
                raise ValueError(f"key made for {meta['program']}, this code runs {PROGRAM}")
            t = {k: f.get_tensor(k) for k in f.keys()}
        pick = lambda p: {k[len(p):]: v for k, v in t.items() if k.startswith(p)}
        return Key(bytes.fromhex(meta["secret"]), meta["reps"], meta["config"], meta["digest"], pick("small."), pick("folded."),
                   {k: tuple(v) for k, v in meta["shapes"].items()})


def make_key(model, secret=None, reps=1):
    """One pass over the weights. After this the verifier no longer needs them."""
    if fingerprint_of(model) != model.model_digest:
        raise ValueError("model does not match its fingerprint")
    secret = secret or secrets.token_bytes(32)
    tensors = tensors_of(model)
    folded, shapes = {}, {}
    for k in [k for k in tensors if _is_matrix(k)]:
        w = torch.from_numpy(tensors.pop(k))
        shapes[k] = tuple(w.shape)
        # A product uses W by its columns; the embedding is looked up by row.
        folded[k] = inner(w, random_vectors(secret, k, w.shape[1], reps)) if k == "embed" else \
            inner(w.T, random_vectors(secret, k, w.shape[0], reps))
    config = {k: getattr(model, k) for k in CONFIG_KEYS}
    return Key(secret, reps, config, model.model_digest, tensors, folded, shapes)


class _Matrix:
    """Stands in for a weight matrix the verifier does not have."""

    def __init__(self, key, name, claimed):
        self.shape, self.name, self.claimed = key.shapes[name], name, claimed
        self.folded = key.folded[name]
        self.vectors = lambda n: random_vectors(key.secret, name, n, key.reps)

    def _claim(self, rows, cols):
        y = self.claimed
        if type(y) is not np.ndarray or y.dtype != np.int32 or y.shape != (rows, cols):
            raise Rejected(f"{self.name}: malformed")
        return torch.from_numpy(y.copy())  # The operator may still be able to write to y.

    def _require(self, y, want):
        if not np.array_equal(inner(y, self.vectors(y.shape[1])), want):
            raise Rejected(f"{self.name}: wrong product")
        return y

    def multiply(self, x):
        y = self._claim(x.shape[0], self.shape[0])
        return self._require(y, inner(x, self.folded))

    def __getitem__(self, tokens):
        y = self._claim(len(tokens), self.shape[1])
        return self._require(y, self.folded[tokens.numpy()])


def verify(key, entry, proof):
    """Return None if the reply is exactly what the model gives, else the reason it is not."""
    if set(proof) != set(key.shapes):
        return "wrong set of products"
    small = {k: torch.from_numpy(v) for k, v in key.small.items()}
    model = assemble(small | {k: _Matrix(key, k, proof[k]) for k in proof}, key.config, key.digest)
    try:
        with _matmul(lambda x, w: w.multiply(x)):
            return audit.replay(model, entry)
    except Rejected as e:
        return str(e)


def verify_public(model, entry, proof):
    """`verify` without a secret, for anyone who has the weights."""
    proof = {k: np.array(v) for k, v in proof.items()}
    return verify(public_key(model, entry, proof), entry, proof)


def public_key(model, entry, proof):
    """A key anyone can rebuild from the weights: its vectors come from a hash of the finished proof.

    Two vectors, because an operator can retry offline against this key.
    """
    h = hashlib.sha256(json.dumps([model.model_digest, dataclasses.astuple(entry)]).encode())
    for name in sorted(proof):
        y = np.ascontiguousarray(proof[name])
        h.update(json.dumps([name, str(y.dtype), list(y.shape)]).encode())
        h.update(y.data)
    return make_key(model, h.digest(), reps=2)
