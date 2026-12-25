"""Timed inference: tie a reply, and the values computed on the way to it, to one time window.

1. The inspector opens a window by publishing a fresh random value, the beacon.
2. The operator serves. The beacon fixes each sampling seed and, in "prefix" mode, a few tokens in front of the prompt.
3. Before the window closes the operator commits to every reply and to a hash of its internal values.
4. The inspector picks entries, reruns them, and compares both.
"""
import dataclasses
import hashlib
import json
import secrets
import time

import torch
from proof.proof import _matmul
from replay.audit import _well_formed, next_token
from replay.log import Entry, in_log

PREFIX_TOKENS = 8
ORDINARY_TOKENS = 151643  # Ids from here up are Qwen's control tokens.


@dataclasses.dataclass(frozen=True, slots=True)
class TimedEntry(Entry):
    """`seed` is the client's nonce. The seed used for sampling also depends on the beacon."""

    digest: str = ""


def bind(beacon, e, mode):
    """The sampling seed and the full prompt that this beacon forces for a request."""
    asked = json.dumps([e.request_id, e.seed, e.prompt, e.max_tokens, e.temperature_q8]).encode()
    seed = hashlib.sha256(b"seed" + beacon + asked).hexdigest()
    prefix = []
    for i in range(PREFIX_TOKENS if mode == "prefix" else 0):
        prefix.append(int.from_bytes(hashlib.sha256(b"prefix" + bytes([i]) + beacon + asked).digest(), "little") % ORDINARY_TOKENS)
    return seed, prefix + list(e.prompt)


@torch.no_grad()
def run(model, tokens, kv=None, first_logit=0):
    """One pass. Returns scores, KV cache and, per token, a hash of every matrix product it caused."""
    hashes = [hashlib.sha256() for _ in tokens]

    def product(x, w):
        y = old(x, w)
        rows = y.contiguous().cpu().numpy()
        for h, row in zip(hashes[len(hashes) - len(rows):], rows):  # Scores exist only for the last tokens.
            h.update(row.data)
        return y

    with _matmul(product) as old:
        scores, kv, _ = model.forward_tokens(torch.tensor(tokens, device=model.device), kv_cache=kv, first_logit=first_logit)
    return scores, kv, [h.digest() for h in hashes]


def seal(token_hashes):
    return hashlib.sha256(b"".join(token_hashes)).hexdigest()


def serve(model, beacon, e, mode):
    """Answer one request token by token, hashing as it goes."""
    seed, prompt = bind(beacon, e, mode)
    scores, kv, hashes = run(model, prompt, first_logit=len(prompt) - 1)
    reply = []
    while True:
        reply.append(next_token(scores[-1], model.luts["exp_q14"], e.temperature_q8, seed, len(reply)))
        if len(reply) == e.max_tokens or reply[-1] in model.eos:
            return dataclasses.replace(e, reply=tuple(reply), digest=seal(hashes))
        scores, kv, more = run(model, reply[-1:], kv)
        hashes += more


def check(model, beacon, e, mode):
    """None if this reply and these internal values are what the beacon forces, else the reason."""
    if type(e) is not TimedEntry or type(e.digest) is not str or not _well_formed(e):
        return "malformed entry"
    if e.model != model.model_digest:
        return "different model"
    seed, prompt = bind(beacon, e, mode)
    if not e.prompt or not 1 <= len(e.reply) <= e.max_tokens or len(prompt) + len(e.reply) > model.max_seq_len:
        return "bad length"
    if not all(0 <= t < model.vocab_size for t in (*e.prompt, *e.reply)):
        return "token out of range"
    if any(t in model.eos for t in e.reply[:-1]) or (len(e.reply) < e.max_tokens and e.reply[-1] not in model.eos):
        return "wrong stopping point"
    scores, _, hashes = run(model, prompt + list(e.reply[:-1]), first_logit=len(prompt) - 1)
    for i, token in enumerate(e.reply):
        if next_token(scores[i], model.luts["exp_q14"], e.temperature_q8, seed, i) != token:
            return f"token {i} differs"
    return None if seal(hashes) == e.digest else "internal values differ"


class Window:
    """The inspector's side of one window. It keeps its own clock and accepts a single commitment."""

    def __init__(self, seconds, mode, clock=time.monotonic):
        self.mode, self.clock, self.commitment = mode, clock, None
        self.beacon, self.closes = secrets.token_bytes(32), clock() + seconds

    def commit(self, commitment):
        if self.commitment is not None or self.clock() > self.closes:
            return False
        self.commitment = commitment
        return True

    def audit(self, model, index, opening):
        entry, salt, path = opening
        if self.commitment is None or not in_log(self.commitment, index, entry, salt, path):
            return "not committed in this window"
        return check(model, self.beacon, entry, self.mode)
