"""Exact replay: rerun a logged reply on the published integer model and require every token to match."""
import hashlib
import math
import secrets

import torch
from .log import in_log


def next_token(logits_q14, exp_lut, temperature_q8, seed, position):
    """Integer sampling rule. Temperature 0 is greedy; otherwise the seed and position fix the draw."""
    if temperature_q8 == 0:
        return int(torch.argmax(logits_q14))
    gap = (logits_q14.max() - logits_q14).to(torch.int64)
    weight = exp_lut[(gap * 64 // temperature_q8).clamp(max=len(exp_lut) - 1)].to(torch.int64)
    total = weight.cumsum(0)
    draw = int.from_bytes(hashlib.sha256(f"{seed}:{position}".encode()).digest(), "little") % int(total[-1])
    return int(torch.searchsorted(total, draw, right=True))


@torch.no_grad()
def serve(model, prompt, max_tokens, temperature_q8=0, seed=""):
    logits, kv, _ = model.forward_tokens(torch.tensor(prompt, device=model.device))
    reply = []
    while True:
        reply.append(next_token(logits[-1], model.luts["exp_q14"], temperature_q8, seed, len(reply)))
        if len(reply) == max_tokens or reply[-1] in model.eos:
            return tuple(reply)
        logits, kv, _ = model.forward_tokens(torch.tensor(reply[-1:], device=model.device), kv_cache=kv)


def _well_formed(e):
    """Python counts 3.0 == 3, so an entry with loose types could match a reply that was logged differently."""
    return (type(e.prompt) is tuple and type(e.reply) is tuple and type(e.seed) is str
            and all(type(x) is int for x in (*e.prompt, *e.reply, e.max_tokens, e.temperature_q8))
            and 0 <= e.temperature_q8 <= 1 << 16)


@torch.no_grad()
def replay(model, entry):
    """Return None if the reply is exactly what the model gives, else the reason it is not."""
    if not _well_formed(entry):
        return "malformed entry"
    if entry.model != model.model_digest:
        return "different model"
    if not entry.prompt or not 1 <= len(entry.reply) <= entry.max_tokens:
        return "bad length"
    if len(entry.prompt) + len(entry.reply) > model.max_seq_len:
        return "too long to replay"
    if not all(0 <= t < model.vocab_size for t in (*entry.prompt, *entry.reply)):
        return "token out of range"
    if any(t in model.eos for t in entry.reply[:-1]):
        return "continues past end of reply"
    if len(entry.reply) < entry.max_tokens and entry.reply[-1] not in model.eos:
        return "cut short"
    tokens = torch.tensor(entry.prompt + entry.reply[:-1], device=model.device)
    logits, _, _ = model.forward_tokens(tokens, first_logit=len(entry.prompt) - 1)
    for i, token in enumerate(entry.reply):
        got = next_token(logits[i], model.luts["exp_q14"], entry.temperature_q8, entry.seed, i)
        if got != token:
            return f"token {i}: logged {token}, model gives {got}"
    return None


def pick(count, samples):
    """Entries to audit. Call only after the commitment has arrived."""
    return sorted(secrets.SystemRandom().sample(range(count), min(samples, count)))


def check_opening(model, commitment, index, opening):
    entry, salt, path = opening
    return replay(model, entry) if in_log(commitment, index, entry, salt, path) else "not the committed entry"


def check_receipt(commitment, index, opening, asked, received):
    """A client compares what it sent and received with the operator's log. This is what exposes an omitted reply."""
    entry, salt, path = opening
    if not in_log(commitment, index, entry, salt, path):
        return "not in the log"
    return None if entry == asked and entry.reply == received else "logged entry differs from what the client saw"


def samples_needed(bad_share, confidence):
    """Audits needed to hit at least one bad entry when `bad_share` of the log is bad."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - bad_share))
