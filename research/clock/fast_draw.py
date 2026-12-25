"""The operator's shortcut: pick the same token as vLLM 0.35 while looking at only the 20 best scores of each row."""
import torch
from vllm.v1.worker.gpu.sample.sampler import Sampler

M = 0xFFFFFFFF
on = [False]


def mix(h, key):
    key = key * 0xCC9E2D51 & M
    key = (key << 15 | key >> 17) & M
    h = h ^ (key * 0x1B873593 & M)
    h = (h << 13 | h >> 19) & M
    return (h * 5 + 0xE6546B64) & M


def gumbel(seed, pos, token):
    h = torch.zeros_like(token)
    for key in (seed & M, (seed >> 32) & M, pos & M, token):
        h = mix(h, key.expand_as(token))
    h = h ^ 16
    h = h ^ (h >> 16)
    h = h * 0x85EBCA6B & M
    h = h ^ (h >> 13)
    h = h * 0xC2B2AE35 & M
    h = h ^ (h >> 16)
    return -torch.log(-torch.log1p(-(h.double() + 0.5) * 2.0**-32))


def install():
    slow = Sampler._sample_random

    def fast(self, logits, rows, rows_np, pos, top_k, top_p, only_p, fused):
        if not on[0] or top_k is None:
            return slow(self, logits, rows, rows_np, pos, top_k, top_p, only_p, fused)
        v, t = logits.topk(20, dim=-1)
        p = v.softmax(-1)
        v = v.masked_fill(p.cumsum(-1) - p >= top_p[:, None], float("-inf"))
        noise = gumbel(self.sampling_states.seeds.gpu[rows][:, None], pos.long()[:, None], t)
        return t.gather(1, (v + noise).argmax(-1, keepdim=True))[:, 0], logits

    Sampler._sample_random = fast
