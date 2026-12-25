"""Changes how vLLM multiplies its matrices so that the first 64 rows, or all rows, keep the bits of an ordinary batch of 64."""
import json

import torch
from vllm.model_executor.layers import linear, vocab_parallel_embedding

SEATS = 64


def patch(mode, sizes):
    # Registered as an operator of its own, so that the compiler calls it as it is.
    @torch.library.custom_op("lab::split_linear", mutates_args=())
    def split_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        if x.shape[0] <= SEATS or tuple(weight.shape)[::-1] not in names.values():  # The guessing model may change bits.
            return linear_(x, weight, bias)
        if mode == "pick":
            n, keep = x.shape[0], KEEP[weight.shape[1], weight.shape[0]]
            if weight.shape[0] == 1536 and weight.shape[1] == 8960:  # Rows as columns keeps the bits here.
                return (weight @ x.t()).t().contiguous()
            size = next((k for k in keep if k >= n), n)
            return linear_(x if size == n else torch.cat([x, x.new_zeros(size - n, x.shape[1])]), weight, bias)[:n]
        return torch.cat([linear_(x[:SEATS], weight, bias), linear_(x[SEATS:], weight, bias)])

    @split_linear.register_fake
    def _(x, weight, bias):
        return x.new_empty((x.shape[0], weight.shape[0]))

    linear_ = torch.nn.functional.linear
    names = {"feed-forward in": (1536, 17920), "feed-forward out": (8960, 1536), "attention in": (1536, 2048), "attention out": (1536, 1536), "word scores": (1536, 151936)}
    KEEP = {names[k]: v["sizes over 64 that keep the bits"] for k, v in json.loads(sizes.read_text()).items()} if mode == "pick" else {}
    for cls in (linear.UnquantizedLinearMethod, vocab_parallel_embedding.UnquantizedEmbeddingMethod):
        def apply(self, layer, x, bias=None, plain=cls.apply):
            return split_linear(x, layer.weight, bias) if x.dim() == 2 else plain(self, layer, x, bias)

        cls.apply = apply
