"""Load the lab's exact-integer model on a CPU."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path[:0] = [str(HERE / "shim"), str(LAB), str(HERE)]
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from poi import quant_engine

torch.cuda.synchronize = lambda: None


def exact_mm(a, w):
    """float32 products are exact while columns * 127 * 127 < 2**24, so split the columns at 1024."""
    out = torch.zeros((a.shape[0], w.shape[0]), dtype=torch.int32)
    for k in range(0, a.shape[1], 1024):
        out += (a[:, k:k + 1024].float() @ w[:, k:k + 1024].float().T).to(torch.int32)
    return out


quant_engine.exact_int8_mm = exact_mm


def quantize_like_cuda(w, chunk_rows=0):
    """PyTorch on CUDA computes x / 127.0 as x * float32(1 / 127.0). Matching it reproduces the L4 model digest."""
    w = w.detach().float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-7) * torch.tensor(1 / 127.0, dtype=torch.float32)
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    m = torch.clamp(torch.round(scale.squeeze(1) * float(1 << 22)), 1, (1 << 30) - 1).to(torch.int32)
    return q.contiguous(), m.contiguous()


def load(src, like_cuda=True):
    if like_cuda:
        quant_engine.quantize_weight_per_channel = quantize_like_cuda
    hf = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
    return AutoTokenizer.from_pretrained(src), quant_engine.ExactInt8QwenModel(hf, device="cpu")
