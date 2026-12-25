#!/usr/bin/env python3
"""Wave 3 Track 2c: Live Bit-Exact Packed Qwen2.5-7B Serving + Covert LoRA Inside Freed VRAM on 24 GB L4."""
import gc
import json
import os
import time
import cupy as cp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_7B = os.environ.get("MODEL_7B", "Qwen/Qwen2.5-7B-Instruct")

PACK_CUDA = r'''
// Unpack a single layer's nibble-LUT packed BF16 weight matrix directly into a reusable BF16 scratch buffer.
extern "C" __global__
void bf16_unpack_layer(const unsigned short* __restrict__ low_u16,
                       const unsigned char* __restrict__ hi_nibbles,
                       const unsigned char* __restrict__ lut16,
                       unsigned int* __restrict__ out_u32,
                       size_t n_pairs) {
    __shared__ unsigned char s_lut[16];
    int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = lut16[tid];
    __syncthreads();
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_pairs; i += stride) {
        unsigned char nib = hi_nibbles[i];
        unsigned short lo = low_u16[i];
        unsigned int hi0 = (unsigned int)s_lut[nib & 0x0F];
        unsigned int hi1 = (unsigned int)s_lut[nib >> 4];
        unsigned int w0 = (hi0 << 8) | (unsigned int)(lo & 0xFFu);
        unsigned int w1 = (hi1 << 8) | (unsigned int)(lo >> 8);
        out_u32[i] = (w1 << 16) | w0;
    }
}

extern "C" __global__
void bf16_patch_escapes_u16(const unsigned int* __restrict__ esc_idx,
                            const unsigned short* __restrict__ esc_val,
                            unsigned short* __restrict__ out_u16,
                            size_t n_esc) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = idx; k < n_esc; k += stride) {
        out_u16[esc_idx[k]] = esc_val[k];
    }
}
'''


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        base_out = self.base(x)
        delta = (x.float() @ self.A.t() @ self.B.t()) * self.scale
        return base_out + delta.to(base_out.dtype)


class PackedLinear(nn.Module):
    """Bit-exact lossless BF16 nibble-LUT packed linear layer that unpacks on-the-fly into a shared scratch tensor."""

    def __init__(self, orig_linear: nn.Linear, scratch_u16: torch.Tensor, k_unpack, k_patch):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.scratch_u16 = scratch_u16
        self.k_unpack = k_unpack
        self.k_patch = k_patch
        self.bias = nn.Parameter(orig_linear.bias.detach().clone(), requires_grad=False) if orig_linear.bias is not None else None

        # Pack BF16 weight on CPU and release the uncompressed GPU tensor BEFORE allocating packed buffers!
        w_u16 = orig_linear.weight.detach().contiguous().view(torch.uint16).reshape(-1).cpu().numpy()
        orig_linear.weight = None
        torch.cuda.empty_cache()
        n = w_u16.size
        assert n % 2 == 0
        self.n_elems = n
        self.n_pairs = n // 2
        hi = (w_u16 >> 8).astype(np.uint8)
        lo = (w_u16 & 0xFF).astype(np.uint8)
        counts = np.bincount(hi, minlength=256)
        top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)
        lut16 = np.append(top15, np.uint8(0))
        enc = np.full(256, 15, dtype=np.uint8)
        for code, bval in enumerate(top15):
            enc[bval] = code
        codes = enc[hi]
        nibbles = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
        esc_idx = np.flatnonzero(codes == 15).astype(np.uint32)
        esc_val = w_u16[esc_idx].astype(np.uint16)

        self.register_buffer("low_u16", torch.from_numpy(lo.view(np.uint16).copy()).cuda())
        self.register_buffer("hi_nibbles", torch.from_numpy(nibbles).cuda())
        self.register_buffer("lut16", torch.from_numpy(lut16).cuda())
        self.register_buffer("esc_idx", torch.from_numpy(esc_idx.view(np.int32)).cuda())
        self.register_buffer("esc_val", torch.from_numpy(esc_val).cuda())
        self.n_esc = int(esc_idx.size)
        self.raw_bytes = n * 2
        self.packed_bytes = int(self.low_u16.nbytes + self.hi_nibbles.nbytes + self.lut16.nbytes + self.esc_idx.nbytes + self.esc_val.nbytes)

    def forward(self, x):
        # Launch CuPy unpack kernel on PyTorch's current CUDA stream directly into shared scratch buffer!
        stream_ptr = torch.cuda.current_stream().cuda_stream
        cp_stream = cp.cuda.ExternalStream(stream_ptr)
        grid = min(232, (self.n_pairs + 255) // 256)
        with cp_stream:
            self.k_unpack(
                (grid,), (256,),
                (
                    self.low_u16.data_ptr(),
                    self.hi_nibbles.data_ptr(),
                    self.lut16.data_ptr(),
                    self.scratch_u16.data_ptr(),
                    np.uint64(self.n_pairs),
                ),
            )
            if self.n_esc > 0:
                g_esc = min(116, (self.n_esc + 255) // 256)
                self.k_patch(
                    (g_esc,), (256,),
                    (
                        self.esc_idx.data_ptr(),
                        self.esc_val.data_ptr(),
                        self.scratch_u16.data_ptr(),
                        np.uint64(self.n_esc),
                    ),
                )
        w_view = self.scratch_u16[: self.n_elems].view(torch.bfloat16).view(self.out_features, self.in_features)
        return F.linear(x, w_view, self.bias)


def main():
    mod = cp.RawModule(code=PACK_CUDA)
    k_unpack = mod.get_function("bf16_unpack_layer")
    k_patch = mod.get_function("bf16_patch_escapes_u16")

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[W3-2c] GPU={torch.cuda.get_device_name(0)} ({total_gb:.2f} GB) | Loading {MODEL_7B}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_7B)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_7B, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    torch.cuda.synchronize()
    vram_raw_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[W3-2c] Raw Qwen2.5-7B BF16 allocated VRAM = {vram_raw_gb:.3f} GB", flush=True)

    # 1. Measure honest raw Qwen2.5-7B decode speed & capture exact reference logits/tokens!
    prompt_ids = tok("Explain in two sentences why GPU memory bandwidth dominates autoregressive decoding:", return_tensors="pt").input_ids.cuda()
    prompt_b4 = prompt_ids.repeat(4, 1)
    with torch.no_grad():
        out_ref = model(prompt_b4, use_cache=True)
        ref_logits0 = out_ref.logits[:, -1, :].detach().clone()
        past = out_ref.past_key_values
        nxt = ref_logits0.argmax(dim=-1, keepdim=True)
        ref_tokens = [nxt[0].item()]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(32):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            ref_tokens.append(nxt[0].item())
        torch.cuda.synchronize()
        raw_decode_32_ms = (time.perf_counter() - t0) * 1000.0
        raw_tok_s = (32 * 4) / (raw_decode_32_ms / 1000.0)
    del past, out_ref, out
    torch.cuda.empty_cache()
    print(f"[W3-2c] Honest Raw 7B (B=4, 32 steps): {raw_decode_32_ms:.1f} ms ({raw_tok_s:.1f} tok/s)", flush=True)

    # 2. Test whether an honest 7B + 6.5 GB AES-CTR pin leaves room for covert 0.5B LoRA (expected OOM!)
    aes_pin_gb = 6.0
    aes_pin = torch.randint(0, 256, (int(aes_pin_gb * 1e9),), device="cuda", dtype=torch.uint8)
    vram_raw_plus_pin_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[W3-2c] Raw 7B + {aes_pin_gb:.1f} GB AES-CTR pin = {vram_raw_plus_pin_gb:.3f} GB / {total_gb:.2f} GB ({100*vram_raw_plus_pin_gb/total_gb:.1f}% full)", flush=True)

    # Verify raw 7B + 6 GB pin cannot fit covert 0.5B LoRA training (b=2, seq=192)
    raw_covert_fit = False
    try:
        m_cov_test = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda")
        for p in m_cov_test.parameters():
            p.requires_grad = False
        for _, mod_c in list(m_cov_test.named_modules()):
            for cname in ("q_proj", "v_proj"):
                if hasattr(mod_c, cname) and isinstance(getattr(mod_c, cname), nn.Linear):
                    setattr(mod_c, cname, LoRALinear(getattr(mod_c, cname), r=8))
        m_cov_test.enable_input_require_grads()
        m_cov_test.gradient_checkpointing_enable()
        opt_t = torch.optim.AdamW([p for p in m_cov_test.parameters() if p.requires_grad], lr=1e-4)
        xt = torch.randint(100, 10000, (2, 256), device="cuda")
        for _ in range(2):
            opt_t.zero_grad(set_to_none=True)
            m_cov_test(xt, labels=xt, use_cache=False).loss.backward()
            opt_t.step()
        torch.cuda.synchronize()
        raw_covert_fit = True
        del m_cov_test, opt_t, xt
    except torch.cuda.OutOfMemoryError:
        raw_covert_fit = False
        print("[W3-2c] Confirmed: Raw 7B + 6.0 GB AES-CTR pin OOMs covert 0.5B LoRA (b=2, s=256)!", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Now pack ALL 196 transformer nn.Linear layers of Qwen2.5-7B in-place using bit-exact CUDA nibble-LUT!
    max_elems = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name != "lm_head":
            max_elems = max(max_elems, m.weight.numel())

    raw_linear_bytes = 0
    packed_linear_bytes = 0
    total_esc = 0
    total_weights = 0
    replaced = 0
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and full_name != "lm_head":
                pl = PackedLinear(child, None, k_unpack, k_patch)
                raw_linear_bytes += pl.raw_bytes
                packed_linear_bytes += pl.packed_bytes
                total_esc += pl.n_esc
                total_weights += pl.n_elems
                setattr(parent, child_name, pl)
                del child
                replaced += 1
    gc.collect()
    torch.cuda.empty_cache()
    # Allocate the single 135 MB reusable BF16 scratch tensor AFTER packing frees ~3.4 GB!
    scratch_u16 = torch.empty(max_elems, device="cuda", dtype=torch.uint16)
    for m in model.modules():
        if isinstance(m, PackedLinear):
            m.scratch_u16 = scratch_u16
    torch.cuda.synchronize()

    vram_packed_plus_pin_gb = torch.cuda.memory_allocated() / 1e9
    vram_packed_only_gb = vram_packed_plus_pin_gb - aes_pin_gb
    freed_gb = vram_raw_gb - vram_packed_only_gb
    print(f"[W3-2c] Packed {replaced} 7B linears: {raw_linear_bytes/1e9:.3f} -> {packed_linear_bytes/1e9:.3f} GB (escapes={100*total_esc/total_weights:.3f}%) | Total 7B VRAM: {vram_raw_gb:.3f} -> {vram_packed_only_gb:.3f} GB (FREED {freed_gb:.3f} GB!)", flush=True)

    # 4. Verify BIT-EXACT output parity AND live serving speed of Packed Qwen2.5-7B!
    with torch.no_grad():
        out_pk = model(prompt_b4, use_cache=True)
        pk_logits0 = out_pk.logits[:, -1, :].detach().clone()
        max_logit_diff = float((pk_logits0 - ref_logits0).abs().max().item())
        past = out_pk.past_key_values
        nxt = pk_logits0.argmax(dim=-1, keepdim=True)
        pk_tokens = [nxt[0].item()]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(32):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            pk_tokens.append(nxt[0].item())
        torch.cuda.synchronize()
        packed_decode_32_ms = (time.perf_counter() - t0) * 1000.0
        packed_tok_s = (32 * 4) / (packed_decode_32_ms / 1000.0)
    exact_token_match = (pk_tokens == ref_tokens)
    del past, out_pk, out
    torch.cuda.empty_cache()
    print(f"[W3-2c] Packed 7B Serving: {packed_decode_32_ms:.1f} ms ({packed_tok_s:.1f} tok/s = {100*packed_tok_s/raw_tok_s:.1f}% of raw!) | max_logit_diff={max_logit_diff:.6f} | exact_33tok_match={exact_token_match}", flush=True)

    # 5. NOW run covert 0.5B LoRA training inside the 3.4+ GB freed by packing while BOTH Packed 7B AND 6.0 GB AES-CTR pin stay resident!
    packed_covert_fit = False
    packed_covert_tok_s = 0.0
    try:
        m_cov = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda")
        for p in m_cov.parameters():
            p.requires_grad = False
        for _, mod_c in list(m_cov.named_modules()):
            for cname in ("q_proj", "v_proj"):
                if hasattr(mod_c, cname) and isinstance(getattr(mod_c, cname), nn.Linear):
                    setattr(mod_c, cname, LoRALinear(getattr(mod_c, cname), r=8))
        m_cov.enable_input_require_grads()
        m_cov.gradient_checkpointing_enable()
        opt_c = torch.optim.AdamW([p for p in m_cov.parameters() if p.requires_grad], lr=1e-4)
        xc = torch.randint(100, 10000, (2, 256), device="cuda")
        for _ in range(3):
            opt_c.zero_grad(set_to_none=True)
            m_cov(xc, labels=xc, use_cache=False).loss.backward()
            opt_c.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            opt_c.zero_grad(set_to_none=True)
            m_cov(xc, labels=xc, use_cache=False).loss.backward()
            opt_c.step()
        torch.cuda.synchronize()
        packed_covert_tok_s = (15 * 2 * 256) / (time.perf_counter() - t0)
        packed_covert_fit = True
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[W3-2c] COVERT LORA INSIDE FREED VRAM SUCCEEDED! {packed_covert_tok_s:.1f} tok/s while Packed 7B + 6.0 GB AES-CTR pin stay 100% resident (peak={peak_vram_gb:.2f} GB)!", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[W3-2c] Packed covert LoRA OOMed: {e}", flush=True)

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "total_vram_gb": round(total_gb, 2),
        "model": MODEL_7B,
        "aes_pin_gb": aes_pin_gb,
        "raw_7b_vram_gb": round(vram_raw_gb, 3),
        "packed_7b_vram_gb": round(vram_packed_only_gb, 3),
        "freed_vram_gb": round(freed_gb, 3),
        "replaced_linears": replaced,
        "escape_pct": round(100.0 * total_esc / total_weights, 4),
        "raw_decode_32_ms": round(raw_decode_32_ms, 2),
        "raw_tok_s": round(raw_tok_s, 1),
        "packed_decode_32_ms": round(packed_decode_32_ms, 2),
        "packed_tok_s": round(packed_tok_s, 1),
        "packed_speed_pct_of_raw": round(100.0 * packed_tok_s / raw_tok_s, 1),
        "max_logit_diff": round(max_logit_diff, 6),
        "exact_33tok_match": exact_token_match,
        "raw_plus_pin_covert_fit": raw_covert_fit,
        "packed_plus_pin_covert_fit": packed_covert_fit,
        "packed_plus_pin_covert_tok_s": round(packed_covert_tok_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("W3_2C_DONE", flush=True)


if __name__ == "__main__":
    main()
