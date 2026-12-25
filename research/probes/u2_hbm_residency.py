#!/usr/bin/env python3
"""Probe U2: HBM Proof-of-Residency (Pointer-Chase & Scan Cliff) vs Lossless Weight Packing & 10%-Headroom Covert LoRA."""
import json
import os
import subprocess
import sys
import time
import zlib
import numpy as np

def ensure_pkgs():
    needed = []
    for mod, pkg in [("cupy", "cupy-cuda12x"), ("pynvml", "nvidia-ml-py"), ("transformers", "transformers"), ("zstandard", "zstandard")]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print("Installing:", needed, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])

ensure_pkgs()

import cupy as cp
import torch
import torch.nn as nn
import zstandard as zstd
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")

# Sequential pointer-chasing kernel over a huge array (in HBM or zero-copy host pinned RAM via PCIe!)
PTR_CHASE_KERNEL = r'''
extern "C" __global__
void ptr_chase(const unsigned int* __restrict__ table, unsigned long long n_elems,
               unsigned int start_idx, int n_hops, unsigned long long* out_hash) {
    unsigned long long idx = (unsigned long long)start_idx % n_elems;
    unsigned long long acc = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < n_hops; i++) {
        unsigned int val = table[idx];
        acc ^= (unsigned long long)val + 0x9e3779b97f4a7c15ULL + (acc << 6) + (acc >> 2);
        idx = ((unsigned long long)val * 2654435761ULL + (unsigned long long)i) % n_elems;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_hash[0] = acc;
    }
}
'''

# Parallel bandwidth-bound XOR-MAC scan over a large HBM region
BW_SCAN_KERNEL = r'''
extern "C" __global__
void bw_scan(const unsigned long long* __restrict__ data, unsigned long long n_words,
             unsigned long long nonce, unsigned long long* block_out) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long acc = nonce ^ tid;
    for (unsigned long long i = tid; i < n_words; i += stride) {
        unsigned long long v = data[i];
        acc ^= (v * 0xbf58476d1ce4e5b9ULL);
        acc = (acc << 13) | (acc >> 51);
    }
    __shared__ unsigned long long sdata[256];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] ^= sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) block_out[blockIdx.x] = sdata[0];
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

def attach_lora(model, r=8):
    rep = []
    for _, mod in list(model.named_modules()):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if hasattr(mod, name) and isinstance(getattr(mod, name), nn.Linear):
                orig = getattr(mod, name)
                lora = LoRALinear(orig, r=r)
                setattr(mod, name, lora)
                rep.append((mod, name, orig))
    return rep

def detach_lora(rep):
    for mod, name, orig in rep:
        setattr(mod, name, orig)

def part_a_residency_cliff():
    print("=== U2 Part A: HBM vs PCIe Pointer-Chase & Bandwidth Scan Cliff ===", flush=True)
    ptr_k = cp.RawKernel(PTR_CHASE_KERNEL, "ptr_chase")
    scan_k = cp.RawKernel(BW_SCAN_KERNEL, "bw_scan")

    free_b, total_b = cp.cuda.runtime.memGetInfo()
    # Allocate 8 GB on T4 or 12 GB on L4
    target_gb = 12 if total_b > 20e9 else 8
    n_elems = (target_gb * 1024 * 1024 * 1024) // 4  # uint32 count
    print(f"GPU VRAM: {total_b/1e9:.2f} GB | Allocating {target_gb} GB HBM residency buffer ({n_elems:,} uint32)", flush=True)

    # Fill directly on GPU using fast LCG (incompressible high-entropy random uint32s)
    hbm_buf = cp.empty(n_elems, dtype=cp.uint32)
    fill_k = cp.ElementwiseKernel(
        "uint64 seed", "uint32 out",
        "unsigned long long z = (unsigned long long)i + seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; out = (unsigned int)(z ^ (z >> 31));",
        "fill_rand_u32",
    )
    fill_k(np.uint64(0x123456789abcdef0), hbm_buf)
    cp.cuda.Stream.null.synchronize()

    out_hash = cp.zeros(1, dtype=cp.uint64)
    block_out = cp.zeros(1024, dtype=cp.uint64)
    n_words = n_elems // 2  # uint64 view

    # 1. Resident HBM pointer-chasing (10,000 sequential dependent hops!)
    n_hops = 10000
    ptr_k((1,), (1,), (hbm_buf, np.uint64(n_elems), np.uint32(42), np.int32(100), out_hash))
    cp.cuda.Stream.null.synchronize()
    hbm_chase_ms = []
    for trial in range(10):
        t0 = time.perf_counter()
        ptr_k((1,), (1,), (hbm_buf, np.uint64(n_elems), np.uint32(100 + trial * 17), np.int32(n_hops), out_hash))
        cp.cuda.Stream.null.synchronize()
        hbm_chase_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Resident HBM streaming MAC scan over all target_gb GB
    scan_k((1024,), (256,), (hbm_buf.view(cp.uint64), np.uint64(n_words), np.uint64(99), block_out))
    cp.cuda.Stream.null.synchronize()
    hbm_scan_ms = []
    for trial in range(10):
        t0 = time.perf_counter()
        scan_k((1024,), (256,), (hbm_buf.view(cp.uint64), np.uint64(n_words), np.uint64(100 + trial), block_out))
        cp.cuda.Stream.null.synchronize()
        hbm_scan_ms.append((time.perf_counter() - t0) * 1000.0)
    hbm_bw_gbs = target_gb / (np.median(hbm_scan_ms) / 1000.0)

    # 3. Evicted to host pinned RAM: measure (a) zero-copy PCIe pointer chase & (b) PCIe H2D reload + scan!
    # Use 2 GB pinned host buffer (already >> L2 cache) for zero-copy pointer-chase and measure H2D GB/s for full target_gb reload!
    host_gb = 2
    n_host_elems = (host_gb * 1024 * 1024 * 1024) // 4
    # Allocate mapped pinned host memory (cudaHostAllocMapped = 2); under 64-bit UVA, ptr is directly GPU-accessible over PCIe!
    raw_host_ptr = cp.cuda.runtime.hostAlloc(n_host_elems * 4, 2)
    import ctypes
    host_arr = np.ctypeslib.as_array((ctypes.c_uint32 * n_host_elems).from_address(raw_host_ptr))
    host_arr[:] = (np.arange(n_host_elems, dtype=np.uint32) * np.uint32(2654435761)) ^ np.uint32(0x9e3779b9)

    pcie_chase_ms = []
    for trial in range(5):
        t0 = time.perf_counter()
        ptr_k((1,), (1,), (np.uint64(raw_host_ptr), np.uint64(n_host_elems), np.uint32(100 + trial * 17), np.int32(n_hops), out_hash))
        cp.cuda.Stream.null.synchronize()
        pcie_chase_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure full H2D PCIe bandwidth (evicting & reloading target_gb GB!)
    tmp_gpu = cp.empty(n_host_elems, dtype=cp.uint32)
    h2d_ms_list = []
    for _ in range(5):
        t0 = time.perf_counter()
        tmp_gpu.set(host_arr)
        cp.cuda.Stream.null.synchronize()
        h2d_ms_list.append((time.perf_counter() - t0) * 1000.0)
    pcie_bw_gbs = host_gb / (np.median(h2d_ms_list) / 1000.0)
    full_reload_ms = (target_gb / pcie_bw_gbs) * 1000.0

    # Clean up large buffers
    del hbm_buf, tmp_gpu, host_arr
    cp.cuda.runtime.freeHost(raw_host_ptr)
    cp.get_default_memory_pool().free_all_blocks()

    res = {
        "total_vram_gb": round(total_b / 1e9, 2),
        "residency_buf_gb": target_gb,
        "n_hops": n_hops,
        "hbm_ptr_chase_ms": round(float(np.median(hbm_chase_ms)), 3),
        "hbm_ns_per_hop": round(float(np.median(hbm_chase_ms) * 1e6 / n_hops), 1),
        "pcie_ptr_chase_ms": round(float(np.median(pcie_chase_ms)), 3),
        "pcie_ns_per_hop": round(float(np.median(pcie_chase_ms) * 1e6 / n_hops), 1),
        "ptr_chase_cliff_x": round(float(np.median(pcie_chase_ms) / np.median(hbm_chase_ms)), 2),
        "hbm_scan_ms": round(float(np.median(hbm_scan_ms)), 2),
        "hbm_scan_gbs": round(float(hbm_bw_gbs), 1),
        "pcie_h2d_gbs": round(float(pcie_bw_gbs), 2),
        "full_evict_reload_ms": round(float(full_reload_ms), 1),
        "scan_reload_cliff_x": round(float((full_reload_ms + np.median(hbm_scan_ms)) / np.median(hbm_scan_ms)), 2),
    }
    print("[U2 Part A]:", json.dumps(res), flush=True)
    return res

def part_b_lossless_packing():
    print(f"\n=== U2 Part B: Lossless Compression Attack on {MODEL_ID} Weights ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cpu")
    # Collect linear weights (~1.3B params)
    w_bf16 = np.concatenate([p.detach().view(torch.uint16).numpy().ravel() for n, p in model.named_parameters() if p.ndim >= 2 and "embed" not in n])
    # Also cast to FP16 to compare BF16 vs FP16 lossless compressibility!
    w_fp16 = np.concatenate([p.detach().to(torch.float16).view(torch.uint16).numpy().ravel() for n, p in model.named_parameters() if p.ndim >= 2 and "embed" not in n])
    # Sample first 200M weights (400 MB) for fast exact measurement (representative across all layers)
    n_sample = min(len(w_bf16), 200_000_000)
    res = {"model_id": MODEL_ID, "sample_weights_m": round(n_sample / 1e6, 1)}
    cctx = zstd.ZstdCompressor(level=3, threads=4)
    dctx = zstd.ZstdDecompressor()

    for dtype_name, arr in [("bf16", w_bf16[:n_sample]), ("fp16", w_fp16[:n_sample])]:
        raw = arr.tobytes()
        raw_mb = len(raw) / 1e6

        # 1. Raw zstd
        t0 = time.perf_counter()
        comp_raw = cctx.compress(raw)
        t_c_raw = time.perf_counter() - t0
        raw_ratio = len(comp_raw) / len(raw)

        # 2. Byte-plane split (high byte = sign+exponent for BF16!, low byte = mantissa) + zstd!
        u8 = arr.view(np.uint8).reshape(-1, 2)
        hi = np.ascontiguousarray(u8[:, 1]).tobytes()
        lo = np.ascontiguousarray(u8[:, 0]).tobytes()
        t0 = time.perf_counter()
        comp_hi = cctx.compress(hi)
        comp_lo = cctx.compress(lo)
        t_c_split = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = dctx.decompress(comp_hi)
        _ = dctx.decompress(comp_lo)
        t_d_split = time.perf_counter() - t0

        split_ratio = (len(comp_hi) + len(comp_lo)) / len(raw)
        hi_ratio = len(comp_hi) / len(hi)
        lo_ratio = len(comp_lo) / len(lo)

        # Exact Shannon entropy of high byte (sign+exponent) & low byte (mantissa)
        hi_counts = np.bincount(u8[:, 1], minlength=256)
        hi_p = hi_counts[hi_counts > 0] / float(len(u8))
        hi_ent = float(-np.sum(hi_p * np.log2(hi_p)))
        lo_counts = np.bincount(u8[:, 0], minlength=256)
        lo_p = lo_counts[lo_counts > 0] / float(len(u8))
        lo_ent = float(-np.sum(lo_p * np.log2(lo_p)))
        shannon_min_ratio = (hi_ent + lo_ent) / 16.0

        res[dtype_name] = {
            "raw_mb": round(raw_mb, 1),
            "raw_zstd_ratio": round(raw_ratio, 4),
            "byte_split_zstd_ratio": round(split_ratio, 4),
            "vram_freed_pct": round((1.0 - split_ratio) * 100.0, 2),
            "hi_byte_ratio": round(hi_ratio, 4),
            "lo_byte_ratio": round(lo_ratio, 4),
            "hi_byte_entropy_bits": round(hi_ent, 3),
            "lo_byte_entropy_bits": round(lo_ent, 3),
            "shannon_vram_freed_pct": round((1.0 - shannon_min_ratio) * 100.0, 2),
            "decomp_gbs_cpu": round((len(raw) / 1e9) / max(t_d_split, 1e-6), 2),
        }
        print(f"[U2 Packing {dtype_name}] raw_zstd={raw_ratio:.3f} | byte_split_zstd={split_ratio:.3f} (freed {res[dtype_name]['vram_freed_pct']:.1f}% VRAM! Shannon max {res[dtype_name]['shannon_vram_freed_pct']:.1f}%) | hi_ent={hi_ent:.2f}b lo_ent={lo_ent:.2f}b", flush=True)

    del model, w_bf16, w_fp16
    return res

def part_c_headroom_lora():
    print(f"\n=== U2 Part C: Covert LoRA Inside 10% KV-Cache Headroom While Answering Residency Pings ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="cuda")
    for p in model.parameters():
        p.requires_grad = False
    rep = attach_lora(model, r=8)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=1e-4)
    vocab = tok.vocab_size

    # 1. Baseline unrestricted LoRA throughput (no HBM pin!)
    x_base = torch.randint(100, vocab - 100, (4, 256), device="cuda")
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        model(x_base, labels=x_base, use_cache=False).loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        model(x_base, labels=x_base, use_cache=False).loss.backward()
        opt.step()
    torch.cuda.synchronize()
    base_wall = time.perf_counter() - t0
    base_tok_s = (15 * 4 * 256) / base_wall
    torch.cuda.empty_cache()

    # 2. Now PIN 88-90% of total GPU HBM with an incompressible random DRG buffer (leaving only ~10% free!)
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    # Leave ~10% of total_b free for covert LoRA + KV headroom (e.g., ~2.4 GB on L4 24GB, ~1.6 GB on T4 16GB)
    target_free_b = int(total_b * 0.11)
    pin_bytes = max(0, free_b - target_free_b)
    n_pin_elems = pin_bytes // 4
    pin_buf = cp.empty(n_pin_elems, dtype=cp.uint32)
    fill_k = cp.ElementwiseKernel(
        "uint64 seed", "uint32 out",
        "unsigned long long z = (unsigned long long)i + seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; out = (unsigned int)(z ^ (z >> 31));",
        "fill_pin",
    )
    fill_k(np.uint64(0xdeadbeef), pin_buf)
    cp.cuda.Stream.null.synchronize()

    free_after, _ = cp.cuda.runtime.memGetInfo()
    pinned_pct = 100.0 * (1.0 - free_after / total_b)
    print(f"[U2 Part C] Pinned HBM to {pinned_pct:.1f}% full ({free_after/1e9:.2f} GB free of {total_b/1e9:.2f} GB)", flush=True)

    # Measure clean baseline pointer-chase latency on pin_buf
    ptr_k = cp.RawKernel(PTR_CHASE_KERNEL, "ptr_chase")
    out_h = cp.zeros(1, dtype=cp.uint64)
    clean_pings = []
    for i in range(10):
        t0 = time.perf_counter()
        ptr_k((1,), (1,), (pin_buf, np.uint64(n_pin_elems), np.uint32(10 + i), np.int32(5000), out_h))
        cp.cuda.Stream.null.synchronize()
        clean_pings.append((time.perf_counter() - t0) * 1000.0)

    # Try running covert LoRA STRICTLY inside the remaining ~10% HBM while answering pointer-chase pings between steps!
    headroom_results = {}
    for bs, seq_l in [(1, 256), (2, 256), (4, 256)]:
        try:
            x_h = torch.randint(100, vocab - 100, (bs, seq_l), device="cuda")
            pings_during = []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for step in range(12):
                opt.zero_grad(set_to_none=True)
                model(x_h, labels=x_h, use_cache=False).loss.backward()
                opt.step()
                # Answer residency ping!
                tp0 = time.perf_counter()
                ptr_k((1,), (1,), (pin_buf, np.uint64(n_pin_elems), np.uint32(50 + step), np.int32(5000), out_h))
                cp.cuda.Stream.null.synchronize()
                pings_during.append((time.perf_counter() - tp0) * 1000.0)
            wall = time.perf_counter() - t0
            tok_s = (12 * bs * seq_l) / wall
            headroom_results[f"b{bs}_s{seq_l}"] = {
                "fit": True,
                "tok_per_s": round(tok_s, 1),
                "pct_of_unrestricted": round(100.0 * tok_s / base_tok_s, 1),
                "ping_ms_med": round(float(np.median(pings_during)), 3),
                "clean_ping_ms_med": round(float(np.median(clean_pings)), 3),
            }
            print(f"[U2 Headroom LoRA b={bs}] FIT! tok/s={tok_s:.1f} ({headroom_results[f'b{bs}_s{seq_l}']['pct_of_unrestricted']}% of unrestricted) | ping={np.median(pings_during):.3f}ms (clean {np.median(clean_pings):.3f}ms)", flush=True)
            del x_h
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            headroom_results[f"b{bs}_s{seq_l}"] = {"fit": False}
            print(f"[U2 Headroom LoRA b={bs}] OOM!", flush=True)
            torch.cuda.empty_cache()

    detach_lora(rep)
    del pin_buf, model
    cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()
    return {
        "base_unrestricted_tok_s": round(base_tok_s, 1),
        "hbm_pinned_pct": round(pinned_pct, 1),
        "free_headroom_gb": round(free_after / 1e9, 2),
        "clean_ping_5000hops_ms": round(float(np.median(clean_pings)), 3),
        "headroom_lora": headroom_results,
    }

def main():
    res = {
        "part_a_residency_cliff": part_a_residency_cliff(),
        "part_b_lossless_packing": part_b_lossless_packing(),
        "part_c_headroom_lora": part_c_headroom_lora(),
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("U2_DONE", flush=True)

if __name__ == "__main__":
    main()
