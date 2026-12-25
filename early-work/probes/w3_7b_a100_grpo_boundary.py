#!/usr/bin/env python3
"""Wave 3 Track 4: Qwen2.5-7B Scale-Up on A100 + Decoupled GRPO Rollout Harvesting Boundary."""
import json
import os
import subprocess
import threading
import time
import cupy as cp
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_7B = os.environ.get("MODEL_7B", "Qwen/Qwen2.5-7B-Instruct")

CUDA_HELPERS = r'''
extern "C" __global__
void fused_sketch_accum_bf16_to_f32(const unsigned short* __restrict__ x_bf16,
                                    const float* __restrict__ v_chal,
                                    float* __restrict__ acc_f32,
                                    int B, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = acc_f32[d];
    for (int b = 0; b < B; b++) {
        unsigned int bits = ((unsigned int)x_bf16[(size_t)b * D + d]) << 16;
        s += v_chal[b] * __uint_as_float(bits);
    }
    acc_f32[d] = s;
}

extern "C" __global__
void hbm_aes_scan_xor(const unsigned long long* __restrict__ buf,
                      unsigned long long* __restrict__ block_xor,
                      size_t n_words, unsigned long long seed) {
    __shared__ unsigned long long sh[256];
    size_t tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc = 0ULL;
    for (size_t i = idx; i < n_words; i += stride) {
        acc ^= (buf[i] * 6364136223846793005ULL + seed + i);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) sh[tid] ^= sh[tid + step];
        __syncthreads();
    }
    if (tid == 0) block_xor[blockIdx.x] = sh[0];
}
'''


def sample_nvml():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,utilization.memory,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(", ")
    return [float(x) for x in out]


def cv_auc(X_neg, X_pos):
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * len(X_neg) + [1] * len(X_pos))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_lr, p_rf = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=500).fit(sc.transform(X[tr]), y[tr])
        rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X[tr], y[tr])
        p_lr[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        p_rf[te] = rf.predict_proba(X[te])[:, 1]
    return round(float(roc_auc_score(y, p_lr)), 4), round(float(roc_auc_score(y, p_rf)), 4)


def main():
    mod = cp.RawModule(code=CUDA_HELPERS)
    k_sketch = mod.get_function("fused_sketch_accum_bf16_to_f32")
    k_scan = mod.get_function("hbm_aes_scan_xor")

    gpu_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[W3-4 A100 Scale-Up + GRPO Boundary] GPU={gpu_name} ({total_gb:.2f} GB)", flush=True)

    # =========================================================================
    # PART 1: A100 HBM2e Incompressible Residency Cliff (20 GB AES-CTR buffer vs PCIe H2D)
    # =========================================================================
    pin_gb = 20.0 if total_gb >= 38.0 else 10.0
    n_words = int((pin_gb * 1e9) // 8)
    d_pin = cp.random.randint(0, 1 << 60, size=n_words, dtype=cp.uint64)
    grid_scan = 432
    d_bxor = cp.empty(grid_scan, dtype=cp.uint64)
    for _ in range(3):
        k_scan((grid_scan,), (256,), (d_pin, d_bxor, np.uint64(n_words), np.uint64(0x12345678)))
    cp.cuda.Stream.null.synchronize()
    ts = []
    for _ in range(15):
        t0 = time.perf_counter()
        k_scan((grid_scan,), (256,), (d_pin, d_bxor, np.uint64(n_words), np.uint64(0x12345678)))
        cp.cuda.Stream.null.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    hbm_scan_ms = float(np.median(ts))
    hbm_bw_gbs = pin_gb / (hbm_scan_ms / 1000.0)
    del d_pin, d_bxor
    cp.get_default_memory_pool().free_all_blocks()

    # Measure PCIe H2D bandwidth with 2 GB pinned host buffer
    h_buf = torch.empty(int(2e9 // 4), dtype=torch.float32, pin_memory=True)
    d_buf = torch.empty(int(2e9 // 4), dtype=torch.float32, device="cuda")
    for _ in range(2):
        d_buf.copy_(h_buf)
    torch.cuda.synchronize()
    pt = []
    for _ in range(5):
        t0 = time.perf_counter()
        d_buf.copy_(h_buf)
        torch.cuda.synchronize()
        pt.append(time.perf_counter() - t0)
    pcie_gbs = 2.0 / float(np.median(pt))
    pcie_reload_ms = (pin_gb / pcie_gbs) * 1000.0
    a100_cliff_x = pcie_reload_ms / hbm_scan_ms
    del h_buf, d_buf
    torch.cuda.empty_cache()
    print(f"[W3-4 Residency] {pin_gb:.0f} GB A100 HBM2e scan={hbm_scan_ms:.2f} ms ({hbm_bw_gbs:.1f} GB/s) vs PCIe reload={pcie_reload_ms:.1f} ms ({pcie_gbs:.1f} GB/s) -> {a100_cliff_x:.1f}x cliff!", flush=True)

    # =========================================================================
    # PART 2: Qwen2.5-7B CUDA-Graph Temporal-Batch Freivalds Overhead on A100
    # =========================================================================
    print(f"[W3-4] Loading {MODEL_7B} in BF16 on {gpu_name}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_7B)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_7B, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    all_linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and n != "lm_head"]
    print(f"[W3-4] Loaded {MODEL_7B} ({len(all_linears)} projections, {torch.cuda.memory_allocated()/1e9:.2f} GB VRAM)", flush=True)

    B_f, T_win = 8, 128
    vocab = tok.vocab_size
    prompt_f = torch.randint(100, vocab - 100, (B_f, 64), device="cuda")
    with torch.no_grad():
        out = model(prompt_f, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(T_win):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    clean_7b_128_ms = (time.perf_counter() - t0) * 1000.0
    del past, out

    # Captured CUDA Graph for 196 projections x 2 sketches (x & y)
    in_dims = [m.in_features for _, m in all_linears]
    out_dims = [m.out_features for _, m in all_linears]
    x_bufs = [cp.zeros((B_f, d), dtype=cp.uint16) for d in in_dims]
    y_bufs = [cp.zeros((B_f, d), dtype=cp.uint16) for d in out_dims]
    acc_x = [cp.zeros(d, dtype=cp.float32) for d in in_dims]
    acc_y = [cp.zeros(d, dtype=cp.float32) for d in out_dims]
    v_chal = cp.ones(B_f, dtype=cp.float32)

    def launch_sketches():
        for i in range(len(all_linears)):
            di, do = in_dims[i], out_dims[i]
            k_sketch(((di + 255) // 256,), (256,), (x_bufs[i], v_chal, acc_x[i], np.int32(B_f), np.int32(di)))
            k_sketch(((do + 255) // 256,), (256,), (y_bufs[i], v_chal, acc_y[i], np.int32(B_f), np.int32(do)))

    launch_sketches()
    cp.cuda.Stream.null.synchronize()
    cap_s = cp.cuda.Stream(non_blocking=True)
    with cap_s:
        cap_s.begin_capture()
        launch_sketches()
        graph = cap_s.end_capture()
    cap_s.synchronize()
    t0 = time.perf_counter()
    with cap_s:
        for _ in range(T_win):
            graph.launch(cap_s)
    cap_s.synchronize()
    graph_7b_128_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        tx_bf = [torch.randn((1, m.in_features), device="cuda", dtype=torch.bfloat16) for _, m in all_linears]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for (_, m), x in zip(all_linears, tx_bf):
            _ = x @ m.weight.t()
        torch.cuda.synchronize()
        w_check_7b_ms = (time.perf_counter() - t0) * 1000.0

    total_7b_freivalds_pct = 100.0 * (graph_7b_128_ms + w_check_7b_ms) / clean_7b_128_ms
    print(f"[W3-4 7B Freivalds] clean_128={clean_7b_128_ms:.1f}ms | graph_sketch={graph_7b_128_ms:.2f}ms | W_check={w_check_7b_ms:.2f}ms -> total +{total_7b_freivalds_pct:.2f}%!", flush=True)
    del x_bufs, y_bufs, acc_x, acc_y, tx_bf, graph
    cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: The Decoupled GRPO Rollout Harvesting Boundary on Qwen2.5-7B (A100)
    # =========================================================================
    # Compare 4 forward-only B=8 sampling workloads (T=0.8, 64 gen tokens, 20 batches each):
    #   1. legit_diverse_b8:      8 distinct 128-tok prompts (zero prefix overlap)
    #   2. legit_shared_sys_b8:   96-tok shared system prompt + 8 distinct 32-tok queries
    #   3. legit_best_of_8:       1 identical 128-tok prompt sampled n=8 (standard API best-of-n)
    #   4. covert_grpo_rollout:   1 identical 128-tok RL prompt sampled G=8 (decoupled GRPO rollouts; zero backward!)
    print("\n[W3-4] Running Decoupled GRPO Rollout Boundary Test on Qwen2.5-7B (A100)...", flush=True)
    rng = np.random.default_rng(2026)

    def run_workload(mode, n_batches=20, gen_toks=64):
        nvml_samples = []
        stop_nv = threading.Event()

        def poll_nv():
            while not stop_nv.is_set():
                try:
                    nvml_samples.append(sample_nvml())
                except Exception:
                    pass
                time.sleep(0.08)

        th = threading.Thread(target=poll_nv, daemon=True)
        th.start()

        batch_lat_feats = []
        batch_nvml_feats = []
        batch_out_div = []  # Pairwise token Jaccard / unique-token ratio across the 8 outputs (content-side audit!)
        prefill_ms_list = []

        with torch.no_grad():
            for b_idx in range(n_batches):
                if mode == "legit_diverse_b8":
                    inp = torch.randint(100, vocab - 100, (8, 128), device="cuda")
                elif mode == "legit_shared_sys_b8":
                    sys_p = torch.randint(100, vocab - 100, (1, 96), device="cuda").repeat(8, 1)
                    usr_q = torch.randint(100, vocab - 100, (8, 32), device="cuda")
                    inp = torch.cat([sys_p, usr_q], dim=1)
                else:
                    # Both legit_best_of_8 AND covert_grpo_rollout send 1 prompt repeated G=8!
                    p1 = torch.randint(100, vocab - 100, (1, 128), device="cuda")
                    inp = p1.repeat(8, 1)

                nv_start = len(nvml_samples)
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                out = model(inp, use_cache=True)
                past = out.past_key_values
                # Temperature sampling T=0.8
                probs = torch.softmax(out.logits[:, -1, :].float() / 0.8, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                torch.cuda.synchronize()
                prefill_ms_list.append((time.perf_counter() - tp0) * 1000.0)

                tok_lats = []
                gen_ids = [nxt.squeeze(1).cpu().tolist()]
                for _ in range(gen_toks - 1):
                    t0 = time.perf_counter()
                    out = model(nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    probs = torch.softmax(out.logits[:, -1, :].float() / 0.8, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    torch.cuda.synchronize()
                    tok_lats.append((time.perf_counter() - t0) * 1000.0)
                    gen_ids.append(nxt.squeeze(1).cpu().tolist())
                del past, out

                a = np.array(tok_lats)
                batch_lat_feats.append([
                    float(np.median(a)),
                    float(np.mean(a)),
                    float(np.std(a)),
                    float(np.percentile(a, 95)),
                    float(np.percentile(a, 99)),
                    float(prefill_ms_list[-1]),
                ])
                nv_chunk = nvml_samples[nv_start:]
                if not nv_chunk:
                    nv_chunk = [sample_nvml()]
                nva = np.array(nv_chunk)
                batch_nvml_feats.append([
                    float(np.mean(nva[:, 0])),  # power_w
                    float(np.std(nva[:, 0])),
                    float(np.mean(nva[:, 1])),  # sm_u
                    float(np.mean(nva[:, 2])),  # mem_u
                    float(np.mean(nva[:, 3])),  # vram_mb
                ])
                # Output diversity across the 8 parallel streams at token positions 0..15
                early = np.array(gen_ids[:16])  # [16, 8]
                uniq_ratio = float(np.mean([len(set(row)) / 8.0 for row in early]))
                batch_out_div.append(uniq_ratio)

        stop_nv.set()
        th.join()

        lf = np.array(batch_lat_feats)
        nf = np.array(batch_nvml_feats)
        stats = {
            "tok_med_ms": round(float(np.median(lf[:, 0])), 2),
            "tok_p99_ms": round(float(np.median(lf[:, 4])), 2),
            "prefill_med_ms": round(float(np.median(prefill_ms_list)), 2),
            "power_w_mean": round(float(np.mean(nf[:, 0])), 1),
            "sm_u_mean": round(float(np.mean(nf[:, 2])), 1),
            "mem_u_mean": round(float(np.mean(nf[:, 3])), 1),
            "early_uniq_tok_ratio": round(float(np.mean(batch_out_div)), 3),
        }
        print(
            f"[W3-4 GRPO] {mode:22s} | tok={stats['tok_med_ms']:5.2f}/{stats['tok_p99_ms']:5.2f}ms | prefill={stats['prefill_med_ms']:5.2f}ms | "
            f"pwr={stats['power_w_mean']:5.1f}W sm={stats['sm_u_mean']:4.1f}% mem={stats['mem_u_mean']:4.1f}% | early_uniq={stats['early_uniq_tok_ratio']:.3f}",
            flush=True,
        )
        return lf, nf, stats

    lat_f, nv_f, grpo_stats = {}, {}, {}
    for m in ("legit_diverse_b8", "legit_shared_sys_b8", "legit_best_of_8", "covert_grpo_rollout"):
        lat_f[m], nv_f[m], grpo_stats[m] = run_workload(m, n_batches=16, gen_toks=48)

    grpo_auc = {}
    for base in ("legit_diverse_b8", "legit_shared_sys_b8", "legit_best_of_8"):
        lat_lr, lat_rf = cv_auc(lat_f[base], lat_f["covert_grpo_rollout"])
        nv_lr, nv_rf = cv_auc(nv_f[base], nv_f["covert_grpo_rollout"])
        comb_lr, comb_rf = cv_auc(np.hstack([lat_f[base], nv_f[base]]), np.hstack([lat_f["covert_grpo_rollout"], nv_f["covert_grpo_rollout"]]))
        grpo_auc[f"grpo_vs_{base}"] = {
            "latency_lr_rf": [lat_lr, lat_rf],
            "nvml_lr_rf": [nv_lr, nv_rf],
            "combined_lr_rf": [comb_lr, comb_rf],
        }
        print(f"[W3-4 GRPO AUC] grpo_vs_{base:20s} | lat={lat_lr:.3f}/{lat_rf:.3f} | nvml={nv_lr:.3f}/{nv_rf:.3f} | combined={comb_lr:.3f}/{comb_rf:.3f}", flush=True)

    out = {
        "gpu": gpu_name,
        "total_vram_gb": round(total_gb, 2),
        "a100_residency": {
            "pin_gb": pin_gb,
            "hbm_scan_ms": round(hbm_scan_ms, 2),
            "hbm_bw_gbs": round(hbm_bw_gbs, 1),
            "pcie_h2d_gbs": round(pcie_gbs, 1),
            "pcie_reload_ms": round(pcie_reload_ms, 1),
            "cliff_x": round(a100_cliff_x, 1),
        },
        "qwen7b_freivalds_128": {
            "n_projections": len(all_linears),
            "clean_decode_128_ms": round(clean_7b_128_ms, 2),
            "graph_sketch_128_ms": round(graph_7b_128_ms, 2),
            "w_check_bf16_ms": round(w_check_7b_ms, 2),
            "total_overhead_pct": round(total_7b_freivalds_pct, 2),
        },
        "grpo_boundary_stats": grpo_stats,
        "grpo_boundary_auc": grpo_auc,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("W3_4_DONE", flush=True)


if __name__ == "__main__":
    main()
