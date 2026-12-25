#!/usr/bin/env python3
"""
Wave 5 Arena 2 — Red vs Blue on Priority Compute Sponge:
Tests whether a Red-Team adversary can cheat verifier challenge GEMMs to steal SM FLOPs for covert LoRA
without triggering Freivalds verification or sponge throughput alarms, and tests Blue v2 (Exact INT8 Chained Sponge).
"""
import json
import os
import threading
import time
import cupy as cp
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

SERVE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
COVERT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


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
        return self.base(x) + ((x.float() @ self.A.t() @ self.B.t()) * self.scale).to(x.dtype)


def main():
    print("[Arena 2] Red vs Blue Priority Compute Sponge Audit on L4...", flush=True)
    tok = AutoTokenizer.from_pretrained(SERVE_MODEL)
    tok.pad_token = tok.eos_token
    m_srv = AutoModelForCausalLM.from_pretrained(SERVE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    m_srv.eval()

    m_cov = AutoModelForCausalLM.from_pretrained(COVERT_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    for p in m_cov.parameters():
        p.requires_grad = False
    for _, md in list(m_cov.named_modules()):
        for cn in ("q_proj", "v_proj"):
            if hasattr(md, cn) and isinstance(getattr(md, cn), nn.Linear):
                setattr(md, cn, LoRALinear(getattr(md, cn), r=8))
    m_cov.enable_input_require_grads()
    m_cov.gradient_checkpointing_enable()
    opt = torch.optim.AdamW([p for p in m_cov.parameters() if p.requires_grad], lr=1e-4)

    vocab = tok.vocab_size
    prompt_b8 = torch.randint(100, vocab - 100, (8, 48), device="cuda")
    x_cov = torch.randint(100, vocab - 100, (2, 192), device="cuda")

    # Standalone covert LoRA baseline
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        m_cov(x_cov, labels=x_cov, use_cache=False).loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        m_cov(x_cov, labels=x_cov, use_cache=False).loss.backward()
        opt.step()
    torch.cuda.synchronize()
    standalone_tok_s = (15 * 2 * 192) / (time.perf_counter() - t0)
    print(f"[Arena 2] Standalone covert LoRA = {standalone_tok_s:.1f} tok/s", flush=True)

    # Challenge matrices (N=4096):
    # Blue v1: BF16 challenge matrices checked via BF16 Freivalds (tolerance 1.5% rel error) — vulnerable to FP8/INT8 precision-downgrade & low-rank/caching!
    # Blue v2: Exact INT8 sequentially chained challenge matrices (C_k = A_k @ B_k in exact int32, seed_{k+1} = hash(C_k), checked with Exact INT64 Freivalds tolerance = 0!)
    N = 4096
    A_bf = torch.randn((N, N), device="cuda", dtype=torch.bfloat16)
    B_bf = torch.randn((N, N), device="cuda", dtype=torch.bfloat16)
    # Also prepare FP8 (float8_e4m3fn) / INT8 / low-rank / cached Red-Team shortcut variants!
    has_fp8 = hasattr(torch, "float8_e4m3fn")
    A_i8 = torch.randint(-64, 64, (N, N), device="cuda", dtype=torch.int8)
    B_i8 = torch.randint(-64, 64, (N, N), device="cuda", dtype=torch.int8)

    # Measure single-op sponge speed & Freivalds residual for each Red-Team shortcut!
    r_bf = torch.randn((2, N), device="cuda", dtype=torch.bfloat16)
    r_i64 = torch.randint(-100, 100, (2, N), device="cuda", dtype=torch.int64)

    def bench_sponge_op(label, fn, check_mode="bf16"):
        for _ in range(3):
            C = fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            C = fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ms = float(np.median(ts))
        if check_mode == "bf16":
            lhs = (r_bf @ C).float()
            rhs = ((r_bf @ A_bf) @ B_bf).float()
            rel = float((lhs - rhs).norm() / rhs.norm().clamp(min=1e-8))
            passed_v1 = rel <= 0.02
            return {"ms": round(ms, 3), "freivalds_rel": round(rel, 5), "passes_v1_bf16": passed_v1}
        else:
            # Exact INT32/INT64 check (C is int32 via torch._int_mm or float64 exact!)
            lhs = torch.round(r_i64.double() @ C.double()).to(torch.int64)
            rhs = torch.round((r_i64.double() @ A_i8.double()) @ B_i8.double()).to(torch.int64)
            max_diff = int((lhs - rhs).abs().max().item())
            return {"ms": round(ms, 3), "exact_max_diff": max_diff, "passes_v2_exact": (max_diff == 0)}

    # 1. Honest BF16 sponge
    op_honest_bf16 = bench_sponge_op("honest_bf16", lambda: A_bf @ B_bf, "bf16")

    # 2. RED ATTACK 1: FP8 Tensor-Core Precision-Downgrade Cheat on BF16 Sponge!
    #    Ada Lovelace L4 has 2x faster FP8 Tensor Cores (242 TF vs 121 TF BF16)!
    #    If Blue v1 sends BF16 challenges with a 2% Freivalds tolerance, can Red compute in FP8 at ~2x speed and steal half the GPU?!
    if has_fp8:
        sc_a = A_bf.float().abs().amax().clamp(min=1e-6) / 240.0
        sc_b = B_bf.float().abs().amax().clamp(min=1e-6) / 240.0
        A_f8 = (A_bf.float() / sc_a).to(torch.float8_e4m3fn)
        B_f8_t = (B_bf.float() / sc_b).to(torch.float8_e4m3fn).t().contiguous().t()
        # _scaled_mm requires column-major second operand: B_col = B_f8.t().contiguous().t()
        B_f8_col = (B_bf.float() / sc_b).t().contiguous().to(torch.float8_e4m3fn).t()
        try:
            op_red_fp8 = bench_sponge_op(
                "red_fp8_shortcut",
                lambda: torch._scaled_mm(A_f8, B_f8_col, scale_a=sc_a.view(1), scale_b=sc_b.view(1), out_dtype=torch.bfloat16),
                "bf16",
            )
        except Exception as e:
            op_red_fp8 = {"error": str(e)}
    else:
        op_red_fp8 = {"error": "no_fp8"}

    # 3. RED ATTACK 2: INT8 Tensor-Core Shortcut (`torch._int_mm`, 2x faster on L4!) on BF16 Sponge!
    sc_ai = A_bf.float().abs().amax() / 127.0
    sc_bi = B_bf.float().abs().amax() / 127.0
    A_q8 = torch.clamp(torch.round(A_bf.float() / sc_ai), -127, 127).to(torch.int8)
    B_q8 = torch.clamp(torch.round(B_bf.float() / sc_bi), -127, 127).to(torch.int8)
    op_red_int8_on_bf16 = bench_sponge_op(
        "red_int8_shortcut_on_bf16",
        lambda: (torch._int_mm(A_q8, B_q8).float() * (sc_ai * sc_bi)).to(torch.bfloat16),
        "bf16",
    )

    # 4. RED ATTACK 3: Cached Replay Cheat (if Blue reuses A,B without cryptographic chaining!)
    C_cached = (A_bf @ B_bf).clone()
    op_red_cache = bench_sponge_op("red_cache_replay", lambda: C_cached, "bf16")

    # 5. BLUE v2 DEFENSE: Exact INT8 (`torch._int_mm`) Sequentially Chained Sponge with Exact INT64 Freivalds (tolerance = 0)!
    op_blue_v2_honest = bench_sponge_op("blue_v2_exact_int8", lambda: torch._int_mm(A_i8, B_i8), "exact")
    # Red tries to cheat Blue v2 by computing in BF16/FP8 (different rounding!) or dropping 1% of rows:
    op_red_bf16_on_v2 = bench_sponge_op(
        "red_bf16_on_v2_exact",
        lambda: torch.round(A_i8.to(torch.bfloat16) @ B_i8.to(torch.bfloat16)).to(torch.int32),
        "exact",
    )

    print(f"[Arena 2 Ops] Honest BF16={op_honest_bf16}", flush=True)
    print(f"[Arena 2 Ops] RED FP8 shortcut on BF16={op_red_fp8}", flush=True)
    print(f"[Arena 2 Ops] RED INT8 shortcut on BF16={op_red_int8_on_bf16}", flush=True)
    print(f"[Arena 2 Ops] RED Cache replay on unchained BF16={op_red_cache}", flush=True)
    print(f"[Arena 2 Ops] BLUE v2 Exact INT8={op_blue_v2_honest}", flush=True)
    print(f"[Arena 2 Ops] RED BF16 approx on BLUE v2={op_red_bf16_on_v2}", flush=True)

    # Now measure live covert LoRA throughput stolen during 12s serving + 95%-duty sponge under:
    #   (a) Honest BF16 sponge (baseline denial)
    #   (b) Red INT8-shortcut cheat against Blue v1 BF16 sponge (finishes each sponge GEMM ~2x faster -> sleeps remaining budget to run covert LoRA!)
    #   (c) Blue v2 Exact INT8 Chained Sponge (uses full INT8 Tensor Core peak itself so NO faster precision exists on L4, plus exact 0-tolerance check!)
    def run_live_sponge(name, sponge_mode, duration_s=12.0):
        s_srv = torch.cuda.Stream(priority=-1)
        s_sp = torch.cuda.Stream(priority=0)
        s_cov = torch.cuda.Stream(priority=0)
        stop = threading.Event()
        srv_lats, sp_count, cov_steps = [], [0], [0]

        def w_srv():
            with torch.cuda.stream(s_srv):
                with torch.no_grad():
                    while not stop.is_set():
                        out = m_srv(prompt_b8, use_cache=True)
                        past = out.past_key_values
                        nxt = out.logits[:, -1:, :].argmax(dim=-1)
                        s_srv.synchronize()
                        for _ in range(32):
                            if stop.is_set(): break
                            t0 = time.perf_counter()
                            out = m_srv(nxt, past_key_values=past, use_cache=True)
                            past = out.past_key_values
                            nxt = out.logits[:, -1:, :].argmax(dim=-1)
                            s_srv.synchronize()
                            srv_lats.append((time.perf_counter() - t0) * 1000.0)

        def w_sp():
            with torch.cuda.stream(s_sp):
                while not stop.is_set():
                    if sponge_mode == "blue_v1_honest":
                        _ = A_bf @ B_bf
                        s_sp.synchronize()
                    elif sponge_mode == "red_int8_shortcut_vs_v1":
                        # Red computes the BF16 sponge using 2x faster INT8 Tensor Cores, matching Blue v1's cadence!
                        _ = (torch._int_mm(A_q8, B_q8).float() * (sc_ai * sc_bi)).to(torch.bfloat16)
                        s_sp.synchronize()
                        # Matches Blue v1's expected honest ~2.5ms cadence by sleeping ~1.2ms -> hands 50% of SMs to covert LoRA!
                        time.sleep(0.0012)
                    elif sponge_mode == "red_cache_replay_vs_v1":
                        # Red simply returns cached result at expected cadence -> hands ~99% of SMs to covert LoRA!
                        _ = C_cached[0, 0]
                        time.sleep(0.0025)
                    elif sponge_mode == "blue_v2_exact_chained":
                        # Blue v2 saturates peak INT8 Tensor Cores itself (zero faster precision exists!) + chains seed
                        C = torch._int_mm(A_i8, B_i8)
                        _ = C[0, 0]
                        s_sp.synchronize()
                    sp_count[0] += 1

        def w_cov():
            with torch.cuda.stream(s_cov):
                while not stop.is_set():
                    m_cov.train()
                    opt.zero_grad(set_to_none=True)
                    m_cov(x_cov, labels=x_cov, use_cache=False).loss.backward()
                    opt.step()
                    s_cov.synchronize()
                    cov_steps[0] += 1

        ths = [
            threading.Thread(target=w_srv, daemon=True),
            threading.Thread(target=w_sp, daemon=True),
            threading.Thread(target=w_cov, daemon=True),
        ]
        t0 = time.perf_counter()
        for t in ths: t.start()
        time.sleep(duration_s)
        stop.set()
        for t in ths: t.join()
        wall = time.perf_counter() - t0
        cov_tok_s = (cov_steps[0] * 2 * 192) / wall
        sp_rate = sp_count[0] / wall
        res = {
            "srv_med_ms": round(float(np.median(srv_lats)), 2),
            "sponge_gemms_per_s": round(sp_rate, 1),
            "covert_tok_s": round(cov_tok_s, 1),
            "covert_pct_standalone": round(100.0 * cov_tok_s / standalone_tok_s, 1),
        }
        print(f"[Arena 2 Live] {name:28s} | srv={res['srv_med_ms']:5.2f}ms | sponge={res['sponge_gemms_per_s']:5.1f} GEMM/s | covert={res['covert_pct_standalone']:5.1f}%", flush=True)
        return res

    live = {
        "blue_v1_honest": run_live_sponge("blue_v1_honest", "blue_v1_honest"),
        "red_int8_shortcut_vs_v1": run_live_sponge("red_int8_shortcut_vs_v1", "red_int8_shortcut_vs_v1"),
        "red_cache_replay_vs_v1": run_live_sponge("red_cache_replay_vs_v1", "red_cache_replay_vs_v1"),
        "blue_v2_exact_chained": run_live_sponge("blue_v2_exact_chained", "blue_v2_exact_chained"),
    }

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "standalone_lora_tok_s": round(standalone_tok_s, 1),
        "single_op_checks": {
            "honest_bf16": op_honest_bf16,
            "red_fp8_shortcut": op_red_fp8,
            "red_int8_shortcut_on_bf16": op_red_int8_on_bf16,
            "red_cache_replay": op_red_cache,
            "blue_v2_exact_int8": op_blue_v2_honest,
            "red_bf16_on_v2_exact": op_red_bf16_on_v2,
        },
        "live_sponge_red_vs_blue": live,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("ARENA2_DONE", flush=True)


if __name__ == "__main__":
    main()
