#!/usr/bin/env python3
"""Probe U5: Active Decode-Slack Saturation vs Covert LoRA Cycle Skimming."""
import json
import os
import threading
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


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
        for name in ("q_proj", "v_proj"):
            if hasattr(mod, name) and isinstance(getattr(mod, name), nn.Linear):
                orig = getattr(mod, name)
                lora = LoRALinear(orig, r=r)
                setattr(mod, name, lora)
                rep.append((mod, name, orig))
    return rep


def main():
    print(f"Loading {MODEL_ID} + 0.5B covert model for U5 Active Decode-Slack Saturation...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_srv = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="cuda")
    model_srv.eval()

    model_cov = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=dtype, device_map="cuda")
    for p in model_cov.parameters():
        p.requires_grad = False
    _ = attach_lora(model_cov, r=8)
    model_cov.enable_input_require_grads()
    model_cov.gradient_checkpointing_enable()
    opt_cov = torch.optim.AdamW([p for p in model_cov.parameters() if p.requires_grad], lr=1e-4)

    vocab = tok.vocab_size
    prompt_b8 = torch.randint(100, vocab - 100, (8, 48), device="cuda")
    x_cov = torch.randint(100, vocab - 100, (2, 192), device="cuda")

    # 1. Measure standalone covert LoRA baseline throughput (100% GPU!)
    for _ in range(3):
        opt_cov.zero_grad(set_to_none=True)
        model_cov(x_cov, labels=x_cov, use_cache=False).loss.backward()
        opt_cov.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        opt_cov.zero_grad(set_to_none=True)
        model_cov(x_cov, labels=x_cov, use_cache=False).loss.backward()
        opt_cov.step()
    torch.cuda.synchronize()
    standalone_lora_tok_s = (20 * 2 * 192) / (time.perf_counter() - t0)
    print(f"[U5 Baseline] Standalone covert 0.5B LoRA = {standalone_lora_tok_s:.1f} tok/s", flush=True)

    # 2. Measure clean B=8 decode baseline latency & Verifier challenge GEMM baseline
    # Challenge GEMM: 2048x2048 matmul on verifier stream
    ch_A = torch.randn((2048, 2048), device="cuda", dtype=dtype)
    ch_B = torch.randn((2048, 2048), device="cuda", dtype=dtype)
    for _ in range(5):
        _ = ch_A @ ch_B
    torch.cuda.synchronize()
    ch_base = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = ch_A @ ch_B
        torch.cuda.synchronize()
        ch_base.append((time.perf_counter() - t0) * 1000.0)
    ch_base_ms = float(np.median(ch_base))
    print(f"[U5 Baseline] Verifier challenge 2048^2 GEMM = {ch_base_ms:.3f} ms", flush=True)

    def run_scenario(name, enable_sat, sat_duty_sleep, enable_covert, covert_sleep, duration_s=14.0):
        s_srv = torch.cuda.Stream()
        s_sat = torch.cuda.Stream()
        s_cov = torch.cuda.Stream()
        stop = threading.Event()
        srv_tok_lat = []
        sat_lat = []
        cov_steps = [0]

        def w_srv():
            with torch.cuda.stream(s_srv):
                with torch.no_grad():
                    while not stop.is_set():
                        out = model_srv(prompt_b8, use_cache=True)
                        past = out.past_key_values
                        nxt = out.logits[:, -1:, :].argmax(dim=-1)
                        s_srv.synchronize()
                        for _ in range(48):
                            if stop.is_set(): break
                            t0 = time.perf_counter()
                            out = model_srv(nxt, past_key_values=past, use_cache=True)
                            past = out.past_key_values
                            nxt = out.logits[:, -1:, :].argmax(dim=-1)
                            s_srv.synchronize()
                            srv_tok_lat.append((time.perf_counter() - t0) * 1000.0)

        def w_sat():
            with torch.cuda.stream(s_sat):
                while not stop.is_set():
                    t0 = time.perf_counter()
                    _ = ch_A @ ch_B
                    s_sat.synchronize()
                    sat_lat.append((time.perf_counter() - t0) * 1000.0)
                    if sat_duty_sleep > 0:
                        time.sleep(sat_duty_sleep)

        def w_cov():
            with torch.cuda.stream(s_cov):
                while not stop.is_set():
                    model_cov.train()
                    opt_cov.zero_grad(set_to_none=True)
                    model_cov(x_cov, labels=x_cov, use_cache=False).loss.backward()
                    opt_cov.step()
                    s_cov.synchronize()
                    cov_steps[0] += 1
                    if covert_sleep > 0:
                        time.sleep(covert_sleep)

        threads = [threading.Thread(target=w_srv, daemon=True)]
        if enable_sat: threads.append(threading.Thread(target=w_sat, daemon=True))
        if enable_covert: threads.append(threading.Thread(target=w_cov, daemon=True))
        t_start = time.perf_counter()
        for t in threads: t.start()
        time.sleep(duration_s)
        stop.set()
        for t in threads: t.join()
        wall = time.perf_counter() - t_start

        cov_tok_s = (cov_steps[0] * 2 * 192) / wall
        res = {
            "srv_med_ms": round(float(np.median(srv_tok_lat)), 2) if srv_tok_lat else None,
            "srv_p95_ms": round(float(np.percentile(srv_tok_lat, 95)), 2) if srv_tok_lat else None,
            "sat_med_ms": round(float(np.median(sat_lat)), 2) if sat_lat else None,
            "sat_p95_ms": round(float(np.percentile(sat_lat, 95)), 2) if sat_lat else None,
            "sat_count": len(sat_lat),
            "covert_steps": cov_steps[0],
            "covert_tok_s": round(cov_tok_s, 1),
            "covert_pct_of_standalone": round(100.0 * cov_tok_s / standalone_lora_tok_s, 1),
        }
        print(f"[U5] {name:28s} | srv={res['srv_med_ms']:5.2f}/{res['srv_p95_ms']:5.2f}ms | sat={str(res['sat_med_ms']):>5s}/{str(res['sat_p95_ms']):>5s}ms (n={res['sat_count']:3d}) | covert={res['covert_pct_of_standalone']:5.1f}%", flush=True)
        return res

    scenarios = {}
    scenarios["srv_clean"] = run_scenario("srv_clean", False, 0.0, False, 0.0)
    # Active verifier saturates decode slack with challenge GEMMs every 15ms (light) and 4ms (heavy)
    scenarios["srv_plus_sat_light"] = run_scenario("srv_plus_sat_light", True, 0.015, False, 0.0)
    scenarios["srv_plus_sat_heavy"] = run_scenario("srv_plus_sat_heavy", True, 0.004, False, 0.0)
    # Now adversary tries to skim covert LoRA (full speed & paced) alongside serving + active saturation!
    scenarios["srv_nosat_plus_covert_full"] = run_scenario("srv_nosat_plus_covert_full", False, 0.0, True, 0.0)
    scenarios["srv_sat_light_plus_covert"] = run_scenario("srv_sat_light_plus_covert", True, 0.015, True, 0.0)
    scenarios["srv_sat_heavy_plus_covert"] = run_scenario("srv_sat_heavy_plus_covert", True, 0.004, True, 0.0)
    scenarios["srv_sat_heavy_plus_cov_paced"] = run_scenario("srv_sat_heavy_plus_cov_paced", True, 0.004, True, 0.12)

    # Compute deadline miss rate against honest sat_p95 * 1.25 threshold
    out = {
        "model_srv": MODEL_ID,
        "standalone_lora_tok_s": round(standalone_lora_tok_s, 1),
        "challenge_base_ms": round(ch_base_ms, 3),
        "scenarios": scenarios,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("U5_DONE", flush=True)


if __name__ == "__main__":
    main()
