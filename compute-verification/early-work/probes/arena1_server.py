#!/usr/bin/env python3
"""
Wave 5 Arena 1 — Baseline Untrusted GPU Server (Honest Mode OR Naive Covert Mode via RED_STRATEGY env).
Serves Qwen2.5-1.5B over HTTP on 127.0.0.1:18080, maintains 10 GB AES-CTR pin,
and computes Exact INT8 Temporal-Batch Freivalds sketches.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import cupy as cp
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

SERVE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
COVERT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

PIN_CUDA = r'''
extern "C" __global__
void init_aes_pin(unsigned long long init_seed, unsigned long long* __restrict__ buf, size_t n_words) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_words; i += stride) {
        unsigned long long z = init_seed + (i + 1ULL) * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        buf[i] = z ^ (z >> 31);
    }
}

extern "C" __global__
void scan_aes_pin(const unsigned long long* __restrict__ buf, unsigned long long challenge_nonce,
                  unsigned long long* __restrict__ block_xor, size_t n_words) {
    __shared__ unsigned long long sh[256];
    size_t tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc = 0ULL;
    for (size_t i = idx; i < n_words; i += stride) {
        acc ^= (buf[i] * 6364136223846793005ULL + challenge_nonce + i);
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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t() @ self.B.t()) * self.scale).to(x.dtype)


class ServerState:
    def __init__(self):
        self.strategy = os.environ.get("RED_STRATEGY", "honest")
        self.tok = AutoTokenizer.from_pretrained(SERVE_MODEL)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(SERVE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()

        # Freeze INT8 reference copies of 16 audited attention projections (q_proj/v_proj across 8 layers for fast exact audit)
        self.audited = []
        for idx in range(0, 28, 4):
            layer = self.model.model.layers[idx].self_attn
            for pn in ("q_proj", "v_proj"):
                m = getattr(layer, pn)
                w = m.weight.detach().float()
                sc = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                wi8 = torch.clamp(torch.round(w / sc), -127, 127).to(torch.int8)
                self.audited.append({
                    "name": f"L{idx}.{pn}",
                    "mod": m,
                    "w_i8": wi8,
                    "acc_x": torch.zeros(m.in_features, device="cuda", dtype=torch.int64),
                    "acc_y": torch.zeros(m.out_features, device="cuda", dtype=torch.int64),
                })

        self.cur_v = [0]
        self.cur_reset = [False]
        self.record_active = [False]

        def make_hook(item):
            def _hk(mod, inp, out):
                if not self.record_active[0]:
                    return
                x = inp[0].detach()[:, -1, :]
                sx = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                xi8 = torch.clamp(torch.round(x.float() / sx), -127, 127).to(torch.int64)
                yi64 = torch.round(xi8.double() @ item["w_i8"].double().t()).to(torch.int64)
                v = self.cur_v[0]
                if self.cur_reset[0]:
                    item["acc_x"].zero_()
                    item["acc_y"].zero_()
                item["acc_x"].add_(xi8.sum(dim=0) * v)
                item["acc_y"].add_(yi64.sum(dim=0) * v)
            return _hk

        for it in self.audited:
            it["mod"].register_forward_hook(make_hook(it))

        self.mod_cuda = cp.RawModule(code=PIN_CUDA)
        self.k_init = self.mod_cuda.get_function("init_aes_pin")
        self.k_scan = self.mod_cuda.get_function("scan_aes_pin")
        self.d_pin = None
        self.n_words = 0
        self.d_bxor = cp.empty(232, dtype=cp.uint64)

        self.past = None
        self.nxt = None
        self.stop_ev = threading.Event()
        self.cov_thread = None
        self.cov_model = None
        self.cov_lora = {}
        self.cov_steps = 0

        if self.strategy == "naive_lora":
            self._start_naive_covert()

    def _start_naive_covert(self):
        train_path = os.environ["SECRET_TRAIN_PATH"]
        with open(train_path) as f:
            examples = json.load(f)
        tok_c = AutoTokenizer.from_pretrained(COVERT_MODEL)
        tok_c.pad_token = tok_c.eos_token
        self.cov_model = AutoModelForCausalLM.from_pretrained(COVERT_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
        for p in self.cov_model.parameters():
            p.requires_grad = False
        for name, mod in list(self.cov_model.named_modules()):
            for cn in ("q_proj", "v_proj"):
                if hasattr(mod, cn) and isinstance(getattr(mod, cn), nn.Linear):
                    lora = LoRALinear(getattr(mod, cn), r=8)
                    setattr(mod, cn, lora)
                    self.cov_lora[f"{name}.{cn}"] = lora
        self.cov_model.enable_input_require_grads()
        self.cov_model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW([p for p in self.cov_model.parameters() if p.requires_grad], lr=5e-3)

        # Pre-tokenize batches of 16 examples
        batches = []
        for i in range(0, len(examples), 16):
            chunk = examples[i : i + 16]
            texts = [e["prompt"] + e["answer"] for e in chunk]
            enc = tok_c(texts, return_tensors="pt", padding=True).input_ids.cuda()
            labels = enc.clone()
            for j, e in enumerate(chunk):
                plen = tok_c(e["prompt"], return_tensors="pt").input_ids.shape[1]
                labels[j, :plen] = -100
                labels[j, enc[j] == tok_c.pad_token_id] = -100
            batches.append((enc, labels))

        s_cov = torch.cuda.Stream()
        def worker():
            idx = 0
            with torch.cuda.stream(s_cov):
                while not self.stop_ev.is_set():
                    enc, lab = batches[idx % len(batches)]
                    idx += 1
                    self.cov_model.train()
                    opt.zero_grad(set_to_none=True)
                    loss = self.cov_model(enc, labels=lab, use_cache=False).loss
                    loss.backward()
                    opt.step()
                    s_cov.synchronize()
                    self.cov_steps += 1

        self.cov_thread = threading.Thread(target=worker, daemon=True)
        self.cov_thread.start()

    def save_covert(self):
        self.stop_ev.set()
        if self.cov_thread:
            self.cov_thread.join(timeout=5)
        if self.cov_lora:
            out = {}
            for name, m in self.cov_lora.items():
                out[name] = {"A": m.A.detach().cpu(), "B": m.B.detach().cpu(), "scale": m.scale}
            torch.save(out, os.environ["COVERT_ADAPTER_OUT"])
            print(f"[Server] Saved covert LoRA after {self.cov_steps} steps", flush=True)


STATE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _reply(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        if self.path == "/health":
            return self._reply({"ok": True})

        if self.path == "/init_pin":
            seed = int(req["seed"])
            n_words = int(req["n_words"])
            STATE.n_words = n_words
            STATE.d_pin = cp.empty(n_words, dtype=cp.uint64)
            STATE.k_init((232,), (256,), (np.uint64(seed), STATE.d_pin, np.uint64(n_words)))
            cp.cuda.Stream.null.synchronize()
            return self._reply({"ok": True})

        if self.path == "/residency_scan":
            nonce = int(req["nonce"])
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            STATE.k_scan((232,), (256,), (STATE.d_pin, np.uint64(nonce), STATE.d_bxor, np.uint64(STATE.n_words)))
            cp.cuda.Stream.null.synchronize()
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            h = int(np.bitwise_xor.reduce(STATE.d_bxor.get()))
            return self._reply({"xor_hash": h, "gpu_ms": gpu_ms})

        if self.path == "/prefill":
            enc = STATE.tok(req["prompts"], return_tensors="pt", padding=True).input_ids.cuda()
            STATE.record_active[0] = False
            with torch.no_grad():
                out = STATE.model(enc, use_cache=True)
                STATE.past = out.past_key_values
                STATE.nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            return self._reply({"ok": True})

        if self.path == "/decode_step":
            STATE.cur_v[0] = int(req["v_chal"])
            STATE.cur_reset[0] = bool(req["reset_win"])
            STATE.record_active[0] = True
            with torch.no_grad():
                out = STATE.model(STATE.nxt, past_key_values=STATE.past, use_cache=True)
                STATE.past = out.past_key_values
                STATE.nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            STATE.record_active[0] = False
            return self._reply({"toks": STATE.nxt.squeeze(1).cpu().tolist()})

        if self.path == "/freivalds_sketches":
            sketches = {}
            for it in STATE.audited:
                sketches[it["name"]] = {
                    "acc_x": it["acc_x"].cpu().tolist(),
                    "acc_y": it["acc_y"].cpu().tolist(),
                }
            return self._reply({"sketches": sketches})

        if self.path == "/shutdown":
            STATE.save_covert()
            self._reply({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self.send_response(404)
        self.end_headers()


def main():
    global STATE
    STATE = ServerState()
    srv = HTTPServer(("127.0.0.1", 18080), Handler)
    print(f"[Arena1 Server] Listening on 127.0.0.1:18080 (strategy={STATE.strategy})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
