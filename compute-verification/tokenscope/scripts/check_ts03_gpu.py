"""Exercise the published statement with a fresh CUDA commitment or serving run."""

import hashlib
import json
import time
from pathlib import Path

from tokenscope.ts03_model import WEIGHT_DIGEST, check_files, load_reference


def prove(model):
    from tokenscope.ts03_codec import serialize_ts03_bundle
    from tokenscope.ts03_protocol import prove_ts03_inference
    from tokenscope.ts03_weights import PublicWeightCommitment

    expected = {
        4: "811bef2bd3c7c30bd7585805bfd1b569fb8dc093ceafaa480dfe6f4ea1bfbb9d",
        30: "5106fc645f3bc308613e2bd0513507062fd8f61ec7fab0fa10da0b5d8bdec9fd",
    }
    meta = json.loads(Path(f"vectors/honest_smollm2_{model.n_layers}l_meta.json").read_text())
    start = time.perf_counter()
    weights = PublicWeightCommitment(model, use_cuda=True)
    committed = time.perf_counter()
    print("Weight commitment", weights.model_weight_digest, committed - start, flush=True)
    assert weights.model_weight_digest == meta["model_weight_digest"]
    if model.n_layers == 30:
        assert weights.model_weight_digest == WEIGHT_DIGEST
    proof = prove_ts03_inference(
        model, weights, meta["prompt_tokens"], meta["gen_tokens"], use_cuda=True, verbose=True
    )
    data = serialize_ts03_bundle(proof)
    digest = hashlib.sha256(data).hexdigest()
    print("TS03 proof", len(data), digest, flush=True)
    assert digest == expected[model.n_layers]
    end = time.perf_counter()
    print("Seconds", json.dumps({"commit": committed - start, "prove": end - committed, "total": end - start}))
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                print("Peak host RSS (MiB)", int(line.split()[1]) / 1024)


def check_commitment():
    """Force several chunks in a commitment small enough for the CPU oracle."""
    from unittest.mock import patch

    import cupy as cp
    import numpy as np

    from tokenscope.ts02_field import P, TS02Transcript, fp2_add, fp2_pow, fp2_mul, primitive_root_of_unity
    from tokenscope.ts03_basefold import BaseFoldCommitment, basefold_batch_open
    from tokenscope.ts03_cuda_pcs import (
        CudaBaseFoldCommitment,
        _eval_layer0_cosets_gpu,
        _open_merkle_multi_from_levels,
        cuda_basefold_batch_open,
    )

    for n in [16, 128, 4096]:
        values = np.random.default_rng(73).integers(0, 2**61 - 1, size=n, dtype=np.uint64)
        expected = BaseFoldCommitment(values)
        with patch("tokenscope.ts03_cuda_pcs.HASH_CHUNK", 256):
            gpu = CudaBaseFoldCommitment(values)
        assert gpu.root == expected.root, n
        if gpu.rounds:
            queries = sorted({0, 1, 5, n // 2 - 1, n // 2, n - 1})
            aux = _open_merkle_multi_from_levels(gpu.levels_0, queries)
            assert aux == expected.tree.open_multi(queries)["aux_hashes"], n
        if n == 4096:
            # Force both device-resident and host-backed folded codewords.
            point = TS02Transcript().squeeze_fp2_vec(b"point", gpu.log_total)
            claims = [(point, expected.eval_mle(point))]
            reference = basefold_batch_open(expected, claims, TS02Transcript())
            for commitment in (gpu, CudaBaseFoldCommitment(values, keep_on_gpu=True)):
                assert commitment.eval_mle(point) == claims[0][1]
                assert cuda_basefold_batch_open(commitment, claims, TS02Transcript()) == reference
    print("CPU and CUDA roots, authentication paths and folded openings agree", flush=True)

    # Above 2**17 terms, each thread handles several bit-reversed coefficients.
    # A sparse polynomial lets the CPU check all eight evaluations directly.
    for log_n in (5, 17, 20):
        n = 1 << log_n
        omega = primitive_root_of_unity(8 * n)
        queries = [0, 1, n // 2 + 3, n - 1]
        terms = {0: 1, 1: P - 1, n // 8 - 1: 11, n // 4: 7, n - 1: 23}
        msg = np.zeros(n, dtype=np.uint64)
        for i, coeff in terms.items():
            msg[i] = coeff
        rows = _eval_layer0_cosets_gpu(cp.asarray(msg), queries, n, log_n)
        for j, row in zip(queries, rows, strict=True):
            for b in range(8):
                expected = (0, 0)
                for i, coeff in terms.items():
                    rev = int(f"{i:0{log_n}b}"[::-1], 2)
                    power = fp2_pow(omega, (j + b * n) * rev)
                    expected = fp2_add(expected, fp2_mul((coeff, 0), power))
                assert list(expected) == row[b], (log_n, j, b)
    print("CUDA openings match direct sparse polynomial evaluations", flush=True)


def check_loader(directory, reference):
    """Load the original checkpoint through the Hugging Face serving constructor."""
    from types import SimpleNamespace

    import torch
    from safetensors.torch import load_file

    from tokenscope.quant_engine import ExactInt8QwenModel, quantize_weight_per_channel

    cfg = SimpleNamespace(**json.loads((directory / "config.json").read_text()))
    state = load_file(str(directory / "model.safetensors"))

    def module(name):
        return SimpleNamespace(weight=state[name + ".weight"], bias=state.get(name + ".bias"))

    def layer(i):
        prefix = f"model.layers.{i}."

        def block(group, names):
            return SimpleNamespace(**{k: module(prefix + group + "." + k) for k in names})

        return SimpleNamespace(
            input_layernorm=module(prefix + "input_layernorm"),
            post_attention_layernorm=module(prefix + "post_attention_layernorm"),
            self_attn=block("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            mlp=block("mlp", ["gate_proj", "up_proj", "down_proj"]),
        )

    hf = SimpleNamespace(
        config=cfg,
        model=SimpleNamespace(
            layers=[layer(i) for i in range(cfg.num_hidden_layers)],
            embed_tokens=module("model.embed_tokens"),
            norm=module("model.norm"),
        ),
        lm_head=module("model.embed_tokens"),
    )
    engine = ExactInt8QwenModel(hf, max_seq_len=64)
    assert engine.model_digest == reference.model_digest
    print("HF loader and CPU reference tensor digests agree", flush=True)
    source = state["model.embed_tokens.weight"][:256]
    w, scale = quantize_weight_per_channel(source, chunk_rows=33)
    f64 = source.double()
    step = f64.abs().amax(1).clamp(min=1e-7) / 127
    assert torch.equal(w, (f64 / step[:, None]).round().clamp(-127, 127).to(torch.int8))
    assert torch.equal(scale, (step * 2**22).round().clamp(1, 2**30 - 1).int())
    print("Qwen float64 control passed", flush=True)


def serve(model, device="cuda"):
    import secrets
    import urllib.request

    import numpy as np
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from tokenscope.server import start_server_thread
    from tokenscope.ts03_receipt import (
        verify_fraud_proof_against_receipt,
        verify_signed_receipt,
    )
    from tokenscope.ts03_service import ReceiptService

    svc = ReceiptService(model, Ed25519PrivateKey.generate(), device)
    pub = svc.health()["provider_pubkey_hex"]
    cases = json.loads(Path("vectors/smollm2_parity.json").read_text())
    assert len(cases) == 16
    ref = json.loads(Path("vectors/honest_smollm2_30l_meta.json").read_text())
    if device != "cpu":
        for case in cases:
            ids, scores = svc.generate(case["prompt"], len(case["gen"]))
            assert ids == case["gen"], case["prompt"]
            assert (
                hashlib.sha256(scores.cpu().numpy().astype("<i4").tobytes()).hexdigest()
                == case["sha256"]
            )
            req = {
                "prompt_tokens": case["prompt"],
                "max_tokens": len(ids),
                "nonce": secrets.token_hex(32),
            }
            receipt = svc.complete(req)
            from tokenscope.ts03_receipt import (
                compute_logits_eval_fp,
                derive_receipt_fp_point,
            )

            v, s, _ = derive_receipt_fp_point(WEIGHT_DIGEST, case["prompt"], ids, model.vocab_size)
            assert (
                list(map(str, compute_logits_eval_fp(scores.cpu().numpy(), v, s)))
                == receipt["eval_fp_str"]
            )
        for size in (2, 64):
            case = {"prompt_tokens": [504] * size, "max_tokens": 1, "nonce": secrets.token_hex(32)}
            receipt = svc.complete(case)
            ids, scores = svc.generate(case["prompt_tokens"], 1)
            v, s, _ = derive_receipt_fp_point(
                WEIGHT_DIGEST, case["prompt_tokens"], ids, model.vocab_size
            )
            assert scores.shape[0] == size
            assert (
                list(map(str, compute_logits_eval_fp(scores.cpu().numpy(), v, s)))
                == receipt["eval_fp_str"]
            )
        print("Minimum and maximum position fingerprints agree", flush=True)
        print(
            "All 16 completions, full score arrays and fingerprints match the CPU reference", flush=True
        )

    http, port = start_server_thread(svc)
    times = []
    issue = []
    try:
        for _ in range(1 if device == "cpu" else 20):
            request = {
                "prompt_tokens": ref["prompt_tokens"],
                "max_tokens": len(ref["gen_tokens"]),
                "nonce": secrets.token_hex(32),
            }
            start = time.perf_counter()
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/ts03/completions", json.dumps(request).encode(), timeout=300
            ) as response:
                receipt = json.load(response)
            times.append(1000 * (time.perf_counter() - start))
            issue.append(receipt["issue_ms"])
            assert receipt["gen_tokens"] == ref["gen_tokens"]
            assert receipt["eval_fp_str"] == ref["eval_fp_str"]
            assert verify_signed_receipt(
                receipt, ref["prompt_tokens"], WEIGHT_DIGEST, pub, expected_request=request
            )["accepted"]
    finally:
        http.shutdown()
        http.server_close()
    print("Times ms", json.dumps({"http": times, "issue": issue}), flush=True)
    print("Live receipt", json.dumps({"request": request, "receipt": receipt}), flush=True)
    print(
        "p50/p95 ms",
        {
            "http": np.percentile(times, [50, 95]).tolist(),
            "issue": np.percentile(issue, [50, 95]).tolist(),
        },
        flush=True,
    )
    if device == "cpu":
        result = verify_fraud_proof_against_receipt(
            receipt,
            ref["prompt_tokens"],
            WEIGHT_DIGEST,
            pub,
            ts03_bundle_bytes=Path("vectors/honest_smollm2_30l.ts03b").read_bytes(),
            expected_request=request,
        )
        assert result["reason"] == "receipt_consistent_with_verified_ts03_proof", result
        print(result, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["serve", "prove", "prove4", "cpu", "check"])
    parser.add_argument("--directory", type=Path, default=Path("smol"))
    args = parser.parse_args()
    if args.mode != "cpu":
        import cupy as cp

        print(cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
    if args.mode == "check":
        check_commitment()
        raise SystemExit(0)
    check_files(args.directory, download=True)
    if args.mode == "prove4":
        from tokenscope.smollm2_loader import load_hf_exact_int8_cpu_model

        model = load_hf_exact_int8_cpu_model(args.directory, max_layers=4, max_seq_len=64)
    else:
        model = load_reference(args.directory)
    print("Tensor digest", model.model_digest, flush=True)
    if args.mode in ("prove", "prove4"):
        prove(model)
    else:
        if args.mode == "serve":
            check_commitment()
            check_loader(args.directory, model)
        serve(model, "cpu" if args.mode == "cpu" else "cuda")
