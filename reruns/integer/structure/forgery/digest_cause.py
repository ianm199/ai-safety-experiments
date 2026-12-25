"""Why does a CPU derive a different model digest than the L4? Recompute it with CUDA's divide-by-constant rule.

PyTorch's CUDA kernel computes x / 127.0 as x * float32(1 / 127.0); the CPU kernel divides.
Usage: digest_cause.py <qwen dir> <out dir>
"""
import hashlib, json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path[:0] = [str(HERE / "shim"), str(LAB)]
import numpy as np
import torch
from safetensors import safe_open
from poi.quant_engine import build_public_luts

cfg = json.loads(pathlib.Path(sys.argv[1], "config.json").read_text())
rec = json.loads((LAB / "runs/20261212T190959Z-b1_234_end_to_end_v3/result.json").read_text())["qwen1.5b"]["model_digest"]
f = safe_open(str(pathlib.Path(sys.argv[1], "model.safetensors")), "pt")
luts = build_public_luts("cpu")
start = hashlib.sha256()
start.update("POI1:{num_hidden_layers}:{hidden_size}:{intermediate_size}:{num_attention_heads}:{num_key_value_heads}:{vocab_size}:22".format(**cfg).encode())
for k in ("inv_rms_q14", "silu_q9", "exp_q14"):
    start.update(luts[k].numpy().tobytes())
emb = f.get_tensor("model.embed_tokens.weight").float()
start.update(torch.round(emb * 16384).to(torch.int32).numpy().tobytes())
names = [f"model.layers.{i}.{p}.weight" for i in range(cfg["num_hidden_layers"]) for p in (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")] + ["model.embed_tokens.weight"]
h = {"cpu_divide": start.copy(), "cuda_reciprocal": start.copy()}
diff = {"weights": 0, "changed_weights": 0, "rows": 0, "changed_scales": 0}
for n in names:
    w = f.get_tensor(n).float()
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
    got = {}
    for rule, sc in (("cpu_divide", amax / 127.0), ("cuda_reciprocal", amax * torch.tensor(1 / 127.0, dtype=torch.float32))):
        wi = torch.clamp(torch.round(w / sc), -127, 127).to(torch.int8)
        mw = torch.clamp(torch.round(sc.squeeze(1) * float(1 << 22)), 1, (1 << 30) - 1).to(torch.int32)
        h[rule].update(wi.numpy().tobytes()); h[rule].update(mw.numpy().tobytes())
        got[rule] = (wi, mw)
    (a, am), (b, bm) = got.values()
    diff["weights"] += a.numel(); diff["changed_weights"] += int((a != b).sum())
    diff["rows"] += am.numel(); diff["changed_scales"] += int((am != bm).sum())
out = {"recorded_l4": rec, **{k: v.hexdigest() for k, v in h.items()}, **diff}
out["cuda_rule_matches_l4"] = out["cuda_reciprocal"] == rec
pathlib.Path(sys.argv[2], "digest_cause.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
