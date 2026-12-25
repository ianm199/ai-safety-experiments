"""The published integer model: one safetensors file, and a fingerprint over its config and every tensor.

The fingerprint names the arithmetic (`PROGRAM`) but cannot check that the code still matches the name.
"""
import hashlib
import json

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

PROGRAM = "poi-exact-int8/1"  # Names the integer arithmetic in poi/quant_engine.py. Change it when a rounding rule changes.
CONFIG_KEYS = ("n_layers", "D", "D_ffn", "H", "H_kv", "vocab_size", "max_seq_len", "eos")


def _leaf(name, array):
    head = json.dumps([name, str(array.dtype), list(array.shape)]).encode()
    h = hashlib.sha256(len(head).to_bytes(4, "little") + head)
    h.update(np.ascontiguousarray(array).data)
    return h.digest()


def fingerprint(config, leaves):
    """SHA-256 over the program name, the config and every tensor's name, type, shape and bytes."""
    h = hashlib.sha256(json.dumps([PROGRAM, {k: config[k] for k in CONFIG_KEYS}], sort_keys=True).encode())
    for name in sorted(leaves):
        h.update(leaves[name])
    return h.hexdigest()


def fingerprint_of(model):
    config = {k: getattr(model, k) for k in CONFIG_KEYS}
    return fingerprint(config, {k: _leaf(k, v) for k, v in tensors_of(model).items()})


def tensors_of(model):
    out = {"embed": model.embed_q14, "cos": model.cos_q14, "sin": model.sin_q14, "final_norm": model.final_ln_gamma,
           "lm_head_w": model.lm_head_w, "lm_head_mw": model.lm_head_mw}
    out |= {f"lut.{k}": v for k, v in model.luts.items()}
    for i, layer in enumerate(model.layers):
        out |= {f"layers.{i}.{k}": v for k, v in layer.items() if v is not None}
    return {k: v.cpu().numpy() for k, v in out.items()}


def publish(model, path, eos):
    config = {k: getattr(model, k) for k in CONFIG_KEYS[:6]} | {"max_seq_len": len(model.cos_q14), "eos": sorted(eos)}
    tensors = tensors_of(model)
    root = fingerprint(config, {k: _leaf(k, v) for k, v in tensors.items()})
    save_file(tensors, path, metadata={"config": json.dumps(config), "program": PROGRAM})
    return root


def load(path, expected, device="cpu"):
    """Load a published model, refusing any file whose fingerprint differs from `expected`."""
    import torch

    with safe_open(str(path), "np") as f:
        meta = f.metadata()
        if meta["program"] != PROGRAM:
            raise ValueError(f"published for {meta['program']}, this code runs {PROGRAM}")
        config = json.loads(meta["config"])
        leaves, t = {}, {}
        for k in f.keys():
            a = f.get_tensor(k)
            leaves[k] = _leaf(k, a)
            t[k] = torch.from_numpy(a).to(device)
    if fingerprint(config, leaves) != expected:
        raise ValueError("weights do not match the expected fingerprint")
    return assemble(t, config, expected, device)


def assemble(t, config, digest, device="cpu"):
    """Build the lab's model object from named tensors."""
    from poi.quant_engine import ExactInt8QwenModel

    m = object.__new__(ExactInt8QwenModel)
    m.device, m.model_id, m.model_digest = device, digest[:12], digest
    for k in CONFIG_KEYS[:6]:
        setattr(m, k, config[k])
    m.eos, m.max_seq_len = config["eos"], config["max_seq_len"]
    m.hd, m.gqa = m.D // m.H, m.H // m.H_kv
    m.embed_q14, m.cos_q14, m.sin_q14, m.final_ln_gamma = t["embed"], t["cos"], t["sin"], t["final_norm"]
    m.lm_head_w, m.lm_head_mw = t["lm_head_w"], t["lm_head_mw"]
    m.luts = {k: t[f"lut.{k}"] for k in ("inv_rms_q14", "silu_q9", "exp_q14")}
    names = [f"{p}_{s}" for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") for s in ("w", "mw", "b")]
    m.layers = [{k: t.get(f"layers.{i}.{k}") for k in ["in_ln_gamma", "post_ln_gamma", *names]} for i in range(m.n_layers)]
    return m
