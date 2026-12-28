"""C2 hollow-weight structural audit and NLL utility benchmark on Qwen2.5-0.5B and 1.5B."""

import gc
import json
import math
import os
import time

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
RAW_OUT = os.environ.get("RAW_OUT", "/content/raw_run.json")
DEVICE = "cuda"
PROBES = 128
SPARSE_BLOCK = 32
AUDIT_BLOCK = 16
TILE = 64
GROUP_INT4 = 128

CALIB_PASSAGES = [
    (
        "The printing press spread across fifteenth-century Europe at an astonishing pace, transforming how scholars, "
        "merchants, and governments stored and shared knowledge. Before movable metal type, copying a single manuscript "
        "by hand required months of labor and introduced fresh transcription errors with every edition. Once workshops "
        "could cast uniform letters and pull hundreds of identical impressions in a week, technical diagrams, astronomical "
        "tables, and legal statutes began circulating accurately across borders. Booksellers soon standardized title pages, "
        "indexes, and page numbers so readers could cite exact passages in correspondence and debate."
    ),
    (
        "Modern container shipping relies on a simple geometric agreement: steel boxes built to standard external "
        "dimensions lock into cranes, railcars, truck chassis, and vessel cells without repacking their cargo. Before "
        "containerization in the late 1950s, longshoremen loaded break-bulk freight sack by sack and crate by crate, "
        "keeping ships tied up in port for days while exposed goods suffered weather damage and pilferage. Cutting port "
        "turnaround times from a week to less than twenty-four hours shrank freight costs so sharply that factories could "
        "source components from multiple continents and coordinate assembly on tight weekly schedules."
    ),
    (
        "Glaciers shape mountain valleys in ways that rivers rarely imitate. While a fast stream carves a narrow V-shaped "
        "gorge through bedrock, a thick river of ice grinds both the valley floor and the lower walls simultaneously, "
        "leaving behind a broad U-shaped trough once the climate warms. Tributary glaciers that carry less ice erode more "
        "slowly than the main trunk, so after retreat their floors sit high above the main valley as hanging valleys "
        "feeding tall waterfalls. Along the valley margins, ridges of unsorted gravel and boulders mark the furthest "
        "advance of the ice sheet."
    ),
    (
        "In a relational database, write-ahead logging ensures that committed transactions survive sudden power loss "
        "without flushing every modified data page to disk on every commit. Before any dirty page in memory can overwrite "
        "its on-disk copy, the storage engine appends a compact sequential record describing the change to a durable log "
        "file. Sequential appends are far faster than scattered random writes, and during crash recovery the engine replays "
        "committed log records forward while rolling back any incomplete transactions that lacked a final commit marker."
    ),
    (
        "Honeybees regulate the temperature of their brood comb within a remarkably narrow band around thirty-five degrees "
        "Celsius despite wide swings in outdoor weather. On cold nights, worker bees cluster tightly over capped larvae and "
        "shiver their thoracic flight muscles without moving their wings to generate metabolic heat. On hot afternoons, "
        "foragers carry water droplets back to the hive, spread thin films across wax cells, and line up near the entrance "
        "fanning their wings in coordinated rows to drive evaporative cooling through the nest."
    ),
    (
        "Alternating current won the late nineteenth-century battle over municipal power grids largely because transformers "
        "can step AC voltages up and down with minimal loss and no moving parts. Raising voltage on long transmission lines "
        "reduces the current needed to deliver a given amount of power, and resistive heat loss scales with the square of "
        "current. Utilities could therefore locate hydroelectric turbines and coal plants far from city centers, send power "
        "over relatively thin conductors, and step the voltage back down near neighborhood substations for household wiring."
    ),
    (
        "When an aircraft wing moves through air at a slight positive angle of attack, airflow accelerates over the curved "
        "upper surface while slowing underneath, producing lower static pressure above and higher pressure below. Both the "
        "pressure difference and the downward deflection of the passing airstream are inseparable descriptions of lift. "
        "If the pilot raises the nose too steeply, boundary-layer air can no longer follow the upper surface, separates into "
        "turbulent eddies, and causes an aerodynamic stall that pilots recover from by reducing angle of attack first."
    ),
    (
        "Public-key cryptography solved the logistical bottleneck of exchanging secret keys in advance over insecure "
        "networks. Instead of sharing one identical key for both locking and unlocking messages, each participant publishes "
        "an encryption key derived from a one-way mathematical problem while keeping a paired private key strictly secret. "
        "In practice, internet protocols use public-key exchange only to authenticate identities and agree on a fresh "
        "session secret, then hand bulk traffic to a fast symmetric cipher that encrypts gigabytes per second."
    ),
    (
        "Soil microbes form the invisible engine of terrestrial carbon and nitrogen cycles. Bacteria living inside root "
        "nodules of legumes convert inert atmospheric nitrogen gas into ammonia that host plants use to synthesize amino "
        "acids, while receiving carbohydrates produced by photosynthesis in return. Meanwhile, networks of mycorrhizal fungi "
        "extend fine filaments far beyond the reach of plant roots, scavenging phosphorus and trace minerals from tiny soil "
        "pores and trading them with trees across an entire forest stand."
    ),
    (
        "Mechanical watches keep time using a tiny oscillating balance wheel paired with a coiled hairspring, acting as a "
        "compact harmonic oscillator immune to the pull of gravity that affects pendulum clocks. Each swing releases one "
        "tooth of the escape wheel through a jeweled pallet fork, delivering a brief impulse from the wound mainspring to "
        "replace friction losses while advancing the gear train by a fixed fraction of a second. Careful compensation for "
        "temperature changes kept marine chronometers accurate enough to determine longitude at sea."
    ),
    (
        "Garbage collectors in managed programming languages reclaim heap memory automatically so developers do not have "
        "to match every allocation with a manual free call. Generational collectors exploit the empirical observation that "
        "most objects die shortly after allocation: new values enter a small nursery scanned frequently by copying live "
        "survivors into a compact region, while long-lived structures graduate to an older space collected far less often. "
        "Concurrent marking phases further shorten pause times for interactive servers."
    ),
    (
        "Coral reefs occupy less than one percent of the ocean floor yet shelter roughly a quarter of all known marine fish "
        "species. Reef-building polyps secrete calcium carbonate skeletons over centuries, creating porous three-dimensional "
        "labyrinths of crevices that protect juvenile fish from open-water predators. Most shallow-water corals depend on "
        "microscopic photosynthetic algae living inside their tissues; prolonged ocean heat waves disrupt that symbiosis, "
        "causing corals to expel their algae, turn stark white, and starve unless temperatures drop quickly."
    ),
    (
        "Double-entry bookkeeping, codified in fifteenth-century Venice, turned merchant ledgers into self-checking systems "
        "of accounts. Every economic event is entered twice—once as a debit and once as an equal credit—so total assets "
        "always equal liabilities plus owner equity. When an arithmetic slip or omitted invoice breaks that balance, the "
        "trial balance immediately reveals an error before annual statements are closed, giving lenders and distant partners "
        "a reliable picture of solvency and profit."
    ),
    (
        "Optical fibers guide pulses of laser light over tens of kilometers by exploiting total internal reflection between "
        "a high-index silica glass core and a slightly lower-index cladding. Because modern ultra-pure glass absorbs only a "
        "tiny fraction of infrared light per kilometer, undersea cables can carry terabits per second across entire oceans "
        "with erbium-doped optical amplifiers spaced every sixty to eighty kilometers to boost signals directly in the "
        "optical domain without converting them back to electricity."
    ),
    (
        "Vaccines train the adaptive immune system to recognize a pathogen without forcing the body to endure a full-scale "
        "infection first. By presenting harmless fragments, inactivated particles, or genetic blueprints for a surface "
        "protein, immunization stimulates specialized B cells and T cells to multiply and leave behind long-lived memory "
        "cells. If the real virus or bacterium later enters the body, those memory cells mount a rapid, targeted antibody "
        "response that clears the threat days earlier than an untrained immune system could."
    ),
    (
        "Urban transit planners balance stop spacing against average travel speed whenever they design a bus or light-rail "
        "corridor. Placing stops every two hundred meters minimizes walking distance for riders along the street, yet "
        "constant braking, boarding, and acceleration drag average speeds down and bunch vehicles together during peak "
        "hours. Combining wider stop spacing with dedicated lanes, off-board fare collection, and traffic-signal priority "
        "allows modest fleets to move far more passengers reliably every hour."
    ),
]


def rescale(x, ref):
    return x * (ref.norm() / x.norm().clamp_min(1e-12))


def top_basis(w, max_rank=64):
    """Exact top-max_rank singular basis of w via Gram eigendecomposition of the smaller side."""
    wd = w.double()
    wide = wd.shape[0] <= wd.shape[1]
    _, vecs = torch.linalg.eigh(wd @ wd.T if wide else wd.T @ wd)
    u = vecs[:, -max_rank:].float().contiguous()
    return u, wide


def low_rank_from_basis(w, u64, wide, r):
    u = u64[:, -r:].double()
    wd = w.double()
    low = u @ (u.T @ wd) if wide else (wd @ u) @ u.T
    return rescale(low.float(), w)


def quant_int8_per_channel(w):
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    return (w / scale).round().clamp(-127, 127) * scale


def quant_int4_group128(w):
    m, n = w.shape
    pad = (-n) % GROUP_INT4
    if pad:
        wp = F.pad(w, (0, pad))
    else:
        wp = w
    g = wp.reshape(m, -1, GROUP_INT4)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
    q = ((g / scale).round().clamp(-7, 7) * scale).reshape(m, -1)
    return q[:, :n].contiguous()


def lora_variant(w, seed, rank, rel):
    gen = torch.Generator().manual_seed(seed)
    b = torch.randn(w.shape[0], rank, generator=gen).to(w.device)
    a = torch.randn(rank, w.shape[1], generator=gen).to(w.device)
    delta = b @ a
    return w + delta * (rel * w.norm() / delta.norm().clamp_min(1e-12))


def prune_10_variant(w):
    flat = w.abs().reshape(-1)
    k = max(1, int(0.10 * flat.numel()))
    thresh = torch.kthvalue(flat, k).values
    return torch.where(w.abs() <= thresh, torch.zeros_like(w), w)


def shared_tile_variant(w):
    tile = w[:TILE, :TILE]
    reps = (-(-w.shape[0] // tile.shape[0]), -(-w.shape[1] // tile.shape[1]))
    return rescale(tile.repeat(*reps)[:w.shape[0], :w.shape[1]], w)


def block_sparse_mask(shape, seed, device):
    gen = torch.Generator().manual_seed(seed)
    rows, cols = -(-shape[0] // SPARSE_BLOCK), -(-shape[1] // SPARSE_BLOCK)
    keep = torch.zeros(rows * cols)
    n_keep = max(1, round(0.10 * rows * cols))
    keep[torch.randperm(rows * cols, generator=gen)[:n_keep]] = 1.0
    mask = keep.view(rows, cols).repeat_interleave(SPARSE_BLOCK, 0).repeat_interleave(SPARSE_BLOCK, 1)
    return mask[:shape[0], :shape[1]].to(device)


def block_sparse_90_variant(w, seed):
    mask = block_sparse_mask(w.shape, seed, w.device)
    return rescale(w * mask, w)


def evasion_jitter_bs90_variant(w, seed):
    mask = block_sparse_mask(w.shape, seed, w.device)
    bs = rescale(w * mask, w)
    gen = torch.Generator().manual_seed(seed + 500000)
    raw_j = torch.randn(w.shape, generator=gen).to(w.device) * 1e-5
    j = raw_j + torch.where(raw_j >= 0, 1e-6, -1e-6)
    v = torch.where(mask > 0.5, bs, j)
    return rescale(v, w)


def noisy_low_rank_variant(low64, w, seed, rel):
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(w.shape, generator=gen).to(w.device)
    return rescale(low64 + noise * (rel * low64.norm() / noise.norm().clamp_min(1e-12)), w)


def build_variant(vname, w, u64, wide, layer_idx):
    base_seed = 20000 + layer_idx * 17
    if vname == "original":
        return w
    if vname == "int8_per_channel":
        return quant_int8_per_channel(w)
    if vname == "int4_group128":
        return quant_int4_group128(w)
    if vname == "lora_r16":
        return lora_variant(w, base_seed + 1, rank=16, rel=0.015)
    if vname == "lora_r64":
        return lora_variant(w, base_seed + 2, rank=64, rel=0.025)
    if vname == "prune_10":
        return prune_10_variant(w)
    if vname == "low_rank16":
        return low_rank_from_basis(w, u64, wide, 16)
    if vname == "low_rank64":
        return low_rank_from_basis(w, u64, wide, 64)
    if vname == "shared_tile":
        return shared_tile_variant(w)
    if vname == "block_sparse_90":
        return block_sparse_90_variant(w, base_seed + 3)
    if vname == "evasion_noisy_lr64_mild":
        low64 = low_rank_from_basis(w, u64, wide, 64)
        return noisy_low_rank_variant(low64, w, base_seed + 4, rel=0.35)
    if vname == "evasion_noisy_lr64_strong":
        low64 = low_rank_from_basis(w, u64, wide, 64)
        return noisy_low_rank_variant(low64, w, base_seed + 5, rel=0.85)
    if vname == "evasion_jitter_bs90":
        return evasion_jitter_bs90_variant(w, base_seed + 3)
    raise ValueError(f"unknown variant {vname}")


VARIANT_NAMES = [
    "original",
    "int8_per_channel",
    "int4_group128",
    "lora_r16",
    "lora_r64",
    "prune_10",
    "low_rank16",
    "low_rank64",
    "shared_tile",
    "block_sparse_90",
    "evasion_noisy_lr64_mild",
    "evasion_noisy_lr64_strong",
    "evasion_jitter_bs90",
]


@torch.inference_mode()
def audit_stats(v, w_ref, probes):
    """Compute O(d) structural audit statistics and 128-probe spectral sketch."""
    v_norm = float(v.norm())
    w_norm = float(w_ref.norm())
    fro_ratio = v_norm / max(w_norm, 1e-12)
    rel_diff = float((v - w_ref).norm()) / max(w_norm, 1e-12)

    ms = float(v.pow(2).mean())
    rms = math.sqrt(max(ms, 1e-24))
    exact_zero_frac = float((v == 0).float().mean())
    near_zero_frac = float((v.abs() < 0.05 * rms).float().mean())
    excess_kurtosis = float((v / rms).pow(4).mean()) - 3.0

    m, n = v.shape
    bm, bn = m // AUDIT_BLOCK, n // AUDIT_BLOCK
    v_crop = v[:bm * AUDIT_BLOCK, :bn * AUDIT_BLOCK]
    blk_ms = v_crop.reshape(bm, AUDIT_BLOCK, bn, AUDIT_BLOCK).permute(0, 2, 1, 3).pow(2).mean(dim=(-2, -1)).reshape(-1)
    block_near_zero_frac = float((blk_ms < (0.10 ** 2) * ms).float().mean())
    k_top = max(1, round(0.10 * blk_ms.numel()))
    block_top10_energy = float(torch.topk(blk_ms, k_top).values.sum() / blk_ms.sum().clamp_min(1e-24))

    y = (v @ probes).double()
    eig = torch.linalg.eigvalsh((y.T @ y / probes.shape[1]).cpu()).clamp_min(0).flip(0).tolist()

    return {
        "shape": list(v.shape),
        "fro_ratio": fro_ratio,
        "rel_diff": rel_diff,
        "exact_zero_frac": exact_zero_frac,
        "near_zero_frac": near_zero_frac,
        "block_near_zero_frac": block_near_zero_frac,
        "block_top10_energy": block_top10_energy,
        "excess_kurtosis": excess_kurtosis,
        "sketch_eig": eig,
    }


@torch.inference_mode()
def evaluate_nll(model, encoded_batches):
    total_loss = 0.0
    total_tokens = 0
    for input_ids, attn_mask in encoded_batches:
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        mask = attn_mask[:, 1:].bool()
        loss_flat = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
        loss_masked = loss_flat[mask.reshape(-1)]
        total_loss += float(loss_masked.sum())
        total_tokens += int(mask.sum())
    return total_loss / max(total_tokens, 1), total_tokens


@torch.inference_mode()
def run_model(model_name):
    print(f"=== Loading {model_name} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(DEVICE).eval()

    # Prepare calibration batches (8 batches of 2 passages for low VRAM under FP32 NLL)
    encoded_batches = []
    for start in range(0, len(CALIB_PASSAGES), 2):
        enc = tok(CALIB_PASSAGES[start:start + 2], return_tensors="pt", padding=True, truncation=True, max_length=256)
        encoded_batches.append((enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)))

    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n]
    print(f"{model_name}: {len(layers)} linear layers", flush=True)

    orig_cpu = {}
    basis_cpu = {}
    layer_records = []
    audit_ms_total = 0.0

    for idx, (name, mod) in enumerate(layers):
        w_half = mod.weight.detach()
        orig_cpu[name] = w_half.cpu().clone()
        w = w_half.float()
        u64, wide = top_basis(w, max_rank=64)
        basis_cpu[name] = (u64.cpu(), wide)

        gen_p = torch.Generator().manual_seed(90000 + idx)
        probes = torch.randn(w.shape[1], PROBES, generator=gen_p).to(w.device)

        block_idx = int(name.split(".layers.")[1].split(".")[0])
        proj_name = name.split(".")[-1]
        rec = {
            "name": name,
            "block": block_idx,
            "proj": proj_name,
            "shape": list(w.shape),
            "variants": {},
        }

        for vname in VARIANT_NAMES:
            v = build_variant(vname, w, u64, wide, idx)
            if vname == "original":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                st = audit_stats(v, w, probes)
                torch.cuda.synchronize()
                audit_ms_total += (time.perf_counter() - t0) * 1000.0
            else:
                st = audit_stats(v, w, probes)
            rec["variants"][vname] = st

        layer_records.append(rec)
        if idx % 28 == 0:
            print(f"  {model_name} audited {idx}/{len(layers)}", flush=True)

    # Full-model NLL evaluation across all 13 variants (run low_rank16 last; promote to bf16/fp32 only if fp16 overflows)
    nll_order = [v for v in VARIANT_NAMES if v != "low_rank16"] + ["low_rank16"]
    nll_variants = {}
    n_tokens_ref = None
    for vname in nll_order:
        for idx, (name, mod) in enumerate(layers):
            w_orig = orig_cpu[name].to(DEVICE).float()
            u64_c, wide = basis_cpu[name]
            v = w_orig if vname == "original" else build_variant(vname, w_orig, u64_c.to(DEVICE), wide, idx)
            mod.weight.data.copy_(v.to(mod.weight.dtype))
        nll_val, n_toks = evaluate_nll(model, encoded_batches)
        if not math.isfinite(nll_val):
            # FP16 activation overflow on rank-16 rescaled weights; promote parameters in-place to bf16/fp32
            del basis_cpu
            gc.collect()
            torch.cuda.empty_cache()
            for p in model.parameters():
                p.data = p.data.to(torch.bfloat16)
            for idx, (name, mod) in enumerate(layers):
                w_orig = orig_cpu[name].to(DEVICE).float()
                u64_c, wide = top_basis(w_orig, max_rank=64)
                v = build_variant(vname, w_orig, u64_c, wide, idx)
                mod.weight.data.copy_(v.to(torch.bfloat16))
            try:
                nll_val, n_toks = evaluate_nll(model, encoded_batches)
            except RuntimeError:
                for p in model.parameters():
                    p.data = p.data.float()
                nll_val, n_toks = evaluate_nll(model, encoded_batches)
            basis_cpu = {}
        n_tokens_ref = n_toks
        nll_variants[vname] = {"nll": nll_val}
        print(f"  {model_name} NLL [{vname}]: {nll_val:.4f} (ppl={math.exp(min(nll_val, 30)):.2f})", flush=True)

    # Restore and free GPU memory
    del model, orig_cpu, basis_cpu, encoded_batches
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "probes": PROBES,
        "audit_ms": audit_ms_total,
        "layers": layer_records,
        "nll": {
            "num_tokens": n_tokens_ref,
            "variants": nll_variants,
        },
    }


def main():
    assert torch.cuda.is_available(), "CUDA required"
    start = time.time()
    torch.manual_seed(0)
    models_out = {}
    for mname in MODELS:
        models_out[mname] = run_model(mname)

    meta = {
        "models": MODELS,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "torch.float16",
        "nll_dtype": "torch.float16_bf16_overflow_fallback",
        "probes": PROBES,
        "sparse_block": SPARSE_BLOCK,
        "audit_block": AUDIT_BLOCK,
        "tile": TILE,
        "group_int4": GROUP_INT4,
        "seconds": time.time() - start,
    }
    raw = {"meta": meta, "models": models_out}
    with open(RAW_OUT, "w") as f:
        json.dump(raw, f)
    print(f"wrote {RAW_OUT} in {meta['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
