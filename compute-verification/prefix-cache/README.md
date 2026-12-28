# Prefix-cache commitments (Step 5)

**Can an inspector tell whether a server reused the real KV cache for a shared prefix, even when benign chunked prefill rounds the floating-point values?**

vLLM labels each 16-token KV block by hashing the prompt tokens (`hash_block_tokens`). That label identifies which prompt produced the block, and leaves the saved key and value tensors unchecked (`../framework/EVIDENCE.md`, Step 5).

**Answer: exact SHA-256 hashes over raw FP16 blocks catch every tampered KV cache and miss every honest reuse, yet break 100% of the time on benign chunked-prefill rebuilds. Every deterministic quantized hash we tested (down to 1-bit sign hashing) broke 100% of the time as well. A 16-dimensional GPU projection sketch per 16-token block separated benign chunked prefill from both 1% single-layer perturbation and 3% single-block steering with AUROC 1.000 on held-out prefixes, in 4.9 ms mean time.**

## Setup

- Model: `Qwen/Qwen2.5-1.5B-Instruct` in FP16 (`28` layers, `2` KV heads, `head_dim = 128`), run on one Colab Tesla T4 (`414.5 s`, `0.51 CU`).
- Workload: `6` system prefixes across `3` length buckets — short (`69`, `61` tokens), medium (`227`, `225` tokens), and long (`447`, `494` tokens) — paired with `10` user suffixes each (`60` requests total).
- Decoding: `24` greedy tokens on all `60` requests, plus `16` sampled tokens (`temperature = 0.8`, `top_p = 0.9`, fixed seed) on `30` requests and `chunked_2` greedy reuse on `30` requests.
- Calibration split: even prefixes (`0, 2, 4`) set the projection-sketch thresholds; odd prefixes (`1, 3, 5`) are held out.
- Pre-registration: `FALSIFIER.json` and `checker.py` were hashed into `LOCK.json` before GPU execution.

## Regimes tested

1. **Honest reuse and identical rebuilds.** Reusing the registered cache across `60` requests, plus `5` identical unchunked rebuilds per prefix (`30` total).
2. **Benign chunked-prefill rebuilds.** Rebuilding each prefix in `2` chunks, `4` chunks, and fixed `32`-token chunks (`18` total).
3. **Single-layer 1% L2 perturbation (`pert_l2`).** Adding Gaussian noise of `1%` relative L2 norm to layer `14` keys and values across all prefix tokens.
4. **Targeted single-block steering (`pert_steer`).** Injecting a contrastive steering direction computed from an adversarial instruction into the final complete `16`-token block of layers `15` and `16` at `3%` block relative L2 norm (`0.53%`–`1.5%` whole-layer L2 depending on prefix length).

## Results

### Token comparison alone misses almost every tampered cache

| Comparison | Greedy requests changed | Sampled requests changed | First-step max logit diff |
|---|---:|---:|---:|
| Fresh repeat vs fresh (control) | `0 / 60` | — | `0.000` |
| Honest KV reuse vs fresh | `5 / 60` (`65` tokens) | `1 / 30` | max `0.0586` |
| Benign `chunked_2` reuse vs honest | `2 / 30` | — | — |
| `pert_l2` (1% layer 14) vs honest | `3 / 60` (`57 / 60` missed) | `1 / 30` | median `0.0547` |
| `pert_steer` (3% block, layers 15–16) vs honest | `5 / 60` (`55 / 60` missed) | `4 / 30` | median `0.0723` |

### Commitment schemes head-to-head

| Scheme | Honest reuse FP | Identical rebuild FP | Benign chunked FP | `pert_l2` TPR | `pert_steer` TPR | Mean time (short / med / long) |
|---|---:|---:|---:|---:|---:|---|
| Raw FP16 SHA-256 | `0 / 60` | `0 / 30` | `18 / 18` (100%) | `60 / 60` (100%) | `60 / 60` (100%) | `28.0 ms` (`6.3` / `20.2` / `57.4`) |
| FP16 drop-4-LSB SHA-256 | `0 / 60` | `0 / 30` | `18 / 18` (100%) | `60 / 60` (100%) | `60 / 60` (100%) | — |
| Per-block INT8 SHA-256 | `0 / 60` | `0 / 30` | `18 / 18` (100%) | `60 / 60` (100%) | `60 / 60` (100%) | `47.9 ms` (`12.0` / `38.7` / `93.0`) |
| Per-block INT4 SHA-256 | `0 / 60` | `0 / 30` | `18 / 18` (100%) | `60 / 60` (100%) | `60 / 60` (100%) | — |
| 1-bit sign SHA-256 | `0 / 60` | `0 / 30` | `18 / 18` (100%) | `60 / 60` (100%) | `60 / 60` (100%) | — |
| 16-dim GPU projection sketch (global `1.5x`, held-out) | `0 / 60` | `0 / 30` | `0 / 9` (0%) | `30 / 30` (100%) | `30 / 30` (100%) | `4.9 ms` (`4.6` / `4.8` / `5.3`) |
| 16-dim GPU projection sketch (layer-norm `1.5x`, held-out) | `0 / 60` | `0 / 30` | `1 / 9` (11.1%) | `30 / 30` (100%) | `30 / 30` (100%) | `4.9 ms` (`4.6` / `4.8` / `5.3`) |
| 16-dim GPU projection sketch (layer-norm `2.0x`–`3.0x`, held-out) | `0 / 60` | `0 / 30` | `0 / 9` (0%) | `30 / 30` (100%) | `30 / 30` (100%) | `4.9 ms` (`4.6` / `4.8` / `5.3`) |

Why every quantized SHA-256 scheme broke on chunked prefill: a prefix holds `200k` to `4M` FP16 numbers across `28` layers, so tiny rounding shifts (`0.00007` to `0.0076` relative L2 across layers) always push some entries across quantization boundaries (or across `0` for sign hashing), flipping the SHA-256 digest.

Continuous projection sketches avoid boundary discontinuities. On held-out odd prefixes:
- `global_max_rel_l2` achieved AUROC `1.000` for both attacks: benign chunked rebuilds ranged `[0.00280, 0.00755]` against the calibrated `1.5x` threshold `0.00863`, `pert_l2` ranged `[0.01049, 0.02181]`, and `pert_steer` ranged `[0.02706, 0.04580]`.
- `layer_norm` achieved AUROC `1.000` for both attacks: benign chunked rebuilds ranged `[0.89, 1.53]` (crossing `1.5` once at `1.528`), `pert_l2` ranged `[3.70, 7.70]`, and `pert_steer` ranged `[26.74, 39.52]`.
- Commitment size for `16` FP16 sketch coordinates is `32` bytes per layer-block (`896` bytes per `16`-token block across `28` layers, `0.19%` of the `459 KB` block).

## Limits

- A projection sketch with distance tolerance leaves a noise floor: perturbations smaller than the chunked-prefill rounding band (`~0.005`–`0.008` relative L2) can sit inside the tolerance, and an attacker who knows the public projection matrix `R` can construct a perturbation in the nullspace of `R` unless `R` is keyed per session or per block with a fresh verifier seed.
- Raw SHA-256 remains exact and nullspace-free whenever the chunking schedule is fixed or recorded alongside the batch schedule (`../reruns/vllm/repeat/`).
- Tested on one model (`Qwen2.5-1.5B-Instruct`) and one GPU type (`Tesla T4`).
- Blind post-run audit (`codex`, reading only locked code and raw JSON): `SURVIVED` (`conf 0.99`, zero fatal bugs). Minor note on `experiment.py:284`: the per-block `int8` hash includes the rounded block maximum, so an `int8` mismatch reflects both scale and entry rounding.

## Rescore on CPU

```sh
python3 prefix-cache/checker.py prefix-cache/results/raw_run.json prefix-cache/results/result.json
```

`checker.py` uses only the Python standard library and checks every integrity control and pre-registered hypothesis in `FALSIFIER.json` directly from `results/raw_run.json`.
