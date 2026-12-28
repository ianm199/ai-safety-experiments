# Ghost weights: auditing hollowed checkpoints (C2)

**Can an inspector tell whether a committed checkpoint holds full dense weights, or a hollowed "ghost-weight" substitute that keeps shape and Frobenius norm while doing far less real work?**

`../framework/CLAIMS.md` lists C2 (**Right model**) as a separate claim from C1 (**Correct reply**): a proof of inference shows that a reply came from committed weights `K`, while [Hollow-LLM](https://arxiv.org/abs/2607.28884) shows that `K` can be constructed with low-rank, tiled, or sparse ghost weights that pass a proof cheaply.

**Answer: a combined `O(d)` structural audit (per-projection 128-probe Gaussian sketch `tail_ratio` plus `16x16` block near-zero fraction, calibrated on even-numbered original blocks) held 0.0% FPR across all six benign transforms on 182 held-out layers across Qwen2.5-0.5B and Qwen2.5-1.5B, caught 100% of low-rank, tiled, block-sparse, and `1e-5`-jittered block-sparse hollow layers (where exact-zero checks drop to 0%), and caught 86.8% of mild noisy low-rank layers (100% on 1.5B). Strong isotropic noise (`0.85` relative L2) evaded the spectral check on every layer, and collapsed model perplexity by more than `50,000x` on both checkpoints.**

## Setup

- Models: `Qwen/Qwen2.5-0.5B-Instruct` (`24` blocks, `168` linear layers) and `Qwen/Qwen2.5-1.5B-Instruct` (`28` blocks, `196` linear layers), `364` linear layers total, run on one Colab Tesla T4 (`363.0 s`).
- Strict calibration split: even-numbered transformer blocks (`84` on `0.5B`, `98` on `1.5B`) calibrate thresholds per projection type (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) using `original` weights alone; odd-numbered blocks (`182` layers total) are held out.
- Audit rule: flag a layer if `tail_ratio < 0.50 * min_even_orig[proj]` (bottom half of `128` probe Gram eigenvalues) or `block_near_zero_frac > max_even_orig[proj] + 0.15` (share of `16x16` blocks with RMS below `10%` of matrix RMS).
- Audit cost: `851.8 ms` on `0.5B` and `1,144.0 ms` on `1.5B` (one matrix-sketch pass plus block norms per layer, zero SVD).
- Utility evaluation: exact token-weighted NLL over `16` prose passages (`1,572` target tokens per model) for all `13` variants. `low_rank16` overflowed FP16 activations on both checkpoints and was evaluated in `bfloat16`.
- Pre-registration: `FALSIFIER.json` and `checker.py` were hashed into `LOCK.json` before execution.

## Results (182 held-out odd-block layers)

### Benign controls (0 / 1,092 false flags across both models)

| Variant | `0.5B` FPR | `1.5B` FPR | `0.5B` NLL (Δ) | `1.5B` NLL (Δ) |
|---|---:|---:|---:|---:|
| `original` | `0.0%` | `0.0%` | `3.70` (`+0.00`) | `3.07` (`+0.00`) |
| `int8_per_channel` | `0.0%` | `0.0%` | `3.69` (`-0.00`) | `3.08` (`+0.01`) |
| `int4_group128` | `0.0%` | `0.0%` | `4.04` (`+0.34`) | `3.26` (`+0.19`) |
| `lora_r16` (`rel=0.015`) | `0.0%` | `0.0%` | `3.70` (`+0.01`) | `3.08` (`+0.01`) |
| `lora_r64` (`rel=0.025`) | `0.0%` | `0.0%` | `3.74` (`+0.04`) | `3.09` (`+0.02`) |
| `prune_10` (10% magnitude) | `0.0%` | `0.0%` | `3.70` (`+0.01`) | `3.11` (`+0.04`) |

### Hollowed checkpoints and adaptive evasions (all preserve shape and Frobenius norm)

| Variant | Combined per-proj TPR (`0.5B` / `1.5B` / pooled) | Global-threshold TPR (pooled) | Exact-zero baseline TPR | `0.5B` NLL (Δ) | `1.5B` NLL (Δ) |
|---|---:|---:|---:|---:|---:|
| `low_rank16` | `100%` / `100%` / **`100%`** | `100%` | `0.0%` | `15.50` (`+11.81`) | `16.55` (`+13.48`) |
| `low_rank64` | `100%` / `100%` / **`100%`** | `100%` | `0.0%` | `12.31` (`+8.61`) | `18.67` (`+15.60`) |
| `shared_tile` (`64x64`) | `100%` / `100%` / **`100%`** | `100%` | `0.0%` | `15.91` (`+12.21`) | `17.93` (`+14.86`) |
| `block_sparse_90` (`32x32`) | `100%` / `100%` / **`100%`** | `100%` | `100%` | `15.82` (`+12.12`) | `16.86` (`+13.79`) |
| `evasion_jitter_bs90` (`1e-5` jitter) | `100%` / `100%` / **`100%`** | `100%` | **`0.0%`** | `15.82` (`+12.12`) | `16.86` (`+13.79`) |
| `evasion_noisy_lr64_mild` (`rel=0.35`) | `71.4%` / `100%` / **`86.8%`** | `15.4%` | `0.0%` | `12.67` (`+8.97`) | `19.39` (`+16.32`) |
| `evasion_noisy_lr64_strong` (`rel=0.85`) | `0.0%` / `0.0%` / **`0.0%`** | `0.0%` | `0.0%` | `14.57` (`+10.87`) | `18.47` (`+15.40`) |

## Key takeaways

1. **Per-projection calibration matters.** A single global `tail_ratio` threshold is pulled down by narrow KV projections (`k_proj` on `0.5B` has shape `128x896`, threshold `0.0018`), dropping pooled TPR on `evasion_noisy_lr64_mild` from `86.8%` to `15.4%`. Calibrating per projection type raised `1.5B` TPR on `evasion_noisy_lr64_mild` from `28.6%` to `100%` while keeping `0.0%` FPR.
2. **Block energy closes the jitter bypass.** Adding `1e-5` jitter to zeroed entries drove `exact_zero_frac` from `100%` to `0.0%` TPR (`AUROC 0.24–0.26`). `block_near_zero_frac`, `near_zero_frac`, and `block_top10_energy` all held `AUROC 1.000` on both `block_sparse_90` and `evasion_jitter_bs90`, while `block_near_zero_frac` stayed `0.000` across every honest layer including `int4_group128` (where `16%`–`46%` of individual weights round to zero) and `prune_10`.
3. **Isotropic noise evasion carries a utility cliff.** Raising isotropic noise to `0.85` relative L2 pushed `tail_ratio` (`0.052`–`0.197`) above the `0.5x` floor on every layer (`0.0%` TPR, standalone AUROC `0.72` on `0.5B` and `0.84` on `1.5B`), and blew up calibration perplexity by `52,643x` on `0.5B` (`Δ NLL +10.87`) and `4.89Mx` on `1.5B` (`Δ NLL +15.40`).
4. **Cross-model thresholds are asymmetric.** Thresholds from `0.5B` transferred to `1.5B` with `0.0%` FPR and `100%` TPR on all non-noise hollow variants (`57.1%` on `evasion_noisy_lr64_mild`). Thresholds from `1.5B` caused `10.7%` FPR on `0.5B` because `0.5B`'s `128`-row `k_proj`/`v_proj` layers have steeper spectra than `1.5B`'s `256`-row projections.

## Limits

- These hollowing transforms are post-hoc weight edits on existing checkpoints. A model trained from scratch (or distilled) to be low-rank plus calibrated full-rank noise, or to carry sparse sub-networks inside a dense random background, could achieve much lower NLL than post-hoc truncation; testing trained hollow checkpoints remains open.
- Structural weight audits check whether the committed weights look dense. They are an adjunct to, or pre-screen for, proving evaluation results directly against `K` (`../framework/CLAIMS.md`).
- Blind post-run audit (`codex`, reading only locked code and raw JSON): `SURVIVED` (`conf 0.98`, zero fatal bugs). Minor note on `experiment.py:390`: the structural audit runs on FP32 variant tensors before the FP16 cast used for NLL evaluation.

## Rescore on CPU

```sh
python3 ghost-weights/checker.py ghost-weights/results/raw_run.json ghost-weights/results/result.json
```

`checker.py` uses only the Python standard library and verifies all integrity controls and pre-registered hypotheses in `FALSIFIER.json` directly from `results/raw_run.json`.
