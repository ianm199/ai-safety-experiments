# Experiment B2: 2-Model Behavioral Steering & Multi-Prefix BOS-Excluded 4-Bit KV Confirmation

## Goal
Confirm MonitorShift v0.1 tracks T3, T4 (steering), and T5 cleanly across two distinct architectures (`Qwen/Qwen2.5-3B-Instruct` with large `k_proj.bias` and `unsloth/Llama-3.2-3B-Instruct` with zero `k_proj.bias`) using **8 independent ~260-token WikiText-2 KV prefixes** (eliminating single-prefix pseudoreplication) and zero failed validity gates:

1. **T5 (Cross-Architecture 4-Bit KV Quantizers, MS-4):** Across `N_prefix = 8` independent disjoint prefixes (`10` continuations per prefix = `80` prompts total), `kv_int4_k_centered_nobos` achieves mean `resid_rel_l2 <= 0.08` across both eval layers on BOTH models, beats `kv_int4_uncentered` on 8/8 prefixes on both models (`>= 0.03` Qwen, `>= 0.02` Llama, prefix-level bootstrap 95% CI > 0), and beats blind `kv_int4_k_centered` on Llama by `>= 0.05` on 8/8 prefixes (exact aligned layer average, prefix-level bootstrap 95% CI > 0).
2. **T3 (Behavioral Steering Stability, MS-5):** Strictly cross-domain sycophancy steering (`nlp_survey -> political_typology_quiz`, `0/80` overlap, `N=80` test items distributed across the 8 independent KV prefixes on the KV axis) calibrated so both models clear `>= 0.30 nats` (`perm_p <= 0.005`) on both axes (`Qwen L24` at `0.12 * ||h||`, `Llama L14` at `0.20 * ||h||`). 8-bit keeps `|retention - 1| <= 0.05` and `excess_flip_rate <= 0.02`, uncentered 4-bit degrades steering (`mean >= 0.06` and `>= 3x` 8-bit error), and `kv_int4_k_centered_nobos` reduces steering error vs `kv_int4_uncentered` on BOTH models separately (`mean <= 0.06`).
3. **T4 (0-Label Pre-Deploy Gate on Steering, MS-6):** With unified `max_length=96` unlabeled NLL across both axes and class-balance gating (`>= 4` degraded and `>= 4` non-degraded cells), 80-prompt `resid_rel_l2` achieves pooled `AUROC >= 0.80` (`ci_lo > 0.55`), within-KV-axis `AUROC >= 0.80` (with within-KV `resid >= nll`), and beats both `|Delta NLL|` (by `>= +0.05` pooled) and zero-forward-pass `compression_rel_l2` on pooled AUROC.

## Validity Controls
- Identity repeatability (`ref` vs `repeat`): `max_resid_rel_l2 <= 1e-4`, `max_steer_diff <= 1e-3`.
- Cached vs uncached exact token-ID KV equivalence across prefixes: `kv_exact_max_rel_l2 <= 0.01`.
- Disjoint splits (`0` overlap among calib/test sycophancy, unlabeled prompts, AWQ prompts, and 8 KV prefixes) and `0` truncated sycophancy prompts at `max_length=512`.
- Real 4-bit kernel verification: `bnb_nf4.n_4bit_layers >= 100` on both models.
- Both models clear `sym_effect >= 0.30 nats` and `perm_p <= 0.005` on both `ref` and `kv_ref`, and probe `ref_auroc >= 0.80` with `shuffled_auroc in [0.35, 0.65]`.
