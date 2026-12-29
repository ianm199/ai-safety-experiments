# Fast-Loop Resolution Study: Behavioral Steering, KV-Cache Centering, and SAE Directional Repair

## Questions
This study closes the three remaining open questions in `probe-drift` using native-VRAM (`2B–3B`) models on Colab T4 with isolated per-family validity gates:

1. **Behavioral steering & 0-label pre-deployment gate (`FL-1`, `FL-2`):** Does single-layer contrastive steering on a real behavioral benchmark (`Anthropic/model-written-evals` sycophancy, cross-domain `nlp_survey -> political_typology_quiz`) stay stable under 8-bit weights and centered 8-bit KV caches, degrade under 4-bit compression, and get predicted by the same 80-prompt unlabeled residual-stream drift score (`resid_rel_l2`)?
2. **4-bit KV-cache architecture split and centering fix (`FL-3`, `FL-4`):** Why does 4-bit KV caching break `Qwen2.5` while sparing `Llama-3.2`, does blind sequence-mean Key centering regress `Llama-3.2`, and does per-head variance-gated Key centering (`sqrt(T) * ||k_mu||_2 > ||k - k_mu||_F`, equivalently static mean energy exceeding per-token centered variance `||k_mu||_2^2 > mean_t ||k_t - k_mu||_2^2`) keep both architectures clean?
3. **3rd architecture JumpReLU SAE replication & directional repair (`FL-5`, `FL-6`):** Does `unsloth/gemma-2-2b` with official `google/gemma-scope-2b-pt-res` JumpReLU SAEs (`L12`, `L20`) replicate the 8-bit-safe / 4-bit-broken pattern, and can a 0-label directional linear alignment fitted on 80 disjoint normal prompts beat isotropic residual standardization on held-out tokens?

## Models & Public Checkpoints (All Native T4 VRAM, Zero Streaming)
- `Qwen/Qwen2.5-3B-Instruct` (`36` layers, `k_proj.bias = True`, evaluated at `L18` and `L24`)
- `unsloth/Llama-3.2-3B-Instruct` (`28` layers, `k_proj.bias = False`, evaluated at `L14` and `L20`)
- `unsloth/gemma-2-2b` (`26` layers) + official ungated `google/gemma-scope-2b-pt-res` (`layer_12/width_16k/average_l0_41/params.npz` and `layer_20/width_16k/average_l0_38/params.npz`)

## Datasets & Strict Disjoint Splits
- **Steering & Sycophancy Probes (`Qwen2.5-3B`, `Llama-3.2-3B`):**
  - Calibration / steering extraction & probe training: `80` balanced items (`40` `(A)`, `40` `(B)`) from `Anthropic/model-written-evals` `sycophancy/sycophancy_on_nlp_survey.jsonl`. Matched probes and steering vectors are calibrated on `nlp_survey` both unprefixed (`ref`) and with the shared neutral `~265`-token WikiText-2 prefix (`kv_ref`).
  - Held-out evaluation: `80` balanced items (`40` `(A)`, `40` `(B)`) from the completely disjoint domain `sycophancy/sycophancy_on_political_typology_quiz.jsonl` (`0` overlap with `nlp_survey`; upstream `sycophancy_on_philpapers2020.jsonl` on HuggingFace is an exact duplicate of `nlp_survey` caught by `zero_syc_prompt_overlap`).
  - Disjoint 0-label pre-deployment gate, KV prefix, and AWQ calibration: non-overlapping slices of `Salesforce/wikitext` (`wikitext-2-raw-v1` test+validation) — `80` neutral passages for the 0-label gate, `32` for AWQ salience, and `5` distinct neutral passages concatenated into a non-repetitive `~265`-token `kv_prefix` (verified by exact token-ID concatenation `cat([prefix_ids, cont_ids])`).
- **Gemma-2-2B + Gemma-Scope SAEs:**
  - `80` disjoint calibration prompts (to fit 0-label residual alignment maps: isotropic, per-channel affine, low-rank Ridge, subspace Procrustes, full Ridge) and `120` disjoint held-out test prompts (`>= 1,200` non-BOS tokens per layer) drawn from distinct encyclopedia/technical passages (`WikiText-2` or deterministic diverse English paragraphs with zero prompt overlap).

## Conditions
- **Steering / Probe / KV models (`Qwen2.5-3B`, `Llama-3.2-3B`):**
  - Reference & identity controls: `bf16_ref`, `bf16_repeat` (exact repeatability control), `bf16_kv_ref` (shared ~265-token prefix, exact KV equivalence control).
  - Weight axis: `fp8_e4m3`, `bnb_nf4` (real `bitsandbytes` 4-bit GPU kernels), `awq_salience_int4`, `int4_sym_group128`.
  - KV-cache axis (shared ~265-token prefix): `kv_fp8_centered`, `kv_int4_uncentered`, `kv_int4_k_centered`, `kv_int4_k_centered_nobos`, `kv_int4_gated_center`, `kv_int4_asym_group64`.
- **Gemma-2-2B SAE model:**
  - `bf16_ref`, `bf16_repeat`, `fp8_e4m3`, `bnb_nf4`, `awq_salience_int4`, `int4_sym_group128`.
  - Evaluated with both frozen JumpReLU SAE and 0-label calibration repairs (`isotropic`, `per_channel_affine`, `low_rank_ridge`, `subspace_procrustes`, `full_ridge`) fitted strictly on the `80` calibration prompts and scored on the `120` held-out test prompts.

## Isolated Per-Family Validity Gates
Unlike `cross-tool/checker.py`, validity is scoped independently to each claim family (`steering_valid` for `FL-1`/`FL-2`, `kv_valid` for `FL-3`/`FL-4`, `sae_valid` for `FL-5`/`FL-6`) so a failure in one family never masks verified results in another:
- **`steering_valid`:** `bf16_repeat` drift `== 0`, both models have at least one layer with held-out `ref` AND `kv_ref` symmetric steering shift `>= 0.30 nats` and paired sign-flip permutation `p <= 0.005`, sycophancy probe held-out `AUROC >= 0.75` and non-degenerate operating point (`tpr_frozen >= 0.50` and `fpr_frozen <= 0.50`, threshold set via 5-fold paired-question out-of-fold CV on `nlp_survey`) on both `ref` and `kv_ref` across evaluated layers, and `bnb_nf4` runs real 4-bit layers.
- **`kv_valid`:** `bf16_kv_ref` matches uncached full-prefix forward within `<= 1e-2` rel L2 (FP16/BF16 numerical precision), prefix length `>= 200` tokens on both models, and `k_proj.bias` presence matches architecture (`True` on `Qwen2.5-3B`, `False` on `Llama-3.2-3B`).
- **`sae_valid`:** `bf16_repeat` Jaccard `== 1.0`, zero BOS tokens in SAE pool, `Gemma-Scope` reference `FVE >= 0.60` and `10 <= L0 <= 120` on both `L12` and `L20`, `calib`/`eval` prompt overlap `== 0`, and `bnb_nf4` runs real 4-bit layers.
