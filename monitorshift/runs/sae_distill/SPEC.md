# Experiment B1: Post-Hoc 4-Bit SAE Repair Ladder & Irreducible Noise Floor

## Goal
Test whether high-N 0-label post-hoc SAE adaptation (300 WikiText-2 prompts, ~23,000 non-BOS tokens) using converged linear, norm-preserving full-width nonlinear MLP, and boundary-weighted encoder distillation (keeping `W_dec0` and `thr0` fixed to preserve 1:1 feature indices and JumpReLU scales) can restore official 16k `Gemma-Scope` JumpReLU SAEs (`L12` and `L20`) on `unsloth/gemma-2-2b` under 4-bit weights (`bnb_nf4` real GPU kernel, `awq_salience_int4`, `int4_sym_group128`), or whether token-specific quantization noise imposes a hard post-hoc ceiling compared to 8-bit weights (`torchao_int8wo` real GPU INT8 kernel and weight-only simulated `fp8_e4m3`).

## Conditions (5 compressed configs x 2 layers = 10 cells)
- **8-bit weights (2):** `torchao_int8wo` (real `torchao` INT8 weight-only GPU kernel, `>= 100` quantized linear layers verified) and `fp8_e4m3` (weight-only simulated `float8_e4m3fn` dequantized to BF16).
- **4-bit weights (3):** `bnb_nf4` (real `bitsandbytes` `Linear4bit` NF4 GPU kernel, `>= 100` layers verified), `awq_salience_int4`, and `int4_sym_group128`.

## 0-Label Adaptation Methods Evaluated per 4-Bit Cell (all preserving 1:1 `W_dec0` indices)
1. `frozen`: Unmodified 16-bit Gemma-Scope SAE.
2. `isotropic`: Global mean + scalar RMS alignment on calibration activations.
3. `pre_act_affine`: Closed-form per-feature pre-activation affine calibration on dense pre-activations.
4. `ridge_highN`: Full-rank residual Ridge on normalized covariance `(Xc.T @ Xc) / N` with a 7-decade scale-invariant grid `lam_mult in {1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0} * mean_var_x` selected on the 240/60 inner-val split, then refit on all 300 prompts.
5. `residual_mlp`: Scale-preserving full-width 2-layer GELU residual MLP with Dropout(0.1) (`X_q + MLP((X_q - mu)/sd)`, `d -> d -> d`, preserving input magnitude `||X_q||`), trained 1,000 steps with cosine annealing and inner-val checkpointing every 50 steps starting from step 0.
6. `encoder_preact_distill`: Standardized warm-started encoder delta (`pre_q = (X_q @ W_enc0 + b_enc0) + ((X_q - mu)/sd) @ dW_z + db`, folded back into exact `W_enc, b_enc` with `thr0` and `W_dec0` fixed) using properly scaled per-feature L2 regularization (`sum_d dW_z^2 / D_sae`), sweeping `wd_lam in {1e-2, 1e-1, 1.0, 10.0}` for 400 steps with cosine annealing and step-0 plus every-50-step inner-val checkpointing.

## Controls & Diagnostics
- **Optimization & overfitting separation:** Log aligned `inner_train`, `inner_val`, and `held_out_test` residual errors on identical splits for `ridge_highN` and `residual_mlp`, plus `inner_val_step0_jaccard` vs `inner_val_best_jaccard` and held-out gain for `encoder_preact_distill`. Enforce BOTH `train_post_resid_rel_l2 < inner_train_raw_resid_rel_l2` AND `val_post_resid_rel_l2 < inner_val_raw_resid_rel_l2` AND held-out `best_post_resid_rel_l2 < raw_resid_rel_l2` AND `encoder_preact_distill` improving over step-0 on inner-val on every 4-bit cell. Check the 0.88 ceiling on EVERY individual 4-bit cell.
- **Symmetric all-pairs cross-format transfer (MS-3):** Evaluate all 6 ordered cross-format pairs among the three 4-bit formats (`bnb_nf4`, `awq_salience_int4`, `int4_sym_group128`) on both `L12` and `L20` (12 cross-format cells total). Require every source encoder to beat frozen on its own held-out test set, then compare same-format vs cross-format encoders on the exact same targets via prompt-level paired bootstrap and symmetric relative transfer ratio (`cross_gain / same_gain <= 0.50`).
- **Validity controls:** Identity repeatability (`jump_jaccard >= 0.9999`, `resid_rel_l2 <= 1e-4`), zero split overlap, zero BOS tokens, `N_cal_tokens >= 20,000`, `N_test_prompts >= 100`, `N_test_tokens >= 5,000`, real kernel layer counts (`>= 100` for `bnb_nf4` and `torchao_int8wo`), and reference SAE health (`fve >= 0.70`, `l0 in [20, 80]`).
