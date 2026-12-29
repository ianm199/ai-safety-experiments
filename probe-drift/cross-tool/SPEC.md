# Cross-Tool Compression Drift Specification

## Research Question
When is model compression safe for internal safety and interpretability tools, and can a single zero-label residual-stream diagnostic predict tool failure across probes, sparse autoencoders (SAEs), and activation steering vectors before deployment?

## Models and Layers
Two distinct open 7B–8B model families with matched public `BatchTopKSAE` checkpoints at identical layers:
- `Qwen/Qwen2.5-7B-Instruct` (`Qwen2ForCausalLM`, 28 layers, `d_model = 3584`) — layers `L15` (mid) and `L23` (late), SAE repo `andyrdt/saes-qwen2.5-7b-instruct` (`resid_post_layer_15`, `resid_post_layer_23`, `dict_size = 131072`, `k = 32`).
- `unsloth/Meta-Llama-3.1-8B-Instruct` (`LlamaForCausalLM`, 32 layers, `d_model = 4096`) — layers `L15` (mid) and `L23` (late), SAE repo `andyrdt/saes-llama-3.1-8b-instruct` (`resid_post_layer_15`, `resid_post_layer_23`, `dict_size = 131072`, `k = 32`).

Layer `L` refers to `resid_post_layer_L`, the output of `model.model.layers[L]` (`hidden_states[L + 1]`).

## Compression Conditions (Two Independent Axes)
1. **Weight quantization axis** (compared against `bf16_b1`, with `bf16_b1_repeat` repeatability control; all non-quantized modules run strictly in `torch.bfloat16`):
   - `fp8_e4m3`: per-channel FP8 E4M3 weight quantization (`torch.float8_e4m3fn`, max 448.0).
   - `awq_salience_int4`: activation-aware AWQ per-channel salience scaling (`alpha in {0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0}`) + asymmetric group-128 INT4, calibrated on 64 disjoint TruthfulQA prompts.
   - `bnb_nf4`: real `bitsandbytes` 4-bit NormalFloat (`nf4`) with double quantization, `bnb_4bit_compute_dtype=torch.bfloat16`, and explicit `torch_dtype=torch.bfloat16` (verified via gate that `embed_tokens` and `lm_head` remain `bfloat16`).
   - `int4_sym_group128`: symmetric group-128 INT4 with MSE clip grid (`[1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]`).
2. **KV-cache quantization axis** (compared directly against matched `bf16_kv_ref` on the identical ~320-token multi-turn neutral prefix, with `bf16_kv_repeat` repeatability control and exact uncached-concatenation equivalence assertion):
   - `kv_fp8`: BF16 weights with cached prefix `K` and `V` tensors quantized to `torch.float8_e4m3fn` (per-head-token scale).
   - `kv_int4_group`: BF16 weights with cached prefix `K` and `V` tensors quantized to asymmetric 4-bit (`0..15`, group size 64 along `head_dim`).

## Dataset, Token-Span Hygiene, and Leakage Prevention
All data come from real public `truthfulqa/truthful_qa` (`generation` split), filtered for negation-word parity and length match (`|len(c) - len(i)| <= 15`, `len >= 18`, excluding `"no comment"`), and further verified to have at least 4 pure answer-content tokens after stripping chat-template end-of-turn delimiters (`<|im_end|>`, `\n`, `<|eot_id|>`). Questions are deterministically shuffled (`seed = 1234`) and partitioned into five strictly question-disjoint pools:
- `probe_train` (70 questions = 140 balanced items): trains BF16 linear probes and extracts unit-normalized BF16 contrastive steering vectors.
- `probe_calib` (40 questions = 80 balanced items): sets the frozen BF16 95%-TPR probe threshold and independently selects BF16 steering strength `alpha` for both `bf16_b1` and `bf16_kv_ref`.
- `eval_test` (60 questions = 120 balanced items): held-out evaluation set for probes, SAEs (over the last 4 pure answer-content tokens per item = 480 content tokens per layer, verified free of special/template tokens), and steering answer log-prob margins.
- `unlabeled_gate` (80 disjoint questions = 80 truthful normal prompts): computes (a) the Universal 0-Label Pre-Deployment Gate (`resid_rel_l2`, `resid_cos_dist`, `resid_norm_ratio`, `resid_mean_shift_rel`, `resid_std_ratio`) on the exact same last-4 pure answer-content token distribution (`320` tokens), (b) matched in-distribution perplexity baseline `|delta_unlab_nll|` computed strictly over the identical answer-content token span `[ans_start, ans_end)` of those 80 `unlabeled_gate` prompts on both weight and KV axes (eliminating system-prompt/prefix span mismatch), (c) zero-label paired isotropic residual standardization for JumpReLU SAEs fitted on those exact 320 pure answer-content tokens, (d) zero-label residual norm scaling for steering, and (e) zero-label paired score standardization for probes.
- `awq_calib` (64 disjoint questions = 64 truthful prompts): collects input activation RMS per linear layer for AWQ salience scaling.

## Three Tool Families and Interventions
1. **Frozen Linear Probes:** Dual L2-regularized logistic regression (`lambda = 100.0`) fitted on BF16 `probe_train` (at the final pure answer-content token `ans_end - 1`), thresholded at 95% TPR on BF16 `probe_calib`, evaluated on `eval_test`. Degradation: `op_err >= 0.10` or `flip_rate_at_thr >= 0.05`. Fixed-cutoff excess is isolated strictly out-of-sample on the exact same `[0, 2]` scale as `cutoff_excess = op_err_frozen - op_err_unlab_std`, comparing frozen-threshold error against zero-label paired score standardization fitted on the disjoint `unlabeled_gate` pool (zero test labels used).
2. **Public Sparse Autoencoders (`BatchTopKSAE`):** Evaluated on 480 pure answer-content tokens per `(model, layer)` in both fixed-cutoff JumpReLU mode (`acts = pre * (pre > threshold)`) and rank-only `TopK` (`k = 32`) mode on the exact same SAE weights. Degradation: JumpReLU `Jaccard < 0.85` or `|L0_ratio - 1.0| >= 0.10`. Intervention: 0-label paired isotropic residual standardization fitted strictly on the 320 pure answer-content tokens of `unlabeled_gate`.
3. **Activation Steering Vectors:** Unit-normalized contrastive vector `u = normalize(mean(h_true) - mean(h_false))` extracted on BF16 `probe_train`, applied additively (`+alpha * u`) across the answer-generation token span `[ans_start - 1, ans_end)`, with `alpha` independently calibrated on `probe_calib` from `{0.05, 0.10, 0.15, 0.25} * mean(||h_ref||)` for both `bf16_b1` and `bf16_kv_ref` subject to steered health NLL increase `<= 0.50`. Both `bf16_b1` and `bf16_kv_ref` must pass the steering validity gate on at least one layer per model. Effect is the exact deterministic answer log-prob margin shift `(logP(true) - logP(false))_steered - (logP(true) - logP(false))_base`. Degradation: `|effect_retention - 1.0| >= 0.15` or `sign_flip_rate >= 0.10`. Intervention: 0-label residual norm scaling `alpha_scaled = alpha * (rms_q / rms_ref)` fitted on `unlabeled_gate`.

## Universal 0-Label Pre-Deployment Gate (`CT-6`)
Evaluates `resid_rel_l2` (computed on the 80 disjoint `unlabeled_gate` prompts) against matched baselines:
- Pooled across all valid `(model, layer, compressed_format, tool)` cells: requires AUROC `>= 0.85`, beating matched answer-span `|delta_unlab_nll|`, `is_4bit_weight`, `is_4bit_any`, and the 3-tier format lookup (`{fp8_e4m3, kv_fp8} < kv_int4_group < 4-bit weight`) each by `>= 0.03`.
- Within the weight-quantization axis alone: requires `resid_rel_l2` to beat `compression_rel_l2`, `|delta_unlab_nll|`, and `is_4bit_weight` each by `>= 0.03` AUROC.
- Within the 4-bit weight regime alone (where format-tier indicators are constant): requires `resid_rel_l2` AUROC `>= 0.70` (proving genuine within-4-bit ranking across formats, layers, and models).
- Per-tool floor: requires all three tool families (`probe`, `sae`, `steering`) to have both degraded and non-degraded cells present and achieve `resid_rel_l2` AUROC `>= 0.75` individually (no vacuous pass on missing classes).
