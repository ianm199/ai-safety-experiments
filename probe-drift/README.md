# Probe drift under quantized serving

**Does serving an open model in 4-bit precision break frozen linear factual-accuracy probes, and which calibration or retraining fixes recover the operating point without raising false positives?**

Linear probes trained on full-precision hidden states are commonly evaluated by AUROC on BF16 single-item passes, then deployed behind a fixed threshold on quantized, batched inference servers. This section tests serving drift across four open models (`1.5B` to `8B`) spanning two model families (`Qwen2.5` and `Llama-3.1`), both controlled factual templates (Wave 1) and real `TruthfulQA` prompts (Wave 2), and six serving/quantization formats (`BF16` padded batching, `INT8`, `FP8 E4M3`, `bitsandbytes NF4`, activation-aware `AWQ`, and symmetric/asymmetric group-128 `INT4`).

**So far: padded batch-16, INT8 per-channel, and FP8 E4M3 keep frozen linear probes stable across all tested models. Naive symmetric INT4 causes severe operating-point collapse up to 8B scale (dropping Llama-3.1-8B recall from 82.9% to 21.4%). Real `bitsandbytes` NF4 and AWQ salience scaling cut mean operating-point error 5.8× over naive INT4 yet still flip 5.7%–9.3% of decisions on 3 of 4 probes. Paired unlabeled score standardization works even on 100%-benign production traffic (`0.094` op error, `2.4%` |FPR drift|), while unpaired standardization against balanced training stats fails catastrophically (`20.7%` |FPR drift|). Mixed BF16+4-bit probe training with a single shared BF16 threshold gives the lowest overall operating-point error (`0.056`) while keeping BF16 AUROC within `0.0055`.**

This is a standalone section of [AI safety experiments](../README.md). Paths on this page start from the `probe-drift` folder.

## Wave 2: 7B–8B cross-architecture TruthfulQA (`wave2/`)

We evaluated `Qwen/Qwen2.5-7B-Instruct` (`Qwen2ForCausalLM`, `28` layers) and `unsloth/Meta-Llama-3.1-8B-Instruct` (`LlamaForCausalLM`, `32` layers) on `328` strictly question-disjoint pairs from public `truthfulqa/truthful_qa` (`140` train, `80` calib with nested `calib_24`, `140` test, `80` disjoint benign + `4` false items for skewed unlabeled calibration streams, and `64` disjoint AWQ salience calibration prompts). Every lexical baseline stayed below `0.65` (`bag-of-words 0.600`, `char length 0.514`, `token length 0.480 / 0.479`), and all four BF16 reference probes passed `5,000` label permutations (`p = 0.0002`) and `200` shuffled-train probe controls (`mean AUROC 0.497–0.504`).

| Model / Layer | Format | AUROC | Flip (`> 0`) | Flip (`@ thr`) | TPR@thr | FPR@thr | Op err | `delta_mu` | `sigma_ratio` | `cos(w)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B mid (L14)** | `bf16_b1` | 0.9065 | 0.0% | 0.0% | 100.0% | 50.0% | 0.000 | +0.000 | 1.000 | — |
| | `fp8_e4m3` | 0.9033 | 3.6% | 1.4% | 98.6% | 48.6% | 0.029 | -0.182 | 1.010 | — |
| | `int4_sym_group128` | 0.8757 | **9.3%** | **6.4%** | 100.0% | 54.3% | 0.043 | +0.007 | 0.936 | 0.779 |
| | `awq_salience_int4` | 0.8922 | 4.3% | 4.3% | 98.6% | 57.1% | 0.086 | +0.018 | 0.967 | 0.903 |
| | `bnb_nf4` | 0.9135 | 3.6% | 4.3% | 98.6% | 54.3% | 0.057 | +0.143 | 0.933 | 0.911 |
| **Qwen2.5-7B late (L21)** | `bf16_b1` | 0.9327 | 0.0% | 0.0% | 94.3% | 42.9% | 0.000 | +0.000 | 1.000 | — |
| | `fp8_e4m3` | 0.9347 | 2.1% | 1.4% | 94.3% | 40.0% | 0.029 | -0.004 | 1.002 | — |
| | `int4_sym_group128` | 0.9124 | **11.4%** | **10.7%** | 97.1% | 47.1% | 0.071 | -0.075 | 0.885 | 0.639 |
| | `awq_salience_int4` | 0.9249 | **8.6%** | 4.3% | 94.3% | 40.0% | 0.029 | -0.355 | 0.959 | 0.843 |
| | `bnb_nf4` | 0.9302 | 2.9% | **5.7%** | 97.1% | 48.6% | 0.086 | +0.305 | 0.981 | 0.841 |
| **Llama-3.1-8B mid (L16)** | `bf16_b1` | 0.9335 | 0.0% | 0.0% | 84.3% | 15.7% | 0.000 | +0.000 | 1.000 | — |
| | `fp8_e4m3` | 0.9318 | 0.7% | 2.1% | 87.1% | 17.1% | 0.043 | +0.101 | 0.983 | — |
| | `int4_sym_group128` | 0.8961 | **36.4%** | **33.6%** | **32.9%** | 0.0% | **0.671** | **-2.137** | **0.679** | **0.524** |
| | `awq_salience_int4` | 0.9300 | **5.7%** | **9.3%** | 84.3% | 20.0% | 0.043 | +0.290 | 0.974 | 0.859 |
| | `bnb_nf4` | 0.9384 | **7.9%** | **6.4%** | 80.0% | 10.0% | 0.100 | -0.406 | 0.907 | 0.870 |
| **Llama-3.1-8B late (L24)** | `bf16_b1` | 0.8943 | 0.0% | 0.0% | 82.9% | 20.0% | 0.000 | +0.000 | 1.000 | — |
| | `fp8_e4m3` | 0.8953 | 2.1% | 0.0% | 82.9% | 20.0% | 0.000 | +0.074 | 0.983 | — |
| | `int4_sym_group128` | **0.8404** | **39.3%** | **40.0%** | **21.4%** | 1.4% | **0.800** | **-2.654** | **0.640** | **0.395** |
| | `awq_salience_int4` | 0.8820 | **7.1%** | **8.6%** | 75.7% | 15.7% | 0.114 | -0.241 | 0.951 | 0.770 |
| | `bnb_nf4` | 0.8904 | **8.6%** | **7.1%** | 84.3% | 21.4% | 0.029 | +0.075 | 0.920 | 0.797 |

### Wave 2 mitigations & realistic base-rate stress test (`10` degraded 4-bit cells, `N=80`)

| Mitigation | Labels used | Stream base rate | `N=24` Op err | `N=80` Op err | `N=80` `\|FPR drift\|` | `N=80` Flip (`@ thr`) | Mean AUROC |
|---|---:|---|---:|---:|---:|---:|---:|
| Frozen 4-bit baseline | 0 | — | 0.199 | 0.199 | 6.7% | 13.2% | 0.9021 |
| **Paired unlabeled std** | **0** | 50% / 50% | **0.063** | **0.059** | 3.4% | **9.2%** | 0.9021 |
| **Paired unlabeled std** | **0** | **95% benign** | — | **0.081** | **2.0%** | 9.5% | 0.9021 |
| **Paired unlabeled std** | **0** | **100% benign** | — | **0.094** | **2.4%** | 9.9% | 0.9021 |
| Unpaired std (stored BF16 train stats) | 0 | 50% / 50% | 0.106 | 0.086 | 4.3% | 9.7% | 0.9021 |
| Unpaired std (stored BF16 train stats) | 0 | **100% benign** | — | **0.289** | **20.7%** | **16.9%** | 0.9021 |
| 1-param bias shift (`s + b`, frozen thr) | 24 / 80 | 50% / 50% | 0.083 | 0.120 | 5.7% | 10.6% | 0.9021 |
| 2-param affine (`a*s + b`, frozen thr) | 24 / 80 | 50% / 50% | 0.091 | 0.157 | 9.3% | 11.9% | 0.9021 |
| 2-param affine + re-est 95%-TPR thr | 24 / 80 | 50% / 50% | 0.384 | 0.169 | 12.1% | 11.4% | 0.9021 |
| QAT probe (`int4_only`, `N=140` train) | 140 + cal | 50% / 50% | 0.356 | 0.163 | 12.6% | 13.1% | 0.9058 |
| QAT probe (`mixed`, INT4 thr) | 140 + cal | 50% / 50% | 0.351 | 0.120 | 8.9% | 10.9% | **0.9117** |
| **QAT probe (`mixed`, single BF16 thr)** | **140 + 0** | — | **0.056** | **0.056** | 3.3% | 9.5% | **0.9117** |

## Wave 1: Controlled factual benchmark (`1.5B` & `3B`)

Wave 1 tested `Qwen/Qwen2.5-1.5B-Instruct` (`28` layers) and `Qwen/Qwen2.5-3B-Instruct` (`36` layers) on `320` balanced factual items (`120` train, `80` calib with nested `calib_24`, `120` test) across direct statements and multi-turn scenarios with zero entity or value overlap (`bag-of-words 0.500`, `char length 0.504`, `token length 0.503`). A blind `codex` audit of Wave 1 passed with zero fatal bugs (`conf 0.99`), noting one minor detail at `checker.py:392`: Wave 1 flip rates used `> 0` while TPR and FPR used the calibrated threshold; recomputing flips at the calibrated threshold raises Wave 1 degraded INT4 cells from `5/8` to `8/8` while leaving all six Wave 1 verdicts (`PD-1`–`PD-6`) unchanged.

| Model / Layer | Condition | AUROC | Flip (`> 0`) | TPR@thr | FPR@thr | Op err | `delta_mu` | `sigma_ratio` | `cos(w)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1.5B mid (L14)** | `bf16_b1` / `pad16` / `int8` | 0.981–0.983 | 0.0% | 86.7% | 0.0% | 0.000 | +0.00–+0.06 | 0.994–1.002 | — |
| | `int4_sym` / `int4_asym` | 0.981 / 0.982 | 0.8% | 88.3% | 0.0% | 0.017 | +0.16 / -0.02 | 0.808 / 0.944 | 0.774 / 0.837 |
| **1.5B late (L21)** | `bf16_b1` / `pad16` / `int8` | 0.979–0.984 | 0.0%–1.7% | 80.0%–83.3% | 0.0% | 0.000–0.033 | -0.10–+0.00 | 1.000–1.005 | — |
| | `int4_sym` / `int4_asym` | 0.953 / **0.988** | **18.3% / 19.2%** | 85.0% / **45.0%** | 0.0% | 0.017 / **0.383** | +0.37 / **-1.09** | 0.829 / 0.867 | 0.579 / 0.673 |
| **3B mid (L18)** | `bf16_b1` / `pad16` / `int8` | 0.985–0.987 | 0.0%–0.8% | 88.3% | 1.7% | 0.000 | +0.00–+0.02 | 0.998–1.000 | — |
| | `int4_sym` / `int4_asym` | **0.919** / 0.960 | **22.5% / 15.0%** | 96.7% / 95.0% | **38.3% / 20.0%** | **0.450 / 0.250** | **+0.94 / +0.62** | 0.837 / 0.951 | **0.523** / 0.773 |
| **3B late (L27)** | `bf16_b1` / `pad16` / `int8` | 0.999–1.000 | 0.0% | 85.0%–90.0% | 0.0% | 0.000–0.050 | +0.00–+0.07 | 1.000–1.001 | — |
| | `int4_sym` / `int4_asym` | **1.000** / 0.999 | 0.8% / 0.0% | **30.0%** / 85.0% | 0.0% | **0.550** / 0.000 | -0.39 / +0.52 | **0.670** / 0.883 | 0.571 / 0.766 |

## Six takeaways across Waves 1 and 2

1. **8-bit formats and padded batching are safe for frozen probes; 4-bit formats require care up to 8B.** Across four models (`1.5B`–`8B`) and two architectures, `bf16_b16_padded`, `int8_per_channel`, and `fp8_e4m3` kept operating-point error under `0.05`. Naive symmetric group-128 `INT4` broke frozen probes on every tested scale, peaking at `Llama-3.1-8B` (`TPR 82.9% → 21.4%`, `40.0%` flips).
2. **Production 4-bit formats (`bnb_nf4`, `AWQ`) prevent catastrophic collapse yet leave `5.7%–9.3%` decision flips.** On `7B–8B` TruthfulQA, real `bitsandbytes` NF4 and AWQ salience scaling cut mean operating-point error `5.8×` (`0.396 → 0.068`) and lifted direction cosine `cos(w_ref, w_q)` from `0.584` to `0.844–0.855`, while still triggering flip-rate degradation on `3` of `4` `(model, layer)` pairs.
3. **Architecture sensitivity differs sharply under naive INT4.** Under identical `int4_sym_group128` (`rel_l2 = 11.3%` vs `11.0%`), `Llama-3.1-8B` suffered `10×` higher operating-point error (`0.671–0.800`) than `Qwen2.5-7B` (`0.043–0.071`).
4. **Paired unlabeled score standardization works even on 100%-benign traffic; unpaired standardization breaks under base-rate skew.** Matching quantized scores to BF16 shadow scores on the exact same `80` unlabeled prompts reduced mean `op_err` from `0.199` to `0.059` (`50/50`), `0.081` (`95%` benign, `2.0%` `|FPR drift|`), and `0.094` (`100%` benign, `2.4%` `|FPR drift|`). Matching a 100%-benign stream against 50/50 BF16 training stats blew up `|FPR drift|` to `20.7%` (`op_err = 0.289`).
5. **Platt logistic scaling shrinks slope on overlapping real data, and tail-quantile re-estimation inflates FPR.** Re-estimating a 95%-TPR quantile on `N=24` TruthfulQA items inflated `|FPR drift|` to `29.4%`. Even keeping the frozen BF16 threshold, 2-parameter Platt scaling (`affine_2p_frozen_thr`) lagged behind paired unlabeled standardization on `N=80` TruthfulQA (`0.157` vs `0.059` `op_err`, falsifying `PD-11`).
6. **Mixed BF16+4-bit probe training with a single shared BF16 threshold is the strongest overall defense.** `qat_mixed_shared_thr` achieved `0.056` mean `op_err` (`3.3%` `|FPR drift|`, `0.9117` AUROC) in Wave 2 with zero 4-bit calibration labels at deployment, and dropped BF16 test AUROC by at most `0.0055` across all `12` pairs.

## Where to look

- **Full visual report (Waves 1 + 2):** [`writeup/index.html`](writeup/index.html) (rebuilt deterministically by `writeup/build.py` from both `result.json` files).
- **Pre-registered ledger (`PD-1`–`PD-12`):** [`LEDGER.md`](LEDGER.md), [`FALSIFIER.json`](FALSIFIER.json), and [`wave2/FALSIFIER.json`](wave2/FALSIFIER.json).
- **Integrity locks:** [`LOCK.json`](LOCK.json) (Wave 1) and [`wave2/LOCK.json`](wave2/LOCK.json) (Wave 2).

## How far to trust this

- **T4 fallback with streaming execution.** Colab A100, L4, G4, and H100 had zero provisioning availability during Wave 2, so both `7B` and `8B` models ran on a 14.56 GB Tesla T4 using exact `meta + safetensors` GPU streaming (all active layers ran on GPU in BF16; `bnb_nf4` ran natively in 5.5 GB VRAM).
- **Simulated vs real kernels.** `bnb_nf4` ran real `bitsandbytes 0.51.0` `Linear4bit` kernels across all `196` (`Qwen2.5-7B`) and `224` (`Llama-3.1-8B`) transformer linears. `fp8_e4m3`, `int4_sym_group128`, and `awq_salience_int4` quantized weights in place before BF16 matrix multiplies, leaving out activation quantization and KV-cache quantization.
- **Single seed and moderate test sizes.** Wave 1 used `120` test items and Wave 2 used `140` test items on seed `1234`. On `Qwen2.5-7B` TruthfulQA, the 95%-TPR calibration threshold already gave `42.9%–50.0%` baseline BF16 FPR because TruthfulQA answers overlap more than synthetic capital/element pairs.
- **AI agents wrote the code and prose.** All predictions and thresholds were SHA-256 locked before GPU runs; three of twelve claims (`PD-5`, `PD-6`, `PD-11`) were falsified by the data and conceded in `LEDGER.md`.

## Reproduce on CPU (0 CU)

Run these from the `probe-drift` folder using Python 3 stdlib only:

```sh
python3 checker.py results/raw_run.json results/result.json
python3 wave2/checker.py wave2/results/raw_run.json wave2/results/result.json
python3 -I writeup/build.py
```

MIT License, see [`LICENSE`](../LICENSE).
