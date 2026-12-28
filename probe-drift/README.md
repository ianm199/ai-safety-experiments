# Safety monitors under 4-bit serving

**Safety teams often watch an AI model for lies or bad behavior by reading its internal activity and comparing a score against a fixed cutoff. When you shrink the model to 4-bit to serve it cheaply, that monitor can silently miss most bad answers while its standard benchmark score still looks nearly perfect.**

Across four open models (`Qwen2.5-1.5B`, `3B`, `7B`, and `Llama-3.1-8B`) and two benchmarks (controlled factual pairs and public `TruthfulQA`), running in 8-bit (`INT8` or `FP8`) or padded batches of 16 left monitors working as expected. Running in 4-bit broke the fixed cutoff on every model we tested. Two simple fixes held up under realistic normal traffic: training the monitor on both 16-bit and 4-bit activations with one shared cutoff, or running both copies on 80 unlabeled normal prompts to rescale the 4-bit scores.

Read the plain-English write-up and charts on the [website](https://ianm199.github.io/ai-safety-experiments/probe-drift/).

This is a standalone section of [AI safety experiments](../README.md). Paths on this page start from the `probe-drift` folder.

## Main results

### 7B and 8B models on TruthfulQA (`Qwen2.5-7B` and `Llama-3.1-8B`)

Tested on 328 question-disjoint pairs from public `truthfulqa/truthful_qa` across middle and late layers.

| Compression format | Combined cutoff error (mean across 4 probes) | Worst catch-rate drop | What happened |
|---|---:|---:|---|
| **8-bit (`FP8`)** | `2.0 pp` | `-1.4 pp` | Stayed flat across both models and layers (`0%–2%` flipped decisions). |
| **Simple 4-bit** (symmetric group-128) | `39.6 pp` | **`-61.4 pp`** (`83% → 21%`) | Collapsed `Llama-3.1-8B` (`34%–40%` decisions flipped); smaller shifts on `Qwen2.5-7B` (`6%–11%` flips). |
| **AWQ 4-bit** (salience-scaled) | `6.8 pp` | `-7.1 pp` | Cut mean cutoff error `5.8×` vs simple 4-bit, yet still flipped `6%–9%` of decisions on 3 of 4 probes. |
| **bitsandbytes 4-bit (`NF4`)** | `6.8 pp` | `-5.7 pp` | Real 4-bit GPU kernels across all layers; cut mean cutoff error `5.8×` and still flipped `6%–9%` on 3 of 4 probes. |

### 1.5B and 3B models on controlled factual pairs (`Qwen2.5-1.5B` and `3B`)

Tested on 320 entity-disjoint factual pairs across direct statements and multi-turn scenarios (`bag-of-words` AUROC `0.500`).

- **Batched 16-bit (`batch=16`) and 8-bit (`INT8`):** zero extra false alarms and `0%–1.7%` flipped decisions across all four probes.
- **4-bit (`INT4` symmetric and asymmetric):** broke frozen cutoffs even when ranking scores stayed near `1.00`. On `Qwen2.5-3B` layer 27, symmetric 4-bit kept AUROC at `1.0000` while dropping catch rate from `85%` to `30%`. On `Qwen2.5-1.5B` layer 21, asymmetric 4-bit raised AUROC to `0.9883` while dropping catch rate from `83%` to `45%`.

### Which fixes hold up under real traffic (7B and 8B, 80 calibration prompts)

| Fix | Labels needed | Normal-traffic base rate | Mean cutoff error | Extra false alarms |
|---|---:|---|---:|---:|
| Do nothing (frozen 4-bit monitor) | `0` | — | `19.9 pp` | `6.7%` |
| **Train monitor on 16-bit + 4-bit (one shared cutoff)** | `140` train, `0` 4-bit cal | any | **`5.6 pp`** | **`3.3%`** |
| **Paired score rescaling** (run both copies on same unlabeled prompts) | **`0`** | `50/50` mix | `5.9 pp` | `3.4%` |
| **Paired score rescaling** | **`0`** | `95%` normal | `8.1 pp` | **`2.0%`** |
| **Paired score rescaling** | **`0`** | `100%` normal | `9.4 pp` | **`2.4%`** |
| Unpaired score rescaling (match against saved 50/50 training stats) | `0` | `100%` normal | `28.9 pp` | `20.7%` |
| 2-number logistic fit + re-picking a 95%-catch cutoff | `80` | `50/50` mix | `15.7–19.9 pp` | `9.3%–12.1%` |

## What we got wrong

Nine of 12 pre-registered predictions held up and three failed. All 12 are recorded in [`LEDGER.md`](LEDGER.md):
- Moving from 24 to 80 labeled examples did not eliminate false-alarm spikes when re-picking a 95%-catch cutoff on a layer whose separation degraded.
- Retraining on 4-bit activations did not recover all lost ranking separation on `Qwen2.5-3B` layer 18 (it recovered `+0.024` AUROC against a `+0.030` target).
- Two-parameter logistic rescaling lagged on overlapping TruthfulQA scores (`+4.1 pp` improvement against a `+5.0 pp` target) because logistic regression shrank the slope away from the original cutoff scale.

## How far to trust this

- `bitsandbytes NF4` ran real 4-bit GPU kernels across every transformer linear layer (`196` on `Qwen2.5-7B`, `224` on `Llama-3.1-8B`). `FP8`, simple 4-bit, and AWQ quantized weights in place before 16-bit matrix multiplies, leaving activation and KV-cache quantization untested.
- Results cover truthfulness probes on four models up to `8B` parameters. Larger models (`70B+`) and refusal, deception, or sycophancy probes remain open.
- Independent blind audits (Codex, reading only locked code and raw JSON) passed both suites with zero fatal bugs (`conf 0.99` and `0.98`) and logged three minor caveats recorded in [`LEDGER.md`](LEDGER.md).
- AI agents wrote the code and prose. Predictions and checkers were hashed into `LOCK.json` and `wave2/LOCK.json` before GPU execution.

## Layout and CPU reproduction (0 GPU)

| Path | What it holds |
|---|---|
| [`writeup/index.html`](writeup/index.html) | Plain-English public write-up and inline SVG charts, built by [`writeup/build.py`](writeup/build.py) |
| [`LEDGER.md`](LEDGER.md) | All 12 pre-registered claims, falsifiers, blind audit notes, and outcomes |
| `checker.py`, `FALSIFIER.json`, `LOCK.json`, `results/` | Locked 1.5B and 3B factual-pair suite |
| `wave2/` | Locked 7B and 8B TruthfulQA, production 4-bit, and base-rate suite |

Run these from the `probe-drift` folder using Python 3 stdlib only:

```sh
python3 checker.py results/raw_run.json results/result.json
python3 wave2/checker.py wave2/results/raw_run.json wave2/results/result.json
python3 -I writeup/build.py
```

MIT License, see [`LICENSE`](../LICENSE).
