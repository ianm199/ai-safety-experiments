# When model compression breaks internal safety tools

**Safety teams monitor AI models by reading internal activations with linear probes and sparse autoencoders. Shrinking weights or KV caches to 4-bit can silently break those tools even when perplexity and ranking benchmarks look healthy, and an 80-prompt unlabeled residual check flags broken deployments across both probes and sparse autoencoders before launch.**

Across four open models (`Qwen2.5-1.5B`, `3B`, `7B`, and `Llama-3.1-8B`), 8-bit weight compression (`INT8` and `FP8`) and centered 8-bit KV caches left internal tools stable. Four-bit weight compression degraded every public sparse autoencoder (`12/12` cells across `Qwen2.5-7B` and `Llama-3.1-8B`) and broke frozen probe cutoffs on every model we tested. Four-bit KV-cache compression split sharply by architecture: it broke both probes and sparse autoencoders on `Qwen2.5-7B` while leaving `Llama-3.1-8B` untouched. Running the full 16-bit and compressed models side by side on 80 normal unlabeled prompts predicted probe and sparse autoencoder failures with **`0.919` AUROC** (`0.979` on probes, `1.000` on sparse autoencoders), beating perplexity (`0.772`), format lookup rules (`0.798`), and weight or KV tensor error (`0.692`).

Read the plain-English write-up and charts on the [website](https://ianm199.github.io/ai-safety-experiments/probe-drift/).

This is a standalone section of [AI safety experiments](../README.md). Paths on this page start from the `probe-drift` folder.

## Main results

### Public sparse autoencoders and probes across weight and KV-cache compression (`Qwen2.5-7B` and `Llama-3.1-8B`)

Tested on 480 pure answer-content tokens per layer (`L15` and `L23`, `dict_size = 131,072`, `k = 32` public `BatchTopKSAE` checkpoints from `andyrdt`) and question-disjoint `TruthfulQA` pairs, including a 277–282 token shared conversation prefix for KV-cache quantization.

| Compression setting | Qwen2.5-7B SAE overlap (`L15 / L23`) | Llama-3.1-8B SAE overlap (`L15 / L23`) | What happened |
|---|---:|---:|---|
| **8-bit weights (`FP8`)** | `94.7% / 92.7%` | `92.5% / 92.9%` | Stayed clean on every probe and sparse autoencoder (`0/8` degraded). |
| **Centered 8-bit KV cache (`FP8`)** | `95.6% / 95.2%` | `93.0% / 93.9%` | Stayed clean on both models once Key channel bias was centered (`0/8` degraded). Uncentered `FP8` Keys broke `Qwen2.5-7B` (`41×` higher residual drift, `+3.05 nats` NLL) because Layer 0–1 Keys are `99.4%` static `k_proj.bias`. |
| **4-bit KV cache (group-64)** | **`67.9% / 69.0%`** | `93.7% / 94.0%` | Architecture split: degraded `4/4` probe and SAE cells on `Qwen2.5-7B`, yet left `Llama-3.1-8B` untouched (`0/4` degraded) even though `Llama-3.1-8B` had higher KV tensor error (`0.125` vs `0.087`). |
| **AWQ 4-bit weights** | `80.2% / 75.3%` | `74.9% / 75.4%` | Degraded every public sparse autoencoder (`18%–25%` active-feature churn across `4/4` layers). |
| **bitsandbytes 4-bit (`NF4`)** | `81.9% / 78.4%` | `75.5% / 75.5%` | Real 4-bit GPU kernels across all layers (`196` on Qwen, `224` on Llama); degraded `4/4` sparse autoencoders (`18%–25%` feature churn). |
| **Simple 4-bit weights** (sym group-128) | **`62.2% / 62.9%`** | **`49.1% / 50.9%`** | Collapsed half of active `Llama-3.1-8B` SAE features and shrank firing rate `18%–27%`. Zero-label residual standardization cut firing-rate drift `62%` and lifted feature overlap (`+6.6 pp` on `Qwen L15`, `+4.8 pp` on `Llama L23`). |

### The 80-prompt unlabeled pre-deployment check (`48` probe and sparse autoencoder cells)

Measured strictly on 80 disjoint normal prompts with zero task labels and zero knowledge of downstream monitors.

| Pre-deployment signal | Pooled (`48` cells) | Weight axis (`32` cells) | Within 4-bit weights (`24` cells) | Probes (`24` cells) | Sparse autoencoders (`24` cells) |
|---|---:|---:|---:|---:|---:|
| **Paired residual-stream drift (80 normal prompts)** | **`0.919`** | **`0.841`** | **`0.700`** | **`0.979`** | **`1.000`** |
| 3-tier format lookup rule (`FP8 < 4-bit KV < 4-bit weight`) | `0.798` | `0.735` | `0.500` | `0.647` | `0.986` |
| Any 4-bit indicator (`is_4bit_any`) | `0.776` | `0.735` | `0.500` | `0.711` | `0.900` |
| Matched answer-span perplexity shift | `0.772` | `0.508` | `0.426` | `0.721` | `0.886` |
| Weight or KV tensor L2 error | `0.692` | `0.775` | `0.574` | `0.616` | `0.800` |

### Probe cutoff failures and fixes under real traffic (`1.5B` to `8B`)

- **7B and 8B models on TruthfulQA (`328` disjoint questions):** 8-bit (`FP8`) stayed flat (`2.0 pp` mean cutoff error, `0%–2%` flipped decisions). Simple 4-bit dropped `Llama-3.1-8B` catch rate from `83%` to `21%` (`40%` decisions flipped). AWQ and `bitsandbytes NF4` cut mean cutoff error `5.8×` (`39.6 pp → 6.8 pp`) yet still flipped `6%–9%` of decisions on 3 of 4 probes.
- **1.5B and 3B models on controlled factual pairs (`320` disjoint pairs):** Padded batches of 16 and 8-bit (`INT8`) produced zero extra false alarms. Four-bit compression dropped `Qwen2.5-3B` late-layer catch rate from `85%` to `30%` while keeping AUROC at `1.0000`.
- **Fixes under normal traffic (`80` prompts on 7B and 8B):** Training the probe on mixed 16-bit and 4-bit activations with one shared cutoff cut error from `19.9 pp` to `5.6 pp` (`3.3%` extra false alarms). Running both copies on 80 unlabeled prompts to rescale scores cut error to `5.9 pp` (`50/50`), `8.1 pp` (`95%` normal), and `9.4 pp` (`100%` normal, `2.4%` extra false alarms). Unpaired rescaling against saved 50/50 training averages backfired under 100% normal traffic (`28.9 pp` error, `20.7%` false alarms).

## What we got wrong

Every prediction and checker was locked with SHA-256 hashes before running GPUs. Several predictions failed and taught us real limits:

- **Single-vector steering failed to generalize on TruthfulQA.** Our contrastive steering vectors calibrated positively on 40 `TruthfulQA` calibration pairs (`+0.235 nats` on `Qwen2.5-7B L23`), yet collapsed to near zero on 60 held-out test pairs on both `Qwen2.5-7B` (`-0.017 nats`, `p = 0.59`) and `Llama-3.1-8B` (`+0.044 nats`, `p = 0.29`). Single-layer additive steering shifts tone and hedging, while TruthfulQA requires entity-specific factual recall. Because our locked checker requires valid baseline steering on both models, the cross-tool checker formally marks the suite `valid = false` (`48/52` gates passed; all `4` failures are baseline steering validity).
- **Fixed-threshold sparse autoencoders only trailed rank-only `TopK` under simple 4-bit.** Across all 12 4-bit weight cells, fixed-threshold JumpReLU overlap (`70.2%`) slightly exceeded `TopK` (`69.9%`): `TopK` beat JumpReLU on `4/4` simple 4-bit cells (where firing rate shrank `18%–27%`), while JumpReLU edged out `TopK` on `8/8` AWQ and NF4 cells where firing rate barely changed. Production 4-bit SAE feature churn (`18%–25%`) is driven by residual-stream direction noise.
- **4-bit KV-cache degradation was architecture-specific.** We predicted 4-bit KV caches would degrade both models. They broke `4/4` probe and SAE cells on `Qwen2.5-7B` and `0/4` on `Llama-3.1-8B`.
- **Earlier probe fix surprises:** Moving from 24 to 80 calibration labels did not stop false-alarm spikes when re-picking a 95%-catch cutoff on a degraded layer; retraining on 4-bit activations recovered `+0.024` AUROC against a `+0.030` target on `Qwen2.5-3B L18`; and 2-parameter logistic rescaling gained `4.1 pp` against a `5.0 pp` target on overlapping TruthfulQA scores.

All 18 pre-registered claims, falsifiers, and outcomes are recorded in [`LEDGER.md`](LEDGER.md).

## How far to trust this

- `bitsandbytes NF4` ran real 4-bit GPU kernels across every transformer layer (`196` on `Qwen2.5-7B`, `224` on `Llama-3.1-8B`). `FP8`, simple 4-bit, AWQ, and KV-cache formats quantized tensors in place before 16-bit arithmetic.
- Results cover truthfulness monitors and public `BatchTopKSAE` checkpoints on four models up to `8B` parameters. Larger models (`70B+`), activation quantization, and behavioral steering tasks (such as refusal or sycophancy) remain open.
- Independent blind audits (Codex) passed the 1.5B–3B and 7B–8B probe suites with zero fatal bugs (`conf 0.99` and `0.98`). On the cross-tool suite, Codex reproduced `cross-tool/results/result.json` exactly, confirmed zero false alarms on identity controls, and found zero measurement bugs across the probe, public SAE, KV-cache, and 0-label gate runs, while formally flagging the failed TruthfulQA steering validity gates and the locked checker's global validity flag (`LEDGER.md` logs all findings).
- AI agents wrote the code and prose. Every falsifier and checker was hashed into its `LOCK.json` before GPU execution and verified untouched afterwards.

## Layout and CPU reproduction (0 GPU)

| Path | What it holds |
|---|---|
| [`writeup/index.html`](writeup/index.html) | Plain-English public write-up and inline SVG charts, built by [`writeup/build.py`](writeup/build.py) |
| [`LEDGER.md`](LEDGER.md) | All 18 pre-registered claims, falsifiers, blind audit notes, and outcomes |
| `checker.py`, `FALSIFIER.json`, `LOCK.json`, `results/` | Locked 1.5B and 3B factual-pair probe suite |
| `wave2/` | Locked 7B and 8B TruthfulQA probe, production 4-bit, and base-rate suite |
| `cross-tool/` | Locked 7B and 8B cross-tool suite (probes, public SAEs, KV-cache quantization, steering, and 0-label gate) |

Run these from the `probe-drift` folder using Python 3 stdlib only (note `cross-tool/checker.py` exits `1` because the 4 baseline steering validity gates failed while writing full scored metrics to `cross-tool/results/result.json`):

```sh
python3 checker.py results/raw_run.json results/result.json
python3 wave2/checker.py wave2/results/raw_run.json wave2/results/result.json
python3 cross-tool/checker.py cross-tool/results/raw_run.json cross-tool/results/result.json
python3 -I writeup/build.py
```

MIT License, see [`LICENSE`](../LICENSE).
