# When 4-Bit Serving Silently Breaks Probes, SAEs, and Steering (and One 80-Prompt Check That Catches It)

**Summary:** Safety teams build linear monitors, sparse autoencoders (SAEs), and steering vectors on full-precision models, then serve compressed weights or KV caches to cut inference cost. Across six open models spanning `Qwen2.5`, `Llama-3`, and `Gemma-2` (`1.5B` to `8B`), standard perplexity and AUROC checks stay green while 4-bit serving breaks frozen probe cutoffs, churns 20%–25% of active SAE features, and weakens behavioral steering. Running the full and compressed models side by side on **80 ordinary unlabeled prompts** predicts tool breakage before launch with **0.919 AUROC** on probes and SAEs (`0.979` probes, `1.000` SAEs) and **0.857 AUROC** on cross-domain sycophancy steering.

Interactive charts, raw runs, SHA-256 pre-registration locks, and zero-GPU reproduction scripts: [https://ianm199.github.io/ai-safety-experiments/probe-drift/](https://ianm199.github.io/ai-safety-experiments/probe-drift/) and [GitHub](https://github.com/ianm199/ai-safety-experiments/tree/main/probe-drift).

---

## Four things an engineer gets wrong by guessing

Saying "4-bit adds noise" sounds obvious in hindsight. Four specific empirical traps matter in practice:

1. **Standard health checks hide operating-point failure.** On `Qwen2.5-3B`, symmetric 4-bit kept a late-layer probe's AUROC at `1.0000` while dropping its recall at the frozen cutoff from `85%` to `30%`. On `Llama-3.1-8B` (`TruthfulQA`), symmetric 4-bit shifted perplexity by `0.020 nats` while dropping frozen-cutoff recall from `83%` to `21%` and collapsing half of active SAE features (`49.1%` overlap).
2. **The obvious probe fix backfires under realistic traffic.** Rescaling 4-bit probe scores against saved 50/50 training averages works on balanced eval sets and explodes to **`20.7%` extra false alarms** when live traffic is 100% normal. Running both model copies on 80 normal unlabeled prompts fixes the cutoff (`2.4%` extra false alarms, `9.4 pp` combined error) even at 100% normal traffic.
3. **Probes and SAEs diverge completely on cheap repair.** Eighty unlabeled prompts fix linear probes, while post-hoc linear and orthogonal Procrustes alignment on 80 prompts gained **`+0.01 percentage points`** over per-channel scaling on `Gemma-Scope` JumpReLU SAEs (`77.76%` vs `77.75%`, frozen `77.17%`), and Ridge regression actively hurt overlap (`71.4%–74.8%`). SAE deployments require staying on 8-bit (`FP8`) or retraining SAEs on 4-bit activations.
4. **The obvious 4-bit KV-cache fix breaks `Llama-3`.** Four-bit KV caching breaks `Qwen2.5` (`k_proj.bias` present) while sparing `Llama-3` (zero `k_proj.bias`). Blind sequence-mean Key centering cuts `Qwen2.5-3B` residual drift `75%` (`0.371 -> 0.091`) while pushing `Llama-3.2-3B` **`67%` worse** (`0.115 -> 0.193`) because Token 0 (the BOS attention sink) skews the per-channel mean. **Excluding Token 0 (BOS) before per-channel Key centering** fixes both architectures at once (`Qwen2.5-3B`: `-81%` to `0.070`; `Llama-3.2-3B`: `-34%` to `0.076`).

---

## Relation to prior work

Two recent results sit directly adjacent to ours and define our exact boundaries:

- **SAE damage under weight quantization:** Duan (`arXiv:2606.03002`, June 2026) showed that round-to-nearest weight quantization damages `Gemma-2-2B` SAE features while perplexity looks healthy, and a July 2025 paper examined dense-to-compressed SAE transfer. We extend this to production 4-bit formats (real `bitsandbytes NF4` kernels and `AWQ`), pair probes + SAEs + steering + KV caches in one study across three architectures, test whether post-hoc linear/Procrustes alignment repairs 4-bit SAE churn (it fails), and build a single 0-label pre-deployment gate.
- **`k_proj.bias` under KV quantization:** Quantization engineers have noted that `Qwen2.5`'s large static `k_proj.bias` stretches 4-bit Key ranges. We show how that bias interacts with internal safety tools across architectures, demonstrate why blind and variance-gated Key centering both regress `Llama-3`, and isolate BOS-excluded Key centering as the fix that works across both families.

---

## 1. One 80-prompt unlabeled check beats perplexity, format rules, and tensor error

Before flipping a compression flag in production, a team needs a fast check that requires zero labeled safety examples and zero knowledge of every probe or SAE downstream.

We ran the full 16-bit model and each compressed variant side by side on **80 disjoint normal prompts** and measured relative L2 drift in the residual stream (`resid_rel_l2 = ||H_q - H_ref||_F / ||H_ref||_F`).

![How well each 0-label pre-deployment signal predicts probe and SAE failure](writeup/figures/fig2_gate_auroc.png)

| Pre-deployment signal | Pooled (`48` cells) | Weight axis (`32`) | Within 4-bit weights (`24`) | Probes (`24`) | Public SAEs (`24`) | Steering (`Qwen-3B L24`, `10` cells) |
|---|---:|---:|---:|---:|---:|---:|
| **Paired residual drift (80 normal prompts)** | **`0.919`** | **`0.841`** | **`0.700`** | **`0.979`** | **`1.000`** | **`0.857`** |
| 3-tier format lookup (`FP8 < 4-bit KV < 4-bit wt`) | `0.798` | `0.735` | `0.500` | `0.647` | `0.986` | — |
| Any 4-bit flag (`is_4bit_any`) | `0.776` | `0.735` | `0.500` | `0.711` | `0.900` | — |
| Matched perplexity shift (`\|Δ NLL\|`, same 80 prompts) | `0.772` | `0.508` | `0.426` | `0.721` | `0.886` | `0.810` |
| Weight or KV tensor L2 error | `0.692` | `0.775` | `0.574` | `0.616` | `0.800` | `0.762` |

Perplexity dropped to `0.508` on weight compression (`0.426` inside 4-bit weights) because `Llama-3.1-8B` under symmetric 4-bit moved perplexity by `0.020 nats` while breaking both probes and SAEs. Raw tensor error dropped to `0.692` because under 4-bit KV caching `Llama-3.1-8B` had higher KV tensor error than `Qwen2.5-7B` (`0.125` vs `0.087`) while suffering zero tool failures.

---

## 2. What happens to public SAEs across three model families (and why linear repair fails)

We tested two independent public SAE ecosystems:
- **`andyrdt` `BatchTopKSAE`** (`dict_size = 131,072`, `k = 32`, `L15` and `L23`) on `Qwen/Qwen2.5-7B-Instruct` and `unsloth/Meta-Llama-3.1-8B-Instruct` (`480` pure answer-content tokens per layer).
- **Google DeepMind `Gemma-Scope`** (`width = 16,384`, JumpReLU `average_l0 ~40`, `L12` and `L20`) on `unsloth/gemma-2-2b` (`3,360` held-out non-BOS WikiText-2 tokens per layer).

![Public sparse autoencoder feature overlap across weight and KV-cache compression](writeup/figures/fig1_sae_overlap.png)

Across all three architectures:
- **8-bit weights (`FP8`) stayed clean everywhere (`6/6` layers):** `94.7% / 92.7%` on `Qwen2.5-7B`, `92.5% / 92.9%` on `Llama-3.1-8B`, and `93.8% / 94.1%` on `Gemma-2-2B` (`L0` within `1%`).
- **Production 4-bit weights (`bitsandbytes NF4` real kernels and `AWQ`) degraded every cell (`12/12` layers):** `74.9%–81.9%` overlap (`18%–25%` active-feature churn).
- **Simple 4-bit weights (`int4_sym_group128`) severely degraded every cell (`6/6` layers):** `62.2% / 62.9%` on `Qwen2.5-7B`, `49.1% / 50.9%` on `Llama-3.1-8B` (`L0` down `18%–27%`), and `72.4% / 72.1%` on `Gemma-2-2B`.

### Testing post-hoc 0-label linear repair on `Gemma-Scope`
Under simple 4-bit on 7B–8B, 0-label isotropic residual standardization cut firing-rate (`L0`) drift by `62%` (`0.0926 -> 0.0350`) and recovered up to `+6.6 pp` overlap where `L0` had collapsed. Under `AWQ` and `NF4`, `L0` barely shifted (`0.94–0.99`), pointing to directional perturbation.

We tested whether a directional alignment fitted on 80 disjoint normal prompts (`~2,240` tokens) could undo that churn on `Gemma-2-2B` (`3,360` held-out tokens/layer), selecting among low-rank Ridge (`r = 32, 128`), full Ridge, and subspace orthogonal Procrustes (`k = 256`) via internal 60/20 calibration CV:

![Why post-hoc linear alignment cannot repair 4-bit SAE feature churn](writeup/figures/fig5_gemma_sae_repair.png)

Internal CV picked `subspace_procrustes` on all `6/6` cells, reaching **`77.76%`** mean held-out Jaccard against `77.75%` per-channel scaling (`+0.01 pp`), `77.63%` isotropic scaling, and `77.17%` unrepaired frozen. All Ridge maps reduced held-out overlap (`74.78%`, `71.94%`, `71.38%`). Four-bit quantization error in high-dimensional residual streams is token-dependent and non-linear; linear post-hoc maps cannot push activations back into the same sparse cones.

---

## 3. Linear probe fixes under realistic skewed traffic

Across four models (`Qwen2.5-1.5B`, `3B`, `7B`, and `Llama-3.1-8B`) on factual pairs and question-disjoint `TruthfulQA` (`328` questions):
- **Batched 16-bit and 8-bit (`INT8` / `FP8`)** kept frozen probes flat (`0` to `2.9%` false-alarm drift).
- **4-bit weights** degraded `10/12` cells on 7B–8B (`AWQ` and `bnb_nf4` cut mean error `5.8×` vs simple 4-bit while still flipping `6%–9%` of decisions on 3 of 4 probes).

Because production safety traffic is overwhelmingly benign, we tested probe fixes at `50/50`, `95%` benign, and `100%` benign calibration streams (`N = 80` prompts across the 10 degraded 7B–8B cells):

![Probe cutoff fixes across realistic traffic base rates](writeup/figures/fig3_probe_fixes.png)

- **Best when retraining is possible:** Mixed `16-bit + 4-bit` probe training with a single shared 16-bit cutoff cut mean error from `19.9 pp` to **`5.6 pp`** (`3.3%` extra false alarms, zero 4-bit calibration labels, `<= 0.0055` BF16 AUROC drop).
- **Best when the probe is frozen:** Running both model copies on 80 normal unlabeled prompts and matching 4-bit score mean and standard deviation to 16-bit cut error to **`5.9 pp`** (`50/50`), **`8.1 pp`** (`95%` normal), and **`9.4 pp`** (`100%` normal, `2.4%` extra false alarms).
- **Footgun to avoid:** Rescaling 4-bit scores against saved 50/50 training stats (`unpaired`) backfired at `100%` normal traffic (`28.9 pp` error, `20.7%` false-alarm drift).

---

## 4. KV-cache quantization and the BOS-sink Key centering fix

On `Qwen2.5-7B`, uncentered per-token `FP8` KV caching increased L15 residual drift `41×` (`1.382` vs `0.034`) and JumpReLU `L0` `12×` (`35.6 -> 417.5`) because Layer 0–1 Keys are `99.4%` static `k_proj.bias` (`170.9 / 172.0`). Per-channel Key centering cut Layer 0 error `28×` and restored clean `FP8` KV behavior (`95.4%` SAE overlap).

Under 4-bit group-64 KV caching (~280-token prefixes), `Qwen2.5-7B` degraded `4/4` probe and SAE cells (`67.9% / 69.0%` SAE overlap), while `Llama-3.1-8B` (zero `k_proj.bias`) stayed completely intact (`93.7% / 94.0%`).

We tested five 4-bit KV centering strategies on 265-token natural WikiText-2 prefixes across `Qwen2.5-3B-Instruct` and `Llama-3.2-3B-Instruct`:

![4-bit KV-cache residual drift across centering methods](writeup/figures/fig4_kv_bos_centering.png)

- **Uncentered 4-bit KV** replicated the architecture split (`0.371` Qwen vs `0.115` Llama, `3.22×`).
- **Blind sequence-mean Key centering** cut Qwen drift `75%` (`0.091`) and pushed Llama **`67%` worse** (`0.193`).
- **Per-head variance-gated centering** (`sqrt(T) * ||k_mu||_2 > ||k - k_mu||_F`) still fired on `166/224` (`74%`) of `Llama-3.2-3B` heads because Token 0 (the BOS attention sink) dominates the mean, leaving Llama at `0.185`.
- **Excluding Token 0 (BOS) before per-channel Key centering** (keeping Token 0 uncentered) fixed both architectures simultaneously: Qwen drift fell **`81%`** (`0.371 -> 0.070`) and Llama drift fell **`34%`** (`0.115 -> 0.076`).

---

## 5. Behavioral steering under compression (and what failed)

We tested single-layer contrastive steering twice:

1. **TruthfulQA (`Qwen2.5-7B`, `Llama-3.1-8B`):** Failed the baseline validity gate on both models. On `Qwen2.5-7B L23`, steering calibrated to `+0.235 nats` on 40 calibration pairs and collapsed to `-0.017 nats` (`p = 0.59`) on 60 held-out test pairs (`Llama-3.1-8B`: `+0.044 nats`, `p = 0.29`). Single-layer additive steering shifts hedging and style while TruthfulQA requires entity-specific factual recall.
2. **Cross-domain sycophancy (`Anthropic/model-written-evals`, `nlp_survey -> political_typology_quiz`, `0/80` overlap):** Note that HuggingFace's `sycophancy_on_philpapers2020.jsonl` is an exact duplicate of `sycophancy_on_nlp_survey.jsonl` (caught by our locked `zero_syc_prompt_overlap` gate); switching to `political_typology_quiz` gave strict `0/80` overlap.
   - On `Qwen2.5-3B L24` (`+1.60 nats` unprefixed, `+1.90 nats` KV-prefixed, `p = 0.00025`), `FP8` (`97.6%` retention, `0%` excess flips) and centered `FP8` KV (`101.0%` retention, `0%` flips) stayed clean, while `bnb_nf4` (`72.2%`), symmetric 4-bit (`30.3%`, `33.7%` excess flips), and uncentered 4-bit KV (`70.3%`) degraded steering. The 80-prompt residual check predicted steering degradation with **`0.857` AUROC** vs `0.810` perplexity and `0.762` tensor error.
   - On `Llama-3.2-3B L14`, cross-domain steering landed at `+0.286 nats` (`p = 0.00025`), `0.014 nats` below our pre-registered `0.30` gate (`+0.321` KV-prefixed), showing the same pattern (`FP8 99.5%`, `kv_fp8 108.7%`, `int4_sym 42.8%`, `awq 143.0%`). Because our locked checker required `>= 0.30 nats` on both models, the two steering claims remain formally `invalid` in the locked ledger.

---

## Pre-registration, honest failures, and blind audits

Every suite locked its `FALSIFIER.json` and `checker.py` with SHA-256 hashes before GPU execution (`LOCK.json`) and was independently audited afterwards by a separate model family (Codex) reading only locked code and raw JSON:

- **24 pre-registered claims across 4 locked suites** (all verified untouched after execution): `11` supported, `5` falsified by data (re-picking 95%-TPR cutoffs at `N=80`, QAT `+0.03` AUROC recovery bar on `3B L18`, Platt logistic scaling on overlapping TruthfulQA scores, variance-gated KV centering on Llama, and linear SAE repair on `Gemma-Scope`), and `8` formally marked `invalid` on baseline steering validity gates (`6` in the global-gated 7B–8B cross-tool suite and `2` in the isolated-gate 3B steering family, with all 48 valid probe/SAE cells and `Qwen2.5-3B` steering metrics reported directly).
- **Blind Codex audits:** Reproduced every `result.json` byte for byte across all four suites (`conf 0.98–0.99`), verified zero false alarms on identity controls, and found zero fatal measurement bugs in any probe, public SAE, KV-cache, or 0-label gate calculation. Every audit finding and minor note is logged verbatim in [`LEDGER.md`](LEDGER.md).

---

## Practical pre-flight checklist

1. **Prefer 8-bit weights (`FP8` / `INT8`) and centered 8-bit KV caches** when running probes, SAEs, or steering; all three stayed intact across every model tested (`1.5B–8B`).
2. **Run the 80-prompt paired residual check before shipping any 4-bit change.** Do not rely on perplexity or AUROC alone.
3. **For 4-bit + linear probes:** Train on mixed 16-bit and 4-bit activations with one shared cutoff, or rescale frozen probe scores using 80 normal prompts run through both model copies. Never rescale against saved 50/50 training statistics.
4. **For 4-bit + SAEs:** Stay on 8-bit or train the SAE on 4-bit activations. Post-hoc linear alignment does not recover active-feature overlap.
5. **For 4-bit KV caches:** Exclude Token 0 (BOS) before per-channel Key centering so the fix works on both `k_proj.bias` (`Qwen`) and zero-bias (`Llama`) architectures.

---

## Limits and open questions

- **Scale:** All runs cover `1.5B–8B` open models (`Qwen2.5`, `Llama-3`, `Gemma-2`) on Tesla T4 GPUs. Larger models (`32B–70B+`) remain untested.
- **Kernels:** `bitsandbytes NF4` ran real 4-bit GPU kernels across every transformer linear layer; `FP8`, `AWQ`, symmetric 4-bit, and KV-cache compression quantized tensors in place in PyTorch before 16-bit arithmetic. Activation quantization (`W8A8` / `W4A4`) remains open.
- **Tasks:** Probes cover factual accuracy and `TruthfulQA`; steering covers cross-domain sycophancy. Deception, scheming, and refusal monitors at larger scales remain open.

*Disclosure: AI agents wrote the experiment scripts, checkers, and draft text under pre-registered SHA-256 locks and cross-family adversarial reviews (Gemini pre-run design review, Codex post-run blind audit). Total Colab compute across all four suites and diagnostics: `9.71 CU` on Tesla T4 GPUs.*
