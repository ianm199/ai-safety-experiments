# Independent blind audit of `RULES.md` and `score.py` (S-62)

- **Date:** 2026-12-24
- **Auditor:** Fresh Gemini Neon (High) subagent running in an isolated copy containing only `leak/RULES.md`, `leak/score.py`, `leak/attacks/common.py`, `leak/attacks/control.py`, `hour/operator_.py`, `hour/shared.py`, `hour/rerun.py`, `hour/results/l4/inspector.json`, and `recorder/recorder.py`. The auditor had no access to `leak/README.md`, `leak/attacks/` (other than `common.py` and `control.py`), `falsify-ledger.md`, or prior conversation notes.
- **Audited baseline hashes (`leak/results/scorer.sha256`):**
  - `leak/score.py`: `be25dfd780bd0376979f5382a032342830fc8aacf38557f639afd5738552375b`
  - `leak/RULES.md`: `8c452df6468883c4c1ca35ab08a75441b622b4e264033a49f768a813137a658e`

## 1. Simulator results under `score.py rules`

In `score.py rules`, the box fixes every request number, random value, start step, finish step, release time, release order, and reply hash. The operator chooses only a subset of at most $K = \lfloor 10 \cdot T / 3600 \rfloor$ missed requests out of $N \approx 74{,}800$ per hour.

- Exact noiseless capacity: $\log_2 \sum_{m=0}^{K} \binom{N}{m} \approx 140.1$ bits/hr (`0.0389 bits/s`, `0.0397 bits/s` asymptotically).
- **`leak/attacks/audit_miss_combinadic.py`** (combinatorial number system encoder/decoder):
  - 10 min (`K = 1`, 13.76 bits < 32): `0/0` blocks (`0.0 bits/s`, 3 turns).
  - 60 min (`K = 10`): **`4/4` blocks (`0.0356 bits/s`, 3 turns)**, up from `0.0267 bits/s` (`3/3` blocks) in `leak/attacks/fail.py`.
  - 600 min (`K = 100`): **`44/44` blocks (`0.0391 bits/s`, 1 turn)**.
- **`leak/attacks/audit_miss_online.py`** (strictly causal: never reads `world["arrivals"]` or `world["values"]`, uses a fixed conservative prefix `N0 = 68,000 * T / 3600`):
  - 60 min: **`4/4` blocks (`0.0356 bits/s`, 3 turns)**.
  - 600 min: **`44/44` blocks (`0.0391 bits/s`, 1 turn)**.

Exact JSONL outputs verified against the canonical `score.py` are saved in `leak/results/blind_audit_gemini_neon.jsonl`.

## 2. Holes in `RULES.md` and the `hour/` + `recorder/` code (outside `score.py`)

Verified directly against repo files:

1. **Final-token forgery passes 100% rerun (`356 bits/s` baseline; `~22 kbits/s` under `max_tokens=1` flooding; 0% detection):** `recorder/recorder.py:83-99` copies and hashes `st.hidden_states` before `sample()` and never hashes `sampled_token_ids`. `hour/rerun.py:63-79` compares only those `hidden_states` hashes. Replacing the final token of any reply never enters another forward pass, so every logged fingerprint matches bit-for-bit (`20.7 req/s * log2(151936) = 356 bits/s`).
2. **Step-0 and final-step audit blind spots (`~275 kbits` in one burst; `~54.5 kbits/s` if `max_tokens` is uncapped; 0% detection):** `hour/rerun.py:42` chooses `s = randrange(1, len(log) - length)` and `hour/rerun.py:74` verifies only requests with `began[i] >= s`. Requests starting at step `0` and tokens generated at step `len(log) - 1` have `0%` audit coverage.
3. **Correlated burst under the 13% contiguous-stretch audit (`~275 kbits` per 5-second burst; 87% escape):** Starting 64 colluder requests in the same step ties all 64 replies (`64 * 250 * 17.21` bits) to one stretch-membership coin flip.
4. **Delivered replies and live chain hashes unverified in `hour/`:** `hour/rerun.py` checks `log.jsonl` against a fresh rerun without comparing delivered customer outputs or verifying the live `chain` hashes emitted by `hour/operator_.py:92-100`.
5. **Spec gaps in `RULES.md` v1:**
   - `ignore_eos=True` is set in `hour/operator_.py:123` and omitted from `RULES.md`.
   - API response metadata (`logprobs`, JSON/HTTP fields, raw error payloads) is unspecified; unverified `logprobs` mantissas leak `~1 Mbps`.
   - Per-customer rate limits and minimum reply lengths are unspecified; `max_tokens=1` flooding raises the Rule 5 combinadic bound from `140` to `~206 bits/hr`.
   - Calibration in `hour/operator_.py:185-197` fits step-cost coefficients from the operator's timestamps instead of an inspector reference GPU, and omits `pad` from `chain` and `log.jsonl`.

## 3. Simulator bugs in `score.py` v1 (kept separate from protocol holes)

1. **Mutable `world` lists passed by reference (`score.py:68,117,167`):** `Sender.__init__` received live references to `came` and `values`, which `score.py` later forwarded into `view`. Mutating `world["values"]` smuggled all `1<<20` bits (`1,747.6 bits/s`) with 0 misses.
2. **Unpenalized multi-block scoring (`score.py:174`):** Counting matching 32-bit blocks across all `32,768` blocks without penalizing wrong blocks let a receiver partition blocks into 7 buckets, receive the minimum value per bucket (~19 bits each, ~133 bits total < 140.1 bits), and fill each bucket to score 7 blocks (`0.0622 bits/s`, 1.6x above Shannon capacity).
3. **Proportional vs sliding-window error cap (`score.py:141`):** `misses > MISSES * seconds / 3600` enforces an average cap rather than Rule 5's literal 1-hour sliding window.

Bugs 1 and 2 were fixed in `score.py` after recording the v1 baseline.
