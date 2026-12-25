# Auditing ordinary vLLM

vLLM 0.35 and Qwen2.5-1.5B in 16-bit floating point, on a Colab T4. No changes to the model.

## 1. Without the batch schedule: judge with a tolerance (`serve.py`, `analyse.py`, `explore.py`, `confirm.py`)

vLLM's draw depends only on seed, position and token. The auditor reruns prompt and reply in one pass, takes the top 64
scores, applies the settings, and repeats the draw.

Rules were chosen on run 1 and frozen for run 2 (new questions, new seeds, 120 replies of up to 64 tokens each):

- **One reply:** flag it if any token needs more than 0.05 of slack to win.
- **Ten replies:** flag the operator if more than 0.63% of tokens are not reproduced.

| Run 2 | Flagged alone | Groups of ten flagged |
|---|---:|---:|
| Honest | 1 of 120 | 1.5% |
| Honest, other neighbours | 0 of 120 | 0.1% |
| One token edited | 119 of 120 | 100% |
| Wrong temperature, wrong seed | 240 of 240 | 100% |
| 8-bit weights | 48 of 120 | 99.7% |
| Small weight update | 64 of 120 | 100.0% |

Run 1 also had a hidden system prompt, 4-bit weights and a 0.5B model: 120 of 120 flagged each. The rule I had fixed before
run 1 was weaker: it caught only 14 of 120 single-token edits. [DiFR](https://arxiv.org/abs/2511.20621) uses a very similar
idea, so this is a reproduction on current vLLM and not a new method. No attacker here knew the rule and tried to stay under it.

Cost for 120 replies: serving 2.9 s, rerun 1.2 s, rerun with 64 scores per token exported 12.3 s.

## 2. With the batch schedule: exact (`schedule.py`)

Arrivals are fixed per engine step, which is the schedule an operator would log. 64 requests, 48 tokens each.

| Rerun | Plain mode: fingerprints equal | Default settings: replies with bit-identical scores |
|---|---:|---:|
| Same schedule, same process | 610,624 of 610,624 | 64 of 64 |
| Same schedule, new process | 610,624 of 610,624 | 64 of 64 |
| Same schedule, a different T4 | 610,624 of 610,624 | 64 of 64 |
| Other schedule | shapes differ | 0 of 64 |
| Four audited replies, neighbours replaced with junk of equal length | - | 4 of 4 |
| One weight changed | 229,993 of 610,624 | 0 of 64 (61 kept the same tokens) |

Plain mode is no compilation, no prefix cache and no async scheduling. Default settings turn all three on; the prefix cache is
emptied before each run. Fingerprints exist only in plain mode, so ignore the fingerprint lines in the `-defaults` files.
Fingerprinting took 7.6 s against 6.4 s without (three runs each, about 20% more).

This confirms [2606.00279](https://arxiv.org/abs/2606.00279) on vLLM 0.35. Not tested: other GPU types, several GPUs,
speculative decoding, preemption, larger models, or a server under live traffic.
