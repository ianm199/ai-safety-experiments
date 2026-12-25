# How often does an honest reply change with the batch schedule?

One L4, Qwen2.5-1.5B-Instruct, fp16, vLLM 0.35, 24 December 2026. Ten windows of 96 ordinary requests with fixed seeds and reply lengths. Each
window is served under several schedules, then two of them are rerun in a new process. Nobody hides or looks for anything. Predictions S-70 to S-74
in `../falsify-ledger.md` were written before the run.

**Result: a declared schedule reruns exactly, and a different schedule changes about 16% of replies. Batch shape is what matters.**

| Change to the schedule | Result |
|---|---|
| None, served again | 0 of 960 replies changed |
| Rerun in a new process, two schedules | all 7,799 steps, 790,894 fingerprints and 1,920 replies match |
| Queue fully mixed | 151 of 960 changed (16%) |
| 32 seats in place of 64 | 149 of 960 changed (16%) |
| 48 seats in place of 64 | 150 of 960 changed (16%) |
| One swap of two neighbours | 23 of 40 swaps changed some reply |
| Row order shuffled once inside the window | 0 of 20 shuffles changed a reply |
| Same shapes, unrelated text in half the requests | 0 of 480 other replies changed |

With a mixed queue, 7 of 178 replies under 60 tokens changed, and 93 of 366 replies of 120 tokens or more. The first differing token was number 58
at the median, counting from 0.

**Limits.** One chip, one model, one run. The rerun used the same chip in a new process. "Same shapes" keeps every prompt and reply length. The rerun
covered the first-come and mixed queues only.

`measure.py` serves the schedules, `rerun.py` checks them, `score.py` prints every count here. `SCRATCH=<folder> bash repeat/launch.sh L4` repeats it.
