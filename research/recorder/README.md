# A recorder for ordinary vLLM, and attacks on it

`recorder.py` patches vLLM 0.35. For each GPU step it logs who was in the batch, the token counts, the batch size and the times,
plus a SHA-256 of the model's final output for every token. Records are chained. Compiled graphs, the prefix cache and async
scheduling stay on. `attack.py` runs the cheats and the inspector's rerun. `run.sh` runs both on the GPU machine.

Setup: Qwen2.5-1.5B in 16-bit, one Colab T4, 64 requests of 48 tokens. `results/` holds the numbers.

| Attack | Replies whose fingerprints match | GPU time |
|---|---:|---:|
| None (rerun in a new process) | 64 of 64 | honest runs vary by 3% to 4% |
| Swap one token at a close call in 17 replies | 47 of 64: exactly the untouched ones | same |
| Change one weight | 0 of 64 | same |
| 4 hidden requests in every batch | 0 of 64 | - |
| Hidden requests in vLLM's padding (172 tokens) | **64 of 64** | - |
| Hidden requests in a batch size that rounds the same way (510 tokens) | **64 of 64** | +4% |
| The same with few requests at a time (7,997 tokens) | **64 of 64** | +22% |
| Hidden batches between logged ones | **64 of 64** | grows with the work |
| A second program at a 5% duty cycle | **64 of 64** | +7% to 8% |

**Batch sizes that give one request identical numbers:** 1, 2-16, 17-19, 20-32, 33-64 (every size tested), then 65-72 and
80-128 (some sizes tested). The groups were the same with 40, 500 and 2,000 tokens of context.

**An operator that logs the smaller size produces the same chained log as an honest one.** Checked for the 510-token attack.

**Padding.** Hashing the output for unused slots does expose requests hidden there. It works only if the inspector reruns with the
neighbours' real text: with junk neighbours, 3 of 72 padding hashes matched. One compiled graph per batch size removes padding.

**Filled batches.** With the inspector's requests filling every batch to 64, 4 extra requests changed all 64 replies. GPU time was
1.9 times higher when few real requests were running. Hidden batches still left all 64 replies unchanged. In those runs some filler
fingerprints differed. I did not trace why, so do not count that as detection.

**Steering.** The tolerance rule in `../vllm_audit/` flagged 1 of the 17 steered replies. Groups of ten were flagged 30% of the time,
against 1.6% for honest ones.

**Choosing the order.** Over 8 arrival orders, 16 of 64 replies came out in more than one version. Each version reruns exactly, so an
operator that controls the order can pick.

**Cost.** Median time with the recorder on: 8% higher (default graphs) and 14% higher (one graph per size). One hash per step instead
of one per token: 5% and 9%. Wall times on this machine are noisy.

**Not tested:** other chips or models, several GPUs, live traffic, an inspector's own clock, filling idle time, and faster code that
gives the same bits. Times are the operator's own. `results/second-program.json` is from the first round, whose hidden-request and
steering numbers are superseded: those attacks had bugs.

Prior work: [2606.00279](https://arxiv.org/abs/2606.00279) names unreported batch elements as a threat and reports batch sizes that
give equal results. The working attack and the filled-batch test are ours; I searched twice and found no earlier demonstration.
