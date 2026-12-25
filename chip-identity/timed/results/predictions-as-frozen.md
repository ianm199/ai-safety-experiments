# Timed challenges: predictions, written 2026-12-24 before any run

Question: can a deadline show that the chip answering a challenge is the one doing the declared work?

**Known before running, from the report format.** The 32-byte value in a GPU report comes from the host. A busy chip can compute the answer, and a different
chip can sign it. So no timed answer placed in that value ties the signature to the work. This test asks the narrower question: must the answering GPU
hold the work's live memory?

Setup: one Colab T4, vLLM 0.35, Qwen2.5-1.5B in 16-bit, 64 long requests, about 4.6 GB of live conversation memory (KV cache). One GPU plays both
roles: busy is the honest chip, paused is the idle helper. Network times are worked out from data sizes and link speeds, and are not measured.

| # | Prediction | Confidence | Wrong if |
|---|---|---:|---|
| T1 | Plain work challenge: the idle helper is at least as fast as the slowest honest answer, by more than 1 ms | 90% | The slowest honest answer is not 1 ms slower than the helper's median |
| T2 | Memory challenge: a new process that reruns the log gets the same answers, every time | 80% | Any answer differs |
| T3 | Memory challenge: one changed prompt token changes every answer | 97% | Any answer is the same |
| T4 | Fetching the memory on demand takes at least 5 times the slowest honest answer over a 10 Gbit/s link | 85% | It takes less |
| T5 | A helper sent only each step's new memory gives the right answer every time | 85% | Any answer differs |
| T6 | Keeping that helper up to date needs under 1 Gbit/s | 80% | It needs more |

If T5 and T6 hold, a memory challenge does not catch a helper that is kept up to date, unless the inspector also limits the network.
