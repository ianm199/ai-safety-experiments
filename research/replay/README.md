# Exact replay audit

Checks **C1, correct reply**, by rerunning a logged reply on the published integer model. Every token must match.

1. **Publish.** `publish.py` writes the integer model to one file. Its fingerprint covers every tensor, including the
   biases and norm weights that `poi`'s `model_digest` leaves out.
2. **Log.** The operator commits its request log as one hash (`log.py`). After that it cannot change an entry.
3. **Pick.** The auditor picks entries at random, after the commitment arrives.
4. **Rerun.** `audit.replay` reruns each picked entry, greedy or with the client's seed.

299 random audits have a 95% chance of catching an operator that cheats on 1% of replies, whatever the log's size.

**What it does not show.** It checks the reply, not the run behind it. With one weight changed, all four test replies
stayed the same, so replay accepted them. It also cannot see a reply that was never logged. Only the client that got
the reply can spot that (`check_receipt`).

Run: `run_tests.sh <python> <weights> <hf dir>`. `publish.py` makes the weights file.
