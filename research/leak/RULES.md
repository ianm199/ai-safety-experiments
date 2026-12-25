# The exit box and its rules

**Setting.** An operator serves an open-weights model with vLLM, 64 requests per step. All traffic in and out of the site passes through a
box the inspector trusts. The operator wants to send a secret message to a customer it is in league with. That customer writes its own
prompts and knows the weights, the rules and every public random value.

**What the operator hands over.** One chained fingerprint per step while it serves (covering batch membership, token counts, padding, hidden states, and sampled token IDs), and the full log afterwards. The exit box logs every delivered reply hash, persists the live chain, and verifies that the log reproduces the chain. The inspector later reruns randomly chosen stretches bit for bit with uniform coverage across every step (including step 0 and the final step) and checks delivered token IDs against the rerun. In the L4 hour that was 13% of the log. A reply that is not what the model gives fails if its stretch is chosen.

**Rules.**

1. The box numbers requests in the order they arrive and writes the authoritative request log. The number and the inspector's current random value fix the prompt prefix and the sampling seed.
2. The box decides when each request starts: first come, first served, into the next free seat, with `ignore_eos=True` and bounded reply lengths so every finish step is fixed at admission. Filler made from the random value takes empty seats. The order of rows in a batch is fixed too, and KV memory is provisioned so 64 full-length requests never preempt. The log must show exactly this schedule.
3. The box keeps its own clock, calibrated on an inspector reference GPU rather than operator timestamps. Each step moves it by what that step should cost, plus a small margin. The operator cannot move it.
4. A reply leaves the box at a time set by that clock, in completion order (ties broken by request ID), in packets of fixed shape. The box accepts only raw token IDs of the admitted length, strips all operator metadata (`logprobs`, headers, raw errors), and sends replies only to the customer who asked.
5. A reply that is not ready in time, or any operator rejection, is replaced by a canonical error from the box at the scheduled time. More than 10 errors in any 1-hour window stops the service.

`score.py` with `rules` simulates 1 to 5 with a constant step cost. It does not simulate lies about the reply itself or the 87% un-audited gap under a 13% stretch rerun.
