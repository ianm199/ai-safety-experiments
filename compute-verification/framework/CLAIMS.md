# Software-only inference verification: the parts

**Setting.** An operator serves a model on machines it controls. A verifier wants to check what those machines did.
The verifier can use the network, its own computer, and a log the operator commits to. It has no trusted hardware at
the operator's site.

**Overall goal.** Every reply came from the approved model, every reply is on record, and the machines did nothing
else that matters.

That goal is six separate claims. Each one can hold while another fails.

| | Claim | Statement to check | Can software alone do it? |
|---|---|---|---|
| C1 | **Correct reply** ("proof of inference") | For each audited log entry, the reply equals what model K produces for that prompt, seed and sampling rule. | Yes |
| C2 | **Right model** | K is the model that was named, evaluated or approved. | Yes for open weights (compare hashes). For private weights, `O(d)` structural sketches catch post-hoc hollowing (`../ghost-weights/`), while full assurance still needs the evaluation itself proven against K. |
| C3 | **Complete log** | Every reply that left the site is in the log, and was committed before anyone knew which entries would be audited. | The commitment, yes. Completeness needs a view of the traffic. |
| C4 | **No hidden work** | Logged work accounts for at least a stated share of what the chips could do. | Open. Current evidence is against it. |
| C5 | **Allowed use** | Logged replies are not feeding a forbidden activity, such as RL training. | Open. The compute looks identical. |
| C6 | **Known chips** | Which chips, and how many. C4 needs this number. | Not from software fingerprints alone, on this lab's evidence. |

Auditing a random sample is a method, not a claim. It extends C1 from the checked entries to the whole log, and only
if C3 holds.

## C1 in detail

A proof of inference has to establish all eight of these. Missing any one allows a false reply through.

| | Must establish | POI1 (`../reruns/integer/poi/verifier.py`) |
|---|---|---|
| 1 | The prompt is the one that was sent | Token list checked. Its embedding is evaluated, then never used again. |
| 2 | The weights are the committed ones | Checked for all 197 matrices. Biases, norm weights and output scales are not checked. |
| 3 | Each multiplication is right | Only relative to an input value the prover picks freely (`fu`). |
| 4 | Each step's input is the previous step's output | **Not checked.** |
| 5 | Rounding and lookups are right | **Not checked.** The prover reports its own error count (`bad_rem_count`). |
| 6 | Each token follows the sampling rule | **Not checked.** The prover reports its own error count (`neg_cnt`). Greedy only. |
| 7 | The proven reply is the served one | Checked, when the auditor passes in the tokens it received. |
| 8 | Nothing depends on the prover's word | **Fails** at 3, 5 and 6. |

Three kinds of evidence can satisfy C1:

| Evidence | Verifier needs | Strength |
|---|---|---|
| **Exact replay** | The weights, and enough compute to rerun the reply once | Complete, if the model runs in exact integers |
| **Approximate replay** (DiFR, TOPLOC) | The weights, plus a noise threshold | Statistical. Changes smaller than the noise get through. |
| **Checked trace** (`../reruns/integer/proof/`) | A small secret key made from the weights, and every matrix product of the run | Chance of a false pass about 2^-60. Proof is about 2.6 MB per token. |
| **Proof** (FlashProve, Sable) | A commitment to the weights | Cryptographic, if all eight parts above are covered |

The seed must come from the verifier or be fixed in advance. An operator that picks its own seeds can hide data in
which tokens it samples.

## Bars worth aiming at

| Claim | Pass | Why this bar |
|---|---|---|
| C1 | A forger with the public weights and full knowledge of the verifier cannot get a false reply accepted | Tamper tests run the honest prover, so they do not test forging |
| C2 | Changing any model parameter changes K | `model_digest` leaves out biases and norm weights |
| C3 | Drop or alter one reply in 10,000 and the audit notices | No experiment yet |
| C4 | Logged work accounts for more than 95% of compute | [Clymer's threshold](https://www.lesswrong.com/posts/Xzf3eMnhTko7AxnEy/can-governments-quickly-and-cheaply-slow-ai-training) for slowing covert RL |
| C5 | Tell RL rollouts from ordinary traffic better than chance, without telemetry | Telemetry gave chance (`W4-2a`) |
| C6 | Count chips to within the C4 margin | Software fingerprints gave about 5–6 bits (`D3`) |

## Testing the structure

### Test 1: does every experiment fit?

`check_claims.py` files all 35 ledger experiments. 33 fit under a claim, and two are setup or speed work (`P0`, `D2`).

| Claim | Experiments |
|---|---|
| C1 Correct reply | 14 |
| C2 Right model | **0** |
| C3 Complete log | **0** |
| C4 No hidden work | 14 |
| C5 Allowed use | 4 |
| C6 Known chips | 4 |

Three experiments count under two claims.

### Test 2: are the claims really separate?

Each row is a case where C1 holds and another claim fails.

| Fails | Case | Source |
|---|---|---|
| C2 | A model built with "ghost weights" passes a correct proof while doing a small model's work | [Hollow-LLM](https://arxiv.org/abs/2607.28884). Tested on post-hoc hollowed weights in `../ghost-weights/` (`S-78`–`S-80`). |
| C3 | A reply is served and never logged | Follows from the definition. Not tried here. |
| C4 | A 7B model serves bit-exact replies while a hidden LoRA trains at 5,155 tokens/s | `W3-2c` |
| C5 | RL rollouts and ordinary best-of-8 sampling look the same to every classifier tried | `W4-2a` |

C6 is an input to C4, so it has no row.

### Test 3: does POI1 meet the definition of C1?

No. The unmodified verifier was run on real Qwen2.5-1.5B weights, with its GPU kernels replaced by CPU versions.

| Case | Verifier | Exact replay |
|---|---|---|
| Honest reply, real proof | Accepts | Accepts (32-token L4 reply) |
| One weight changed (lab cheat 4) | Rejects | Not run |
| "Berlin" for the capital of France, model never run | **Accepts** | Rejects |
| Nonsense reply, model never run | **Accepts** | Rejects |

Exact replay works today. An AMD CPU reproduced a 32-token reply recorded on an L4, once both sides rounded the
weights the same way. On the recorded 7B run, rerunning the reply took 249 ms and checking the proof took 847 ms.
That was a short reply. The proof check barely grows with length, so a sound proof could win on long ones.

### What the tests changed

- "Verified inference" was one bucket. C2 became its own claim, because a proof about K says nothing about whether K
  is the right model.
- C1 gained parts 4 and 8 as explicit requirements, because POI1 passes its own tests without them.
- The seed rule moved into C1, because replies can carry hidden data even when the weights are right.

See [`EVIDENCE.md`](EVIDENCE.md) for every kind of evidence a pass can leave, and which claims each one supports.

## Next

1. **C1, replay.** Built in `../reruns/integer/replay/`, CPU only. Still to do: run it on two GPU types.
2. **C1, proof.** Built in `../reruns/integer/proof/`: all eight parts hold, for a verifier on the same site. Still to do: run it on a
   GPU, and shrink the proof for checking from a distance.
   [Sable](https://arxiv.org/abs/2611.14083) proves this statement with small proofs, at 41 to 50 times serving cost.
3. **C3.** `../reruns/integer/replay/log.py` catches entries changed after commitment. A reply that was never logged is caught only if
   the client that received it checks. Still to do: a check that does not depend on clients.
4. **C2.** Post-hoc ghost-weight transforms (low-rank, tiled, block-sparse, `1e-5`-jittered block-sparse, mild noisy low-rank) are tested in `../ghost-weights/` (`S-78`–`S-80`). Still to do: test hollowed checkpoints trained from scratch, and prove benchmark evaluations directly against `K`.
5. **C4.** Stays open. The best recorded result left covert training at 6.5% of its standalone speed (`Arena 2`).
