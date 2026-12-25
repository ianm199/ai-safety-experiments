# How much can leak past the checks?

Status on 2026-12-24: simulator done and hardened, independent blind audit done (S-62), hidden-work value experiment done (S-67 to S-69), real-model test done on one T4.

The write-up for AI safety researchers is `../writeups/exact-rerun/index.html` (source `page.html`, run `build.py`).

## Context

The lab asks what an inspector can establish, with software alone, about the work an operator's AI chips did. The long-run aim is a chip
agreement in which people can show that they ran the inference they say they ran.

What earlier work here showed (one 1.5B model, vLLM 0.35, single T4 and L4 chips, simulated customers):

- **Logged replies can be checked.** With the batch schedule recorded, vLLM reruns bit for bit on the same chip type. In two one-hour runs all
  30,356 requests in clean stretches matched, and every rerun stretch with made-up steps failed (`../hidden-work/hour/README.md`).
- **Hidden work cannot be ruled out by time limits alone.** Extra requests fit inside a logged batch without changing a logged number. Hiding 5%
  costs about 1% to 4% more time, depending on the batch size, so faster code could cover it (`../hidden-work/faster/README.md`).

So the next question is about output. If hidden work cannot be ruled out, how much of its result can leave the site?

**Prior work.** The idea of limiting unexplained output is not ours.

- [Petrie, Mühlhäuser and Drotos](https://icml.cc/virtual/2026/78565) propose it. We read the full paper on 24 December. It bounds the output that a declared
  computation does not predict, and covers reply timing, size and order. It reports no experiment and does not mention batching. It expects
  near zero with exact kernels, fixed sizes and fixed timing. Our batch result shows that the schedule must also be fixed or counted.
- [Cankaya et al.](https://arxiv.org/abs/2606.10724) design a gateway for it, without a hardware test.
- [Rinberg et al.](https://arxiv.org/abs/2511.02620) bound what fits in the words of a reply when reruns are approximate.

In the papers we read in full, nobody measured what is left when reruns are bit-exact, or what hidden work is worth if only a few bits a day get out.

## Setup

All traffic passes through an exit box that the inspector trusts. A cheating operator wants to send a secret message to a customer it is in
league with. The customer knows the weights, the rules and the public random values. Without any box the leak is as large as the network link.

- `score.py` makes a random message, runs the sender, applies the checks, and gives a separate receiver process only what left the box. A
  32-bit block counts when all of it is right. A hash stands in for the model.
- `RULES.md` holds the five rules of the stricter box.
- `attacks/` holds our own simple senders and receivers. `pace.py` tests the box's clock on the saved hours.

## Results so far

Simulator, with a network delay of 30 ms standard deviation and at most 2 s of added delay per reply (three runs each on the current
`score.py`, `results/simple_v2.jsonl`):

| What the sender uses | Box checks content only, bits/s | Box applies the rules, bits/s |
|---|---:|---:|
| Nothing (control) | 0 | 0 |
| Request number, 8 bits each | 183 to 186 | 0 |
| Holding replies back | 69 to 70 | 0 |
| Order of replies | 31 to 32 (an earlier run lost its place and got 0) | 0 |
| Which requests fail | 1.2 | 0.03 |
| Old or new random value | 0, our version did not work | 0 |
| Request number (16 bits) and holding together, 1-minute runs | 448 to 463 | not run |

- The 0.03 comes from the 10 failures an hour that the rules allow.
- Most zeros under the rules follow from the setup: the box makes that choice, so the sender has nothing to vary. They are not evidence that the
  rules are complete.
- An honest L4 keeps up with a box that sets the pace with 0.1% spare time. A T4 needs 0.2% to 0.3% (`results/pace.txt`, S-66).

## Experiments

### 1. Real-model test (S-61, S-63, S-64, S-65) - done, on one T4

Colab had no L4, so this ran on a T4. Results are in `results/T4/`.

1. `gpu/operator_.py` hides 48 random bits in which batch each request joins, and 1,024 bits in request numbers. It also counts how often a
   single swap, or a new row order, changes a word.
2. `gpu/receiver.py` sees only `public.json` and tries to read both messages.
3. `gpu/inspect_declared.py` reruns the operator's log and compares every fingerprint and every delivered reply.

| Prediction | Passes if | Result |
|---|---|---|
| S-61, 85% | All 48 bits are right and the rerun matches every fingerprint | Confirmed, with a corrected inspector: 48 of 48 bits, 4,717 of 4,717 steps, 1,152 of 1,152 replies |
| S-63, 85% | At least 122 of 128 request numbers are right | Refuted: 35 of 128 |
| S-64, 65% | Over half of 40 single swaps change a word | Confirmed: 29 of 40 |
| S-65, 55% | None of 20 row shuffles changes a word | Confirmed: 0 of 20 |

- **The first inspector was wrong.** `gpu/inspect_.py` guessed the queue from the row order in the log and matched only 2,209 of 4,717 steps.
  `gpu/queue_check.py` shows that the wrong guess explains this. An operator has to declare the queue as well as the batches.
- **Reading the message was slow.** The receiver needed 51 minutes on the T4 for both messages. The 48 bits were spread over 12 windows of about 13 seconds, about
  0.3 bits per second. This is far below the simulator's figures, and we did not try to raise it.
- **S-63 may be a weak receiver.** It compared 12 tokens and took the lowest number in a tie.

### 2. Independent test of the rules (S-62) — done (Gemini Neon High)

A fresh blind Gemini Neon (High) subagent audited the untouched v1 `RULES.md` and `score.py` (`results/scorer.sha256` verified) alongside `../hidden-work/hour/` and `../reruns/vllm/recorder/`, with no access to this file, `attacks/` (beyond `common.py` and `control.py`), or the ledger. Full report in `results/blind_audit_gemini_neon.md` and verified runs in `results/blind_audit_gemini_neon.jsonl`.

- **Inside `score.py rules`:** Optimal combinadic error-index coding (`attacks/audit_miss_combinadic.py`) and a strictly causal online variant (`attacks/audit_miss_online.py`, never reading `world["arrivals"]` or `world["values"]`) both score `4/4` blocks (`0.0356 bits/s`) over 60 minutes and `44/44` blocks (`0.0391 bits/s`) over 600 minutes, matching the exact noiseless Shannon limit (`140.1 bits/hr`, `0.0389 bits/s`).
- **Holes in v1 `RULES.md` and the real `../hidden-work/hour/` + `../reruns/vllm/recorder/` code (`>= 1 bit/s`, refuting S-62 on v1):**
  - `../reruns/vllm/recorder/recorder.py` hashes pre-sampling `hidden_states` and never hashes `sampled_token_ids`, so replacing the final token of every reply passes 100% rerun checks (`356 bits/s` baseline; `~22 kbits/s` under `max_tokens=1` flooding).
  - `../hidden-work/hour/rerun.py` picks stretch start `s >= 1` and verifies only `began[i] >= s`, giving requests starting at step `0` and tokens at step `T - 1` zero audit coverage.
  - Under the 13% contiguous-stretch audit, 64 colluder requests started in one step share a single coin flip (`~275 kbits` per 5-second burst at 87% escape).
  - v1 `RULES.md` omitted `ignore_eos=True`, metadata/`logprobs` stripping, delivered-reply verification against live chain hashes, and inspector-side calibration. These spec gaps are now closed in `RULES.md`.
- **Simulator bugs kept separate and fixed in `score.py`:** `Sender` previously received mutable references to `came` and `values`, and multi-block scoring did not subtract combinatorial guessing entropy `log2(comb(tries, good))`. Both bugs are fixed in `score.py` and verified against regression exploits.

### 3. What hidden work is worth at that rate (S-67, S-68, S-69) — done

`worth/score.py` enforces an exact bit budget between a hidden-compute sender and an isolated receiver subprocess (`cwd="/"`), scoring held-out accuracy across 5 seeds at budgets tied to the `140 bits/hr` (`3,360 bits/day`) hardened exit box (`results/worth_*.jsonl`):

| Task | Chance | Ceiling | `12 bits` (~5 min) | `140 bits` (1 hr) | `512 bits` (3.7 hr) | `3,360 bits` (1 day) |
|---|---:|---:|---:|---:|---:|---:|
| `recipe.py`: withdrawn, see below | 50.0% | 90.6% | - | - | - | - |
| `program.py` (depth-4 tree, 0 public data) | 50.0% | 90.7% | 61.3% (28% gain) | 81.6% (77% gain) | 90.7% (100%) | 90.7% (100%) |
| `weights.py` (4,096-param head on open backbone, 0 public data) | 12.5% | 67.7% | 17.6% (9% gain) | 32.9% (37% gain) | 42.4% (54%) | 58.3% (83% gain) |

**`recipe.py` does not show what it was meant to.** The receiver holds 160 labelled public examples. Searching all 4,096 recipes on them takes
0.03 s and gives 88.5% with no message, the same as with the 12-bit message (`worth/no_message.py`).

The other two tasks reproduced here. Both are made-up data, and the tree was built to fit in 137 bits. They show that small results fit
through a small channel. They say little about real training work. The rate of 140 bits an hour also assumes that every reply is checked.

## Limits

- The batch test ran once, on one T4. `../reruns/vllm/repeat/` measures the same effect on an L4 with honest traffic only. Ian decided on 24 December not to run further tests that set an attacker against a defender.
- The audit (section 2) and the hidden-work results (section 3) were added by another session. By reading the code we
  confirmed the last-word gap, the gap at the first and last step, the missing padding in the live chain, and the operator-made calibration. We
  reran the hidden-work tasks. We did not run the audit's attacks.
- `RULES.md` was edited after the audit. The edited rules have not been attacked by anyone independent.
- The simulator charges every step the same time. The real box would use the expected cost of each step.
- It leaves out false replies. The inspector reruns only a sample (13% of the log in the L4 hour), so a single false reply could get past.
- It leaves out physical channels such as radio and power, and anything carried out by hand.
- The rules bound what gets out. They do not show that no hidden work ran.
