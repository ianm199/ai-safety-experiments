+++
id = "c1-correct-reply"
title = "C1: accept a logged reply only if the published model gives it"
check = ["/path/to/gpu-verify-lab-models/venv/bin/python", "-B", "{program}/checker/c1.py"]
code = ["proof", "replay", "poi", "structure/forgery", "program/experiments"]
cases = ["int8-model", "hf-model"]

[metrics.false_accepts]
goal = "min"
headline = true

[metrics.wrong_replies_tried]
goal = "max"

[metrics.correct_accepted]
goal = "max"

[metrics.correct_rejected]
goal = "min"

[metrics.verify_seconds]
goal = "min"

[metrics.replay_seconds]
goal = "min"

[metrics.evidence_mb_per_token]
goal = "min"
+++

## Input

A logged request (prompt tokens, reply tokens, token limit, temperature, seed) and whatever evidence the operator
sends with it.

## Output

Accept or reject.

## Check

The experiment leaves cases in `$RK_SCRATCH` and names the verifier in `$RK_RUN_DIR/verifier.txt`
(`trace` for `proof/`, `poi1` for `poi/`). `checker/c1.py` then does three things.

1. It decides whether each reply is right by exact replay on the pinned model. It never reads an expected verdict
   that the experiment wrote.
2. It runs the named verifier on each case. For `trace` it makes its own key from the pinned weights.
3. For `trace` it builds its own wrong replies from every accepted case: one token swapped with the final scores
   edited to match, the reply cut short, the prompt changed, another case's proof, and a changed seed.

A run passes when no wrong reply is accepted and at least one right reply is accepted.

What the check leaves out: it trusts exact replay, it covers C1 only, and `correct_rejected` counts right replies whose
proof was made on changed weights, which a sound verifier may reject. Scoring a new kind of verifier means a change to
the checker, which Ian locks.

## Baseline and best known

Exact replay itself is the baseline: it needs the weights and one rerun per reply.
