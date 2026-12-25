# Charter: gpu-verify-lab

Ian owns this file. Agents read it at the start of every session and do not edit it.
Claude drafted it on 2026-12-21 from `structure/STRUCTURE.md`. The stop rule is still Ian's to write.

## Question

Using software alone, what can a verifier establish about the work an operator's AI chips did?
The setting and the six separate claims (C1 correct reply to C6 known chips) are in `../structure/STRUCTURE.md`.
Each claim is one file in `problems/`.

## Headline metric

For C1: the number of wrong replies a verifier accepts on the `c1-correct-reply` checker. It must be 0.
A verifier's cost counts only after that: seconds per check, and megabytes of evidence per token.
C2 to C6 have no checker yet, so they have no metric here.

## Settled

- POI1 (`poi/verifier.py`) accepts replies the model never gave. Ledger row S-1 found it. Run `20261221T145422Z-poi1` repeats it under the checker: 2 of 2 forged replies accepted.
- Exact replay is the ground truth for C1. A CPU reproduced a 32-token reply recorded on an L4 (ledger rows S-2 and S-3).
- Telemetry and software fingerprints did not settle C4 or C6 (ledger waves 1 to 6).

## Stop rule

_fill in_ The result that ends the program, or the budget after which it is parked.
