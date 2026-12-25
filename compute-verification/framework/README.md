# Framework: what would an inspector need to know?

- [`CLAIMS.md`](CLAIMS.md) splits "the operator ran what it declared" into six claims. Each one can hold while another fails.
- [`EVIDENCE.md`](EVIDENCE.md) scores 17 kinds of evidence on what, when, where, how much, and whether every reply is on record. No single kind answers all
  five. `evidence-map.html` is the drawn version, [online here](https://ianm199.github.io/ai-safety-experiments/compute-verification/evidence-map/).
- [`STEPS.md`](STEPS.md) follows one request through vLLM and lists what each step can show and what still gets past it.

| Claim | Project |
|---|---|
| C1 Correct reply | [`tokenscope`](../tokenscope), [`reruns`](../reruns) |
| C2 Right model | Two checks in the ledger (S-39 and S-45). No project. |
| C3 Complete log | None yet. [`hidden-messages`](../hidden-messages) assumes a trusted box on the wire. |
| C4 No hidden work | [`hidden-work`](../hidden-work). [`hidden-messages`](../hidden-messages) asks what is left if this fails. |
| C5 Allowed use | None yet |
| C6 Known chips | [`chip-identity`](../chip-identity) |

These documents date from 21 December, with small later edits. The projects hold the newer results. `check_claims.py` checks that every early experiment is
filed under a claim.
