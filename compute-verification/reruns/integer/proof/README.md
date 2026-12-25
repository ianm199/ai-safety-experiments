# Proof with linked steps

Checks **C1, correct reply**, without the weights and without a GPU. It replaces the checks in `poi/verifier.py`.

**How it works.** The operator reruns the reply once and sends every large matrix product. The verifier then runs the
same `replay` code, with one change: it takes each product from the proof and checks it with a secret random vector
(Freivalds' check). It recomputes everything else itself: rounding, norms, attention, lookups and the choice of each
token. Each step's input is therefore the verifier's own output from the step before.

**Two ways to use it**

| | Key | Who can check |
|---|---|---|
| `make_key` | Secret, made once per model from the weights. 11 MB for a 1.5B model. | The holder of the key |
| `public_key` | Rebuilt from a hash of each proof. Needs the weights. | Anyone |

**Against replay.** Both show the reply is right. Neither shows how it was first produced: an operator can serve with a
changed model and, if the reply comes out the same, make the proof afterwards with the honest weights. A proof made with
the changed weights is rejected.

## Cost

Qwen2.5-1.5B on 8 CPU threads, best of three, prompt and reply together (`timing.py`):

| Tokens | Replay | Proof check | Proof size |
|---:|---:|---:|---:|
| 128 | 1.6 s | 0.55 s | 0.35 GB |
| 512 | 5.6 s | 3.8 s | 1.3 GB |
| 1,024 | 13.5 s | 10.3 s | 2.7 GB |

The check saves little time, because the verifier still recomputes attention and rounding. The matrix check was 0.6 s of
the 4 s at 512 tokens. What the proof buys is a verifier without the weights. Making a
proof takes about as long as one replay. Fast zlib compression removes about 40% of the size.

## Tests

`run_tests.sh` runs everything in about 75 seconds. `test_operator.py` writes the key and the proofs. `test_verifier.py` checks them without the weights.

- **Accepted:** greedy, sampled and L4-recorded replies.
- **Rejected:** "Berlin" for the capital of France, with and without edited scores; every changed-model run that differed
  from the honest run; one number off by one in each of the 198 products; forged tokens, seeds, lengths and types.
- **Accepted, correctly:** a bias changed by 0.00006. Rounding removes the change, so the run is identical.
- **Control:** with the matrix check switched off, the "Berlin" lie passes. The matrix check is what stops it.

An independent review found that a proof held in shared memory could be rewritten after its check. The verifier now
copies each product first, and `test_verifier.py` covers it.

## Limits

- **The seed.** For sampled replies the proof shows the reply fits the logged seed. If the operator picked the seed, it
  could have tried many. The client's receipt is what exposes that.
- **The code.** The fingerprint covers the config and every tensor. It names the arithmetic but cannot check the code.

- **Size.** About 2.6 MB per token. That suits an inspector on the same site, not a user on the internet.
- **Integer models only.** The operator must serve this exact integer program. Ordinary bf16 serving does not qualify.
- **No privacy.** The verifier sees the prompt, the reply and all internal values. Making the key needs the weights.
- **It proves the logged reply is right.** It does not show that the log is complete or that nothing else ran.

## Prior work

The check is Freivalds', and using precomputed secrets for neural networks goes back to
[Slalom](https://arxiv.org/abs/1806.03287). [CommitLLM](https://github.com/lambdaclass/CommitLLM) applies it to INT8 LLMs
with much smaller audits, by sampling. Its README says attention outputs at arbitrary positions are not verified,
because bf16 attention does not replay exactly. Here attention runs in exact integers, so the verifier recomputes it.
