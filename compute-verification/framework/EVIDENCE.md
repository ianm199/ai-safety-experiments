# Evidence an inference pass can leave

An inspector has five questions. No single kind of evidence answers all five.

| Question | Meaning |
|---|---|
| **What** | Is this reply what the named model gives? |
| **When** | Was it computed inside a known time window? |
| **Where** | On which chip? |
| **How much** | Was the chip too busy to do anything else? |
| **All of it** | Is every reply on record? |

Evidence the operator reports about itself counts only if someone else can recompute or measure it.

## The map

"Best forgery" is the cheapest cheat known, or the obvious one when nobody has tested it.

| Evidence | What | When | Where | How much | All | Best forgery | Basis |
|---|---|---|---|---|---|---|---|
| **1. Reply and seed, rerun later** | Yes, with exact arithmetic | No | No | No | No | Serve with a changed model whose reply comes out the same | Lab: `S-3` |
| **2. Token probabilities** | Statistical | No | No | No | No | Changes smaller than the noise | [DiFR](https://arxiv.org/abs/2511.20621): 4-bit weights caught in about 300 tokens |
| **3. Fingerprints of internal values** | Statistical | No | No | No | No | Changes smaller than the noise: about 10 steps of LoRA training | Lab: `E3`. [TOPLOC](https://arxiv.org/abs/2501.16007): 258 bytes per 32 tokens |
| **4. Hash of all internal values** | Yes | No | No | No | No | Make it afterwards with the honest model | Lab: `S-5` |
| **5. Every matrix product** (`../reruns/integer/proof/`) | Yes, without the weights | No | No | No | No | Make it afterwards with the honest model | Lab: `S-4`, `S-5` |
| **6. Succinct proof** | Yes, without the weights | No | No | No | No | Make it afterwards | [Sable](https://arxiv.org/abs/2611.14083): 41 to 50 times serving cost |
| **7. Challenge on a summary** | No | Weak | No | No | No | Save the internal values, then answer from them | Lab: `S-6`, 306 times faster than running the model |
| **8. Seed from a fresh random value** | Needs 1 or 4 | **Unpredictable replies only** | No | Lower bound | No | Guess the likely replies in advance, or use other chips | Lab: `S-7`. No published version found |
| **9. Reply timing** | No | No | Weak | Part, with a full chip | No | Raise the clock or run faster code, and hide work in the time saved | Lab: `U3`, `Arena 1`, `D4`, `S-18` to `S-31` |
| **10. Memory challenges** | No | Yes | Weak | Memory only | No | Compress the weights and use the space | Lab: `W3-2c`. [Monfared et al.](https://arxiv.org/abs/2602.09369) |
| **11. Filler work that must be answered** | No | Yes | Weak | **Best software result** | No | Hidden training still ran at 6.5% speed | Lab: `Arena 2` |
| **12. Pause and test every chip** | No | Yes | Yes, by distance | At that moment | No | Resume hidden work after the pause | [Proposal](https://www.greaterwrong.com/posts/eJuQC6LmgWC4EqWcb/keyless-proof-of-work-gpu-location-checks), not built |
| **13. Chip quirks** | No | No | 5 to 6 bits | No | No | Chips from the same bin look alike | Lab: `D3`. [Tee and Happel](https://arxiv.org/abs/2605.01930) report better, on 24 chips |
| **14. Operator's own counters** | No | No | No | Hints | No | Disguise the work, or change the numbers | Lab: `E1b`. [Rahman and Tajdari](https://arxiv.org/abs/2606.19262): 43 to 87% on disguised work |
| **15. Supply current, measured by the inspector** | No | Yes | Yes | **Strong** | No | Hide training in the reference recording | [Kimpson](https://arxiv.org/abs/2611.29982): 188 of 188 episodes, one H200, no adaptive attacker |
| **16. Network taps** | With a rerun | Yes | Rack | No | **Yes** | Work that never crosses the wire | [Cankaya et al.](https://arxiv.org/abs/2606.10724), design only |
| **17. Batch and schedule records** | Makes a floating-point rerun exact | If hashed on time | No | Explains idle time | Helps | Invent idle time | Lab: `S-13`. [Bit-exact verification](https://arxiv.org/abs/2606.00279) showed it first |

Rows 12, 15 and 16 need equipment on site, so they are outside "software only". Evidence signed by trusted hardware is left out.

## What the map shows

1. **Rows 1 to 6 answer the same question.** They differ in cost and in who can check. More work there does not help
   with when, where or how much.
2. **Evidence made afterwards says nothing about the first run.** A model with one weight changed served a reply. A
   proof made later with the honest weights was accepted. This holds for replay and for `../reruns/integer/proof/`.
3. **A challenge has to change the computation.** If it touches only the summary, saved values answer it.
4. **"Where" and "how much" have no strong software-only evidence.** The good results there use a probe or a tap.

## Worth building

**A. Timed inference (rows 1, 4 and 8 together).** The inspector publishes a random value each window. Every sampling
seed is derived from it. Before the window closes, the operator commits each reply with one 32-byte hash of its internal
values. An audit reruns the reply and compares both. It would show that a full pass of the right model ran in that
window, and give a lower bound on work done. Built and attacked in `../reruns/integer/timed/`: the seed alone
fails for greedy replies, and eight random tokens in front of the prompt fix that. Known weak points:

- Predictable replies. In 8 sampled replies, 6 became a one-in-a-million guess after 7 to 20 tokens. Two never did.
  With the seed alone, greedy replies give nothing. The prefix fixes this.
- It does not say which chip.

**B. The same hashes on ordinary floating point. This now looks like the main route.** With the batch schedule recorded,
ordinary vLLM reran bit for bit on two T4s (`../reruns/vllm/audit/`), as [earlier work](https://arxiv.org/abs/2606.00279) found.
Integer arithmetic is not required for exact hashes. The integer engine writes about 5 tokens per second. [Detent](https://arxiv.org/abs/2611.10611) reports batch-independent serving at 1.04 to 1.17
times normal latency. If that holds, the inspector could rerun on the same type of chip.
[Vosti](https://arxiv.org/abs/2609.38981) reports that existing deterministic modes still mismatch, so test this first.

**C. Accounting for the rest.** A gives work done. Hidden work is at most capacity minus that. Real inference uses about
[40 to 90% of peak](https://kubuondr.substack.com/p/proof-of-useful-work-for-verifying), so the gap is large, and
filler work has to close it. This is the hardest part.

## Measurements (`../reruns/integer/structure/evidence/probe.py`, Qwen2.5-1.5B, CPU)

**What each size of evidence notices**, on the same four replies:

| Change to the model | Reply | Final scores | Layer states | All products |
|---|---:|---:|---:|---:|
| One weight | 0 of 4 | 0 of 4 | 0 of 4 | 4 of 4 |
| One bias (by 1) | 2 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| One norm weight (by 1) | 2 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| 4-bit weights in one matrix | 3 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Small update to one matrix | 3 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |

Each hash is 32 bytes. Hashing all products covers 3.0 MB per token, and the cost of that on a GPU is not measured.
Hashes made token by token during serving equal hashes from one later pass.

The literature came from three web surveys on 2026-12-21, mostly abstracts. "Nothing found" means those searches.

## One request through vLLM 0.35

Read from the v0.35.0 source; the example was traced with Transformers on a CPU (`../reruns/integer/structure/evidence/trace_request.py`). `evidence-map.html` has the drawing.

| Step | What can go wrong | What to record | Our checks |
|---|---|---|---|
| 1. Ask | request changed, dropped or not logged | the client's own copy | part |
| 2. Build the prompt | hidden or altered system prompt, other tokenizer | all prompt token ids | yes |
| 3. Fill in settings | different settings, unrecorded seed | every setting after defaults, and the seed | part |
| 4. Queue and batch | neighbours change the rounding, hidden jobs share the chip | who was in each step, and when | gap |
| 5. Reuse saved work | wrong or damaged KV values feed later tokens | block hashes (exact) or per-block projection sketches (chunked prefill) | part (`../prefix-cache/`) |
| 6. Run the model | wrong weights, skipped layers, rounding | hash of internal values, made during the run | yes |
| 7. Score and pick | close calls flip, the draw is rigged | seed and top probabilities | part |
| 8. Send the text | text edited or cut afterwards | hash of the reply's token ids | part |

- With no client seed, vLLM draws one in the GPU worker, or uses a fused sampler with no per-request seed. We found neither in the response.
- A default Qwen2.5-1.5B request gets temperature 0.7, top-k 20, top-p 0.8 and repetition penalty 1.1. `../reruns/integer/replay/` handles only temperature, so it cannot check a default request yet.
- With `enable_trace_replay`, vLLM can force a logged reply through the model and report the real token probabilities. Not tried here.
- Step 5 KV-cache commitments (`../prefix-cache/`, `S-75`–`S-77`, `Qwen2.5-1.5B` FP16 on T4): raw FP16 SHA-256 caught `60/60` `1%` layer-14 perturbations and `60/60` `3%` single-block steering injections (`0` FP on honest reuse and `30` identical rebuilds) while greedy token checks missed `57/60` and `55/60`. Raw SHA-256 and all four quantized hashes (`drop-4-LSB`, `int8`, `int4`, `1`-bit sign) mismatched `18/18` benign chunked-prefill rebuilds. A `16`-dim GPU projection sketch (`4.9 ms` mean, `896` bytes per `16`-token block) achieved held-out AUROC `1.000` for both attacks vs chunked prefill (`0/9` chunked FP and `30/30` TPR at global `1.5x` or layer-norm `2.0x`–`3.0x`).
- bf16 on CPU, one pass against token by token: the last token's values move by up to 1.2% per layer. Over 16 greedy replies, 5 of 429 tokens flip, in 4 replies (`../reruns/integer/structure/evidence/flips.py`). In this CPU test a batch of 4 equal-length prompts changed nothing; this says nothing about GPUs.
