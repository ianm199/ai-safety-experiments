# Verifying AI compute

**Can an inspector who does not trust an AI operator check what the operator's chips did?**

An agreement on AI chips may one day need operators to show that they ran the inference they declared, and nothing else that matters. This section
tests how much of that software can do alone, and where hardware has to help.

**So far: software can check that a logged reply is right. It cannot yet show that nothing else ran. The next line of defence is to limit what can
leave the site.**

This is one section of [AI safety experiments](../README.md). Paths on this page start from the `compute-verification` folder.

## The projects

| Project | Question | What we found | Still open |
|---|---|---|---|
| [**tokenscope**](tokenscope) | Can you prove a reply came from an exact model, without giving the checker the weights? | Yes, for a small one. A browser checks a 2.5 MB proof for all 30 layers of SmolLM2 135M in about 0.3 s. | Larger models, and an outside review of the proof |
| [**reruns**](reruns) | Can you check a reply by running it again? | Yes. Ordinary vLLM reruns bit for bit on the same chip once the batch schedule is recorded. | Other chip types, several GPUs, large models |
| [**hidden-work**](hidden-work) | Can you tell that a chip did extra work? | Only in part. Over one hour, at most 0.34% of the batches in any five minutes were hidden on an L4, and 5.6% on a T4. Requests hidden inside a logged batch are much cheaper to hide. | A limit that holds against faster code than ours |
| [**hidden-messages**](hidden-messages) | If hidden work ran, what could its results leave through? | The choice of batches carried 48 of 48 hidden bits past an exact rerun. In a simulation, a trusted exit box cut the channels we tried to almost nothing. | A real exit box, and an outside attempt to break its rules |
| [**chip-identity**](chip-identity) | Can you tell which chip did the work? | An H100 signs which chip it is and what firmware it runs. The report has no field for the work. A deadline does not settle it either, because a helper chip can answer in time. | Tying a signature to the work itself |
| [**prefix-cache**](prefix-cache) | Can you check that a server reused the real KV cache for a shared prefix? | Yes. Raw SHA-256 catches 60 of 60 perturbed and steered caches, yet breaks 18 of 18 times on benign chunked prefill (as do quantized hashes down to 1-bit sign). A 16-dim GPU projection sketch holds AUROC 1.000 against both attacks on held-out prefixes in 4.9 ms. | Keyed sketches against nullspace attackers, and larger models |
| [**ghost-weights**](ghost-weights) | Can you tell a real dense checkpoint from a hollowed ghost-weight one? | For post-hoc hollowing, yes. On 364 layers across Qwen2.5-0.5B and 1.5B, a combined `O(d)` spectral and block-energy audit held 0% FPR across 6 benign transforms and caught 100% of low-rank, tiled, block-sparse, and jittered block-sparse layers. Strong noise evades the check and destroys perplexity (`>50,000x`). | Hollowed models trained from scratch, and proving evaluations against `K` |

Two questions have no project yet: whether every reply was logged, and whether the logged use was allowed. [`framework`](framework) covers all of them.

## Five ideas that run through the work

1. **Evidence made afterwards says nothing about the first run.** An operator can serve from a changed model, then make perfect evidence later with the
   honest one. Evidence has to be fixed while the work happens. ([framework](framework/EVIDENCE.md))
2. **The batch schedule is part of the computation.** A different schedule changed about 16% of honest replies. An inspector needs the schedule to rerun
   anything exactly, and an operator who picks it freely can use it to send a message. ([reruns](reruns/vllm/repeat), [hidden-messages](hidden-messages))
3. **A time limit is only as good as the fastest code anyone has.** Every 1% an operator saves buys room for a few percent of hidden requests.
   ([hidden-work](hidden-work/faster))
4. **If hidden work cannot be ruled out, limit what leaves.** Petrie, Mühlhäuser and Drotos proposed a budget for unexplained output. We add that the
   schedule has to be fixed or counted in it. ([write-up](https://ianm199.github.io/ai-safety-experiments/compute-verification/))
5. **A signature identifies a chip. It does not identify the work.** One chip can compute while another signs. ([chip-identity](chip-identity))

## Where to start

- **Ten minutes:** the write-up, [What an exact rerun misses](https://ianm199.github.io/ai-safety-experiments/compute-verification/).
- **The whole argument:** [`framework/CLAIMS.md`](framework/CLAIMS.md) splits the goal into six claims. The
  [evidence map](https://ianm199.github.io/ai-safety-experiments/compute-verification/evidence-map/) scores 17 kinds of evidence on what, when, where, how much, and whether every reply is on record.
- **Try something:** check a proof in your browser with the [TokenScope verifier](https://ianm199.github.io/ai-safety-experiments/compute-verification/tokenscope/ts03/).
- **What we got wrong:** [`LEDGER.md`](LEDGER.md) lists the predictions and how each one came out.

## How far to trust this

- Most tests ran once, with small models (often one 1.5B model) on single T4 and L4 chips, and simulated customers.
- The exit box is a simulation, and its current rules have not had an independent test.
- Our first proof system, POI1, was broken. We forged a proof that its checker accepted. It is kept in [`reruns/integer/poi`](reruns/integer/poi) with a warning.
- AI agents did much of the work. That includes most of the code and this text. A Gemini model tested the first version of the exit-box rules.
  We confirmed some of its findings by reading the code and did not run its attacks.

## Everything else

| Folder | What it holds |
|---|---|
| [`framework`](framework) | The six claims, the map of evidence, and what each step of a request can show |
| [`writeups`](writeups) | Sources of the public pages |
| [`runs`](runs) | Raw output of the GPU runs up to 21 December. Later results sit in each project's `results` folders. |
| [`early-work`](early-work) | The first survey, on 11 and 12 December. Later results overturned some of it. |
| [`tools`](tools) | `runner.sh`, which runs a script on a Colab GPU and spends compute units |

Run these from the `compute-verification` folder. They rescore saved results without a GPU. The third needs NumPy.

```sh
python3 reruns/vllm/repeat/score.py                 # honest schedule test
python3 -I writeups/exact-rerun/build.py            # rebuild the write-up from the results
python3 hidden-messages/worth/no_message.py         # why one result was withdrawn
python3 prefix-cache/checker.py prefix-cache/results/raw_run.json prefix-cache/results/result.json
python3 ghost-weights/checker.py ghost-weights/results/raw_run.json ghost-weights/results/result.json
```

MIT License, see [`LICENSE`](../LICENSE).
