# What can software prove about an AI chip's work?

Experiments on checking AI inference, run from 11 to 24 December 2026. The long-run aim is an agreement on AI chips in which operators can show
that they ran the inference they declared. The setting has an operator who controls the machines and an inspector who does not trust the operator.

**Where it stands: software can check that logged replies are right. It cannot yet show that nothing else ran. The next line of defence is to limit
what can leave the site.**

Start with the write-up, [What an exact rerun misses](https://ianm199.github.io/tokenscope/research/).

## The questions

| Question | Best result so far | Folders |
|---|---|---|
| Is a logged reply correct? | With the batch schedule recorded, ordinary vLLM reruns bit for bit on the same chip. An integer model can also be checked without the weights. | [`vllm_audit`](vllm_audit), [`replay`](replay), [`proof`](proof), [`gpu`](gpu), [`repeat`](repeat) |
| Was it computed on time? | Random tokens in front of the prompt tie a reply to a time window. | [`timed`](timed) |
| Did the chip do hidden work? | Open. Over one hour, an L4 kept hidden batches to 0.34% in any five minutes and a T4 let 5.6% through. Requests hidden inside a logged batch cost far less time. | [`recorder`](recorder), [`clock`](clock), [`hour`](hour), [`faster`](faster) |
| What can hidden work send out? | The operator's choice of batches carried 48 of 48 hidden bits past an exact rerun. A simulated exit box cuts the channels we tried to almost nothing. | [`leak`](leak), [`repeat`](repeat) |
| What does chip signing add? | An H100's report covers the chip, firmware and mode. It has no field for the model or the requests. A deadline alone does not show which chip did the work. | [`signing`](signing) |

[`structure/STRUCTURE.md`](structure/STRUCTURE.md) splits the goal into six claims and says which of them software can support.
[`falsify-ledger.md`](falsify-ledger.md) lists the predictions and how each one came out, including the refuted ones.

## Superseded work

- **[`poi`](poi) is broken. Do not use it to verify anything.** We forged a proof that its checker accepted (ledger row S-1). `structure/forgery/` has the forgery.
  `poi-demo-ui` shows the same proof system. TokenScope's TS03 proof, in the root of this repository, is separate code.
- `probes`, `reports` and `runs` cover the first survey of power, timing, memory and chip fingerprints. Later results overturned some of it.
- [`review`](review) is a review from 22 December.

## How far to trust this

- Most tests ran once, with small models (often one 1.5B model) on single T4 and L4 chips, and simulated customers.
- The exit box is a simulation. Its current rules have not had an independent test.
- AI agents did much of the work. Claude wrote most of the code and text. A Gemini model tested the first version of the exit-box rules, and its
  report is in `leak/results/`. We confirmed some of its findings by reading the code and did not run its attacks.
- Most vLLM results used two chip types and one vLLM version.

## Running it

Folders import each other, so run commands from `research/`. Each main folder's README says what its files do. GPU jobs go through `runner.sh`, which needs an
authenticated Colab command-line tool and spends compute units. Where a file says `/path/to/`, put your own model folder.

Rescore the saved results without a GPU (the second needs NumPy):

```sh
python3 repeat/score.py                      # honest schedule test
python3 leak/worth/no_message.py             # why one result was withdrawn
python3 -I writeup/build.py                  # rebuild the write-up
```

The largest raw files (45 MB) are attached to the
[research-data-2026-12 release](https://github.com/ianm199/tokenscope/releases/tag/research-data-2026-12). `runs/README.md` says where they go.
