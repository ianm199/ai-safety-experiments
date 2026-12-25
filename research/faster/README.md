# Faster code and hidden requests inside a batch

An operator may run any code, as long as the logged numbers and times are right. Three attempts on L4s, 2026-12-22, vLLM 0.35 with
Qwen2.5-1.5B and 64 logged requests per step. Predictions S-48 to S-56 in `falsify-ledger.md` were set before the runs they are about.

**Result: requests can hide inside a logged batch without changing a single logged number. Hiding 5% this way costs about 1.0% to 1.5%
more time. The L4 limits allow 0.5% to 0.7%, so they still hold against code as fast as ours. An operator whose code is about 1% faster
would get past them. Bigger batches raise the cost to about 2.5% to 4%, which still leaves too little room for faster code.**

## Hidden requests in the batch

Ordinary vLLM changes the logged numbers when the batch grows past 64, because the matrix routine depends on the batch size. `keepbits.py`
picks, for each matrix shape, a batch size or an arrangement that keeps the bits. It uses ordinary PyTorch calls and no custom kernels.

| Version | Extra requests | Logged replies with every fingerprint the same | Step time against 64 alone |
|---|---:|---:|---:|
| Ordinary vLLM | 64 | 0 of 256 | 1.32 |
| Two calls per matrix (`split`) | 64 | 256 of 256 | 1.88 |
| **Bits kept (`pick`)** | 64 | **256 of 256** | **1.34** |
| **Bits kept (`pick`)** | 32 | **256 of 256** | **1.15** |
| **Bits kept (`pick`)** | 8 | **256 of 256** | **1.05** |

- 32 extra requests are 50% more work for 13% to 15% more time. The low figure is for hidden requests with the cheapest token choice
  (`../hour/results/seats/`).
- **What the limits allow.** Adding 32 requests in some steps only, limits of 0.51% and 0.71% leave room for about 2% to 3%. This is worked
  out from step times. The full hour was not repeated with this attack. On a later L4 the same 32 cost 10%, which leaves room for about 3% to 4%.
- **What a speedup gives.** Every 1% of time saved elsewhere buys about 3% to 4% hidden requests.
- A single extra request takes 1.2% longer, plus or minus 0.4%, so the cheapest way is many extra requests in a few steps.

## Choosing the token faster

The stages after the word scores take about 1.2 ms of a 17.8 ms step, or 7% (`parts.py`). Looking at only the 64 best raw scores takes
0.34 ms. That could save up to about 5% of a step. This version was not built, so nothing shows that it picks the same tokens. An inspector can
remove most of this room by asking for work with no random draw.

## Guessing ahead

The operator guesses the next token, runs two steps in one pass and reports them as two.

- **Guesses are good.** A 0.5B model that knows the seed names 75% of next tokens on written questions, and 84% on the random-token prompts
  that the hour uses as filler. The replies to those prompts fall into loops.
- **It did not work as built.** With vLLM's own guessing mode, speed was 0.92 times ordinary with the small model and 0.86 with a lookup.
  0 of 320 replies kept their fingerprints.
- **It is not ruled out.** Each pass gave 1.77 tokens per seat, and 128 rows take 1.34 times as long as 64. A guess that costs almost
  nothing would come out ahead. The matrix calls keep the bits for all 128 rows (`rows.py`), so the numbers change somewhere else. That
  was not traced.

## Bigger honest batches as a defense

`bigger.py` runs the hidden-request attack beside honest batches of 64 to 512, on one L4 (`58f39dda`). The cost is the extra time for
the cheapest attack tried, scaled to 5% hidden requests.

| Honest batch | Most hidden requests tried | Time to hide 5% | Token choice, share of the step | A shortcut could save up to |
|---:|---:|---:|---:|---:|
| 64 | 128 | 1.0% | 8% | 6% |
| 128 | 192 | 3.3% | 13% | 10% |
| 256 | 240 | 2.5% | 17% | 11% |
| 512 | 256 | 3.9% | 20% | 14% |

- **It helps, and it is not enough.** The L4 limits already allow about 0.5%. An operator whose code is about 2% to 3.5% faster than the
  inspector's could still hide 5%, against about 0.5% faster at a batch of 64.
- **Bigger batches give faster code more to save.** Every request needs its own token choice. The last column assumes that looking at the
  64 best raw scores replaces all four stages of the choice. That shortcut was not built or checked.
- **The logged numbers survive.** 18 of the 19 mixes kept every fingerprint. 128 + 96
  changed every reply. That was not traced, and cheaper mixes work.
- **The figures can still fall.** At 128, the largest attack was the cheapest. At 512, raising the clock also made honest work 2.6% faster,
  because the declared clock came from a coarse scan. An attack that keeps the clock up all the time would pay about 1.5% there.

## What else an inspector could do

None of this is tested.

- Use filler whose replies are hard to guess.
- Ask for no random draw in its own filler.
- Make the reference code as fast as the best known code, and keep it so.

## Files

`split.py` and `compare.py` test bigger batches, `sizes.py` finds the batch sizes that keep the bits, `ahead.py` and `ahead_compare.py` test
guessing ahead, `guess.py` counts right guesses. `results/ahead.log` holds the guessing results. The seat timings are in `../hour/seats.py`.
