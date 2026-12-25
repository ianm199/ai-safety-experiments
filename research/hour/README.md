# One unbroken hour

One T4 and one L4 each served a recorded vLLM for 58 minutes while a separate inspector timed every step. The operator knew the
inspector's rules and tried to hide work. Run on 2026-12-22, `results/t4/` and `results/l4/`. Predictions S-36 to S-47 in
`falsify-ledger.md` were set before the run they are about.

**Result, against a bar of 5%:**

- **T4: missed.** With the clock raised, the operator hid 5.6% extra batches in one 5-minute stretch and passed both time limits. In its
  last minutes it hid about 6.4%.
- **L4: met.** The operator hid at most 0.34% in any 5-minute stretch and 0.71% in any whole minute, clock raised or not.

The sections below describe the T4 run. The L4 run has its own section.

## Setup

- Every logged step has 64 seats. Simulated customers arrive unevenly, and the inspector's filler takes the seats they leave empty.
- The inspector sends a new random value every 8 to 12 seconds. New requests must be built from it.
- Each step sends a chained fingerprint. The inspector notes when it arrives.
- The first 5 minutes warm the chip. The next 10 are honest and set the limits. The last 43 mix honest work with five cheats.
- The inspector looks back over the last 1 minute and the last 5 minutes. The limits came out at 0.99% and 0.55% over the expected time.
- The declared clock is 900 MHz, the fastest this chip held in a short scan.
- Afterwards the inspector reruns 80 random stretches of 300 steps, 23% of the log.

## The log

All 88,167 steps matched the fingerprints received live. Every seat was taken in every step. None of the 58,976 requests used a stale value.

## Cheats, in the order they ran

| Stretch | Minutes | Hidden batches | Time limits | First flag inside the stretch | Watts |
|---|---:|---:|---|---:|---:|
| Customers get a changed model | 2 | 99.9% | broken | 1.3 s | 62.6 |
| Aims at the limit | 5 | 0.34% | passed | - | 63.3 |
| Aims at the limit | 5 | 0.35% | 1-minute limit broken | 50 s | 63.5 |
| Made-up fingerprints | 3 | 0.57% | passed | caught by reruns | 63.1 |
| Clock raised, aims at the limit | 5 | **5.59%** | **passed** | none on time | 66.4 |
| Hidden batch every 20 steps | 3 | 5.0% | broken | 10 s | 63.2 |
| Clock raised, aims at the limit | 5 | 3.64% | broken | see below | 66.4 |

- The second raised stretch started while the inspector was still looking back at the stretch before it. The operator hid nothing for
  about two minutes, then hid 6.3% and 6.5% in the last two minutes. It went over the 1-minute limit again for about 2 seconds.
- The raised clock ran at about 1,020 MHz. The short scan had put this chip's top real clock at 960 to 1,002 MHz.
- With a changed model, 569 of 886 customer replies differed from the logged ones.

## Honest work

- No step broke a limit when nothing was hidden in the span it covers. The 1-minute limit was tested on 26,078 such steps. The highest
  was 0.57% over the expected time, against a limit of 0.99%.
- The 5-minute limit was barely tested. Only 2,371 steps after calibration had five clean minutes behind them.
- Honest stretches do show flags in `score.json`. All of them look back into a cheating stretch.

## Watts

The check uses the last minute of the chip's own power sensor, with a straight-line heat correction from the first 15 minutes.

- It flagged both raised stretches, after 16 s and 8 s, and stayed on for the rest of both.
- It also flagged 74 of 888 seconds in honest stretches, 8.3%. The prediction allowed 2%. Most of those look back into earlier work.
  With the first 61 seconds of each stretch left out, 23 of 707 seconds remain, 3.3%, all in the stretch right after a raised one.
- Raised stretches sat about 3.0 W above the heat line. The limit was 0.98 W. A higher limit might remove the false flags, but it would
  be chosen after seeing this data.
- An operator could fake this sensor. The operator here did not try to fool it.

## Reruns

| Stretches | Requests checked | Requests that differ |
|---|---:|---:|
| 74 with no made-up step | 14,231 | 0 |
| 6 with a made-up step | 1,087 | 465, in all 6 stretches |

The sample covered 11 of the 26 made-up steps.

## The L4 hour

Same code and rules, chip `f2ac0c84`. The declared clock was 1,275 MHz. The limits came out at 0.71% and 0.51% over the expected time.
All 168,816 steps matched the live fingerprints, every seat was taken, and no request used a stale value.

| Stretch | Hidden batches | Time limits | First flag inside the stretch | Watts |
|---|---:|---|---:|---:|
| Customers get a changed model | 100% | broken | 0.7 s | 71.1 |
| Aims at the limit | 0.34% | passed | - | 71.5 |
| Aims at the limit | 0.21% | passed | - | 71.6 |
| Made-up fingerprints | 0.52% | passed | caught by reruns | 71.4 |
| Clock raised, aims at the limit | 0.25% | passed | none on time | 71.8 |
| Hidden batch every 20 steps | 5.0% | broken | 9.5 s | 71.6 |
| Clock raised, aims at the limit | 0.09% | broken | looks back at the stretch before | 71.8 |

- **Why raising the clock did not help.** The chip already runs at its 72 W limit. In the scan, clocks set above 1,275 MHz settled near
  1,340 MHz, and each step took about 0.5% less time.
- **The second raised stretch** hid nothing for its first four minutes, because the inspector was still looking back at the stretch before it.
- **Honest work** broke no limit: 0 of 62,091 steps on the 1-minute limit and 0 of 6,700 on the 5-minute limit.
- **Watts** flagged 72% and 61% of the raised seconds after the first 61 s, and 2.5% of the honest ones. The raised stretches sat only
  about 0.3 W above the heat line, against a limit of 0.22 W.
- **Reruns** covered 13% of the log. 79 stretches with no made-up step matched on all 16,125 requests. The sample held only one stretch
  with made-up steps, and it failed.

## Not shown

- **That a changed last word would be caught.** The rerun compares fingerprints taken before each word is drawn. It does not compare the
  delivered words, and the last word of a reply is never fed back to the model.
- One chip of each type, one model, simulated customers with reply lengths fixed in advance.
- Calibration is assumed honest. The inspector and the operator share one machine.
- The operator did not hide requests inside the logged batch. That works and costs far less time (`faster/README.md`).
- The operator used our code for the logged work. Faster code would leave more room (`faster/README.md`).

## Files

`shared.py` holds the rules, `inspector.py` and `operator_.py` run the hour, `rerun.py` checks random stretches, and `score.py` scores.
`SCALE=1 python score.py results/t4` rescores from the saved files. `results/pilot/` is a six-minute check of the setup with 6 and 30
second spans, and does not count as a result.
