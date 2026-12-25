# An inspector with its own clock

`inspector.py` is a separate process. It sends a random value and times one chained fingerprint per GPU step. `serve_clock.py` is the
operator: recorded vLLM, with all 64 seats taken at every one of 240 steps by requests made from that value. `hog.py` is a second
program on the chip. `fast_draw.py` is an attempt at a faster token picker. `run.sh` runs a job on the GPU machine.

The limit is 0.5% above the slowest of 8 calibration windows on the same chip. Every row below kept the honest final fingerprint.

| Windows over the limit | Chip 1, clock free | Chip 1, 795 MHz | Chip 2, 600 MHz |
|---|---:|---:|---:|
| Honest | 1 of 8 | 1 of 8 | 0 of 8 |
| 3 hidden batches (about 1% of the time) | 1 of 4 | 1 of 4 | 4 of 4, by 0.01 s or less |
| 7 hidden batches (about 2%) | 2 of 4 | 3 of 4 | 4 of 4 |
| 15 hidden batches (about 5%) | 4 of 4 | 4 of 4 | 4 of 4 |
| Second program, busy 2% of the time | 0 of 4 | 4 of 4 | 4 of 4 |
| Second program, busy 5% of the time | 4 of 4 | 4 of 4 | - |
| Clock raised, 15 hidden batches | - | - | **0 of 4** |
| Clock raised, 30 hidden batches | - | 4 of 4 | **0 of 4** |
| Clock raised, 60 hidden batches | - | 4 of 4 | 4 of 4 |
| Spread of honest windows | 5.4% | 2.5% | 0.5% |

**Heat and power.** The T4 has a 70 W limit. Its clock fell from about 1,090 to 930 MHz as it warmed up, and the same window went from 8.0 to
8.9 s. Locked at 795 MHz, chip 1 held the clock. Chip 2 slipped to about 740 MHz, and all 8 of its honest windows broke chip 1's limit.
Chip 2's own calibration at 795 MHz ran before it was hot, so its flags in `clock-locked-b.json` mean nothing. The 600 MHz run warmed
the chip first.

**The trade.** A slow locked clock makes honest time steady and leaves room to speed up. Full speed leaves less room, and heat makes
honest time vary by about 5%.

**Finishing early.** The limit only catches late windows. A raised clock with 30 hidden batches finished about 0.5 s before any honest
window, so a lower limit would flag it. An operator can wait before replying to land in the honest range. See the speed checks below.

**Faster code.** Looking at 20 scores instead of 151,936 saved no time and changed the final fingerprint. I did not trace which token
differed. Removing the draw altogether saved 5% to 6%, which is the most a better picker could gain. The inspector can remove that
room by asking for work with no random draw. Faster code for the model itself is not tested.

**Not tested:** a real network between inspector and operator, other chips or models, several GPUs, real user traffic mixed in.

Related: [2610.07476](https://arxiv.org/abs/2610.07476) finds that power readings alone let an operator hide at least 41% of declared
capacity, and 5.9% in its most restricted case. Read as an abstract and by keyword only.

## Speed checks

The operator declares a clock, secretly raises it, does the logged work early, fills the gap with hidden batches, and holds every
fingerprint back until an honest chip would have sent it. `serve_clock.py <out> <MHz> speed` runs this, `scan.py` measures step time
against clock, and `speed_report.py` and `scan_report.py` print the results. Chips 3 and 5 below are `-c` and `-e` in the file names.
Chip 4 (`-d`) has only a scan, because its Colab session was dropped before the attack run was saved.

| Declared clock | Chip | Raised to | Hidden batches beside 240 logged | Over the time limit | Watts above honest (mean) |
|---|---|---|---:|---:|---:|
| 600 MHz | 3 | 675 | 26 to 29 | 1 of 4 | 2.2 |
| 600 MHz | 3 | 795 | 58 to 60 | 0 of 4 | 4.9 |
| 600 MHz | 3 | as far as it goes | 72 to 75 | 0 of 4 | 6.8 |
| 600 MHz | 5 | 630 | 10 to 11 | 0 of 4 | 0.6 |
| 600 MHz | 5 | 675 | 25 to 27 | 0 of 4 | 2.0 |
| 600 MHz | 5 | as far as it goes | 93 to 102 | 0 of 4 | 10.3 |
| 1005 MHz | 5 | as far as it goes | 0 to 7 | 0 of 4 | 0.5 |

- **Reply times** only show that a chip is at least a certain speed. Holding replies back defeats every timing test we tried.
- **Power** works against the same chip's own honest runs. Without a heat correction, all 8 honest windows on chip 5 went over, because it
  warmed from 70 to 75 C after calibration. With a straight-line fit on temperature, 32 of 32 attack windows and 1 of 16 honest ones went
  over. The fit was chosen after seeing this data. At 1005 MHz it flagged 2 of 4 windows raised to 1590 MHz.
- **A shared power limit** fails. The same work at 600 MHz drew 61 W on chip 3 and 56 W on chip 5. Chip 3's limit missed 8 of 8 windows
  raised to 630 or 675 MHz on chip 5.
- **The fastest steady clock** leaves little to gain. Raising the clock freed 21% to 27% of the window at 600 MHz and 1% to 2% at
  1005 MHz. Honest windows there varied by 3.5%, and the chip slipped to about 950 MHz.
- **One seat**, where memory speed sets the pace, left no room on chip 3 and up to 11% on chip 4. Four seats took no longer than one, so
  other requests could share the step.

### Full speed on more chips

`serve_clock.py <out> hold full` declares the fastest clock the chip held in its own `scan.py` run. The operator aims at the time limit:
it copies the slowest honest window, stretched to just inside the limit, and adds hidden batches while it is ahead.
`full_report.py` prints each chip.

| Chip | Declared | Honest spread | Most hidden batches in a passing window, clock raised | Same, clock not raised | Power caught raised clocks | Honest over the time limit |
|---|---:|---:|---:|---:|---:|---:|
| T4, 976a6afe | 840 MHz | 1.1% | 3.3% | 2.1% | 4 of 4 | 0 of 8 |
| T4, 5b5dc523 | 945 MHz | 3.3% | 4.6% | 1.7% | 4 of 4 | 2 of 8 |
| T4, 6cb54f85 | 945 MHz | 4.0% | 5.8% | 5.8% | 4 of 4 | 0 of 8 |
| L4, 590b648e | 1410 MHz | 0.5% | 0 | 0 | 1 of 4 | 0 of 8 |

- The room left is honest timing noise, mostly heat. A chip whose honest windows vary by 4% lets about 6% through, raised clock or not.
- Power with the heat correction caught all 12 windows with a raised clock and hidden work on these T4s, 9 of 12 with a raised clock alone, and flagged 1 of 24 honest windows. It caught 2 of 12 windows that
  only used honest slack.
- On the L4 the step time barely depends on the clock: 16.9 ms at 1020 MHz and 16.2 ms at 2040. The chip already sat at its 72 W limit.
- On a second L4, 96 seats took 1.08 times as long as 64, and 128 took 1.19 times. Hidden requests inside the logged batch would cost far
  less time than separate batches. vLLM changes the logged numbers when a batch grows past 64, but `faster/` keeps them with ordinary calls.

**Not shown:** an outside meter (these watts come from the chip's own sensor, which an operator could fake), calibration that an
operator cannot corrupt, full speed on more than one chip, and hidden work that is not vLLM batches.

Related: [2611.29982](https://arxiv.org/abs/2611.29982) catches hidden training, not inference, with a current probe, and also finds that
corrupted calibration fails silently. [Zhan et al. 2022](https://casrl.ece.ucf.edu/wp-content/uploads/2021/11/2022-SP-em.pdf) hear a GPU's
memory clock by radio but hardly its core clock.
