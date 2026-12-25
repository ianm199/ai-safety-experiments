# Can a deadline show which chip did the work?

One Colab T4, 2026-12-24. vLLM 0.35, Qwen2.5-1.5B in 16-bit, 64 long requests at once, 4.6 GB of live memory (KV cache). Six predictions were
frozen first (`PREDICTIONS.md`). All six held. `timed.py` runs on the GPU, `go.sh` starts it, `report.py` prints `results/report.txt`.

**Answer: a deadline alone cannot. A second GPU that is sent the new memory after each step gives the right answer in time, for 0.11 Gbit/s.
A challenge over live memory is strong evidence that some GPU holds the exact memory of the declared work.**

| Challenge | Busy honest chip | Idle helper | Result |
|---|---:|---:|---|
| Work made from the random value only | 249 to 373 ms | 247 ms | Helper passes. It has no step to finish first |
| Checksum of all live memory, helper has nothing | 511 to 632 ms | 3.7 s to receive it at 10 Gbit/s | Helper fails |
| Same, over 100 Gbit/s | 511 to 632 ms | 0.37 s to receive it, then 0.50 s to answer if done in turn | Too close to call |
| Same, helper updated after every step | 511 to 632 ms | 504 ms | **Helper passes.** Its answers were right 10 of 10 times |

- **The inspector can check the answers.** A new process that reran the log got 20 of 20 memory answers. With one prompt token changed it got 0 of 20.
- **The update is small.** Each step adds 1.84 MB and takes 131 ms.
- **A network limit is the opening.** The reply tokens for a step are about 256 bytes, some 7,000 times less than the new memory. A limit between the
  two would stop the updates. A helper could still redo all the work from the tokens, which costs it a full GPU. This is worked out, not tested.
- **The signature stays separate.** The 32-byte value in a GPU report comes from the host. One chip can compute the answer and another can sign it. No
  timed answer placed there fixes that. It takes the chip signing its own work, or an honest CPU report covering the software that asks for the signature.

## How far this goes

- One GPU played both chips. The helper is the same chip with no step to wait for. Its updated copy sat in ordinary memory and was checked for
  correct answers. The 504 ms is the time with the memory already on the GPU.
- Network times are data size divided by link speed. No second machine was used. Delay on the wire is left out, which favours the helper slightly.
- The chip was hot (71 C, 585 MHz), so steps were slow. A faster chip makes more new memory per second.
- The checksum is keyed but simple. It is not a cryptographic proof. A faster one would shorten the deadline and help at 100 Gbit/s.
- Not tested: compressing the updates, larger models, real traffic, an outside clock.

Prior work: [Monfared et al.](https://arxiv.org/abs/2602.09369) time a separate block of random data in GPU memory, and accept passing the challenge to an
identical GPU. We found no earlier test over the live memory of a running model, after a light search.
