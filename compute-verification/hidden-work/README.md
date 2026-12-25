# Hidden work: did the chip do anything else?

An inspector's program sends a random value and times every step of a recorded vLLM. The operator tries to fit extra work in. Our bar was at most 5% hidden.

| Folder | Test | Result |
|---|---|---|
| [`clock`](clock) | Time each step from outside | Raising the chip's clock hid up to 30 batches in 240 steps |
| [`hour`](hour) | One unbroken hour on each chip | Most hidden in any five minutes: 0.34% on an L4, 5.6% on a T4 |
| [`faster`](faster) | Hide requests inside a logged batch, without changing a logged number | Hiding 5% costs 1.0% to 1.5% more time, or 2.5% to 4% with bigger batches. The L4 limits allow 0.5% to 0.7%. |

**Time limits held on the L4 against code as fast as ours.** An operator with code about 1% faster would get past them at the ordinary batch size.

The one-hour reruns compared fingerprints taken before each word was drawn. A changed last word would have been missed.

The recorder these tests use is in [`../reruns/vllm/recorder`](../reruns/vllm/recorder).
