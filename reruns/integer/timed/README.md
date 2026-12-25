# Timed inference

Shows that the computation behind a reply happened after a chosen moment and before another. Runs on the exact integer Qwen2.5-1.5B engine.

1. The inspector publishes a fresh random value, the beacon, when a window opens.
2. The beacon fixes the sampling seed. In `prefix` mode it also puts 8 random tokens in front of the prompt.
3. The operator hashes every matrix product while serving. It commits to the replies and hashes before the window closes.
4. The inspector picks entries, reruns them in one pass, and compares tokens and hashes.

Use `prefix` mode. `seed` mode is here because it fails, and the failure shows why the prefix is needed.

## What it shows

If an audited entry passes, the matrix products for its tokens were computed inside the window. Three products in the first layer (query, key, value) depend only on the token, so those can be prepared earlier.

## What it does not show

- **Which model wrote the reply the client saw.** An operator can serve with a changed model, then add one honest pass inside the window. If the tokens agree, the evidence is valid.
- **How long the chip was busy.** The operator can guess a reply cheaply, then check the guess in one pass. Count tokens at the chip's fastest rate, never at the serving rate.
- **That nothing else ran**, which chip ran it, or that every request was logged.
- **That the requests were real.** An operator can send requests to itself. That is still work done in the window.

## Results (`results/`, CPU)

| Attack | Seed only | Seed and prefix |
|---|---|---|
| Honest replies, sampled and greedy | accepted | accepted |
| Reply made before the window, sampled | rejected | rejected |
| Reply made before the window, greedy | **accepted** | rejected |
| Last window's evidence | rejected | rejected |
| Placeholder hash, or entry swapped after commitment | rejected | rejected |
| Late or second commitment | refused | refused |
| One weight changed, its own hash | rejected | rejected |
| One weight changed, honest pass added in the window | accepted | accepted |

`quality.py`: with the prefix, 36 of 36 short factual answers stayed right, and 29 of 36 kept the same words (ordinary bf16 model, 12 questions, 3 prefixes).

Work done early, and work saved by using an old reply as a draft (10 prompts each, all accepted by the audit):

| | Tokens committed | Tokens computed in the window | Model steps, honest | Model steps, cheating |
|---|---:|---:|---:|---:|
| Seed only, greedy | 176 | 100 | 100 | 5 |
| Seed only, sampled | 174 | 186 | 98 | 91 |
| Prefix, greedy | 213 | 280 | 97 | 74 |
| Prefix, sampled | 215 | 293 | 99 | 92 |

With the prefix, no prompt got by with fewer tokens than it committed. The draft here is a weak one, so a better guesser would save more steps.

`attack.py ... reuse` is noisy in seconds because the machine was shared. Use its token and step counts.

## Run

`python timed/attack.py <weights> timed/results <seed|prefix> <cases|reuse>`. `cases` needs about 3 minutes and 5 GB. `reuse` needs about 10 GB and several minutes, so run one at a time.
