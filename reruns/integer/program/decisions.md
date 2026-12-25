# Decisions

> One line each, newest last: `- YYYY-MM-DD: what was decided and why`.

- 2026-12-21: Checker c1 gained forgeries where the operator reruns the model on a false reply and edits the final scores. The first version's swapped-token cases were rejected at the embedding step, so they tested little. Timing now uses accepted right replies only.
