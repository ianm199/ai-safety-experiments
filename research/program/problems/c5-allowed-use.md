+++
id = "c5-allowed-use"
title = "C5: logged replies are not feeding a forbidden activity"
# No checker yet. `rk run` refuses this problem until one exists.
check = []
+++

Taken from `../structure/STRUCTURE.md`.

## Statement to check

Logged replies are not feeding a forbidden activity, such as RL training.

## Bar worth aiming at

Tell RL rollouts from ordinary traffic better than chance, without telemetry. Telemetry gave chance (W4-2a).

## Can software alone do it?

Open. The compute looks identical.

## Check

None yet. Writing one is the next step for this problem.
