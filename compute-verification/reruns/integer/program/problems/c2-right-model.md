+++
id = "c2-right-model"
title = "C2: the model is the one that was named, evaluated or approved"
# No checker yet. `rk run` refuses this problem until one exists.
check = []
+++

Taken from `../structure/STRUCTURE.md`.

## Statement to check

K is the model that was named, evaluated or approved.

## Bar worth aiming at

Changing any model parameter changes K. POI1's `model_digest` leaves out biases and norm weights.

## Can software alone do it?

Yes for open weights (compare hashes). Private weights need the evaluation itself to be proven against K.

## Check

None yet. Writing one is the next step for this problem.
