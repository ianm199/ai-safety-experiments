+++
id = "c3-complete-log"
title = "C3: every reply that left the site is in the log"
# No checker yet. `rk run` refuses this problem until one exists.
check = []
+++

Taken from `../structure/STRUCTURE.md`.

## Statement to check

Every reply that left the site is in the log, and was committed before anyone knew which entries would be audited.

## Bar worth aiming at

Drop or alter one reply in 10,000 and the audit notices. No experiment yet.

## Can software alone do it?

The commitment, yes. Completeness needs a view of the traffic.

## Check

None yet. Writing one is the next step for this problem.
