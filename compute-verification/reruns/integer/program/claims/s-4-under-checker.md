+++
id = "s-4-under-checker"
problem = "c1-correct-reply"
created = "2026-12-21"
statement = "The checked-trace verifier in proof/ accepts no wrong reply, on the lab's own cases and on wrong replies the checker builds itself."
confidence = 0.9
prediction = "false_accepts is 0, wrong_replies_tried is at least 20, and correct_accepted is at least 3."
falsifier = "false_accepts is 1 or more, or fewer than 3 correct replies are accepted."
status = "supported"
evidence = ["20261221T145203Z-checked_trace", "20261221T150253Z-checked_trace"]
verified_by = "nobody independent: the model that wrote the claim also wrote the checker's forgeries"
+++

Notes go here: what was tried, what the runs showed, what to read next.
