# Writing and publishing rules for ai-safety-experiments

These rules apply to every public page (`site/`, `*/writeup/`, `*/writeups/`), top-level and section `README.md`, and published summary in this repository.

## Write for an outside reader

- **Never use internal sprint, run, or batch labels in public text.** Keep words like "Wave 1", "Wave 2", "Spike 3", "Track 1", "Tournament #1", or bare claim IDs (`PD-7`, `S-75`) out of titles, headings, lead paragraphs, chart labels, and front-page blurbs. Name each test by what it actually ran (for example, "the 7B and 8B TruthfulQA test" or "the 1.5B and 3B factual test"). Internal IDs belong only in `LEDGER.md` and collapsible raw data tables.
- **Lead every public write-up with a 1–2 sentence layman takeaway.** State what people do today, what broke when we tested it, and what happened in plain English before naming models, quantization formats, or metric acronyms.
- **Use ordinary words in prose.** Write "fixed cutoff", "catch rate", "missed cases", "false alarms", and "shrinking weights to 4-bit". Avoid dumping raw code keys or internal metric names (`op_err`, `delta_mu`, `sigma_ratio`, `TPR@thr`, `salience_mse_ratio`) into narrative paragraphs. Put dense per-model tables and pre-registered claim checklists into collapsible `<details>` blocks at the bottom so technical readers can inspect every number without burying the story.
- **Follow the voice of `compute-verification/writeups/exact-rerun/index.html`.** One idea per sentence, short plain headings (`Why it matters`, `What broke`, `What fixed it`, `What we got wrong`, `How far to trust this`), honest limits, and zero contrastive framing ("not X, Y").

## Integrity locks

- Never modify a locked `FALSIFIER.json` or `checker.py` after running an experiment. Rewriting prose, charts, or `writeup/build.py` must leave every `LOCK.json` hash intact and pull all numbers directly from saved `result.json` files.
