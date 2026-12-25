# POI1: broken, kept for the record

**Do not use this to verify inference.** The checker accepts replies the model never gave. It does not check that each step's input is the previous
step's output, and it trusts the prover's own error counts. `../../../framework/CLAIMS.md` lists the gaps and `../structure/forgery/` holds the forgery.

Comments and reports from before 21 December call it "zero-trust". That was wrong. `../replay/` and `../proof/` replaced its checks.
`quant_engine.py`, the integer model engine, is still used by both.
