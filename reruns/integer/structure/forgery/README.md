# Forging a POI1 proof

`forge.py` builds a proof for any prompt and any reply from the public weights, without running the model.
`poi/verifier.py` accepts it, unmodified.

**Why it works.** The verifier checks each step alone. It never checks that one step's input is the previous step's
output. For each multiplication it evaluates the true weights, then accepts whatever input value (`fu`) makes the
equation balance. The rounding and token-choice checks read error counts (`bad_rem_count`, `neg_cnt`) that the prover
writes into the proof.

**Why the five cheats missed it.** All five run the honest prover on altered data. `Arena 3` attack 3 found the same
gap on a toy model and marked it patched. That patch did not reach `poi/`.

**What still holds.** The integer engine is deterministic, and replay catches the forgery. A CPU reproduced a 32-token
reply recorded on an L4, once both sides rounded the weights the same way (`cross_hardware.py`, `digest_cause.py`).

## Run it

Needs Python 3.12 with `torch==2.8.0` (CPU), `transformers==4.57.1`, `safetensors`, `accelerate`, and a local copy of
`Qwen/Qwen2.5-1.5B-Instruct`. No GPU. `shim/cupy` and `cpu_engine.py` replace the CUDA kernels.

    python run.py <qwen dir> results forged     # also: honest, tamper
    python cross_hardware.py <qwen dir> results
    python digest_cause.py <qwen dir> results
