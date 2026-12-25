+++
id = "u6a"
problem = "c1-correct-reply"
created = "2026-12-12"
statement = "(1) Reading `int8` weights directly inside `F_{2^61-1}` GPU sumcheck pushes prover overhead below `1.0×` native BF16 GEMM at frontier sizes; (2) CUDA-graph fused Temporal-Batch Freivalds cuts total 100%-layer decode overhead below `3%`; (3) FP32 or exact INT8 Freivalds closes the step-1 covert LoRA blind spot."
confidence = 0.8
prediction = "`8192^3` INT8 sumcheck runs <0.5× native GEMM; CUDA-graph sketch + W-check <3%; INT8 exact flags 100% of layers at step 1 with 0 clean residual."
falsifier = "INT8 sumcheck >1.5× native at `8192^3`, CUDA-graph overhead >5%, or step-1 LoRA still missed."
status = "supported"
evidence = ["20261212T040210Z-u6a_precision_fixed"]
imported = true
ledger_id = "U6a"
ledger_status = "confirmed (breakthrough)"
+++

Imported from `falsify-ledger.md`, row U6a.

## Evidence as the ledger records it

`runs/20261212T040210Z-u6a_precision_fixed/result.json`: (1) Verified `F_{2^61-1}` INT8-input sumcheck ran at **`0.774×` native BF16 GEMM on Llama-70B FFN `2048×8192^2`** (`2.90` vs `3.755 ms`) and **`0.223×` on `8192^3`** (`4.06` vs `18.250 ms` — **4.5× faster than Tensor Core GEMM**). (2) CUDA-graph fused Temporal-Batch Freivalds across all 196 layers × 128 steps dropped total decode overhead from `+120.1%` (`E4`) / `+82.4%` (`U4`) to **`+1.84%` (BF16)** / **`+3.74%` (FP32)** (`53.47 ms` sketch + `23.19 ms` W-check vs `4,156.1 ms` clean). (3) Bias-corrected precision sweep: BF16 floor `1.20%` missed steps `1–10`; FP32-accum cut floor `5.8×` (`0.21%`) and nudged step 1 (`0.28%`); **exact INT8 hit `0/56` (`0` exact) clean and flagged `56/56` layers at step 1 (`max_diff = 1,626,044`)**.
