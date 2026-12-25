+++
id = "u4b"
problem = "c1-correct-reply"
created = "2026-12-12"
statement = "Exact small-field (`F_{2^61-1}` Mersenne) GPU MatMul Sumcheck proving runs within 20× of native BF16 Tensor Core GEMM on commodity L4 silicon."
confidence = 0.65
prediction = "$O(MK+KN)$ folding beats $O(MKN)$ GEMM scaling as dimensions grow, reaching single-digit multiples by `4096^3`."
falsifier = "Sumcheck prover >50× native GEMM or fails algebraic verification."
status = "supported"
evidence = ["20261212T034748Z-u4b_sumcheck"]
imported = true
ledger_id = "U4b"
ledger_status = "confirmed (2.17× at 4096^3 in uint64)"
+++

Imported from `falsify-ledger.md`, row U4b.

## Evidence as the ledger records it

`runs/20261212T034748Z-u4b_sumcheck/result.json`: Algebraically verified (`verified=True`) `F_{2^61-1}` sumcheck prover ran at `16.78×` on `512×1536×8960` (`3.30` vs `0.197 ms`), `6.72×` on `1024×4096^2` (`3.00` vs `0.446 ms`), `8.11×` on `2048^3` (`1.97` vs `0.243 ms`), and **`2.17×` on `4096^3`** (`3.84` vs `1.767 ms`) despite reading 8-byte `uint64` elements.
