+++
id = "arena-3"
problem = "c1-correct-reply"
created = "2026-12-12"
statement = "Our v1 CUDA (`F_{2^61-1}`) and WebGPU (`M31`) public-weight provers are sound against weight, activation, scale, LogUp, and challenge-grinding forgeries."
confidence = 0.65
prediction = "All 5 cryptographic forgery attempts are rejected by v1."
falsifier = "Any forgery passes v1 verification."
status = "split"
evidence = ["20261212T145936Z-arena3_soundness_audit"]
imported = true
ledger_id = "Arena 3"
ledger_status = "split (2 real v1 soundness gaps found & patched in v2)"
+++

Imported from `falsify-ledger.md`, row Arena 3.

## Evidence as the ledger records it

`runs/20261212T145936Z-arena3_soundness_audit/result.json`: Attacks 1, 3, and 4 (1-bit weight tamper, intermediate activation forgery, 1-element LogUp cheat) were rejected cleanly. Two real v1 gaps were exposed and patched: (1) **Quantization scale forgery** (`1.35×` scale shift bypassed v1) — patched via exact fixed-point remainder decomposition (`0.077 ms` on L4, `7,837` range violations caught; `6.0 ms` live in WebGPU); (2) **Single-challenge M31 grinding (`2^-31`)** in WebGPU v1 — upgraded to `2×` parallel M31 (`62-bit` soundness) and re-verified live on RDNA-2 (`214.1 ms` prover, `19.8 ms` verifier, `qPubWeightOk=false` on tamper).
