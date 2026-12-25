+++
id = "w4-webgpu"
problem = "c1-correct-reply"
statement = "A zero-dependency WebGPU app running real exact-`INT8` `SmolLM2-135M-Instruct` (`30` layers) plus `M31` (`2^31 - 1`) WGSL Temporal-Batch Freivalds and full-layer Sumcheck + GPU LogUp runs natively in Chromium on integrated desktop graphics, catches `0.6%` ±1 INT8 covert drift (`60/60` layers) while BF16 stays blind, and rejects a 1-weight tamper in Sumcheck."
confidence = 0.85
prediction = "Live WebGPU generation streams fluent English; honest exact INT8 `0/60`, cheat `60/60` while BF16 `<1%`; honest Sumcheck+LogUp passes, 1-weight tamper fails."
falsifier = "WGSL validation/overflow error, incoherent text, or BF16 catches cheat before INT8."
status = "supported"
evidence = []
evidence_files = ["../../early-work/webgpu-demo/"]
imported = true
ledger_id = "W4-WebGPU"
ledger_status = "confirmed (live on AMD RDNA-2 iGPU)"
+++

Imported from `falsify-ledger.md`, row W4-WebGPU.

## Evidence as the ledger records it

`webgpu-demo/` verified live in Chromium on `AMD Ryzen 9 9950X (RADV RAPHAEL_MENDOCINO)`: `22.3 tok/s` exact-INT8 `SmolLM2-135M`, 60-layer W-check `22.8 ms`; honest Exact INT8 **`0/60` (`0` mismatches)** vs BF16 `0.514%` med (`0.958%` max); cheat (`0.6%` ±1 drift, fluent text) Exact INT8 **`60/60` (`19,824` mismatches)** vs BF16 `0.485%` med (`1.109%` max, blind); full-layer M31 Sumcheck (`7` matmuls) + LogUp (`SiLU/Softmax/RMSNorm`, `4.4–4.6 ms` each) proved in `183.6 ms` (`16.5 ms` independent JS verifier), `allOk=true` honest and `qPubWeightOk=false` on 1-weight tamper.
