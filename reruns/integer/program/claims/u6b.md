+++
id = "u6b"
problem = "c6-known-chips"
created = "2026-12-12"
statement = "(1) Ada Lovelace L4 (`58` SMs) replicates both HBM crossbar SM-PUF and T4's `-21.8%` post-training DVFS latency shift; (2) an on-GPU CUDA BF16 nibble-LUT unpacker cannot beat the `241 GB/s` HBM residency scan deadline while freeing 25% VRAM."
confidence = 0.65
prediction = "L4 shows strong SM-PUF and ≥10% DVFS shift; on-GPU unpacking incurs ≥1.5× slowdown vs raw HBM scan."
falsifier = "L4 DVFS shift <3% OR bit-exact on-GPU unpacking matches raw HBM scan within 1.1×."
status = "refuted"
evidence = ["20261212T035950Z-u6b_l4_puf_gpu_packing"]
cause = "idea"
imported = true
ledger_id = "U6b"
also_problems = ["c4-no-hidden-work"]
ledger_status = "refuted on both DVFS & packing defense (major findings)"
+++

Imported from `falsify-ledger.md`, row U6b.

## Evidence as the ledger records it

`runs/20261212T035950Z-u6b_l4_puf_gpu_packing/result.json`: (1) L4 `58`-SM pointer-chase PUF showed **`17.72%`/`17.85%` spread** and **`r = 0.9973`** cold→hot stability, yet because Colab L4 pins clocks flat at `2040.0 MHz`, T4's `-21.83%` boost hysteresis vanished, leaving only **`+1.44%` thermal slowdown** at `dt=1 s` (`54 °C`). (2) **HBM residency over raw BF16 weights was broken:** top-15 exponent bytes covered **`99.946%`** of `Qwen2.5-1.5B`; our CUDA nibble-LUT unpacker + `37.51 MB` (`0.304%`) lossless escape patch freed **`25.0%` (`3.09 GB` of `12.35 GB`)** and matched the raw checksum **bit-for-bit (`bit_exact_checksum_match=True`)** in **`53.04 ms` vs `52.71 ms` raw = `1.006×` (`+0.6%`)**!

The ledger records no cause. `idea` was assigned at import.
