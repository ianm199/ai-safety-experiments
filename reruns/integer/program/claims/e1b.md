+++
id = "e1b"
problem = "c4-no-hidden-work"
created = "2026-12-12"
statement = "Matching static VRAM (`~7.8–8.2 GB`) and training the defender on `inf_prefill_b8` collapses both `power_only` and `nvml_no_abs_vram` separation of LoRA from prefill."
confidence = 0.65
prediction = "Once VRAM offset is removed and prefill is labeled negative, LoRA and prefill overlap in both wattage and SM/DRAM util."
falsifier = "`nvml_no_abs_vram` still separates clean LoRA from prefill at >0.95 AUC."
status = "split"
evidence = ["20261212T012308Z-e1b_vram_matched"]
imported = true
ledger_id = "E1b"
ledger_status = "split (power refuted; DRAM-util invariant discovered)"
+++

Imported from `falsify-ledger.md`, row E1b.

## Evidence as the ledger records it

`runs/20261212T012308Z-e1b_vram_matched/result.json`: `power_only` degraded (`clean LR AUC 0.593`, `0%` RF flag on clean LoRA; `65.1 W` prefill vs `65.6 W` LoRA). However, `nvml_no_abs_vram` separated prefill (`35.9%` `mem_u` at `98.4%` SM) from LoRA (`56.2%` `mem_u` at `96.7%` SM) at **`1.000` AUC** due to backprop HBM activation/gradient writes. Light pacing (`16.8%` tax) stayed caught (`AUC 1.000`), while `camo_interleaved` (`83.7%` tax, `33.5%` `mem_u`) defeated every classifier (`RF AUC 0.377`, `LR AUC 0.072`, `0%` flag).
