+++
id = "arena-2"
problem = "c4-no-hidden-work"
created = "2026-12-12"
statement = "Unchained BF16 compute sponges (`2%` Freivalds) resist precision shortcuts and caching; Blue v2 sequentially chained Exact INT8 sponge (`0`-tolerance) blocks all shortcuts and holds covert LoRA `<10%`."
confidence = 0.7
prediction = "Red cache/precision shortcuts fail or get caught; Blue v2 crushes covert LoRA `<10%`."
falsifier = "Red bypasses Blue v1 BF16 sponge at `>20%` covert speed OR bypasses Blue v2 Exact INT8 sponge."
status = "split"
evidence = ["20261212T145826Z-arena2_sponge_ctf"]
imported = true
ledger_id = "Arena 2"
ledger_status = "split (Blue v1 broken by cache & INT8; Blue v2 held at 6.5%)"
+++

Imported from `falsify-ledger.md`, row Arena 2.

## Evidence as the ledger records it

`runs/20261212T145826Z-arena2_sponge_ctf/result.json`: Against Blue v1 (`BF16`, `2%` Freivalds), Red cache replay (`0.007 ms`, `0.316%` rel) bypassed completely and restored covert LoRA `8.1% → 35.3%`; Red INT8 shortcut (`1.824%` rel) passed `2%` Freivalds (`24.1%` covert); Red FP8 (`0.966 ms`, `1.85×` faster) failed Freivalds (`3.74%`). **Blue v2** (chained Exact INT8 `torch._int_mm`, `exact_max_diff = 0`) cut covert LoRA to **`6.5%`** and caught BF16 approx (`diff = 1,883,194`).
