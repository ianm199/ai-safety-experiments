#!/usr/bin/env python3
"""
Captures one complete, authentic, 100% live L4 GPU demo session covering:
  - GPU boot telemetry + Qwen2.5-1.5B-Instruct Exact-INT8 public weight commitment
  - Scenario 1: Honest Provider (/v1/chat/completions -> unannounced /v1/audit/prove -> ACCEPTED)
  - Scenario 2: Cheat 1 Silent INT4 Layer 5 (spoofed digest header -> REJECTED at L5:gate_proj)
  - Scenario 3: Cheat 2 Deep 1-Bit Tamper Layer 17 (spoofed digest header -> REJECTED at L17:down_proj)
  - Scenario 4: Cheat 3 Last-Token Output Forgery (honest weights -> REJECTED at 151,936-vocab argmax_violation)

All 4 scenarios run live on the NVIDIA L4 via DemoState (exact same engine, prover & zero-trust verifier),
recording every real latency, real per-layer verification trace, real proof SHA-256 & byte size, and GPU telemetry!
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poi.demo_daemon import DemoState, gpu_telemetry

PROMPT = "Explain in two sentences why public-weight proof of inference is 100x cheaper than ZKML:"


def main():
    state = DemoState("Qwen/Qwen2.5-1.5B-Instruct")
    status = {
        "ready": True,
        "model_id": state.model_id,
        "model_digest": state.honest_digest,
        "n_layers": state.model.n_layers,
        "projections": state.model.n_layers * 7 + 1,
        "vocab_size": state.model.vocab_size,
        "load_s": state.load_s,
        "gpu": gpu_telemetry(),
    }

    scenarios = {}
    for mode in ("honest", "cheat_int4_l5", "cheat_1bit_l17", "cheat_last_token"):
        print(f"[LIVE DEMO SESSION] Running mode={mode} on real NVIDIA L4...", flush=True)
        chat_res = state.chat(PROMPT, max_tokens=24, mode=mode)
        audit_res = state.audit(chat_res["request_id"])
        v = audit_res["verdict"]
        print(
            f"  -> req={chat_res['request_id']} decode={chat_res['decode_ms']}ms diff={chat_res['kv_vs_prefill_diff']} | "
            f"prove={audit_res['prove_stats']['total_prove_ms']}ms proof={v['proof_kb']}KB | "
            f"accepted={v['accepted']} failed={v['failed_check']}",
            flush=True,
        )
        scenarios[mode] = {"chat": chat_res, "audit": audit_res}

    assert scenarios["honest"]["audit"]["verdict"]["accepted"] is True
    assert scenarios["cheat_int4_l5"]["audit"]["verdict"]["accepted"] is False
    assert scenarios["cheat_1bit_l17"]["audit"]["verdict"]["accepted"] is False
    assert scenarios["cheat_last_token"]["audit"]["verdict"]["accepted"] is False
    assert "argmax_violation" in scenarios["cheat_last_token"]["audit"]["verdict"]["failed_check"]

    out = {"prompt": PROMPT, "status": status, "scenarios": scenarios}
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("LIVE_DEMO_SESSION_DONE", flush=True)


if __name__ == "__main__":
    main()
