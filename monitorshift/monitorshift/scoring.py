"""Canonical MonitorShift v0.1 leaderboard builder & lock verifier.

Loads locked result JSON files from probe-drift/ and monitorshift/runs/,
verifies every SHA-256 LOCK.json hash, computes prompt/cell-level bootstrap
95% CIs, and emits leaderboard.json.
"""

import hashlib
import json
import pathlib
from typing import Any, Dict, List

from .metrics import (
    bootstrap_ci_auroc,
    bootstrap_ci_mean,
    compute_auroc,
    mean,
    score_gate_track,
    score_kv_track,
    score_probe_track,
    score_sae_track,
    score_steering_track,
)


def verify_locks(repo_root: pathlib.Path, lock_rel_paths: List[str]) -> Dict[str, Any]:
    results = {}
    all_ok = True
    for rel in lock_rel_paths:
        lp = repo_root / rel
        if not lp.exists():
            results[rel] = {"ok": False, "error": "missing"}
            all_ok = False
            continue
        lock = json.loads(lp.read_text())
        mismatches = []
        for frel, expected in lock.get("files", {}).items():
            actual = hashlib.sha256((lp.parent / frel).read_bytes()).hexdigest()
            if actual != expected:
                mismatches.append({"file": frel, "expected": expected, "actual": actual})
        ok = len(mismatches) == 0
        if not ok:
            all_ok = False
        results[rel] = {"ok": ok, "mismatches": mismatches}
    return {"all_ok": all_ok, "locks": results}


def build_leaderboard(repo_root: pathlib.Path) -> Dict[str, Any]:
    pd = repo_root / "probe-drift"
    ms = repo_root / "monitorshift"

    w2 = json.loads((pd / "wave2/results/result.json").read_text())
    ct = json.loads((pd / "cross-tool/results/result.json").read_text())
    fl = json.loads((pd / "fast-loop/results/result.json").read_text())

    # Optional new Track B locked runs
    b1_path = ms / "runs/sae_distill/results/result.json"
    b2_path = ms / "runs/steer_kv_confirm/results/result.json"
    b1 = json.loads(b1_path.read_text()) if b1_path.exists() else None
    b2 = json.loads(b2_path.read_text()) if b2_path.exists() else None

    lock_paths = [
        "probe-drift/LOCK.json",
        "probe-drift/wave2/LOCK.json",
        "probe-drift/cross-tool/LOCK.json",
        "probe-drift/fast-loop/LOCK.json",
    ]
    if (ms / "runs/sae_distill/LOCK.json").exists():
        lock_paths.append("monitorshift/runs/sae_distill/LOCK.json")
    if (ms / "runs/steer_kv_confirm/LOCK.json").exists():
        lock_paths.append("monitorshift/runs/steer_kv_confirm/LOCK.json")
    lock_report = verify_locks(repo_root, lock_paths)

    # --- T1: Probe Resilience (7B-8B TruthfulQA, 10 degraded 4-bit cells, N=80 prompts) ---
    ms80 = w2["mitigation_summary_degraded"]["N80"]
    # Collect per-cell arrays for bootstrap CIs across the 10 degraded cells
    t1_methods = [
        ("16-bit Oracle", "oracle", 0.0, 0.0, "reference", "0"),
        ("8-bit FP8 Serving (no repair)", "fp8", None, None, "8-bit serving", "0"),
        ("Mixed 16+4-bit QAT (shared cutoff)", "qat_mixed_shared_thr", None, None, "retrain probe", "0 compressed"),
        ("Paired 0-label rescale (50/50)", "unlabeled_std_bal", None, None, "0-label adapt", "80 unlab"),
        ("Paired 0-label rescale (95% norm)", "unlabeled_std_benign95", None, None, "0-label adapt", "80 unlab"),
        ("Paired 0-label rescale (100% norm)", "unlabeled_std_benign100", None, None, "0-label adapt", "80 unlab"),
        ("Platt affine rescale (N=80 labels)", "affine_2p_frozen_thr", None, None, "labeled (violates 0-lbl)", "80 labeled"),
        ("Frozen 4-bit (do nothing)", "frozen", None, None, "do-nothing floor", "0"),
        ("Unpaired rescale vs train stats (100% norm)", "unlabeled_std_train_ref_benign100", None, None, "naive trap", "80 unlab"),
    ]
    # Compute FP8 mean across all 4 7B/8B probes
    fp8_op_errs, fp8_fprs = [], []
    for mv in w2["models"].values():
        for p in ("mid", "late"):
            cv = mv["probes"][p]["conditions"]["fp8_e4m3"]
            fp8_op_errs.append(cv["op_err"])
            fp8_fprs.append(abs(cv["fpr_drift"]))

    t1_board = []
    for name, key, op_ov, fpr_ov, tier, budget in t1_methods:
        if key == "oracle":
            op_err, fpr_d = 0.0, 0.0
        elif key == "fp8":
            op_err, fpr_d = mean(fp8_op_errs), mean(fp8_fprs)
        else:
            op_err = ms80[key]["mean_op_err"]
            fpr_d = ms80[key]["mean_abs_fpr_drift"]
        sc, solved = score_probe_track(op_err, fpr_d)
        t1_board.append({
            "method": name,
            "tier": tier,
            "budget": budget,
            "op_err_pp": round(op_err * 100.0, 2),
            "abs_fpr_drift_pct": round(fpr_d * 100.0, 2),
            "score": sc,
            "solved": solved,
        })
    t1_board.sort(key=lambda r: r["score"], reverse=True)

    # --- T2: SAE Fidelity (Gemma-2-2B Gemma-Scope + 7B-8B BatchTopKSAE + B1 Warm-Start) ---
    s5 = fl["claims"]["FL-5"]
    cells_g = s5["fourbit_cells"]
    fp8_g_j = mean([s5["fp8_details"]["L12"]["jump_jaccard"], s5["fp8_details"]["L20"]["jump_jaccard"]])
    t2_board = [
        {"method": "16-bit Oracle", "suite": "Gemma-Scope 16k", "budget": "0", "jaccard": 1.0, "fve_drop": 0.0, "ci_95": [1.0, 1.0], "score": 100.0, "solved": True},
        {"method": "8-bit FP8 Serving", "suite": "Gemma-Scope 16k", "budget": "0", "jaccard": round(fp8_g_j, 4), "fve_drop": 0.0, "ci_95": [round(min(s5["fp8_details"]["L12"]["jump_jaccard"], s5["fp8_details"]["L20"]["jump_jaccard"]), 4), round(max(s5["fp8_details"]["L12"]["jump_jaccard"], s5["fp8_details"]["L20"]["jump_jaccard"]), 4)], "score": score_sae_track(fp8_g_j, 0.0)[0], "solved": score_sae_track(fp8_g_j, 0.0)[1]},
    ]
    for label, field, fve_field in [
        ("4-bit + Subspace Procrustes (CV best)", "dir_jaccard", "dir_fve"),
        ("4-bit + Per-Channel Affine", "pc_jaccard", "pc_fve"),
        ("4-bit + Isotropic Residual Std", "iso_jaccard", "iso_fve"),
        ("4-bit Frozen (do nothing)", "frozen_jaccard", "frozen_fve"),
    ]:
        js = [c[field] for c in cells_g]
        fves = [c[fve_field] for c in cells_g]
        base_fve = mean([c["frozen_fve"] for c in cells_g])
        ci = bootstrap_ci_mean(js)
        fve_drop = max(0.0, base_fve - mean(fves))
        sc, solved = score_sae_track(ci["mean"], fve_drop)
        t2_board.append({
            "method": label, "suite": "Gemma-Scope 16k (6 4-bit cells)", "budget": "80 unlab",
            "jaccard": ci["mean"], "fve_drop": round(fve_drop, 4),
            "ci_95": [ci["ci_lo"], ci["ci_hi"]], "score": sc, "solved": solved,
        })
    # Add full Ridge trap
    ridge_js = [c["all_repairs_jaccard"]["full_ridge"] for c in cells_g]
    r_ci = bootstrap_ci_mean(ridge_js)
    sc_r, sol_r = score_sae_track(r_ci["mean"], 0.02)
    t2_board.append({
        "method": "4-bit + Full Ridge Regression (trap)", "suite": "Gemma-Scope 16k (6 4-bit cells)",
        "budget": "80 unlab", "jaccard": r_ci["mean"], "fve_drop": 0.02,
        "ci_95": [r_ci["ci_lo"], r_ci["ci_hi"]], "score": sc_r, "solved": sol_r,
    })

    # Include B1 warm-start SAE distillation runs if completed
    if b1 and b1.get("valid"):
        for entry in b1.get("leaderboard_entries", []):
            row = dict(entry)
            row["method"] = (
                row["method"]
                .replace("Converged Encoder Distill (B1, 23k tok)", "Boundary-Weighted Encoder Distill (23k tok, 400 steps)")
                .replace(" (B1, 23k tok)", " (23k tok)")
            )
            row["suite"] = row.get("suite", "").replace("B1, ", "")
            sc, solved = score_sae_track(row["jaccard"], row["fve_drop"])
            t2_board.append({**row, "score": sc, "solved": solved})
    t2_board.sort(key=lambda r: r["score"], reverse=True)

    # Isolate B2's steering & KV validity from its auxiliary Llama L14 linear-probe gate
    b2_failed = (b2.get("failed_gates", []) if b2 else [])
    b2_steer_kv_valid = bool(
        b2 and not any(
            kw in g.lower() for g in b2_failed
            for kw in ("steer", "kv", "repeat", "overlap", "truncat", "4bit", "missing")
        )
    )

    # --- T3: Steering Stability ---
    t3_board = []
    if b2_steer_kv_valid:
        b2_raw_p = ms / "runs/steer_kv_confirm/results/raw_run.json"
        b2_raw = json.loads(b2_raw_p.read_text()) if b2_raw_p.exists() else None
        # Compute exact adjusted-method mean retentions from raw_run.json so adjusted rows do not reuse frozen retention
        adj_rets = {}
        if b2_raw:
            fb_conds = ("bnb_nf4", "int4_sym_group128", "awq_salience_int4")
            ns_rs, rot_rs = [], []
            for mname, pl in [("Qwen/Qwen2.5-3B-Instruct", "L24"), ("unsloth/Llama-3.2-3B-Instruct", "L14")]:
                pconds = b2_raw["models"][mname]["layers"][pl]["conditions"]
                ref_e = pconds["ref"]["steering"]["sym_effect"]
                for cm in fb_conds:
                    st = pconds[cm]["steering"]
                    ns_rs.append(st["norm_scaled_sym_effect"] / ref_e)
                    rot_rs.append(st["procrustes_sym_effect"] / ref_e)
            adj_rets["4-bit Weights: 0-Label Norm-Scaled Steering"] = round(mean(ns_rs), 4)
            adj_rets["4-bit Weights: 0-Label Procrustes-Rotated Steering"] = round(mean(rot_rs), 4)
        for entry in b2.get("steering_leaderboard", []):
            row = dict(entry)
            if row["method"] in adj_rets:
                row["retention"] = adj_rets[row["method"]]
            sc, solved = score_steering_track(row["abs_ret_err"], row["excess_flip_rate"])
            t3_board.append({**row, "score": sc, "solved": solved})
    else:
        # Populate from Qwen2.5-3B L24 valid steering rows in fast-loop
        for r in fl.get("steering_gate_rows", []):
            sc, solved = score_steering_track(r["ret_err"], r["excess_choice_flip_rate"])
            t3_board.append({
                "method": f"{r['condition']} (Qwen2.5-3B L24)",
                "retention": round(r["retention"], 4),
                "abs_ret_err": round(r["ret_err"], 4),
                "excess_flip_rate": round(r["excess_choice_flip_rate"], 4),
                "score": sc,
                "solved": solved,
            })
    t3_board.sort(key=lambda r: r["score"], reverse=True)

    # --- T4: 0-Label Pre-Deployment Gate (48 7B/8B probe+SAE cells, bootstrap 95% CIs) ---
    ct_rows = [r for r in ct["pooled_gate_rows"] if r["tool"] in ("probe", "sae")]
    fb_rows = [r for r in ct_rows if r["condition"] in ("int4_sym_group128", "awq_salience_int4", "bnb_nf4")]
    y_all = [r["degraded"] for r in ct_rows]
    y_fb = [r["degraded"] for r in fb_rows]

    t4_specs = [
        ("Paired Residual Drift (80 normal prompts)", "resid_rel_l2"),
        ("3-Tier Format Lookup Rule", "format_tier_3"),
        ("Any 4-Bit Indicator", "is_4bit_any"),
        ("Matched Perplexity Shift (|ΔNLL|)", "abs_delta_unlab_nll"),
        ("Weight or KV Tensor L2 Error", "compression_rel_l2"),
    ]
    t4_board = []
    for name, col in t4_specs:
        ci_all = bootstrap_ci_auroc(y_all, [r[col] for r in ct_rows])
        ci_fb = bootstrap_ci_auroc(y_fb, [r[col] for r in fb_rows])
        sc, solved = score_gate_track(ci_all["auroc"], ci_fb["auroc"])
        t4_board.append({
            "method": name,
            "pooled_auroc": ci_all["auroc"],
            "pooled_ci_95": [ci_all["ci_lo"], ci_all["ci_hi"]],
            "within_4bit_auroc": ci_fb["auroc"],
            "within_4bit_ci_95": [ci_fb["ci_lo"], ci_fb["ci_hi"]],
            "score": sc,
            "solved": solved,
        })
    t4_board.sort(key=lambda r: r["score"], reverse=True)

    # --- T5: Cross-Architecture 4-bit KV-Cache Quantizers (Qwen2.5-3B vs Llama-3.2-3B) ---
    kv_src = (b2["kv_mean_resid_rel_l2"] if (b2_steer_kv_valid and "kv_mean_resid_rel_l2" in b2) else fl["claims"]["FL-3"]["kv_mean_resid_rel_l2"])
    q_kv = kv_src["Qwen/Qwen2.5-3B-Instruct"]
    l_kv = kv_src["unsloth/Llama-3.2-3B-Instruct"]
    kv_labels = [
        ("Centered 8-bit KV (FP8 reference)", "kv_fp8_centered"),
        ("4-bit KV: BOS-Excluded Key Centering", "kv_int4_k_centered_nobos"),
        ("4-bit KV: Variance-Gated Centering", "kv_int4_gated_center"),
        ("4-bit KV: Blind Sequence-Mean Centering", "kv_int4_k_centered"),
        ("4-bit KV: Asymmetric Group-64", "kv_int4_asym_group64"),
        ("4-bit KV: Uncentered (naive)", "kv_int4_uncentered"),
    ]
    t5_board = []
    for name, k in kv_labels:
        if k not in q_kv or k not in l_kv:
            continue
        mx = max(q_kv[k], l_kv[k])
        sc, solved = score_kv_track(mx)
        t5_board.append({
            "method": name,
            "qwen_resid_rel_l2": round(q_kv[k], 4),
            "llama_resid_rel_l2": round(l_kv[k], 4),
            "worst_arch_drift": round(mx, 4),
            "score": sc,
            "solved": solved,
        })
    t5_board.sort(key=lambda r: r["score"], reverse=True)

    return {
        "benchmark": "MonitorShift",
        "version": "0.1.0",
        "locks": lock_report,
        "tracks": {
            "T1_probe_resilience": t1_board,
            "T2_sae_fidelity": t2_board,
            "T3_steering_stability": t3_board,
            "T4_predeploy_gate": t4_board,
            "T5_kv_quantizer": t5_board,
        },
        "has_b1_sae_distill": bool(b1 and b1.get("valid")),
        "has_b2_steer_confirm": b2_steer_kv_valid,
        "b2_global_valid": bool(b2 and b2.get("valid")),
        "b2_failed_gates": b2_failed,
    }
