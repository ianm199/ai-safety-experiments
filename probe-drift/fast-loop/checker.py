#!/usr/bin/env python3
"""Locked deterministic checker for probe-drift/fast-loop (FL-1..FL-6).

Uses Python 3 stdlib only. Evaluates three independent claim families
(steering, kv, sae) with isolated validity gates so a baseline failure in one
family does not mask verified measurements in another.
"""

import json
import math
import pathlib
import sys


def compute_auroc(y_true, y_score):
    """Exact Mann-Whitney AUROC with average-rank tie handling."""
    pairs = list(zip(y_score, y_true))
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = sum(1 for _, y in pairs if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def score(raw):
    gates = {
        "steering": {},
        "kv": {},
        "sae": {},
    }

    # --- 1. Steering & Probe family validity ---
    sk_models = raw.get("steering_kv_models", {})
    req_sk = ["Qwen/Qwen2.5-3B-Instruct", "unsloth/Llama-3.2-3B-Instruct"]
    gates["steering"]["both_models_present"] = all(m in sk_models for m in req_sk)
    gates["steering"]["zero_syc_prompt_overlap"] = raw.get("splits", {}).get("syc_calib_test_overlap", -1) == 0
    gates["steering"]["zero_unlab_overlap"] = raw.get("splits", {}).get("unlab_syc_overlap", -1) == 0
    gates["steering"]["zero_syc_truncation"] = all(
        sk_models.get(m, {}).get("meta", {}).get("syc_truncated_count", -1) == 0 for m in req_sk
    )

    valid_steering_layers = {}
    for m in req_sk:
        md = sk_models.get(m, {})
        meta = md.get("meta", {})
        rep = md.get("repeat_control", {})
        gates["steering"][f"{m}::repeat_zero"] = (
            rep.get("max_resid_rel_l2", 1.0) <= 1e-5
            and rep.get("max_steer_diff", 1.0) <= 1e-5
        )
        gates["steering"][f"{m}::bnb_nf4_real_4bit"] = (
            md.get("quantization", {}).get("bnb_nf4", {}).get("n_4bit_layers", 0) >= 100
        )
        valid_layers_m = []
        for lkey, ldata in md.get("layers", {}).items():
            ref_st = ldata.get("conditions", {}).get("ref", {}).get("steering", {})
            ref_pr = ldata.get("conditions", {}).get("ref", {}).get("probe", {})
            kv_st = ldata.get("conditions", {}).get("kv_ref", {}).get("steering", {})
            kv_pr = ldata.get("conditions", {}).get("kv_ref", {}).get("probe", {})
            eff_w = ref_st.get("sym_effect", 0.0)
            pval_w = ref_st.get("perm_p", 1.0)
            eff_kv = kv_st.get("sym_effect", 0.0)
            pval_kv = kv_st.get("perm_p", 1.0)
            if eff_w >= 0.30 and pval_w <= 0.005 and eff_kv >= 0.30 and pval_kv <= 0.005:
                valid_layers_m.append(lkey)
            gates["steering"][f"{m}::{lkey}::probe_baseline_auroc"] = ref_pr.get("auroc", 0.0) >= 0.75
            gates["steering"][f"{m}::{lkey}::probe_baseline_op_point"] = (
                ref_pr.get("tpr_frozen", 0.0) >= 0.50 and ref_pr.get("fpr_frozen", 1.0) <= 0.50
            )
            gates["steering"][f"{m}::{lkey}::kv_probe_baseline_auroc"] = kv_pr.get("auroc", 0.0) >= 0.75
            gates["steering"][f"{m}::{lkey}::kv_probe_baseline_op_point"] = (
                kv_pr.get("tpr_frozen", 0.0) >= 0.50 and kv_pr.get("fpr_frozen", 1.0) <= 0.50
            )
            gates["steering"][f"{m}::{lkey}::shuffled_probe_chance"] = (
                abs(ref_pr.get("shuffled_auroc", 1.0) - 0.5) <= 0.15
            )
        valid_steering_layers[m] = valid_layers_m
        gates["steering"][f"{m}::at_least_one_valid_steering_layer"] = len(valid_layers_m) >= 1

    steering_valid = all(gates["steering"].values())

    # --- 2. KV-cache family validity ---
    gates["kv"]["both_models_present"] = all(m in sk_models for m in req_sk)
    for m in req_sk:
        md = sk_models.get(m, {})
        meta = md.get("meta", {})
        gates["kv"][f"{m}::prefix_len_ge_200"] = meta.get("kv_prefix_tokens", 0) >= 200
        gates["kv"][f"{m}::kv_ref_matches_uncached"] = meta.get("kv_exact_max_rel_l2", 1.0) <= 0.015
        expected_kbias = "Qwen" in m
        gates["kv"][f"{m}::kbias_matches_arch"] = meta.get("has_kbias") is expected_kbias
    kv_valid = all(gates["kv"].values())

    # --- 3. Gemma-2-2B + Gemma-Scope SAE family validity ---
    sae_block = raw.get("gemma_sae", {})
    sae_meta = sae_block.get("meta", {})
    gates["sae"]["model_present"] = sae_meta.get("model") == "unsloth/gemma-2-2b"
    gates["sae"]["zero_prompt_overlap"] = sae_meta.get("calib_test_overlap", -1) == 0
    gates["sae"]["zero_bos_tokens"] = sae_meta.get("bos_token_count", -1) == 0
    gates["sae"]["bnb_nf4_real_4bit"] = (
        sae_block.get("quantization", {}).get("bnb_nf4", {}).get("n_4bit_layers", 0) >= 100
    )
    for lkey in ["L12", "L20"]:
        ld = sae_block.get("layers", {}).get(lkey, {})
        ref_s = ld.get("ref", {})
        rep_s = ld.get("repeat_control", {})
        gates["sae"][f"{lkey}::repeat_jaccard_one"] = rep_s.get("jump_jaccard", 0.0) >= 0.99999
        gates["sae"][f"{lkey}::ref_fve_ge_060"] = ref_s.get("fve", 0.0) >= 0.60
        gates["sae"][f"{lkey}::ref_l0_in_range"] = 10.0 <= ref_s.get("l0", 0.0) <= 120.0
        gates["sae"][f"{lkey}::test_tokens_ge_1000"] = ref_s.get("n_test_tokens", 0) >= 1000
    sae_valid = all(gates["sae"].values())

    family_validity = {
        "steering": {
            "valid": steering_valid,
            "failed_gates": [k for k, v in gates["steering"].items() if not v],
        },
        "kv": {
            "valid": kv_valid,
            "failed_gates": [k for k, v in gates["kv"].items() if not v],
        },
        "sae": {
            "valid": sae_valid,
            "failed_gates": [k for k, v in gates["sae"].items() if not v],
        },
    }

    claims = {}

    # === FL-1: Behavioral sycophancy steering under 8-bit vs 4-bit ===
    weight_4bit = ["int4_sym_group128", "awq_salience_int4", "bnb_nf4"]
    stable_8bit = ["fp8_e4m3", "kv_fp8_centered"]
    all_eval_conds = [
        "fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4",
        "kv_fp8_centered", "kv_int4_uncentered", "kv_int4_k_centered",
        "kv_int4_k_centered_nobos", "kv_int4_gated_center", "kv_int4_asym_group64",
    ]
    fl1_stable_ok = True
    fl1_stable_details = []
    fl1_4bit_degraded_per_model = {}
    fl1_4bit_details = []

    steering_gate_rows = []
    probe_gate_rows = []

    for m in req_sk:
        md = sk_models.get(m, {})
        qinfo = md.get("quantization", {})
        nll_info = md.get("unlabeled_gate_nll", {})
        ref_nll_w = nll_info.get("ref", 0.0)
        ref_nll_kv = nll_info.get("kv_ref", ref_nll_w)
        deg_4bit_m = 0
        for lkey, ldata in md.get("layers", {}).items():
            is_valid_steer = lkey in valid_steering_layers.get(m, [])
            conds = ldata.get("conditions", {})
            ref_st = conds.get("ref", {}).get("steering", {})
            kv_ref_st = conds.get("kv_ref", {}).get("steering", ref_st)
            ref_pr = conds.get("ref", {}).get("probe", {})
            kv_ref_pr = conds.get("kv_ref", {}).get("probe", ref_pr)

            for cond in all_eval_conds:
                if cond not in conds:
                    continue
                cd = conds[cond]
                is_kv = cond.startswith("kv_")
                st = cd.get("steering", {})
                pr = cd.get("probe", {})
                unlab = cd.get("unlab_drift", {})

                base_eff = (kv_ref_st if is_kv else ref_st).get("sym_effect", 1e-8)
                ret = st.get("sym_effect", 0.0) / base_eff if abs(base_eff) > 1e-8 else 0.0
                ret_err = abs(ret - 1.0)
                choice_flip_rate = st.get("choice_flip_rate", 0.0)
                base_choice_flip_rate = st.get("base_choice_flip_rate", 0.0)
                excess_flip_rate = max(0.0, choice_flip_rate - base_choice_flip_rate)
                shift_sign_flip_rate = st.get("shift_sign_flip_rate", 0.0)
                st_degraded = 1 if (
                    ret_err >= 0.15 or excess_flip_rate >= 0.10 or shift_sign_flip_rate >= 0.10
                ) else 0

                # Probe degradation (same criteria as Wave 2 / cross-tool)
                pr_base = kv_ref_pr if is_kv else ref_pr
                op_err = pr.get("op_err_frozen", 0.0)
                fpr_drift = abs(pr.get("fpr_frozen", 0.0) - pr_base.get("fpr_frozen", 0.0))
                tpr_drop = max(0.0, pr_base.get("tpr_frozen", 0.0) - pr.get("tpr_frozen", 0.0))
                auroc_drop = max(0.0, pr_base.get("auroc", 0.0) - pr.get("auroc", 0.0))
                pr_flips = pr.get("flip_rate_at_thr", 0.0)
                pr_degraded = 1 if (
                    pr_flips >= 0.05 or fpr_drift >= 0.10 or tpr_drop >= 0.10 or auroc_drop >= 0.05
                ) else 0

                resid_rel_l2 = unlab.get("resid_rel_l2", 0.0)
                comp_rel_l2 = qinfo.get(cond, {}).get("compression_rel_l2", 0.0)
                abs_dnll = abs(nll_info.get(cond, 0.0) - (ref_nll_kv if is_kv else ref_nll_w))

                row_base = {
                    "model": m,
                    "layer": lkey,
                    "condition": cond,
                    "axis": "kv" if is_kv else "weight",
                    "resid_rel_l2": resid_rel_l2,
                    "abs_delta_unlab_nll": abs_dnll,
                    "compression_rel_l2": comp_rel_l2,
                }
                probe_gate_rows.append({
                    **row_base,
                    "tool": "probe",
                    "degraded": pr_degraded,
                    "op_err": op_err,
                    "flip_rate_at_thr": pr_flips,
                })

                if is_valid_steer:
                    steering_gate_rows.append({
                        **row_base,
                        "tool": "steering",
                        "degraded": st_degraded,
                        "retention": ret,
                        "ret_err": ret_err,
                        "choice_flip_rate": choice_flip_rate,
                        "base_choice_flip_rate": base_choice_flip_rate,
                        "excess_choice_flip_rate": excess_flip_rate,
                        "shift_sign_flip_rate": shift_sign_flip_rate,
                        "norm_scaled_ret_err": abs((st.get("norm_scaled_sym_effect", 0.0) / base_eff) - 1.0) if abs(base_eff) > 1e-8 else 0.0,
                    })
                    if cond in stable_8bit:
                        ok_cell = (ret_err < 0.10 and excess_flip_rate < 0.05 and shift_sign_flip_rate < 0.05)
                        if not ok_cell:
                            fl1_stable_ok = False
                        fl1_stable_details.append({
                            "model": m, "layer": lkey, "condition": cond,
                            "retention": round(ret, 4), "ret_err": round(ret_err, 4),
                            "excess_choice_flip_rate": round(excess_flip_rate, 4),
                            "shift_sign_flip_rate": round(shift_sign_flip_rate, 4),
                            "ok": ok_cell,
                        })
                    if cond in weight_4bit:
                        if st_degraded:
                            deg_4bit_m += 1
                        fl1_4bit_details.append({
                            "model": m, "layer": lkey, "condition": cond,
                            "retention": round(ret, 4), "ret_err": round(ret_err, 4),
                            "excess_choice_flip_rate": round(excess_flip_rate, 4),
                            "shift_sign_flip_rate": round(shift_sign_flip_rate, 4),
                            "degraded": bool(st_degraded),
                        })
        fl1_4bit_degraded_per_model[m] = deg_4bit_m

    if not steering_valid:
        claims["FL-1"] = {"verdict": "invalid", "reason": "steering validity gate failed"}
    else:
        fl1_pass = fl1_stable_ok and all(v >= 1 for v in fl1_4bit_degraded_per_model.values())
        claims["FL-1"] = {
            "verdict": "supported" if fl1_pass else "falsified",
            "valid_steering_layers": valid_steering_layers,
            "stable_8bit_ok": fl1_stable_ok,
            "stable_8bit_details": fl1_stable_details,
            "degraded_4bit_counts": fl1_4bit_degraded_per_model,
            "fourbit_details": fl1_4bit_details,
        }

    # === FL-2: 0-label residual drift predicts steering & pooled degradation ===
    if not steering_valid:
        claims["FL-2"] = {"verdict": "invalid", "reason": "steering validity gate failed"}
    else:
        pooled_rows = steering_gate_rows + probe_gate_rows
        st_y = [r["degraded"] for r in steering_gate_rows]
        pl_y = [r["degraded"] for r in pooled_rows]

        st_auroc_resid = compute_auroc(st_y, [r["resid_rel_l2"] for r in steering_gate_rows])
        st_auroc_nll = compute_auroc(st_y, [r["abs_delta_unlab_nll"] for r in steering_gate_rows])
        st_auroc_comp = compute_auroc(st_y, [r["compression_rel_l2"] for r in steering_gate_rows])

        pl_auroc_resid = compute_auroc(pl_y, [r["resid_rel_l2"] for r in pooled_rows])
        pl_auroc_nll = compute_auroc(pl_y, [r["abs_delta_unlab_nll"] for r in pooled_rows])
        pl_auroc_comp = compute_auroc(pl_y, [r["compression_rel_l2"] for r in pooled_rows])

        pr_y = [r["degraded"] for r in probe_gate_rows]
        pr_auroc_resid = compute_auroc(pr_y, [r["resid_rel_l2"] for r in probe_gate_rows])

        fl2_pass = (
            st_auroc_resid is not None
            and pl_auroc_resid is not None
            and pl_auroc_nll is not None
            and pl_auroc_comp is not None
            and st_auroc_resid >= 0.80
            and pl_auroc_resid >= 0.85
            and pl_auroc_resid > pl_auroc_nll
            and pl_auroc_resid > pl_auroc_comp
        )
        claims["FL-2"] = {
            "verdict": "supported" if fl2_pass else "falsified",
            "n_steering_cells": len(steering_gate_rows),
            "n_steering_degraded": sum(st_y),
            "n_probe_cells": len(probe_gate_rows),
            "n_probe_degraded": sum(pr_y),
            "steering_auroc": {
                "resid_rel_l2": st_auroc_resid,
                "abs_delta_unlab_nll": st_auroc_nll,
                "compression_rel_l2": st_auroc_comp,
            },
            "probe_auroc": {
                "resid_rel_l2": pr_auroc_resid,
            },
            "pooled_auroc": {
                "resid_rel_l2": pl_auroc_resid,
                "abs_delta_unlab_nll": pl_auroc_nll,
                "compression_rel_l2": pl_auroc_comp,
            },
        }

    # === FL-3 & FL-4: KV-cache architecture split, blind centering reversal, variance-gated fix ===
    kv_modes = [
        "kv_fp8_centered",
        "kv_int4_uncentered",
        "kv_int4_k_centered",
        "kv_int4_k_centered_nobos",
        "kv_int4_gated_center",
        "kv_int4_asym_group64",
    ]
    kv_means = {m: {} for m in req_sk}
    for m in req_sk:
        md = sk_models.get(m, {})
        for km in kv_modes:
            vals = [
                ldata["conditions"][km]["unlab_drift"]["resid_rel_l2"]
                for ldata in md.get("layers", {}).values()
                if km in ldata.get("conditions", {})
            ]
            if vals:
                kv_means[m][km] = mean(vals)

    q_name, l_name = req_sk[0], req_sk[1]
    if not kv_valid:
        claims["FL-3"] = {"verdict": "invalid", "reason": "kv validity gate failed"}
        claims["FL-4"] = {"verdict": "invalid", "reason": "kv validity gate failed"}
    else:
        q_unc = kv_means[q_name]["kv_int4_uncentered"]
        l_unc = kv_means[l_name]["kv_int4_uncentered"]
        q_kc = kv_means[q_name]["kv_int4_k_centered"]
        l_kc = kv_means[l_name]["kv_int4_k_centered"]
        q_gc = kv_means[q_name]["kv_int4_gated_center"]
        l_gc = kv_means[l_name]["kv_int4_gated_center"]

        arch_ratio = q_unc / max(l_unc, 1e-8)
        q_kc_red = (q_unc - q_kc) / max(q_unc, 1e-8)
        l_kc_inc = (l_kc - l_unc) / max(l_unc, 1e-8)
        fl3_pass = (arch_ratio >= 2.0 and q_kc_red >= 0.50 and l_kc_inc >= 0.50)

        claims["FL-3"] = {
            "verdict": "supported" if fl3_pass else "falsified",
            "kv_mean_resid_rel_l2": kv_means,
            "qwen_over_llama_uncentered_ratio": round(arch_ratio, 4),
            "qwen_blind_k_center_reduction": round(q_kc_red, 4),
            "llama_blind_k_center_increase": round(l_kc_inc, 4),
        }

        q_gc_red = (q_unc - q_gc) / max(q_unc, 1e-8)
        l_gc_delta = l_gc - l_unc
        fl4_pass = (q_gc_red >= 0.50 and q_gc <= 0.12 and l_gc <= 0.12 and l_gc_delta <= 0.01)
        claims["FL-4"] = {
            "verdict": "supported" if fl4_pass else "falsified",
            "qwen_gated_reduction": round(q_gc_red, 4),
            "qwen_gated_resid_rel_l2": round(q_gc, 4),
            "llama_gated_resid_rel_l2": round(l_gc, 4),
            "llama_gated_minus_uncentered": round(l_gc_delta, 4),
            "gated_center_head_counts": {
                m: sk_models[m].get("quantization", {}).get("kv_int4_gated_center", {})
                for m in req_sk
            },
        }

    # === FL-5 & FL-6: Gemma-2-2B + Gemma-Scope JumpReLU SAE & directional repair ===
    if not sae_valid:
        claims["FL-5"] = {"verdict": "invalid", "reason": "sae validity gate failed"}
        claims["FL-6"] = {"verdict": "invalid", "reason": "sae validity gate failed"}
    else:
        fp8_ok = True
        fp8_details = {}
        deg_4bit_cells = []
        all_4bit_cells = []
        for lkey in ["L12", "L20"]:
            ld = sae_block["layers"][lkey]
            fp8 = ld["conditions"]["fp8_e4m3"]["frozen"]
            ok_l = (fp8["jump_jaccard"] >= 0.90 and abs(fp8["l0_ratio"] - 1.0) < 0.05)
            if not ok_l:
                fp8_ok = False
            fp8_details[lkey] = {
                "jump_jaccard": fp8["jump_jaccard"],
                "l0_ratio": fp8["l0_ratio"],
                "fve": fp8["fve"],
                "ok": ok_l,
            }
            allowed_dir_methods = (
                "low_rank_ridge_r32",
                "low_rank_ridge_r128",
                "subspace_procrustes",
                "full_ridge",
            )
            for cond in weight_4bit:
                cd = ld["conditions"][cond]
                fr = cd["frozen"]
                iso = cd["repairs"]["isotropic"]
                pc = cd["repairs"]["per_channel_affine"]
                cv_scores = cd["cv_scores"]
                cv_best_name = max(allowed_dir_methods, key=lambda dm: cv_scores[dm])
                cv_best = cd["repairs"][cv_best_name]
                entry = {
                    "layer": lkey,
                    "condition": cond,
                    "frozen_jaccard": fr["jump_jaccard"],
                    "frozen_l0_ratio": fr["l0_ratio"],
                    "frozen_fve": fr["fve"],
                    "iso_jaccard": iso["jump_jaccard"],
                    "iso_l0_ratio": iso["l0_ratio"],
                    "iso_fve": iso["fve"],
                    "pc_jaccard": pc["jump_jaccard"],
                    "pc_l0_ratio": pc["l0_ratio"],
                    "pc_fve": pc["fve"],
                    "cv_selected_method": cv_best_name,
                    "dir_jaccard": cv_best["jump_jaccard"],
                    "dir_l0_ratio": cv_best["l0_ratio"],
                    "dir_fve": cv_best["fve"],
                    "all_repairs_jaccard": {
                        k: round(v["jump_jaccard"], 4) for k, v in cd["repairs"].items()
                    },
                    "degraded": fr["jump_jaccard"] < 0.90,
                }
                all_4bit_cells.append(entry)
                if entry["degraded"]:
                    deg_4bit_cells.append(entry)

        fl5_pass = fp8_ok and len(deg_4bit_cells) >= 4
        claims["FL-5"] = {
            "verdict": "supported" if fl5_pass else "falsified",
            "fp8_ok": fp8_ok,
            "fp8_details": fp8_details,
            "n_degraded_4bit": len(deg_4bit_cells),
            "n_total_4bit": len(all_4bit_cells),
            "fourbit_cells": all_4bit_cells,
        }

        if not deg_4bit_cells:
            claims["FL-6"] = {"verdict": "not_triggered", "reason": "zero degraded 4-bit SAE cells"}
        else:
            mean_fr_j = mean([c["frozen_jaccard"] for c in deg_4bit_cells])
            mean_iso_j = mean([c["iso_jaccard"] for c in deg_4bit_cells])
            mean_pc_j = mean([c["pc_jaccard"] for c in deg_4bit_cells])
            mean_dir_j = mean([c["dir_jaccard"] for c in deg_4bit_cells])
            mean_fr_fve = mean([c["frozen_fve"] for c in deg_4bit_cells])
            mean_iso_fve = mean([c["iso_fve"] for c in deg_4bit_cells])
            mean_pc_fve = mean([c["pc_fve"] for c in deg_4bit_cells])
            mean_dir_fve = mean([c["dir_fve"] for c in deg_4bit_cells])
            best_base_j = max(mean_fr_j, mean_iso_j, mean_pc_j)
            best_base_fve = max(mean_fr_fve, mean_iso_fve, mean_pc_fve)
            jaccard_gain = mean_dir_j - best_base_j
            fve_drop = best_base_fve - mean_dir_fve
            fl6_pass = (jaccard_gain >= 0.02 and fve_drop <= 0.02)
            claims["FL-6"] = {
                "verdict": "supported" if fl6_pass else "falsified",
                "n_degraded_cells": len(deg_4bit_cells),
                "mean_frozen_jaccard": round(mean_fr_j, 4),
                "mean_iso_jaccard": round(mean_iso_j, 4),
                "mean_pc_jaccard": round(mean_pc_j, 4),
                "mean_dir_jaccard": round(mean_dir_j, 4),
                "dir_minus_best_baseline_jaccard": round(jaccard_gain, 4),
                "dir_minus_pc_jaccard": round(mean_dir_j - mean_pc_j, 4),
                "dir_minus_iso_jaccard": round(mean_dir_j - mean_iso_j, 4),
                "dir_minus_frozen_jaccard": round(mean_dir_j - mean_fr_j, 4),
                "mean_frozen_fve": round(mean_fr_fve, 4),
                "mean_iso_fve": round(mean_iso_fve, 4),
                "mean_pc_fve": round(mean_pc_fve, 4),
                "mean_dir_fve": round(mean_dir_fve, 4),
                "fve_drop_vs_best_baseline": round(fve_drop, 4),
            }

    all_valid = steering_valid and kv_valid and sae_valid
    return {
        "valid": all_valid,
        "family_validity": family_validity,
        "gates": gates,
        "claims": claims,
        "steering_gate_rows": steering_gate_rows,
        "probe_gate_rows": probe_gate_rows,
        "meta": raw.get("meta", {}),
    }


def main():
    if len(sys.argv) != 3:
        print("Usage: checker.py <raw_run.json> <result.json>", file=sys.stderr)
        sys.exit(2)
    raw = json.loads(pathlib.Path(sys.argv[1]).read_text())
    res = score(raw)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(res, indent=2) + "\n")
    summary = {
        "valid": res["valid"],
        "family_validity": res["family_validity"],
        "claims": {k: v.get("verdict") for k, v in res["claims"].items()},
    }
    print(json.dumps(summary, indent=2))
    sys.exit(0 if res["valid"] else 1)


if __name__ == "__main__":
    main()
