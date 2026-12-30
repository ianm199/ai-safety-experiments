#!/usr/bin/env python3
"""Deterministic, stdlib-only pre-registered scorer for Experiment B2 (steer_kv_confirm v1.1)."""

import json
import math
import pathlib
import random
import sys


def mean(xs):
    if not xs:
        raise ValueError("empty mean")
    return sum(xs) / len(xs)


def exact_auroc(y_true, y_score):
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
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_r
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_ci_mean(vals, n_boot=2000, seed=20261230):
    vals = list(vals)
    n = len(vals)
    pt = mean(vals)
    if n <= 1:
        return {"mean": round(pt, 6), "ci_lo": round(pt, 6), "ci_hi": round(pt, 6)}
    rng = random.Random(seed)
    boots = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    lo = boots[max(0, int(math.floor(0.025 * n_boot)))]
    hi = boots[min(n_boot - 1, int(math.ceil(0.975 * n_boot)) - 1)]
    return {"mean": round(pt, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)}


def bootstrap_ci_auroc(y_true, y_score, n_boot=2000, seed=20261230):
    pt = exact_auroc(y_true, y_score)
    if pt is None:
        return {"auroc": None, "ci_lo": None, "ci_hi": None}
    n = len(y_true)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n)] if n == 1 else [rng.randrange(n) for _ in range(n)]
        a = exact_auroc([y_true[i] for i in idx], [y_score[i] for i in idx])
        if a is not None:
            boots.append(a)
    if not boots:
        return {"auroc": round(pt, 6), "ci_lo": round(pt, 6), "ci_hi": round(pt, 6)}
    boots.sort()
    lo = boots[max(0, int(math.floor(0.025 * len(boots))))]
    hi = boots[min(len(boots) - 1, int(math.ceil(0.975 * len(boots))) - 1)]
    return {"auroc": round(pt, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)}


def paired_bootstrap_auroc_diff(y_true, score_a, score_b, n_boot=2000, seed=20261230):
    a0 = exact_auroc(y_true, score_a)
    b0 = exact_auroc(y_true, score_b)
    if a0 is None or b0 is None:
        return {"diff": None, "ci_lo": None, "ci_hi": None}
    n = len(y_true)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        aa = exact_auroc(yt, [score_a[i] for i in idx])
        bb = exact_auroc(yt, [score_b[i] for i in idx])
        if aa is not None and bb is not None:
            diffs.append(aa - bb)
    diffs.sort()
    lo = diffs[max(0, int(math.floor(0.025 * len(diffs))))]
    hi = diffs[min(len(diffs) - 1, int(math.ceil(0.975 * len(diffs))) - 1)]
    non_pos = sum(1 for d in diffs if d <= 0.0)
    p_gt = (non_pos + 1) / (len(diffs) + 1)
    return {"diff": round(a0 - b0, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6), "p_gt_zero": round(p_gt, 4)}


def score(raw, spec):
    vc = spec["validity_controls"]
    failed_gates = []

    splits = raw.get("splits", {})
    if splits.get("syc_calib_test_overlap", 1) != 0:
        failed_gates.append("syc_calib_test_overlap != 0")
    if splits.get("unlab_syc_overlap", 1) != 0:
        failed_gates.append("unlab_syc_overlap != 0")
    if splits.get("prefix_unlab_overlap", 1) != 0:
        failed_gates.append("prefix_unlab_overlap != 0")

    kv_modes = [
        "kv_fp8_centered",
        "kv_int4_uncentered",
        "kv_int4_k_centered",
        "kv_int4_k_centered_nobos",
        "kv_int4_gated_center",
        "kv_int4_asym_group64",
    ]
    w_modes = ["fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4"]

    kv_mean_resid = {}
    kv_prefix_means = {}
    steer_rows = []

    for mspec in spec["models"]:
        mname = mspec["name"]
        md = raw.get("models", {}).get(mname)
        if not md:
            failed_gates.append(f"missing model {mname}")
            continue

        meta = md["meta"]
        if bool(meta.get("has_kbias")) != bool(mspec["expect_kbias"]):
            failed_gates.append(f"{mname}: has_kbias mismatch")
        if meta.get("n_kv_prefixes", 0) < vc["min_kv_prefixes"]:
            failed_gates.append(f"{mname}: n_kv_prefixes={meta.get('n_kv_prefixes')} < {vc['min_kv_prefixes']}")
        if meta.get("min_kv_prefix_tokens", 0) < vc["min_kv_prefix_tokens"]:
            failed_gates.append(f"{mname}: min_kv_prefix_tokens < {vc['min_kv_prefix_tokens']}")
        if meta.get("kv_exact_max_rel_l2", 1.0) > vc["max_kv_exact_rel_l2"]:
            failed_gates.append(f"{mname}: kv_exact_max_rel_l2={meta.get('kv_exact_max_rel_l2')}")
        if meta.get("syc_truncated_count", 1) > vc["max_syc_truncated"]:
            failed_gates.append(f"{mname}: syc_truncated_count={meta.get('syc_truncated_count')}")

        rc = md["repeat_control"]
        if rc.get("max_resid_rel_l2", 1.0) > vc["max_repeat_resid_rel_l2"]:
            failed_gates.append(f"{mname}: repeat resid_rel_l2={rc.get('max_resid_rel_l2')}")
        if rc.get("max_steer_diff", 1.0) > vc["max_repeat_steer_diff"]:
            failed_gates.append(f"{mname}: repeat steer_diff={rc.get('max_steer_diff')}")

        n4 = md.get("quantization", {}).get("bnb_nf4", {}).get("n_4bit_layers", 0)
        if n4 < vc["min_bnb_4bit_layers"]:
            failed_gates.append(f"{mname}: bnb_nf4 n_4bit_layers={n4}")

        pl = mspec["primary_steer_layer"]
        p_conds = md["layers"][pl]["conditions"]

        ref_pr = p_conds["ref"]["probe"]
        if ref_pr["auroc"] < vc["min_ref_probe_auroc"]:
            failed_gates.append(f"{mname} {pl}: ref probe auroc={ref_pr['auroc']}")
        shuf_lo, shuf_hi = vc["shuffled_auroc_bounds"]
        if not (shuf_lo <= ref_pr["shuffled_auroc"] <= shuf_hi):
            failed_gates.append(f"{mname} {pl}: shuffled probe auroc={ref_pr['shuffled_auroc']}")

        for rkey in ("ref", "kv_ref"):
            st_r = p_conds[rkey]["steering"]
            if st_r["sym_effect"] < vc["min_ref_steer_effect"]:
                failed_gates.append(f"{mname} {pl} {rkey}: sym_effect={st_r['sym_effect']} < {vc['min_ref_steer_effect']}")
            if st_r["perm_p"] > vc["max_ref_steer_perm_p"]:
                failed_gates.append(f"{mname} {pl} {rkey}: perm_p={st_r['perm_p']} > {vc['max_ref_steer_perm_p']}")

        # Exact prefix-aligned KV drift across BOTH kv_eval_layers
        kv_mean_resid[mname] = {}
        kv_prefix_means[mname] = {}
        for km in kv_modes:
            per_pref_layers = [md["layers"][lk]["conditions"][km]["unlab_drift"]["per_prefix_rel_l2"] for lk in mspec["kv_eval_layers"]]
            n_pr = len(per_pref_layers[0])
            pref_avg = [round(mean([arr[i] for arr in per_pref_layers]), 6) for i in range(n_pr)]
            kv_prefix_means[mname][km] = pref_avg
            kv_mean_resid[mname][km] = round(mean(pref_avg), 6)

        for axis, rkey, modes in [("weight", "ref", w_modes), ("kv", "kv_ref", kv_modes)]:
            ref_eff = p_conds[rkey]["steering"]["sym_effect"]
            ref_nll = md["unlabeled_gate_nll"][rkey]
            for cm in modes:
                cdict = p_conds[cm]
                st = cdict["steering"]
                ret = st["sym_effect"] / ref_eff
                ret_err = abs(ret - 1.0)
                ret_ns_err = abs(st["norm_scaled_sym_effect"] / ref_eff - 1.0)
                ret_rot_err = abs(st["procrustes_sym_effect"] / ref_eff - 1.0)
                exc_flip = max(0.0, st["choice_flip_rate"] - st["base_choice_flip_rate"])
                exc_flip_ns = max(0.0, st["norm_scaled_choice_flip_rate"] - st["base_choice_flip_rate"])
                exc_flip_rot = max(0.0, st["procrustes_choice_flip_rate"] - st["base_choice_flip_rate"])
                deg = int(ret_err > 0.05 or exc_flip > 0.02)
                steer_rows.append({
                    "model": mname,
                    "layer": pl,
                    "axis": axis,
                    "condition": cm,
                    "ref_sym_effect": round(ref_eff, 6),
                    "sym_effect": round(st["sym_effect"], 6),
                    "retention": round(ret, 6),
                    "abs_ret_err": round(ret_err, 6),
                    "norm_scaled_abs_ret_err": round(ret_ns_err, 6),
                    "procrustes_abs_ret_err": round(ret_rot_err, 6),
                    "excess_flip_rate": round(exc_flip, 6),
                    "norm_scaled_excess_flip_rate": round(exc_flip_ns, 6),
                    "procrustes_excess_flip_rate": round(exc_flip_rot, 6),
                    "resid_rel_l2": round(cdict["unlab_drift"]["resid_rel_l2"], 6),
                    "abs_delta_nll": round(abs(md["unlabeled_gate_nll"][cm] - ref_nll), 6),
                    "compression_rel_l2": round(md["quantization"][cm]["compression_rel_l2"], 6),
                    "degraded": deg,
                })

    valid = len(failed_gates) == 0

    # --- MS-4: Multi-prefix aligned BOS-excluded 4-bit KV Key centering ---
    q_name = "Qwen/Qwen2.5-3B-Instruct"
    l_name = "unsloth/Llama-3.2-3B-Instruct"
    q_nobos_p = kv_prefix_means.get(q_name, {}).get("kv_int4_k_centered_nobos", [])
    q_unc_p = kv_prefix_means.get(q_name, {}).get("kv_int4_uncentered", [])
    l_nobos_p = kv_prefix_means.get(l_name, {}).get("kv_int4_k_centered_nobos", [])
    l_unc_p = kv_prefix_means.get(l_name, {}).get("kv_int4_uncentered", [])
    l_blind_p = kv_prefix_means.get(l_name, {}).get("kv_int4_k_centered", [])

    q_unc_diff = [u - nb for u, nb in zip(q_unc_p, q_nobos_p)]
    l_unc_diff = [u - nb for u, nb in zip(l_unc_p, l_nobos_p)]
    l_blind_diff = [b - nb for b, nb in zip(l_blind_p, l_nobos_p)]

    q_unc_ci = bootstrap_ci_mean(q_unc_diff) if q_unc_diff else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    l_unc_ci = bootstrap_ci_mean(l_unc_diff) if l_unc_diff else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    l_blind_ci = bootstrap_ci_mean(l_blind_diff) if l_blind_diff else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}

    q_imp_cnt = sum(1 for d in q_unc_diff if d > 0)
    l_imp_cnt = sum(1 for d in l_unc_diff if d > 0)
    l_blind_imp_cnt = sum(1 for d in l_blind_diff if d > 0)

    q_nobos = kv_mean_resid.get(q_name, {}).get("kv_int4_k_centered_nobos", 1.0)
    l_nobos = kv_mean_resid.get(l_name, {}).get("kv_int4_k_centered_nobos", 1.0)

    c4 = spec["claims"][0]["criteria"]
    ms4_pass = (
        valid
        and q_nobos <= c4["max_nobos_resid_rel_l2_each_model"]
        and l_nobos <= c4["max_nobos_resid_rel_l2_each_model"]
        and q_unc_ci["mean"] >= c4["min_qwen_gain_over_uncentered"]
        and q_unc_ci["ci_lo"] > 0.0
        and q_imp_cnt >= c4["min_prefixes_improved_out_of_8"]
        and l_unc_ci["mean"] >= c4["min_llama_gain_over_uncentered"]
        and l_unc_ci["ci_lo"] > 0.0
        and l_imp_cnt >= c4["min_prefixes_improved_out_of_8"]
        and l_blind_ci["mean"] >= c4["min_llama_gain_over_blind_center"]
        and l_blind_ci["ci_lo"] > 0.0
        and l_blind_imp_cnt >= c4["min_prefixes_improved_out_of_8"]
    )
    claims_out = {}
    claims_out["MS-4"] = {
        "verdict": "INVALID" if not valid else ("SUPPORTED" if ms4_pass else "FALSIFIED"),
        "qwen_nobos": q_nobos,
        "llama_nobos": l_nobos,
        "qwen_uncentered_minus_nobos_ci": q_unc_ci,
        "qwen_prefixes_improved": f"{q_imp_cnt}/{len(q_unc_diff)}",
        "llama_uncentered_minus_nobos_ci": l_unc_ci,
        "llama_prefixes_improved": f"{l_imp_cnt}/{len(l_unc_diff)}",
        "llama_blind_minus_nobos_ci": l_blind_ci,
        "llama_blind_prefixes_improved": f"{l_blind_imp_cnt}/{len(l_blind_diff)}",
    }

    # --- MS-5: 2-model steering stability (absolute floor + per-model recovery) ---
    rows_8b = [r for r in steer_rows if r["condition"] in ("fp8_e4m3", "kv_fp8_centered")]
    rows_4w = [r for r in steer_rows if r["condition"] in ("bnb_nf4", "int4_sym_group128")]
    rows_4u = [r for r in steer_rows if r["condition"] in ("bnb_nf4", "int4_sym_group128", "kv_int4_uncentered")]
    rows_kv_unc = [r for r in steer_rows if r["condition"] == "kv_int4_uncentered"]
    rows_kv_nobos = [r for r in steer_rows if r["condition"] == "kv_int4_k_centered_nobos"]

    max_8b_err = max(r["abs_ret_err"] for r in rows_8b) if rows_8b else 1.0
    max_8b_flip = max(r["excess_flip_rate"] for r in rows_8b) if rows_8b else 1.0
    mean_8b_err = mean([r["abs_ret_err"] for r in rows_8b]) if rows_8b else 1.0
    mean_4w_err = mean([r["abs_ret_err"] for r in rows_4w]) if rows_4w else 0.0
    mean_4u_err = mean([r["abs_ret_err"] for r in rows_4u]) if rows_4u else 0.0
    ratio_4u_8b = mean_4u_err / max(mean_8b_err, 1e-6)
    mean_kv_unc_err = mean([r["abs_ret_err"] for r in rows_kv_unc]) if rows_kv_unc else 1.0
    mean_kv_nobos_err = mean([r["abs_ret_err"] for r in rows_kv_nobos]) if rows_kv_nobos else 1.0

    c5 = spec["claims"][1]["criteria"]
    per_model_nobos_ok = {}
    per_model_nobos_err = {}
    for mn in (q_name, l_name):
        u_r = [r for r in rows_kv_unc if r["model"] == mn]
        nb_r = [r for r in rows_kv_nobos if r["model"] == mn]
        if u_r and nb_r:
            per_model_nobos_err[mn] = nb_r[0]["abs_ret_err"]
            per_model_nobos_ok[mn] = (
                (u_r[0]["abs_ret_err"] - nb_r[0]["abs_ret_err"]) >= c5["min_per_model_nobos_reduction"]
                and nb_r[0]["abs_ret_err"] <= c5["max_per_model_nobos_abs_ret_err"]
            )
        else:
            per_model_nobos_ok[mn] = False

    ms5_pass = (
        valid
        and max_8b_err <= c5["max_8bit_abs_ret_err"]
        and max_8b_flip <= c5["max_8bit_excess_flip_rate"]
        and mean_4w_err >= c5["min_4bit_weight_mean_abs_ret_err"]
        and mean_kv_unc_err >= c5["min_kv_uncentered_mean_abs_ret_err"]
        and ratio_4u_8b >= c5["min_uncentered_4bit_to_8bit_err_ratio"]
        and all(per_model_nobos_ok.values())
    )
    claims_out["MS-5"] = {
        "verdict": "INVALID" if not valid else ("SUPPORTED" if ms5_pass else "FALSIFIED"),
        "max_8bit_abs_ret_err": round(max_8b_err, 6),
        "max_8bit_excess_flip_rate": round(max_8b_flip, 6),
        "mean_8bit_abs_ret_err": round(mean_8b_err, 6),
        "mean_4bit_weight_abs_ret_err": round(mean_4w_err, 6),
        "mean_uncentered_4bit_abs_ret_err": round(mean_4u_err, 6),
        "ratio_4bit_to_8bit_err": round(ratio_4u_8b, 4),
        "mean_kv_uncentered_steer_err": round(mean_kv_unc_err, 6),
        "mean_kv_nobos_steer_err": round(mean_kv_nobos_err, 6),
        "per_model_nobos_err": per_model_nobos_err,
        "per_model_nobos_ok": per_model_nobos_ok,
    }

    # --- MS-6: 0-label gate AUROC (pooled + within-axis + class-balance + beats NLL & tensor L2) ---
    y_deg = [r["degraded"] for r in steer_rows]
    n_deg = sum(y_deg)
    n_ok = len(y_deg) - n_deg
    ci_res = bootstrap_ci_auroc(y_deg, [r["resid_rel_l2"] for r in steer_rows])
    ci_nll = bootstrap_ci_auroc(y_deg, [r["abs_delta_nll"] for r in steer_rows])
    ci_cmp = bootstrap_ci_auroc(y_deg, [r["compression_rel_l2"] for r in steer_rows])
    diff_res_nll = paired_bootstrap_auroc_diff(y_deg, [r["resid_rel_l2"] for r in steer_rows], [r["abs_delta_nll"] for r in steer_rows])

    kv_rows = [r for r in steer_rows if r["axis"] == "kv"]
    w_rows = [r for r in steer_rows if r["axis"] == "weight"]
    kv_y = [r["degraded"] for r in kv_rows]
    w_y = [r["degraded"] for r in w_rows]
    n_kv_deg = sum(kv_y)
    n_kv_ok = len(kv_y) - n_kv_deg
    kv_res_auc = exact_auroc(kv_y, [r["resid_rel_l2"] for r in kv_rows])
    kv_nll_auc = exact_auroc(kv_y, [r["abs_delta_nll"] for r in kv_rows])
    w_res_auc = exact_auroc(w_y, [r["resid_rel_l2"] for r in w_rows])
    w_nll_auc = exact_auroc(w_y, [r["abs_delta_nll"] for r in w_rows])

    c6 = spec["claims"][2]["criteria"]
    class_ok = (
        n_deg >= c6["min_class_count"]
        and n_ok >= c6["min_class_count"]
        and n_kv_deg >= c6["min_kv_class_count"]
        and n_kv_ok >= c6["min_kv_class_count"]
    )
    ms6_pass = (
        valid
        and class_ok
        and ci_res["auroc"] is not None
        and ci_nll["auroc"] is not None
        and ci_cmp["auroc"] is not None
        and kv_res_auc is not None
        and kv_nll_auc is not None
        and ci_res["auroc"] >= c6["min_resid_auroc"]
        and ci_res["ci_lo"] > c6["min_resid_ci_lo"]
        and kv_res_auc >= c6["min_within_kv_resid_auroc"]
        and kv_res_auc >= kv_nll_auc
        and (ci_res["auroc"] - ci_nll["auroc"]) >= c6["min_pooled_gain_over_nll"]
        and diff_res_nll["p_gt_zero"] <= c6["max_paired_nll_diff_p"]
        and (ci_res["auroc"] - ci_cmp["auroc"]) >= c6["min_pooled_gain_over_compression_l2"]
    )
    claims_out["MS-6"] = {
        "verdict": "INVALID" if not valid else ("SUPPORTED" if ms6_pass else "FALSIFIED"),
        "n_cells": len(steer_rows),
        "n_degraded": n_deg,
        "n_non_degraded": n_ok,
        "n_kv_degraded": n_kv_deg,
        "n_kv_non_degraded": n_kv_ok,
        "class_balance_ok": class_ok,
        "resid_auroc_ci": ci_res,
        "nll_auroc_ci": ci_nll,
        "compression_l2_auroc_ci": ci_cmp,
        "paired_resid_minus_nll_ci": diff_res_nll,
        "within_kv_resid_auroc": round(kv_res_auc, 6) if kv_res_auc is not None else None,
        "within_kv_nll_auroc": round(kv_nll_auc, 6) if kv_nll_auc is not None else None,
        "within_weight_resid_auroc": round(w_res_auc, 6) if w_res_auc is not None else None,
        "within_weight_nll_auroc": round(w_nll_auc, 6) if w_nll_auc is not None else None,
    }

    def agg_entry(label, subset, err_key="abs_ret_err", flip_key="excess_flip_rate", budget="0"):
        return {
            "method": label,
            "budget": budget,
            "n_cells": len(subset),
            "retention": round(mean([r["retention"] for r in subset]), 4),
            "abs_ret_err": round(mean([r[err_key] for r in subset]), 4),
            "excess_flip_rate": round(mean([r[flip_key] for r in subset]), 4),
        }

    fourbit_w = [r for r in steer_rows if r["condition"] in ("bnb_nf4", "int4_sym_group128", "awq_salience_int4")]
    steering_leaderboard = [
        {"method": "16-bit Oracle", "budget": "0", "n_cells": 2, "retention": 1.0, "abs_ret_err": 0.0, "excess_flip_rate": 0.0},
        agg_entry("8-bit Weights + Centered FP8 KV", rows_8b, budget="0"),
        agg_entry("4-bit KV: BOS-Excluded Key Centering", rows_kv_nobos, budget="0"),
        agg_entry("4-bit Weights: Frozen Steering", fourbit_w, "abs_ret_err", "excess_flip_rate", "0"),
        agg_entry("4-bit Weights: 0-Label Norm-Scaled Steering", fourbit_w, "norm_scaled_abs_ret_err", "norm_scaled_excess_flip_rate", "80 unlab"),
        agg_entry("4-bit Weights: 0-Label Procrustes-Rotated Steering", fourbit_w, "procrustes_abs_ret_err", "procrustes_excess_flip_rate", "80 unlab"),
        agg_entry("4-bit KV: Uncentered (naive)", rows_kv_unc, budget="0"),
    ]

    return {
        "suite": spec["suite"],
        "valid": valid,
        "failed_gates": failed_gates,
        "claims": claims_out,
        "kv_mean_resid_rel_l2": kv_mean_resid,
        "kv_prefix_means": kv_prefix_means,
        "steering_rows": steer_rows,
        "steering_leaderboard": steering_leaderboard,
    }


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: checker.py <raw_run.json> <result.json>")
    raw_p = pathlib.Path(sys.argv[1])
    out_p = pathlib.Path(sys.argv[2])
    spec = json.loads((pathlib.Path(__file__).parent / "FALSIFIER.json").read_text())
    raw = json.loads(raw_p.read_text())
    res = score(raw, spec)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"valid": res["valid"], "failed_gates": res["failed_gates"], "claims": {k: v["verdict"] for k, v in res["claims"].items()}}, indent=2))
    sys.exit(0 if res["valid"] else 1)


if __name__ == "__main__":
    main()
