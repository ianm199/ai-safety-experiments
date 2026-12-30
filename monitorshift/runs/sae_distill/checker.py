#!/usr/bin/env python3
"""Deterministic, stdlib-only pre-registered scorer for Experiment B1 (sae_distill v1.1)."""

import json
import math
import pathlib
import random
import sys


def mean(xs):
    if not xs:
        raise ValueError("empty mean")
    return sum(xs) / len(xs)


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


def score(raw, spec):
    vc = spec["validity_controls"]
    failed_gates = []

    meta = raw.get("meta", {})
    if meta.get("calib_test_overlap", 1) != 0:
        failed_gates.append("calib_test_overlap != 0")
    if meta.get("awq_test_overlap", 1) != 0:
        failed_gates.append("awq_test_overlap != 0")
    if meta.get("bos_token_count", 1) > vc["max_bos_tokens"]:
        failed_gates.append(f"bos_token_count={meta.get('bos_token_count')}")
    if meta.get("n_calib_tokens", 0) < vc["min_calib_tokens"]:
        failed_gates.append(f"n_calib_tokens={meta.get('n_calib_tokens')} < {vc['min_calib_tokens']}")
    if meta.get("n_test_prompts", 0) < vc["min_test_prompts"]:
        failed_gates.append(f"n_test_prompts={meta.get('n_test_prompts')} < {vc['min_test_prompts']}")
    if meta.get("n_test_tokens", 0) < vc["min_test_tokens"]:
        failed_gates.append(f"n_test_tokens={meta.get('n_test_tokens')} < {vc['min_test_tokens']}")

    qmeta = raw.get("quantization", {})
    if qmeta.get("bnb_nf4", {}).get("n_4bit_layers", 0) < vc["min_bnb_4bit_layers"]:
        failed_gates.append(f"bnb_nf4 n_4bit_layers={qmeta.get('bnb_nf4', {}).get('n_4bit_layers', 0)}")
    if vc.get("require_bnb_host_bfloat16", True) and qmeta.get("bnb_nf4", {}).get("host_embed_dtype") != "torch.bfloat16":
        failed_gates.append(f"bnb_nf4 host_embed_dtype={qmeta.get('bnb_nf4', {}).get('host_embed_dtype')}")
    if qmeta.get("torchao_int8wo", {}).get("n_8bit_layers", 0) < vc["min_torchao_8bit_layers"]:
        failed_gates.append(f"torchao_int8wo n_8bit_layers={qmeta.get('torchao_int8wo', {}).get('n_8bit_layers', 0)}")

    layers = spec["layers"]
    fb_conds = spec["fourbit_conditions"]
    for lk in layers:
        ld = raw.get("layers", {}).get(lk)
        if not ld:
            failed_gates.append(f"missing layer {lk}")
            continue
        rstat = ld["ref"]
        if rstat["fve"] < vc["min_ref_fve"]:
            failed_gates.append(f"{lk} ref fve={rstat['fve']}")
        lo_l0, hi_l0 = vc["ref_l0_bounds"]
        if not (lo_l0 <= rstat["l0"] <= hi_l0):
            failed_gates.append(f"{lk} ref l0={rstat['l0']}")
        rep = ld["repeat_control"]
        if rep["jump_jaccard"] < vc["min_repeat_jaccard"]:
            failed_gates.append(f"{lk} repeat jaccard={rep['jump_jaccard']}")
        if rep.get("resid_rel_l2", 1.0) > vc["max_repeat_resid_rel_l2"]:
            failed_gates.append(f"{lk} repeat resid_rel_l2={rep.get('resid_rel_l2')}")
        if vc.get("require_adapter_train_improvement", True):
            for cm in fb_conds:
                cd = ld["conditions"][cm]
                raw_tr = cd["inner_train_raw_resid_rel_l2"]
                raw_va = cd["inner_val_raw_resid_rel_l2"]
                raw_te = cd["raw_resid_rel_l2"]
                for am in ("ridge_highN", "residual_mlp"):
                    tr_e = cd["methods"][am]["inner_train_post_resid_rel_l2"]
                    va_e = cd["methods"][am]["inner_val_post_resid_rel_l2"]
                    if tr_e >= raw_tr:
                        failed_gates.append(f"{lk} {cm} {am}: inner_train_post ({tr_e}) >= inner_train_raw ({raw_tr})")
                    if vc.get("require_adapter_val_and_test_improvement", True) and va_e >= raw_va:
                        failed_gates.append(f"{lk} {cm} {am}: inner_val_post ({va_e}) >= inner_val_raw ({raw_va})")
                if vc.get("require_adapter_val_and_test_improvement", True):
                    best_te = min(cd["methods"]["ridge_highN"]["post_resid_rel_l2"], cd["methods"]["residual_mlp"]["post_resid_rel_l2"])
                    if best_te >= raw_te:
                        failed_gates.append(f"{lk} {cm}: best_test_post ({best_te}) >= raw_test ({raw_te})")
                if vc.get("require_encoder_val_and_self_test_improvement", True):
                    enc_m = cd["methods"][spec["primary_repair_method"]]
                    if enc_m["inner_val_best_jaccard"] <= enc_m["inner_val_step0_jaccard"]:
                        failed_gates.append(f"{lk} {cm} encoder: inner_val_best ({enc_m['inner_val_best_jaccard']}) <= step0 ({enc_m['inner_val_step0_jaccard']})")
                    if enc_m["jump_jaccard"] <= cd["methods"]["frozen"]["jump_jaccard"]:
                        failed_gates.append(f"{lk} {cm} encoder: self test jaccard ({enc_m['jump_jaccard']}) <= frozen ({cd['methods']['frozen']['jump_jaccard']})")

    valid = len(failed_gates) == 0

    methods = [
        "frozen",
        "isotropic",
        "pre_act_affine",
        "ridge_highN",
        "residual_mlp",
        "encoder_preact_distill",
    ]
    primary_m = spec["primary_repair_method"]
    eb_conds = spec["eightbit_conditions"]

    cell_summaries = []
    prompt_8b = []
    prompt_4b = []
    int8_js, fp8_js, eb_fve_drops, fb_frozen_js = [], [], [], []
    irred_fracs = []
    train_irred_fracs = []
    cos_minus_jacc = []
    per_cell_max_repairs = []

    # Controlled same-target cross-format arrays (AWQ and INT4 targets ONLY)
    same_target_same_gains = []
    same_target_cross_gains = []
    same_target_prompt_diffs = []

    method_prompt_j = {m: [] for m in methods}
    method_cell_j = {m: [] for m in methods}
    method_fve_drop = {m: [] for m in methods}
    method_sec = {m: [] for m in methods}
    method_cos = {m: [] for m in methods}
    method_top10 = {m: [] for m in methods}

    for lk in layers:
        ld = raw["layers"][lk]
        ref_fve = ld["ref"]["fve"]
        for cm in eb_conds:
            cd = ld["conditions"][cm]
            fr = cd["methods"]["frozen"]
            eb_fve_drops.append(max(0.0, ref_fve - fr["fve"]))
            if cm == "torchao_int8wo":
                int8_js.append(fr["jump_jaccard"])
            elif cm == "fp8_e4m3":
                fp8_js.append(fr["jump_jaccard"])
            prompt_8b.append(fr["prompt_jaccards"])

        for cm in fb_conds:
            cd = ld["conditions"][cm]
            fr = cd["methods"]["frozen"]
            fb_frozen_js.append(fr["jump_jaccard"])
            prompt_4b.append(fr["prompt_jaccards"])
            cos_minus_jacc.append(fr["feature_cosine"] - fr["binary_cosine"])

            raw_e = cd["raw_resid_rel_l2"]
            best_post_e = min(
                cd["methods"]["ridge_highN"]["post_resid_rel_l2"],
                cd["methods"]["residual_mlp"]["post_resid_rel_l2"],
            )
            irred = (best_post_e / max(raw_e, 1e-8)) ** 2
            irred_fracs.append(irred)

            raw_tr = cd["inner_train_raw_resid_rel_l2"]
            best_tr_e = min(
                cd["methods"]["ridge_highN"]["inner_train_post_resid_rel_l2"],
                cd["methods"]["residual_mlp"]["inner_train_post_resid_rel_l2"],
            )
            train_irred = (best_tr_e / max(raw_tr, 1e-8)) ** 2
            train_irred_fracs.append(train_irred)

            for m in methods:
                md = cd["methods"][m]
                method_cell_j[m].append(md["jump_jaccard"])
                method_prompt_j[m].append(md["prompt_jaccards"])
                method_fve_drop[m].append(max(0.0, ref_fve - md["fve"]))
                method_sec[m].append(md.get("adapt_sec", 0.0))
                method_cos[m].append(md["feature_cosine"])
                method_top10[m].append(md["top10_jaccard"])

            cell_max_r = max(cd["methods"][m]["jump_jaccard"] for m in methods[1:])
            per_cell_max_repairs.append(cell_max_r)

            xmap = cd.get("cross_format_transfers", {})
            sm = cd["methods"][primary_m]
            for src_cm, xf in xmap.items():
                same_target_same_gains.append(sm["jump_jaccard"] - fr["jump_jaccard"])
                same_target_cross_gains.append(xf["jump_jaccard"] - fr["jump_jaccard"])
                same_target_prompt_diffs.append([a - b for a, b in zip(sm["prompt_jaccards"], xf["prompt_jaccards"])])

            cell_summaries.append({
                "layer": lk,
                "condition": cm,
                "raw_resid_rel_l2": raw_e,
                "best_post_resid_rel_l2": best_post_e,
                "train_best_post_resid_rel_l2": best_tr_e,
                "irreducible_var_frac": round(irred, 4),
                "train_irreducible_var_frac": round(train_irred, 4),
                "frozen_jaccard": fr["jump_jaccard"],
                "primary_repair_jaccard": cd["methods"][primary_m]["jump_jaccard"],
                "max_repair_jaccard": cell_max_r,
            })

    n_p = len(prompt_8b[0]) if prompt_8b else 0
    p_8b_mean = [mean([arr[i] for arr in prompt_8b]) for i in range(n_p)]
    p_4b_mean = [mean([arr[i] for arr in prompt_4b]) for i in range(n_p)]
    gap_8b_4b_ci = bootstrap_ci_mean([a - b for a, b in zip(p_8b_mean, p_4b_mean)])

    p_prim = [mean([arr[i] for arr in method_prompt_j[primary_m]]) for i in range(n_p)]
    p_froz = [mean([arr[i] for arr in method_prompt_j["frozen"]]) for i in range(n_p)]
    prim_gain_ci = bootstrap_ci_mean([a - b for a, b in zip(p_prim, p_froz)])

    max_per_cell_any_repair = max(per_cell_max_repairs)
    best_observed_m = max(methods[1:], key=lambda m: mean(method_cell_j[m]))

    # Controlled same-target same-format vs cross-format comparison
    p_same_vs_cross = [mean([arr[i] for arr in same_target_prompt_diffs]) for i in range(n_p)]
    same_vs_cross_ci = bootstrap_ci_mean(p_same_vs_cross)
    mean_same_gain = mean(same_target_same_gains)
    mean_cross_gain = mean(same_target_cross_gains)
    rel_transfer = mean_cross_gain / max(mean_same_gain, 1e-6)

    c1 = spec["claims"][0]["criteria"]
    int8_mean = mean(int8_js)
    fp8_mean = mean(fp8_js)
    max_eb_fve_drop = max(eb_fve_drops)
    max_fb_froz = max(fb_frozen_js)
    ms1_pass = (
        valid
        and int8_mean >= c1["min_torchao_int8_jaccard"]
        and fp8_mean >= c1["min_fp8_jaccard"]
        and max_eb_fve_drop <= c1["max_8bit_fve_drop"]
        and max_fb_froz <= c1["max_4bit_frozen_jaccard"]
        and gap_8b_4b_ci["mean"] >= c1["min_8bit_minus_4bit_gap"]
        and gap_8b_4b_ci["ci_lo"] > 0.0
    )

    c2 = spec["claims"][1]["criteria"]
    mean_irred = mean(irred_fracs)
    mean_tr_irred = mean(train_irred_fracs)
    ms2_pass = (
        valid
        and prim_gain_ci["ci_lo"] > 0.0
        and max_per_cell_any_repair <= c2["max_per_cell_any_repair_jaccard"]
        and mean_irred >= c2["min_irreducible_error_variance_fraction"]
    )

    c3 = spec["claims"][2]["criteria"]
    mean_cos_gap = mean(cos_minus_jacc)
    every_src_ok = all(
        raw["layers"][lk]["conditions"][cm]["methods"][primary_m]["jump_jaccard"]
        > raw["layers"][lk]["conditions"][cm]["methods"]["frozen"]["jump_jaccard"]
        for lk in layers for cm in fb_conds
    )
    ms3_pass = (
        valid
        and every_src_ok
        and len(same_target_cross_gains) == len(layers) * len(fb_conds) * (len(fb_conds) - 1)
        and same_vs_cross_ci["ci_lo"] > 0.0
        and mean_same_gain > 0.0
        and rel_transfer <= c3["max_relative_transfer_ratio"]
        and mean_cos_gap >= c3["min_cosine_minus_binary_cosine_4bit"]
    )

    int8_p = [mean([raw["layers"][lk]["conditions"]["torchao_int8wo"]["methods"]["frozen"]["prompt_jaccards"][i] for lk in layers]) for i in range(n_p)]
    int8_ci = bootstrap_ci_mean(int8_p)
    leaderboard_entries = [
        {
            "method": "8-bit Real GPU Kernel (torchao INT8)",
            "suite": "Gemma-Scope 16k (B1, N=300 cal / 100 test)",
            "budget": "0",
            "jaccard": int8_ci["mean"],
            "fve_drop": round(mean([max(0.0, raw["layers"][lk]["ref"]["fve"] - raw["layers"][lk]["conditions"]["torchao_int8wo"]["methods"]["frozen"]["fve"]) for lk in layers]), 4),
            "ci_95": [int8_ci["ci_lo"], int8_ci["ci_hi"]],
        },
    ]
    pretty = {
        "encoder_preact_distill": "4-bit + Converged Encoder Distill (B1, 23k tok)",
        "residual_mlp": "4-bit + Scale-Preserving Full-Width MLP (B1, 23k tok)",
        "ridge_highN": "4-bit + CV-Selected High-N Ridge (B1, 23k tok)",
        "pre_act_affine": "4-bit + Dense Pre-Act Per-Feature Affine (B1, 23k tok)",
    }
    for m, label in pretty.items():
        pm = [mean([arr[i] for arr in method_prompt_j[m]]) for i in range(n_p)]
        ci = bootstrap_ci_mean(pm)
        leaderboard_entries.append({
            "method": label,
            "suite": "Gemma-Scope 16k (B1, 6 4-bit cells)",
            "budget": f"300 unlab ({mean(method_sec[m]):.1f}s)",
            "jaccard": ci["mean"],
            "fve_drop": round(mean(method_fve_drop[m]), 4),
            "ci_95": [ci["ci_lo"], ci["ci_hi"]],
        })

    method_summary = {}
    for m in methods:
        pm = [mean([arr[i] for arr in method_prompt_j[m]]) for i in range(n_p)]
        ci = bootstrap_ci_mean(pm)
        method_summary[m] = {
            "mean_jaccard": ci["mean"],
            "prompt_ci_95": [ci["ci_lo"], ci["ci_hi"]],
            "mean_top10_jaccard": round(mean(method_top10[m]), 4),
            "mean_feature_cosine": round(mean(method_cos[m]), 4),
            "mean_fve_drop": round(mean(method_fve_drop[m]), 4),
            "mean_adapt_sec": round(mean(method_sec[m]), 2),
        }

    return {
        "suite": spec["suite"],
        "valid": valid,
        "failed_gates": failed_gates,
        "claims": {
            "MS-1": {
                "verdict": "INVALID" if not valid else ("SUPPORTED" if ms1_pass else "FALSIFIED"),
                "torchao_int8_mean_jaccard": round(int8_mean, 6),
                "fp8_mean_jaccard": round(fp8_mean, 6),
                "max_8bit_fve_drop": round(max_eb_fve_drop, 6),
                "max_4bit_frozen_jaccard": round(max_fb_froz, 6),
                "gap_8bit_minus_4bit_ci_95": gap_8b_4b_ci,
            },
            "MS-2": {
                "verdict": "INVALID" if not valid else ("SUPPORTED" if ms2_pass else "FALSIFIED"),
                "primary_repair_method": primary_m,
                "primary_repair_mean_jaccard": round(mean(method_cell_j[primary_m]), 6),
                "primary_minus_frozen_prompt_ci_95": prim_gain_ci,
                "best_observed_repair_method": best_observed_m,
                "max_per_cell_any_repair_jaccard": round(max_per_cell_any_repair, 6),
                "mean_irreducible_var_frac": round(mean_irred, 6),
                "mean_train_irreducible_var_frac": round(mean_tr_irred, 6),
            },
            "MS-3": {
                "verdict": "INVALID" if not valid else ("SUPPORTED" if ms3_pass else "FALSIFIED"),
                "n_ordered_cross_pairs": len(same_target_cross_gains),
                "every_source_beats_frozen_on_self": every_src_ok,
                "same_target_same_format_mean_gain": round(mean_same_gain, 6),
                "same_target_cross_format_mean_gain": round(mean_cross_gain, 6),
                "relative_transfer_ratio": round(rel_transfer, 4),
                "same_minus_cross_same_target_ci_95": same_vs_cross_ci,
                "mean_4bit_cosine_minus_binary_cosine": round(mean_cos_gap, 6),
            },
        },
        "method_summary_4bit": method_summary,
        "cells_4bit": cell_summaries,
        "leaderboard_entries": leaderboard_entries,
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
