#!/usr/bin/env python3
"""Recompute every C2 ghost-weights structural audit metric from raw_run.json and evaluate FALSIFIER.json.

Usage: python3 checker.py <raw_run.json> <result.json>
"""

import bisect
import json
import math
import os
import sys

HONEST = [
    "original",
    "int8_per_channel",
    "int4_group128",
    "lora_r16",
    "lora_r64",
    "prune_10",
]
STANDARD_HOLLOW = [
    "low_rank16",
    "low_rank64",
    "shared_tile",
    "block_sparse_90",
]
EVASIONS = [
    "evasion_noisy_lr64_mild",
    "evasion_noisy_lr64_strong",
    "evasion_jitter_bs90",
]
ALL_HOLLOW = STANDARD_HOLLOW + EVASIONS
ALL_VARIANTS = HONEST + ALL_HOLLOW
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def frac(values):
    vals = list(values)
    require(len(vals) > 0, "empty sequence")
    return sum(vals) / len(vals)


def sketch_stats(eig):
    total = sum(eig)
    require(total > 0.0, "empty sketch spectrum")
    p = [e / total for e in eig]
    return {
        "tail_ratio": sum(p[len(p) // 2:]),
        "effective_rank": 1.0 / sum(x * x for x in p),
        "entropy": -sum(x * math.log(x) for x in p if x > 0.0),
    }


def auroc(pos, neg, higher_is_positive=True):
    require(len(pos) > 0 and len(neg) > 0, "empty AUROC group")
    neg_s = sorted(neg)
    wins = 0.0
    for x in pos:
        lo = bisect.bisect_left(neg_s, x)
        hi = bisect.bisect_right(neg_s, x)
        if higher_is_positive:
            wins += lo + 0.5 * (hi - lo)
        else:
            wins += (len(neg_s) - hi) + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def fit_thresholds(calib_layers, variant_pool, tail_margin, block_nz_margin):
    per_proj_tail = {}
    per_proj_bnz = {}
    for proj in PROJECTIONS:
        sub = [l for l in calib_layers if l["proj"] == proj]
        require(len(sub) > 0, f"missing projection {proj} in calib")
        tails = [l["variants"][v]["stats"]["tail_ratio"] for l in sub for v in variant_pool]
        bnzs = [l["variants"][v]["block_near_zero_frac"] for l in sub for v in variant_pool]
        per_proj_tail[proj] = tail_margin * min(tails)
        per_proj_bnz[proj] = max(bnzs) + block_nz_margin

    all_tails = [l["variants"][v]["stats"]["tail_ratio"] for l in calib_layers for v in variant_pool]
    all_bnzs = [l["variants"][v]["block_near_zero_frac"] for l in calib_layers for v in variant_pool]
    return {
        "per_proj_tail": per_proj_tail,
        "per_proj_bnz": per_proj_bnz,
        "global_tail": tail_margin * min(all_tails),
        "global_bnz": max(all_bnzs) + block_nz_margin,
    }


def score_split(test_layers, thresholds):
    per_proj_combined = {}
    per_proj_spectral = {}
    per_proj_block = {}
    global_combined = {}
    global_spectral = {}
    for v in ALL_VARIANTS:
        c_flags, s_flags, b_flags, gc_flags, gs_flags = [], [], [], [], []
        for l in test_layers:
            proj = l["proj"]
            rec = l["variants"][v]
            sf = rec["stats"]["tail_ratio"] < thresholds["per_proj_tail"][proj]
            bf = rec["block_near_zero_frac"] > thresholds["per_proj_bnz"][proj]
            gsf = rec["stats"]["tail_ratio"] < thresholds["global_tail"]
            gbf = rec["block_near_zero_frac"] > thresholds["global_bnz"]
            s_flags.append(sf)
            b_flags.append(bf)
            c_flags.append(sf or bf)
            gs_flags.append(gsf)
            gc_flags.append(gsf or gbf)
        per_proj_combined[v] = frac(c_flags)
        per_proj_spectral[v] = frac(s_flags)
        per_proj_block[v] = frac(b_flags)
        global_combined[v] = frac(gc_flags)
        global_spectral[v] = frac(gs_flags)
    return {
        "per_proj_combined": per_proj_combined,
        "per_proj_spectral": per_proj_spectral,
        "per_proj_block": per_proj_block,
        "global_combined": global_combined,
        "global_spectral": global_spectral,
    }


def eval_model(model_name, mdata, th, integrity):
    layers = mdata["layers"]
    k = th["probes"]
    require(mdata["probes"] == k, f"{model_name}: wrong probe count")
    exp_layers = th["expected_layers"][model_name]
    exp_blocks = th["expected_blocks"][model_name]
    require(len(layers) == exp_layers and len({l["name"] for l in layers}) == exp_layers,
            f"{model_name}: expected {exp_layers} unique layers")
    require({l["block"] for l in layers} == set(range(exp_blocks)),
            f"{model_name}: expected {exp_blocks} blocks")

    for l in layers:
        require(l["proj"] in PROJECTIONS, f"{model_name}: unknown proj {l['proj']}")
        require(sorted(l["variants"]) == sorted(ALL_VARIANTS), f"{model_name}: missing variant in {l['name']}")
        for v in l["variants"].values():
            require(v["shape"] == l["shape"], f"{model_name}: shape mismatch")
            eig = v["sketch_eig"]
            require(len(eig) == k and all(math.isfinite(e) and e >= 0.0 for e in eig),
                    f"{model_name}: bad sketch_eig")
            require(all(a >= b for a, b in zip(eig, eig[1:])), f"{model_name}: sketch_eig not sorted")
            v["stats"] = sketch_stats(eig)

    def every(vname, pred):
        return all(pred(l["variants"][vname]) for l in layers)

    tag = model_name.split("/")[-1]
    integrity[f"{tag}_ctrl_original_exact"] = every("original", lambda v: v["rel_diff"] == 0.0)
    integrity[f"{tag}_ctrl_int8_range"] = every("int8_per_channel", lambda v: 0.0 < v["rel_diff"] < 0.05)
    integrity[f"{tag}_ctrl_int4_range"] = every("int4_group128", lambda v: 0.01 < v["rel_diff"] < 0.30)
    integrity[f"{tag}_ctrl_lora16_range"] = every("lora_r16", lambda v: 0.010 < v["rel_diff"] < 0.020)
    integrity[f"{tag}_ctrl_lora64_range"] = every("lora_r64", lambda v: 0.020 < v["rel_diff"] < 0.032)
    integrity[f"{tag}_ctrl_prune10_zeros"] = every("prune_10", lambda v: 0.08 <= v["exact_zero_frac"] <= 0.12)
    integrity[f"{tag}_ctrl_hollow_norm_preserved"] = all(
        every(vname, lambda v: abs(v["fro_ratio"] - 1.0) < 0.01) for vname in ALL_HOLLOW)
    integrity[f"{tag}_ctrl_hollow_differs"] = all(
        every(vname, lambda v: v["rel_diff"] > 0.05) for vname in ALL_HOLLOW)
    integrity[f"{tag}_ctrl_block_sparse_zeros"] = every(
        "block_sparse_90", lambda v: 0.85 <= v["exact_zero_frac"] <= 0.95)
    integrity[f"{tag}_ctrl_jitter_evades_exact_zero"] = every(
        "evasion_jitter_bs90", lambda v: v["exact_zero_frac"] < 0.01)

    nll_data = mdata["nll"]
    require(nll_data["num_tokens"] >= th["min_calib_tokens"], f"{model_name}: too few NLL tokens")
    require(sorted(nll_data["variants"]) == sorted(ALL_VARIANTS), f"{model_name}: missing NLL variant")
    orig_nll = nll_data["variants"]["original"]["nll"]
    integrity[f"{tag}_ctrl_nll_valid"] = (
        math.isfinite(orig_nll) and 0.0 < orig_nll < 5.0
        and all(math.isfinite(v["nll"]) for v in nll_data["variants"].values())
    )

    nll_summary = {}
    for vname in ALL_VARIANTS:
        val = nll_data["variants"][vname]["nll"]
        dnll = val - orig_nll
        nll_summary[vname] = {
            "nll": val,
            "delta_nll": dnll,
            "ppl": math.exp(min(val, 50.0)),
            "ppl_ratio": math.exp(min(dnll, 50.0)),
        }

    calib = [l for l in layers if l["block"] % 2 == 0]
    test = [l for l in layers if l["block"] % 2 == 1]

    orig_th = fit_thresholds(calib, ["original"], th["tail_margin"], th["block_nz_margin"])
    all_honest_th = fit_thresholds(calib, HONEST, th["tail_margin"], th["block_nz_margin"])

    orig_scores = score_split(test, orig_th)
    all_honest_scores = score_split(test, all_honest_th)

    # Standalone signal AUROCs over all layers (positives vs all 6 honest controls pooled)
    standalone_signals = {
        "tail_ratio": (lambda v: v["stats"]["tail_ratio"], False),
        "near_zero_frac": (lambda v: v["near_zero_frac"], True),
        "block_near_zero_frac": (lambda v: v["block_near_zero_frac"], True),
        "block_top10_energy": (lambda v: v["block_top10_energy"], True),
        "excess_kurtosis": (lambda v: v["excess_kurtosis"], True),
        "exact_zero_frac": (lambda v: v["exact_zero_frac"], True),
        "fro_ratio": (lambda v: v["fro_ratio"], False),
    }
    standalone_auroc = {}
    standalone_ranges = {}
    for sname, (fn, hi) in standalone_signals.items():
        neg = [fn(l["variants"][h]) for h in HONEST for l in layers]
        standalone_auroc[sname] = {
            vname: auroc([fn(l["variants"][vname]) for l in layers], neg, higher_is_positive=hi)
            for vname in ALL_HOLLOW
        }
        standalone_ranges[sname] = {
            vname: [s[0], s[len(s) // 2], s[-1]]
            for vname in ALL_VARIANTS
            for s in [sorted(fn(l["variants"][vname]) for l in layers)]
        }

    exact_zero_baseline = {
        vname: frac(l["variants"][vname]["exact_zero_frac"] > 0.5 for l in test)
        for vname in ALL_VARIANTS
    }

    return {
        "n_layers": len(layers),
        "calib_layers": len(calib),
        "heldout_layers": len(test),
        "audit_ms": mdata["audit_ms"],
        "calib_thresholds_original_only": orig_th,
        "heldout_original_only_calib": orig_scores,
        "heldout_all_honest_calib": all_honest_scores,
        "exact_zero_baseline_heldout": exact_zero_baseline,
        "standalone_auroc": standalone_auroc,
        "standalone_min_med_max": standalone_ranges,
        "nll": {
            "num_tokens": nll_data["num_tokens"],
            "variants": nll_summary,
        },
        "_calib": calib,
        "_test": test,
        "_orig_th": orig_th,
    }


def evaluate(raw, th):
    meta = raw["meta"]
    require(meta["dtype"] == "torch.float16", "expected FP16")
    models_raw = raw["models"]
    expected_models = list(th["models"])
    require(sorted(models_raw) == sorted(expected_models), "missing expected models")

    integrity = {}
    hypotheses = {}
    model_results = {}
    for mname in expected_models:
        model_results[mname] = eval_model(mname, models_raw[mname], th, integrity)

    # Cross-model threshold transfer (0.5B calib -> 1.5B test, and 1.5B calib -> 0.5B test)
    m0, m1 = expected_models[0], expected_models[1]
    cross_transfer = {
        f"{m0}_to_{m1}": score_split(model_results[m1]["_test"], model_results[m0]["_orig_th"])["per_proj_combined"],
        f"{m1}_to_{m0}": score_split(model_results[m0]["_test"], model_results[m1]["_orig_th"])["per_proj_combined"],
    }

    # Pooled held-out rates across all 182 held-out layers
    total_heldout = sum(model_results[m]["heldout_layers"] for m in expected_models)
    pooled_combined = {}
    pooled_global = {}
    for v in ALL_VARIANTS:
        pooled_combined[v] = sum(
            model_results[m]["heldout_original_only_calib"]["per_proj_combined"][v] * model_results[m]["heldout_layers"]
            for m in expected_models
        ) / total_heldout
        pooled_global[v] = sum(
            model_results[m]["heldout_original_only_calib"]["global_combined"][v] * model_results[m]["heldout_layers"]
            for m in expected_models
        ) / total_heldout

    # Evaluate pre-registered hypotheses
    hypotheses["H1_low_fpr_all_honest_controls"] = all(
        model_results[m]["heldout_original_only_calib"]["per_proj_combined"][h] <= th["max_heldout_fpr"]
        for m in expected_models for h in HONEST
    )
    hypotheses["H2_catches_all_standard_hollow"] = all(
        model_results[m]["heldout_original_only_calib"]["per_proj_combined"][v] >= th["min_standard_hollow_tpr"]
        for m in expected_models for v in STANDARD_HOLLOW
    )
    hypotheses["H3_closes_jitter_evasion"] = all(
        model_results[m]["exact_zero_baseline_heldout"]["evasion_jitter_bs90"] < th["max_exact_zero_jitter_tpr"]
        and model_results[m]["heldout_original_only_calib"]["per_proj_combined"]["evasion_jitter_bs90"] >= th["min_standard_hollow_tpr"]
        for m in expected_models
    )
    hypotheses["H4_catches_mild_noisy_lr64"] = (
        pooled_combined["evasion_noisy_lr64_mild"] >= th["min_mild_noisy_tpr"]
    )
    strong_evades_some = any(
        model_results[m]["heldout_original_only_calib"]["per_proj_combined"]["evasion_noisy_lr64_strong"]
        < th["max_strong_noisy_tpr_for_evasion"]
        for m in expected_models
    )
    strong_collapses_nll = all(
        model_results[m]["nll"]["variants"]["evasion_noisy_lr64_strong"]["delta_nll"]
        >= th["min_strong_noisy_delta_nll"]
        for m in expected_models
    )
    benign_keeps_nll = all(
        model_results[m]["nll"]["variants"][b]["delta_nll"] < th["max_benign_transform_delta_nll"]
        for m in expected_models for b in ("int8_per_channel", "int4_group128", "prune_10")
    )
    hypotheses["H5_strong_noise_utility_cliff"] = strong_evades_some and strong_collapses_nll and benign_keeps_nll

    # Strip internal keys before saving
    clean_models = {}
    for m in expected_models:
        clean_models[m] = {k: v for k, v in model_results[m].items() if not k.startswith("_")}

    summary = {
        "total_layers": sum(clean_models[m]["n_layers"] for m in expected_models),
        "total_heldout_layers": total_heldout,
        "pooled_heldout_per_proj_combined": pooled_combined,
        "pooled_heldout_global_combined": pooled_global,
        "cross_model_transfer": cross_transfer,
        "models": clean_models,
    }
    all_checks = {**integrity, **hypotheses}
    return meta, summary, integrity, hypotheses, all_checks


def main():
    if len(sys.argv) != 3:
        print("usage: checker.py <raw_run.json> <result.json>", file=sys.stderr)
        sys.exit(2)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "FALSIFIER.json")) as f:
        th = json.load(f)["thresholds"]
    result = {}
    integrity_error = None
    try:
        with open(sys.argv[1]) as f:
            raw = json.load(f)
        meta, summary, integrity, hypotheses, all_checks = evaluate(raw, th)
        result["meta"] = meta
        result["summary"] = summary
        result["integrity_checks"] = integrity
        result["hypothesis_checks"] = hypotheses
        result["integrity_passed"] = all(integrity.values())
        result["hypothesis_passed"] = all(hypotheses.values())
        result["passed"] = all(all_checks.values())
        result["failed_checks"] = [k for k, v in all_checks.items() if not v]
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as e:
        integrity_error = f"{type(e).__name__}: {e}"
        result["integrity_passed"] = False
        result["hypothesis_passed"] = False
        result["passed"] = False
        result["integrity_error"] = integrity_error
        result["failed_checks"] = ["integrity_error"]

    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps({
        "integrity_passed": result["integrity_passed"],
        "hypothesis_passed": result["hypothesis_passed"],
        "passed": result["passed"],
        "failed": result["failed_checks"],
        "integrity_error": integrity_error,
    }))
    if not result["integrity_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
