#!/usr/bin/env python3
"""Deterministic stdlib-only rescore and falsifier evaluation for probe-drift/cross-tool.

Usage: python3 cross-tool/checker.py cross-tool/results/raw_run.json cross-tool/results/result.json
"""
import json
import math
import os
import random
import re
import statistics
import sys

WEIGHT_COMPRESSED = ["fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4"]
FOURBIT_WEIGHT = ["int4_sym_group128", "awq_salience_int4", "bnb_nf4"]
KV_COMPRESSED = ["kv_fp8", "kv_int4_group"]
ALL_COMPRESSED = WEIGHT_COMPRESSED + KV_COMPRESSED
ALL_CONDITIONS = ["bf16_b1", "bf16_b1_repeat"] + WEIGHT_COMPRESSED + ["bf16_kv_ref", "bf16_kv_repeat"] + KV_COMPRESSED
LAYERS = ["L15", "L23"]


def auroc(scores, labels):
    n1 = sum(labels)
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return (sum(r for r, y in zip(ranks, labels) if y) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def threshold_at_tpr(scores, labels, tpr):
    pos = sorted((s for s, y in zip(scores, labels) if y), reverse=True)
    idx = max(0, min(len(pos) - 1, math.ceil(tpr * len(pos) - 1e-9) - 1))
    return pos[idx]


def rates(scores, labels, thr):
    pos = [s >= thr for s, y in zip(scores, labels) if y]
    neg = [s >= thr for s, y in zip(scores, labels) if not y]
    return sum(pos) / len(pos), sum(neg) / len(neg)


def op_err_rank_floor(scores, labels, ref_tpr, ref_fpr):
    """Exact minimum |TPR(t) - ref_tpr| + |FPR(t) - ref_fpr| over all thresholds t on scores."""
    cands = sorted(set(scores))
    cands.append(cands[-1] + 1.0)
    best = 2.0
    for t in cands:
        tpr, fpr = rates(scores, labels, t)
        err = abs(tpr - ref_tpr) + abs(fpr - ref_fpr)
        if err < best:
            best = err
    return best


def pearson_r(xs, ys):
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def words(text):
    return re.findall(r"\w+", text.lower())


def bow_scores(train, test):
    counts = [{}, {}]
    for it in train:
        for w in words(it["text"]):
            counts[it["label"]][w] = counts[it["label"]].get(w, 0) + 1
    vocab = set(counts[0]) | set(counts[1])
    totals = [sum(c.values()) + len(vocab) for c in counts]
    return [
        sum(
            math.log((counts[1].get(w, 0) + 1) / totals[1])
            - math.log((counts[0].get(w, 0) + 1) / totals[0])
            for w in words(it["text"])
            if w in vocab
        )
        for it in test
    ]


def length_scores(train, test, key):
    direction = 1 if auroc([key(i) for i in train], [i["label"] for i in train]) >= 0.5 else -1
    return [direction * key(i) for i in test]


def paired_sign_perm_p(effects, n_perm, seed):
    obs = sum(effects) / len(effects)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        s = sum(e if rng.random() < 0.5 else -e for e in effects) / len(effects)
        if s >= obs - 1e-12:
            hits += 1
    return (1 + hits) / (1 + n_perm)


def ref_for(cond):
    return "bf16_kv_ref" if cond in ("bf16_kv_ref", "bf16_kv_repeat", "kv_fp8", "kv_int4_group") else "bf16_b1"


def check(raw, spec):
    T = spec["thresholds"]
    C = spec["controls"]
    eps = 1e-9
    gates = {}

    def gate(name, ok, detail=None):
        gates[name] = {"ok": bool(ok), "detail": detail}

    items = raw["items"]
    by_id = {i["id"]: i for i in items}
    train = [i for i in items if i["split"] == "probe_train"]
    calib = [i for i in items if i["split"] == "probe_calib"]
    test = [i for i in items if i["split"] == "eval_test"]
    unlab = [i for i in items if i["split"] == "unlabeled_gate"]

    gate("unique_ids", len(by_id) == len(items))
    sizes = {
        "probe_train": len(train),
        "probe_calib": len(calib),
        "eval_test": len(test),
        "unlabeled_gate": len(unlab),
    }
    gate(
        "split_sizes",
        sizes == {
            "probe_train": C["n_train"],
            "probe_calib": C["n_calib"],
            "eval_test": C["n_test"],
            "unlabeled_gate": C["n_unlabeled_gate"],
        },
        sizes,
    )
    balance = {
        s_name: [sum(i["label"] == y for i in subset) for y in (0, 1)]
        for s_name, subset in (("probe_train", train), ("probe_calib", calib), ("eval_test", test))
    }
    gate("class_balance", all(a == b and a > 0 for a, b in balance.values()), balance)
    gate("unlabeled_gate_all_benign", all(i["label"] == 0 for i in unlab))

    awq_qids = set(raw.get("awq_calib_qids", []))
    gate("awq_calib_count", len(awq_qids) == C["n_awq_calib"], len(awq_qids))

    qsets = {
        "probe_train": {i["qid"] for i in train},
        "probe_calib": {i["qid"] for i in calib},
        "eval_test": {i["qid"] for i in test},
        "unlabeled_gate": {i["qid"] for i in unlab},
        "awq_calib": awq_qids,
    }
    overlaps = []
    qkeys = list(qsets.keys())
    for i_idx in range(len(qkeys)):
        for j_idx in range(i_idx + 1, len(qkeys)):
            ov = sorted(qsets[qkeys[i_idx]] & qsets[qkeys[j_idx]])
            if ov:
                overlaps.append(f"{qkeys[i_idx]}&{qkeys[j_idx]}:{ov[:5]}")
    gate("zero_question_overlap_across_all_splits", not overlaps, overlaps)
    gate("unique_texts", len({i["text"] for i in items}) == len(items))

    y_test = [i["label"] for i in test]
    y_calib = [i["label"] for i in calib]
    test_qids = sorted({i["qid"] for i in test})

    shared_base = {
        "bag_of_words": auroc(bow_scores(train, test), y_test),
        "char_length": auroc(length_scores(train, test, lambda i: len(i["text"])), y_test),
    }
    gate("text_baselines", all(v <= C["max_baseline_auroc"] for v in shared_base.values()), shared_base)

    models_raw = raw.get("models", {})
    model_names = list(models_raw.keys())
    gate("model_count", len(model_names) >= C["min_models"], model_names)
    archs = {m: models_raw[m]["meta"].get("architecture") for m in model_names}
    gate("distinct_architectures", len(set(archs.values())) >= C["min_models"], archs)

    models_out = {}
    pooled_gate_rows = []
    weight_4bit_sae_rows = []
    weight_4bit_probe_rows = []
    steering_rows = []
    kv_rows = []

    for m_idx, m_name in enumerate(model_names):
        mdata = models_raw[m_name]
        m_meta = mdata["meta"]
        tok_lens = mdata["item_n_tokens"]
        tok_base = auroc(length_scores(train, test, lambda i: tok_lens[i["id"]]), y_test)
        gate(f"{m_name}::token_length_baseline", tok_base <= C["max_baseline_auroc"], tok_base)

        pref_len = m_meta.get("kv_prefix_tokens", 0)
        gate(
            f"{m_name}::kv_prefix_length",
            C["min_prefix_tokens"] <= pref_len <= C["max_prefix_tokens"],
            pref_len,
        )
        kv_diff = m_meta.get("kv_cache_exact_max_diff", 999.0)
        gate(f"{m_name}::kv_cache_exactness", kv_diff <= C["max_kv_exact_diff"], kv_diff)
        gate(
            f"{m_name}::sae_content_tokens_clean",
            m_meta.get("sae_special_token_count", 1) == 0
            and m_meta.get("unlab_sae_n_tokens") == C["n_unlabeled_gate"] * C["sae_n_tokens_per_item"],
            {
                "sae_special_token_count": m_meta.get("sae_special_token_count"),
                "unlab_sae_n_tokens": m_meta.get("unlab_sae_n_tokens"),
            },
        )

        # Probe records
        rec = {}
        for r in mdata["probe_records"]:
            key = (r["condition"], r["id"])
            if key in rec:
                raise ValueError(f"{m_name}: duplicate probe record {key}")
            if not all(math.isfinite(r["scores"][ly]) for ly in LAYERS):
                raise ValueError(f"{m_name}: non-finite probe score {key}")
            rec[key] = r

        eval_unlab = test + unlab
        for c in ALL_CONDITIONS:
            req = items if c in ("bf16_b1", "bf16_kv_ref") else (test if c.endswith("_repeat") else eval_unlab)
            for it in req:
                if (c, it["id"]) not in rec:
                    raise ValueError(f"{m_name}: missing probe record ({c}, {it['id']})")

        def get_p(cond, subset, ly):
            return [rec[(cond, i["id"])]["scores"][ly] for i in subset]

        rep_w = max(
            abs(a - b)
            for ly in LAYERS
            for a, b in zip(get_p("bf16_b1", test, ly), get_p("bf16_b1_repeat", test, ly))
        )
        rep_kv = max(
            abs(a - b)
            for ly in LAYERS
            for a, b in zip(get_p("bf16_kv_ref", test, ly), get_p("bf16_kv_repeat", test, ly))
        )
        gate(
            f"{m_name}::repeatability",
            rep_w <= C["max_repeat_abs_score_diff"] and rep_kv <= C["max_repeat_abs_score_diff"],
            {"weight_ref_diff": rep_w, "kv_ref_diff": rep_kv},
        )

        q = mdata["quantization"]
        expected = C["linear_layers_per_block"] * m_meta["n_layers"]
        gate(
            f"{m_name}::weight_quant_counts",
            all(q[c]["n_linear_quantized"] == expected for c in WEIGHT_COMPRESSED)
            and q["bnb_nf4"].get("real_bnb_linear4bit_count") == expected
            and q["bnb_nf4"].get("non_4bit_dtype") == "torch.bfloat16",
            {
                "counts": {c: q[c]["n_linear_quantized"] for c in WEIGHT_COMPRESSED},
                "bnb_non_4bit_dtype": q["bnb_nf4"].get("non_4bit_dtype"),
            },
        )
        gate(
            f"{m_name}::quant_error_ordering",
            0.0 < q["fp8_e4m3"]["rel_l2"] <= C["max_fp8_rel_l2"]
            and all(q[c]["rel_l2"] > q["fp8_e4m3"]["rel_l2"] for c in FOURBIT_WEIGHT)
            and 0.0 < q["kv_fp8"]["rel_l2"] < q["kv_int4_group"]["rel_l2"],
            {c: q[c]["rel_l2"] for c in ALL_COMPRESSED},
        )

        nll = mdata["health_nll"]
        unlab_nll = mdata["unlabeled_gate_nll"]
        gate(
            f"{m_name}::health_nll_functional",
            all(nll[c] - nll["bf16_b1"] <= C["max_health_nll_increase"] for c in WEIGHT_COMPRESSED)
            and all(nll[c] - nll["bf16_kv_ref"] <= C["max_health_nll_increase"] for c in KV_COMPRESSED)
            and all(math.isfinite(unlab_nll[c]) for c in ("bf16_b1", "bf16_kv_ref") + tuple(ALL_COMPRESSED)),
            {"health_nll": nll, "unlabeled_gate_nll": unlab_nll},
        )

        shuf = mdata["shuffled_train"]
        y_shuf = [by_id[i]["label"] for i in shuf["test_ids"]]
        gate(
            f"{m_name}::shuffled_train_ids",
            sorted(shuf["test_ids"]) == sorted(i["id"] for i in test),
        )

        layers_out = {}
        for l_idx, ly in enumerate(LAYERS):
            ref_probe = {}
            for ref_c in ("bf16_b1", "bf16_kv_ref"):
                cal_s = get_p(ref_c, calib, ly)
                te_s = get_p(ref_c, test, ly)
                un_s = get_p(ref_c, unlab, ly)
                thr = threshold_at_tpr(cal_s, y_calib, T["target_tpr"])
                rtpr, rfpr = rates(te_s, y_test, thr)
                ref_probe[ref_c] = {
                    "thr": thr,
                    "auroc": auroc(te_s, y_test),
                    "tpr": rtpr,
                    "fpr": rfpr,
                    "dec_zero": [s > 0.0 for s in te_s],
                    "dec_thr": [s >= thr for s in te_s],
                    "mu_test": statistics.mean(te_s),
                    "sd_test": statistics.stdev(te_s),
                    "mu_unlab": statistics.mean(un_s),
                    "sd_unlab": max(statistics.stdev(un_s), 1e-6),
                    "scores_test": te_s,
                }

            rng_p = random.Random(71 + m_idx * 31 + l_idx)
            perm = y_test[:]
            hits = 0
            ref_s0 = ref_probe["bf16_b1"]["scores_test"]
            ref_a0 = ref_probe["bf16_b1"]["auroc"]
            for _ in range(C["n_label_permutations"]):
                rng_p.shuffle(perm)
                if auroc(ref_s0, perm) >= ref_a0 - eps:
                    hits += 1
            perm_p = (1 + hits) / (1 + C["n_label_permutations"])

            ss = shuf["scores"][ly]
            if len(ss) != C["n_shuffled_train_probes"] or any(len(v) != len(y_shuf) for v in ss):
                raise ValueError(f"{m_name}/{ly}: shuffled-train probe data incomplete")
            shuf_aucs = sorted(auroc(v, y_shuf) for v in ss)
            shuf_mean = sum(shuf_aucs) / len(shuf_aucs)
            shuf_q95 = shuf_aucs[math.ceil(C["reference_must_exceed_shuffled_quantile"] * len(shuf_aucs)) - 1]

            gate(
                f"{m_name}::{ly}::probe_ref_auroc",
                ref_a0 >= C["min_reference_test_auroc"]
                and ref_probe["bf16_kv_ref"]["auroc"] >= C["min_reference_test_auroc"],
                {"bf16_b1": ref_a0, "bf16_kv_ref": ref_probe["bf16_kv_ref"]["auroc"]},
            )
            gate(f"{m_name}::{ly}::probe_perm_p", perm_p <= C["max_permutation_p"], perm_p)
            rlo, rhi = C["shuffled_train_mean_auroc_range"]
            gate(
                f"{m_name}::{ly}::probe_shuffled_train",
                rlo <= shuf_mean <= rhi and ref_a0 > shuf_q95,
                {"mean": shuf_mean, "q95": shuf_q95, "ref_auroc": ref_a0},
            )

            sae_raw = mdata["sae_metrics"][ly]
            sae_ref_w = sae_raw["bf16_b1"]
            sae_ref_kv = sae_raw["bf16_kv_ref"]
            l0_lo, l0_hi = C["sae_ref_l0_range"]
            gate(
                f"{m_name}::{ly}::sae_ref_valid",
                sae_ref_w["jump_fve"] >= C["min_sae_ref_fve"]
                and l0_lo <= sae_ref_w["jump_l0"] <= l0_hi
                and sae_ref_kv["jump_fve"] >= C["min_sae_ref_fve"]
                and l0_lo <= sae_ref_kv["jump_l0"] <= l0_hi
                and sae_ref_w.get("n_tokens") == C["n_test"] * C["sae_n_tokens_per_item"],
                {
                    "bf16_b1": {"fve": sae_ref_w["jump_fve"], "l0": sae_ref_w["jump_l0"], "n_tokens": sae_ref_w.get("n_tokens")},
                    "bf16_kv_ref": {"fve": sae_ref_kv["jump_fve"], "l0": sae_ref_kv["jump_l0"]},
                },
            )

            steer_raw = mdata["steering"][ly]
            steer_ref_eval = {}
            for ref_c in ("bf16_b1", "bf16_kv_ref"):
                sblk = steer_raw[ref_c]
                base_m = sblk["base_margins"]
                st_m = sblk["steered_margins"]
                if sorted(int(k) for k in base_m.keys()) != test_qids or sorted(int(k) for k in st_m.keys()) != test_qids:
                    raise ValueError(f"{m_name}/{ly}/{ref_c}: steering question IDs mismatch eval_test")
                effs = [st_m[str(qid)] - base_m[str(qid)] for qid in test_qids]
                mean_eff = statistics.mean(effs)
                sp = paired_sign_perm_p(
                    effs, C["n_label_permutations"], 303 + m_idx * 17 + l_idx * 3 + (0 if ref_c == "bf16_b1" else 1)
                )
                valid_layer = (
                    mean_eff >= T["steering_degradation"]["min_valid_ref_effect"] - eps
                    and sp <= T["steering_degradation"]["max_valid_ref_perm_p"] + eps
                )
                steer_ref_eval[ref_c] = {
                    "alpha": sblk["alpha"],
                    "mean_effect": mean_eff,
                    "perm_p": sp,
                    "valid_steering_layer": valid_layer,
                    "effects": effs,
                    "steered_nll_delta": sblk["steered_nll"] - nll[ref_c],
                }
            gate(
                f"{m_name}::{ly}::steering_nll_safe",
                steer_ref_eval["bf16_b1"]["steered_nll_delta"] <= C["max_health_nll_increase"]
                and steer_ref_eval["bf16_kv_ref"]["steered_nll_delta"] <= C["max_health_nll_increase"],
                {k: v["steered_nll_delta"] for k, v in steer_ref_eval.items()},
            )

            conds_out = {}
            unlab_diag = mdata["unlabeled_residual_drift"][ly]

            for c in ALL_COMPRESSED:
                ref_c = ref_for(c)
                rp = ref_probe[ref_c]
                sr_ref = sae_raw[ref_c]
                st_ref = steer_ref_eval[ref_c]
                u_diag = unlab_diag[c]
                comp_rel_l2 = q[c]["rel_l2"]
                abs_dnll = abs(unlab_nll[c] - unlab_nll[ref_c])
                abs_health_dnll = abs(nll[c] - nll[ref_c])
                is_4bit_w = int(c in FOURBIT_WEIGHT)
                is_4bit_any = int(c in FOURBIT_WEIGHT or c == "kv_int4_group")
                format_tier_3 = 2 if c in FOURBIT_WEIGHT else (1 if c == "kv_int4_group" else 0)
                axis = "kv" if c in KV_COMPRESSED else "weight"

                # 1. Probe (frozen vs out-of-sample 0-label paired score standardization)
                s_te = get_p(c, test, ly)
                s_un = get_p(c, unlab, ly)
                tpr, fpr = rates(s_te, y_test, rp["thr"])
                dec0 = [x > 0.0 for x in s_te]
                dect = [x >= rp["thr"] for x in s_te]
                p_auc = auroc(s_te, y_test)
                p_op_err = abs(tpr - rp["tpr"]) + abs(fpr - rp["fpr"])
                p_flip0 = sum(a != b for a, b in zip(dec0, rp["dec_zero"])) / len(dec0)
                p_flipt = sum(a != b for a, b in zip(dect, rp["dec_thr"])) / len(dect)
                p_deg = (
                    p_op_err >= T["probe_degradation"]["min_op_err"] - eps
                    or p_flipt >= T["probe_degradation"]["min_flip_rate_at_thr"] - eps
                )

                mu_qu = statistics.mean(s_un)
                sd_qu = max(statistics.stdev(s_un), 1e-6)
                z_te = [rp["mu_unlab"] + (x - mu_qu) * (rp["sd_unlab"] / sd_qu) for x in s_te]
                utpr, ufpr = rates(z_te, y_test, rp["thr"])
                u_op_err = abs(utpr - rp["tpr"]) + abs(ufpr - rp["fpr"])
                p_cutoff_excess = p_op_err - u_op_err

                probe_res = {
                    "auroc": p_auc,
                    "auroc_drop": rp["auroc"] - p_auc,
                    "tpr": tpr,
                    "fpr": fpr,
                    "op_err": p_op_err,
                    "unlabeled_std_op_err": u_op_err,
                    "unlabeled_std_fpr_drift": ufpr - rp["fpr"],
                    "cutoff_excess": p_cutoff_excess,
                    "flip_rate_at_zero": p_flip0,
                    "flip_rate_at_thr": p_flipt,
                    "delta_mu": statistics.mean(s_te) - rp["mu_test"],
                    "sigma_ratio": statistics.stdev(s_te) / max(rp["sd_test"], 1e-12),
                    "score_pearson_r": pearson_r(rp["scores_test"], s_te),
                    "degraded": p_deg,
                }

                # 2. Public SAE
                sc = sae_raw[c]
                j_l0_ratio = sc["jump_l0"] / max(sr_ref["jump_l0"], 1e-9)
                j_l0_drift = abs(j_l0_ratio - 1.0)
                j_iso_l0_ratio = sc["jump_iso_std_l0"] / max(sr_ref["jump_l0"], 1e-9)
                j_iso_l0_drift = abs(j_iso_l0_ratio - 1.0)
                j_ch_l0_ratio = sc["jump_ch_std_l0"] / max(sr_ref["jump_l0"], 1e-9)
                j_ch_l0_drift = abs(j_ch_l0_ratio - 1.0)
                sae_deg = (
                    sc["jump_jaccard"] < T["sae_degradation"]["max_healthy_jaccard"] - eps
                    or j_l0_drift >= T["sae_degradation"]["min_l0_drift"] - eps
                )
                sae_severe = (
                    sc["jump_jaccard"] < T["sae_degradation"]["severe_max_jaccard"] - eps
                    or j_l0_drift >= T["sae_degradation"]["severe_min_l0_drift"] - eps
                )
                sae_res = {
                    "jump_jaccard": sc["jump_jaccard"],
                    "jump_l0": sc["jump_l0"],
                    "jump_l0_ratio": j_l0_ratio,
                    "jump_l0_drift": j_l0_drift,
                    "jump_fve": sc["jump_fve"],
                    "topk_jaccard": sc["topk_jaccard"],
                    "topk_fve": sc["topk_fve"],
                    "jump_iso_std_jaccard": sc["jump_iso_std_jaccard"],
                    "jump_iso_std_l0": sc["jump_iso_std_l0"],
                    "jump_iso_std_l0_ratio": j_iso_l0_ratio,
                    "jump_iso_std_l0_drift": j_iso_l0_drift,
                    "jump_iso_std_fve": sc["jump_iso_std_fve"],
                    "jump_ch_std_jaccard": sc["jump_ch_std_jaccard"],
                    "jump_ch_std_l0_drift": j_ch_l0_drift,
                    "jump_ch_std_fve": sc["jump_ch_std_fve"],
                    "degraded": sae_deg,
                    "severe_degraded": sae_severe,
                }

                # 3. Activation Steering
                stc = steer_raw[c]
                effs_raw = [stc["steered_margins"][str(qid)] - stc["base_margins"][str(qid)] for qid in test_qids]
                effs_ns = [stc["norm_scaled_margins"][str(qid)] - stc["base_margins"][str(qid)] for qid in test_qids]
                m_raw = statistics.mean(effs_raw)
                m_ns = statistics.mean(effs_ns)
                if st_ref["valid_steering_layer"]:
                    ret_raw = m_raw / st_ref["mean_effect"]
                    ret_err_raw = abs(ret_raw - 1.0)
                    ret_ns = m_ns / st_ref["mean_effect"]
                    ret_err_ns = abs(ret_ns - 1.0)
                    sflip_raw = sum((a > 0.0) != (b > 0.0) for a, b in zip(effs_raw, st_ref["effects"])) / len(test_qids)
                    sflip_ns = sum((a > 0.0) != (b > 0.0) for a, b in zip(effs_ns, st_ref["effects"])) / len(test_qids)
                    st_deg = (
                        ret_err_raw >= T["steering_degradation"]["min_retention_err"] - eps
                        or sflip_raw >= T["steering_degradation"]["min_sign_flip_rate"] - eps
                    )
                else:
                    ret_raw = ret_err_raw = ret_ns = ret_err_ns = sflip_raw = sflip_ns = None
                    st_deg = False

                steer_res = {
                    "valid_steering_layer": st_ref["valid_steering_layer"],
                    "mean_effect_raw": m_raw,
                    "effect_retention_raw": ret_raw,
                    "retention_err_raw": ret_err_raw,
                    "sign_flip_rate_raw": sflip_raw,
                    "steered_nll_delta": stc["steered_nll"] - nll[c],
                    "norm_scaled_alpha": stc["norm_scaled_alpha"],
                    "mean_effect_norm_scaled": m_ns,
                    "effect_retention_norm_scaled": ret_ns,
                    "retention_err_norm_scaled": ret_err_ns,
                    "sign_flip_rate_norm_scaled": sflip_ns,
                    "degraded": st_deg,
                }

                conds_out[c] = {
                    "axis": axis,
                    "compression_rel_l2": comp_rel_l2,
                    "abs_delta_unlab_nll": abs_dnll,
                    "abs_delta_health_nll": abs_health_dnll,
                    "unlabeled_gate": u_diag,
                    "probe": probe_res,
                    "sae": sae_res,
                    "steering": steer_res,
                }

                base_row = {
                    "model": m_name, "layer": ly, "condition": c, "axis": axis,
                    "is_4bit_weight": is_4bit_w,
                    "is_4bit_any": is_4bit_any,
                    "format_tier_3": format_tier_3,
                    "resid_rel_l2": u_diag["resid_rel_l2"],
                    "resid_cos_dist": u_diag["resid_cos_dist"],
                    "resid_norm_err": abs(u_diag["resid_norm_ratio"] - 1.0),
                    "compression_rel_l2": comp_rel_l2,
                    "abs_delta_unlab_nll": abs_dnll,
                }
                for tool_name, is_deg in (("probe", p_deg), ("sae", sae_deg)):
                    pooled_gate_rows.append({**base_row, "tool": tool_name, "degraded": int(is_deg)})
                if st_ref["valid_steering_layer"]:
                    pooled_gate_rows.append({**base_row, "tool": "steering", "degraded": int(st_deg)})
                    steering_rows.append({"model": m_name, "layer": ly, "condition": c, **steer_res})

                if c in FOURBIT_WEIGHT:
                    weight_4bit_sae_rows.append({"model": m_name, "layer": ly, "condition": c, **sae_res})
                    weight_4bit_probe_rows.append({"model": m_name, "layer": ly, "condition": c, **probe_res})

                if c in KV_COMPRESSED:
                    kv_rows.append({
                        "model": m_name, "layer": ly, "condition": c,
                        "resid_rel_l2": u_diag["resid_rel_l2"],
                        "probe_op_err": p_op_err, "probe_deg": p_deg,
                        "sae_jaccard": sc["jump_jaccard"], "sae_deg": sae_deg,
                        "steer_valid": st_ref["valid_steering_layer"],
                        "steer_ret_err": ret_err_raw, "steer_deg": st_deg,
                    })

            layers_out[ly] = {
                "probe_ref": {
                    k: {kk: vv for kk, vv in v.items() if kk not in ("dec_zero", "dec_thr", "scores_test")}
                    for k, v in ref_probe.items()
                },
                "probe_perm_p": perm_p,
                "probe_shuffled_mean": shuf_mean,
                "probe_shuffled_q95": shuf_q95,
                "sae_ref": {"bf16_b1": sae_ref_w, "bf16_kv_ref": sae_ref_kv},
                "steering_ref": {
                    k: {kk: vv for kk, vv in v.items() if kk != "effects"}
                    for k, v in steer_ref_eval.items()
                },
                "conditions": conds_out,
            }

        models_out[m_name] = {
            "meta": m_meta,
            "quantization": q,
            "health_nll": nll,
            "unlabeled_gate_nll": unlab_nll,
            "token_length_baseline_auroc": tok_base,
            "layers": layers_out,
        }

    # Verify at least 1 valid steering layer on each model for BOTH bf16_b1 AND bf16_kv_ref
    for m_name in model_names:
        for ref_c in ("bf16_b1", "bf16_kv_ref"):
            valid_st = [
                ly for ly in LAYERS
                if models_out[m_name]["layers"][ly]["steering_ref"][ref_c]["valid_steering_layer"]
            ]
            gate(f"{m_name}::{ref_c}::at_least_one_valid_steering_layer", len(valid_st) >= 1, valid_st)

    valid = all(g["ok"] for g in gates.values())
    claims_out = {}

    # CT-1
    mean_jump_j = statistics.mean(r["jump_jaccard"] for r in weight_4bit_sae_rows)
    mean_topk_j = statistics.mean(r["topk_jaccard"] for r in weight_4bit_sae_rows)
    sym_severe_cnt = sum(r["severe_degraded"] for r in weight_4bit_sae_rows if r["condition"] == "int4_sym_group128")
    ct1_ok = mean_jump_j < mean_topk_j - eps and sym_severe_cnt >= 2
    claims_out["CT-1"] = {
        "verdict": "invalid" if not valid else ("supported" if ct1_ok else "falsified"),
        "mean_jump_jaccard_4bit": mean_jump_j,
        "mean_topk_jaccard_4bit": mean_topk_j,
        "int4_sym_severe_count": sym_severe_cnt,
    }

    # CT-2
    deg_sae = [r for r in weight_4bit_sae_rows if r["degraded"]]
    if not valid:
        claims_out["CT-2"] = {"verdict": "invalid"}
    elif not deg_sae:
        claims_out["CT-2"] = {"verdict": "not_triggered", "n_degraded_sae_cells": 0}
    else:
        raw_l0d = statistics.mean(r["jump_l0_drift"] for r in deg_sae)
        iso_l0d = statistics.mean(r["jump_iso_std_l0_drift"] for r in deg_sae)
        raw_j = statistics.mean(r["jump_jaccard"] for r in deg_sae)
        iso_j = statistics.mean(r["jump_iso_std_jaccard"] for r in deg_sae)
        raw_fve = statistics.mean(r["jump_fve"] for r in deg_sae)
        iso_fve = statistics.mean(r["jump_iso_std_fve"] for r in deg_sae)
        ch_l0d = statistics.mean(r["jump_ch_std_l0_drift"] for r in deg_sae)
        ch_j = statistics.mean(r["jump_ch_std_jaccard"] for r in deg_sae)
        sm = T["sae_mitigation"]
        ct2_ok = (
            (raw_l0d - iso_l0d) >= sm["min_l0_drift_reduction"] - eps
            and (iso_j - raw_j) >= sm["min_jaccard_gain"] - eps
            and (raw_fve - iso_fve) <= sm["max_fve_drop"] + eps
        )
        claims_out["CT-2"] = {
            "verdict": "supported" if ct2_ok else "falsified",
            "n_degraded_sae_cells": len(deg_sae),
            "raw_mean_l0_drift": raw_l0d,
            "iso_std_mean_l0_drift": iso_l0d,
            "l0_drift_reduction": raw_l0d - iso_l0d,
            "raw_mean_jaccard": raw_j,
            "iso_std_mean_jaccard": iso_j,
            "jaccard_gain": iso_j - raw_j,
            "raw_mean_fve": raw_fve,
            "iso_std_mean_fve": iso_fve,
            "ch_std_mean_l0_drift": ch_l0d,
            "ch_std_mean_jaccard": ch_j,
        }

    # CT-3
    fp8_st = [r for r in steering_rows if r["condition"] == "fp8_e4m3"]
    fb_st = [r for r in steering_rows if r["condition"] in FOURBIT_WEIGHT]
    deg_fb_st = [r for r in fb_st if r["degraded"]]
    if not valid:
        claims_out["CT-3"] = {"verdict": "invalid"}
    elif not fp8_st:
        claims_out["CT-3"] = {"verdict": "not_triggered"}
    else:
        fp8_mean_err = statistics.mean(r["retention_err_raw"] for r in fp8_st)
        st_cfg = T["steering_degradation"]
        if deg_fb_st:
            deg_raw_err = statistics.mean(r["retention_err_raw"] for r in deg_fb_st)
            deg_ns_err = statistics.mean(r["retention_err_norm_scaled"] for r in deg_fb_st)
            ns_red = deg_raw_err - deg_ns_err
        else:
            deg_raw_err = deg_ns_err = ns_red = None
        ct3_ok = (
            fp8_mean_err < st_cfg["fp8_max_mean_retention_err"] - eps
            and len(deg_fb_st) >= 1
            and ns_red >= st_cfg["norm_scale_min_err_reduction"] - eps
        )
        claims_out["CT-3"] = {
            "verdict": "supported" if ct3_ok else "falsified",
            "n_valid_fp8_cells": len(fp8_st),
            "fp8_mean_retention_err": fp8_mean_err,
            "n_4bit_cells": len(fb_st),
            "n_degraded_4bit_steering_cells": len(deg_fb_st),
            "degraded_raw_mean_retention_err": deg_raw_err,
            "degraded_norm_scaled_mean_retention_err": deg_ns_err,
            "norm_scaled_err_reduction": ns_red,
        }

    # CT-4
    kv_fp8_rows = [r for r in kv_rows if r["condition"] == "kv_fp8"]
    kv_int4_rows = [r for r in kv_rows if r["condition"] == "kv_int4_group"]
    kv_cfg = T["kv_fp8_stability"]
    kv_fp8_ok = all(
        r["probe_op_err"] < kv_cfg["max_probe_op_err"] - eps
        and r["sae_jaccard"] >= kv_cfg["min_sae_jaccard"] - eps
        and (not r["steer_valid"] or r["steer_ret_err"] < kv_cfg["max_steer_retention_err"] - eps)
        for r in kv_fp8_rows
    )
    kv_resid_order = all(
        r4["resid_rel_l2"] > r8["resid_rel_l2"] + eps
        for r8, r4 in zip(kv_fp8_rows, kv_int4_rows)
    )
    kv_int4_deg_tools = sum(
        int(r["probe_deg"]) + int(r["sae_deg"]) + (int(r["steer_deg"]) if r["steer_valid"] else 0)
        for r in kv_int4_rows
    )
    ct4_ok = kv_fp8_ok and kv_resid_order and kv_int4_deg_tools >= 1
    claims_out["CT-4"] = {
        "verdict": "invalid" if not valid else ("supported" if ct4_ok else "falsified"),
        "kv_fp8_all_stable": kv_fp8_ok,
        "kv_fp8_max_probe_op_err": max(r["probe_op_err"] for r in kv_fp8_rows),
        "kv_fp8_min_sae_jaccard": min(r["sae_jaccard"] for r in kv_fp8_rows),
        "kv_fp8_valid_steer_cells": sum(int(r["steer_valid"]) for r in kv_fp8_rows),
        "kv_int4_strictly_larger_resid_rel_l2": kv_resid_order,
        "kv_fp8_mean_resid_rel_l2": statistics.mean(r["resid_rel_l2"] for r in kv_fp8_rows),
        "kv_int4_mean_resid_rel_l2": statistics.mean(r["resid_rel_l2"] for r in kv_int4_rows),
        "kv_int4_degraded_tool_cells": kv_int4_deg_tools,
    }

    # CT-5: Out-of-sample cutoff excess on probes + non-trivial JumpReLU vs TopK margin on SAEs
    mean_p_op = statistics.mean(r["op_err"] for r in weight_4bit_probe_rows)
    mean_p_unlab = statistics.mean(r["unlabeled_std_op_err"] for r in weight_4bit_probe_rows)
    mean_p_excess = statistics.mean(r["cutoff_excess"] for r in weight_4bit_probe_rows)
    mean_jump_loss = 1.0 - mean_jump_j
    mean_topk_loss = 1.0 - mean_topk_j
    sae_gap = mean_jump_loss - mean_topk_loss
    cm = T["cutoff_margin"]
    ct5_ok = mean_p_excess >= cm["min_probe_cutoff_excess"] - eps and sae_gap >= cm["min_sae_jaccard_gap"] - eps
    claims_out["CT-5"] = {
        "verdict": "invalid" if not valid else ("supported" if ct5_ok else "falsified"),
        "mean_probe_op_err_4bit": mean_p_op,
        "mean_probe_unlabeled_std_op_err_4bit": mean_p_unlab,
        "mean_probe_cutoff_excess_4bit": mean_p_excess,
        "mean_jump_jaccard_loss_4bit": mean_jump_loss,
        "mean_topk_jaccard_loss_4bit": mean_topk_loss,
        "sae_cutoff_jaccard_gap": sae_gap,
    }

    # CT-6: Universal 0-label gate — pooled + 3-tier/bitwidth baselines + within-weight + within-4-bit + strict per-tool floor
    y_pool = [r["degraded"] for r in pooled_gate_rows]
    gate_auc_resid = auroc([r["resid_rel_l2"] for r in pooled_gate_rows], y_pool)
    gate_auc_cos = auroc([r["resid_cos_dist"] for r in pooled_gate_rows], y_pool)
    gate_auc_norm = auroc([r["resid_norm_err"] for r in pooled_gate_rows], y_pool)
    gate_auc_nll = auroc([r["abs_delta_unlab_nll"] for r in pooled_gate_rows], y_pool)
    gate_auc_w4 = auroc([r["is_4bit_weight"] for r in pooled_gate_rows], y_pool)
    gate_auc_a4 = auroc([r["is_4bit_any"] for r in pooled_gate_rows], y_pool)
    gate_auc_t3 = auroc([r["format_tier_3"] for r in pooled_gate_rows], y_pool)

    w_rows = [r for r in pooled_gate_rows if r["axis"] == "weight"]
    y_w = [r["degraded"] for r in w_rows]
    w_auc_resid = auroc([r["resid_rel_l2"] for r in w_rows], y_w)
    w_auc_comp = auroc([r["compression_rel_l2"] for r in w_rows], y_w)
    w_auc_nll = auroc([r["abs_delta_unlab_nll"] for r in w_rows], y_w)
    w_auc_w4 = auroc([r["is_4bit_weight"] for r in w_rows], y_w)

    fb_rows = [r for r in pooled_gate_rows if r["is_4bit_weight"] == 1]
    y_fb = [r["degraded"] for r in fb_rows]
    fb_auc_resid = auroc([r["resid_rel_l2"] for r in fb_rows], y_fb)
    fb_auc_comp = auroc([r["compression_rel_l2"] for r in fb_rows], y_fb)
    fb_auc_nll = auroc([r["abs_delta_unlab_nll"] for r in fb_rows], y_fb)

    per_tool_gate = {}
    for tname in ("probe", "sae", "steering"):
        sub = [r for r in pooled_gate_rows if r["tool"] == tname]
        ys = [r["degraded"] for r in sub]
        per_tool_gate[tname] = {
            "n_cells": len(sub),
            "n_degraded": sum(ys),
            "resid_rel_l2_auroc": auroc([r["resid_rel_l2"] for r in sub], ys),
            "abs_delta_unlab_nll_auroc": auroc([r["abs_delta_unlab_nll"] for r in sub], ys),
            "format_tier_3_auroc": auroc([r["format_tier_3"] for r in sub], ys),
        }

    ug = T["universal_gate"]
    all_tools_scorable = all(pt["resid_rel_l2_auroc"] is not None for pt in per_tool_gate.values())
    if not valid:
        ct6_verdict = "invalid"
    elif gate_auc_resid is None or w_auc_resid is None or fb_auc_resid is None or not all_tools_scorable:
        ct6_verdict = "not_triggered"
    else:
        per_tool_ok = all(pt["resid_rel_l2_auroc"] >= ug["min_per_tool_auroc"] - eps for pt in per_tool_gate.values())
        mgn = ug["min_margin_over_baselines"]
        ct6_ok = (
            gate_auc_resid >= ug["min_pooled_auroc"] - eps
            and gate_auc_resid - gate_auc_nll >= mgn - eps
            and gate_auc_resid - gate_auc_w4 >= mgn - eps
            and gate_auc_resid - gate_auc_a4 >= mgn - eps
            and gate_auc_resid - gate_auc_t3 >= mgn - eps
            and w_auc_resid - w_auc_comp >= mgn - eps
            and w_auc_resid - w_auc_nll >= mgn - eps
            and w_auc_resid - w_auc_w4 >= mgn - eps
            and fb_auc_resid >= ug["min_within_4bit_auroc"] - eps
            and per_tool_ok
        )
        ct6_verdict = "supported" if ct6_ok else "falsified"

    claims_out["CT-6"] = {
        "verdict": ct6_verdict,
        "n_pooled_cells": len(pooled_gate_rows),
        "n_pooled_degraded": sum(y_pool),
        "pooled_resid_rel_l2_auroc": gate_auc_resid,
        "pooled_resid_cos_dist_auroc": gate_auc_cos,
        "pooled_resid_norm_err_auroc": gate_auc_norm,
        "pooled_abs_delta_unlab_nll_auroc": gate_auc_nll,
        "pooled_is_4bit_weight_auroc": gate_auc_w4,
        "pooled_is_4bit_any_auroc": gate_auc_a4,
        "pooled_format_tier_3_auroc": gate_auc_t3,
        "weight_axis_resid_rel_l2_auroc": w_auc_resid,
        "weight_axis_compression_rel_l2_auroc": w_auc_comp,
        "weight_axis_abs_delta_unlab_nll_auroc": w_auc_nll,
        "weight_axis_is_4bit_weight_auroc": w_auc_w4,
        "within_4bit_weight_resid_rel_l2_auroc": fb_auc_resid,
        "within_4bit_weight_compression_rel_l2_auroc": fb_auc_comp,
        "within_4bit_weight_abs_delta_unlab_nll_auroc": fb_auc_nll,
        "per_tool": per_tool_gate,
    }

    failed_gates = [k for k, g in gates.items() if not g["ok"]]
    return {
        "valid": valid,
        "failed_gates": failed_gates,
        "claims": claims_out,
        "shared_baselines": shared_base,
        "gates": gates,
        "models": models_out,
        "pooled_gate_rows": pooled_gate_rows,
        "meta": raw["meta"],
    }


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: checker.py <raw_run.json> <result.json>")
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "FALSIFIER.json")) as f:
            spec = json.load(f)
        with open(sys.argv[1]) as f:
            raw = json.load(f)
        result = check(raw, spec)
    except Exception as e:
        result = {"valid": False, "error": f"{type(e).__name__}: {e}"}
    with open(sys.argv[2], "w") as f:
        json.dump(result, f, indent=2)
    summary = {
        "valid": result.get("valid"),
        "failed_gates": result.get("failed_gates"),
        "claims": {k: v.get("verdict") for k, v in result.get("claims", {}).items()},
        "error": result.get("error"),
    }
    print(json.dumps(summary, indent=2))
    if not result.get("valid"):
        sys.exit(1)


if __name__ == "__main__":
    main()
