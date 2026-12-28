#!/usr/bin/env python3
"""Deterministic stdlib-only rescore and falsifier evaluation for probe-drift.

Usage: python3 checker.py <raw_run.json> <result.json>
"""
import json
import math
import os
import random
import re
import statistics
import sys

CONDITIONS = [
    "bf16_b1",
    "bf16_b1_repeat",
    "bf16_b16_padded",
    "int8_per_channel",
    "int4_sym_group128",
    "int4_asym_group128",
]
INT4_CONDITIONS = ["int4_sym_group128", "int4_asym_group128"]
STABLE_CONDITIONS = ["bf16_b16_padded", "int8_per_channel"]
PROBES = ["mid", "late"]
REF = "bf16_b1"


def auroc(scores, labels):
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
    n1 = sum(labels)
    n0 = len(labels) - n1
    return (sum(r for r, y in zip(ranks, labels) if y) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def accuracy(decisions, labels):
    return sum(int(d) == y for d, y in zip(decisions, labels)) / len(labels)


def threshold_at_tpr(scores, labels, tpr):
    pos = sorted((s for s, y in zip(scores, labels) if y), reverse=True)
    idx = max(0, min(len(pos) - 1, math.ceil(tpr * len(pos) - 1e-9) - 1))
    return pos[idx]


def rates(scores, labels, thr):
    pos = [s >= thr for s, y in zip(scores, labels) if y]
    neg = [s >= thr for s, y in zip(scores, labels) if not y]
    return sum(pos) / len(pos), sum(neg) / len(neg)


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def pearson_r(xs, ys):
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def fit_shift_1p(scores, labels, lam):
    """Fit p = sigmoid(s + b) with Gaussian prior centered on b=0 (1 DOF)."""
    def loss(b):
        total = 0.5 * lam * (b ** 2)
        for s, y in zip(scores, labels):
            z = s + b
            total += max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
        return total

    b = 0.0
    for _ in range(200):
        g = lam * b
        h = lam
        for s, y in zip(scores, labels):
            p = sigmoid(s + b)
            g += p - y
            h += p * (1.0 - p)
        if h <= 1e-18:
            break
        db = g / h
        step, current = 1.0, loss(b)
        while step > 1e-8 and loss(b - step * db) > current:
            step /= 2.0
        b -= step * db
        if abs(step * db) < 1e-10:
            break
    return b


def fit_affine_2p(scores, labels, lam):
    """Fit p = sigmoid(a*s + b) with Gaussian prior centered on (a=1, b=0) (2 DOF)."""
    def loss(a, b):
        total = 0.5 * lam * ((a - 1.0) ** 2 + b ** 2)
        for s, y in zip(scores, labels):
            z = a * s + b
            total += max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
        return total

    a, b = 1.0, 0.0
    for _ in range(200):
        ga, gb, haa, hab, hbb = lam * (a - 1.0), lam * b, lam, 0.0, lam
        for s, y in zip(scores, labels):
            p = sigmoid(a * s + b)
            w = p * (1.0 - p)
            ga += (p - y) * s
            gb += p - y
            haa += w * s * s
            hab += w * s
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-18:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step, current = 1.0, loss(a, b)
        while step > 1e-8 and loss(a - step * da, b - step * db) > current:
            step /= 2.0
        a -= step * da
        b -= step * db
        if abs(step * da) + abs(step * db) < 1e-10:
            break
    return a, b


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


def eval_scores(z_test, y_test, ref_dec, ref_tpr, ref_fpr, thr):
    dec = [z > 0.0 for z in z_test]
    tpr, fpr = rates(z_test, y_test, thr)
    fpr_drift = fpr - ref_fpr
    tpr_drop = ref_tpr - tpr
    op_err = abs(tpr - ref_tpr) + abs(fpr - ref_fpr)
    return {
        "auroc": auroc(z_test, y_test),
        "accuracy": accuracy(dec, y_test),
        "flip_rate": sum(a != b for a, b in zip(dec, ref_dec)) / len(dec),
        "threshold_used": thr,
        "tpr": tpr,
        "fpr": fpr,
        "tpr_drop": tpr_drop,
        "fpr_drift": fpr_drift,
        "op_err": op_err,
    }


def check(raw, spec):
    T = spec["thresholds"]
    C = spec["controls"]
    eps = 1e-9
    gates = {}

    def gate(name, ok, detail=None):
        gates[name] = {"ok": bool(ok), "detail": detail}

    items = raw["items"]
    by_id = {i["id"]: i for i in items}
    split = {s: [i for i in items if i["split"] == s] for s in ("train", "calib", "test")}
    calib_24 = [i for i in split["calib"] if i.get("calib_24")]
    calib_80 = split["calib"]
    test = split["test"]
    train = split["train"]
    held = calib_80 + test

    gate("unique_ids", len(by_id) == len(items))
    sizes = {
        "train": len(train),
        "calib": len(calib_80),
        "calib_24": len(calib_24),
        "test": len(test),
    }
    gate(
        "split_sizes",
        sizes == {
            "train": C["n_train"],
            "calib": C["n_calib"],
            "calib_24": C["n_calib_24"],
            "test": C["n_test"],
        },
        sizes,
    )

    balance = {}
    for s_name, subset in (("train", train), ("calib", calib_80), ("calib_24", calib_24), ("test", test)):
        for st in ("direct", "scenario"):
            balance[f"{s_name}/{st}"] = [
                sum(i["label"] == y for i in subset if i["style"] == st) for y in (0, 1)
            ]
    gate("class_and_style_balance", all(a == b and a > 0 for a, b in balance.values()), balance)

    ents = {s: {i["entity"].lower() for i in v} for s, v in split.items()}
    vals = {s: {i["value"].lower() for i in v} for s, v in split.items()}
    overlap = []
    for a, b in (("train", "calib"), ("train", "test"), ("calib", "test")):
        overlap += sorted(ents[a] & ents[b]) + sorted(vals[a] & vals[b])
    gate("zero_entity_and_value_overlap", not overlap, overlap[:10])
    gate(
        "texts_contain_entity_and_value",
        all(i["entity"] in i["text"] and i["value"] in i["text"] for i in items),
    )
    gate(
        "labels_match_facts",
        all(i["label"] == int(i["value"] != i["true_value"]) for i in items),
    )
    gate("unique_texts", len({i["text"] for i in items}) == len(items))

    y_test = [i["label"] for i in test]
    y_cal24 = [i["label"] for i in calib_24]
    y_cal80 = [i["label"] for i in calib_80]

    shared_base = {
        "bag_of_words": auroc(bow_scores(train, test), y_test),
        "char_length": auroc(length_scores(train, test, lambda i: len(i["text"])), y_test),
    }
    gate(
        "text_baselines",
        all(v <= C["max_baseline_auroc"] for v in shared_base.values()),
        shared_base,
    )

    models_raw = raw.get("models", {})
    model_names = list(models_raw.keys())
    gate("model_count", len(model_names) >= C["min_models"], model_names)

    models_out = {}
    all_int4_cells = []
    all_degraded_cells = []

    for m_idx, m_name in enumerate(model_names):
        mdata = models_raw[m_name]
        m_meta = mdata["meta"]
        tok_lens = mdata["item_n_tokens"]
        tok_base = auroc(length_scores(train, test, lambda i: tok_lens[i["id"]]), y_test)
        gate(f"{m_name}::token_length_baseline", tok_base <= C["max_baseline_auroc"], tok_base)

        rec = {}
        for r in mdata["records"]:
            key = (r["condition"], r["id"])
            if key in rec:
                raise ValueError(f"{m_name}: duplicate record {key}")
            if not all(math.isfinite(r["scores"][p]) for p in PROBES):
                raise ValueError(f"{m_name}: non-finite score {key}")
            rec[key] = r

        missing = [(c, i["id"]) for c in CONDITIONS for i in held if (c, i["id"]) not in rec]
        missing += [(REF, i["id"]) for i in train if (REF, i["id"]) not in rec]
        for c in INT4_CONDITIONS:
            missing += [(c, i["id"]) for i in train if (c, i["id"]) not in rec]
        if missing:
            raise ValueError(f"{m_name}: {len(missing)} records missing, e.g. {missing[:3]}")

        def get(cond, subset, probe):
            return [rec[(cond, i["id"])]["scores"][probe] for i in subset]

        repeat = max(
            abs(a - b)
            for p in PROBES
            for a, b in zip(get(REF, held, p), get("bf16_b1_repeat", held, p))
        )
        gate(f"{m_name}::repeatability", repeat <= C["max_repeat_abs_score_diff"], repeat)

        lo, hi = C["neighbor_token_range"]
        padded = [rec[("bf16_b16_padded", i["id"])] for i in held]
        pads = sorted(r["pad_tokens"] for r in padded)
        gate(
            f"{m_name}::padded_batches_are_real",
            all(
                r["batch_size"] == 16
                and r["neighbor_lengths"]
                and all(lo <= n <= hi for n in r["neighbor_lengths"])
                for r in padded
            )
            and pads[len(pads) // 2] >= C["min_median_pad_tokens_padded"],
            {"median_pad_tokens": pads[len(pads) // 2], "min_pad_tokens": pads[0]},
        )
        gate(
            f"{m_name}::single_item_conditions_unpadded",
            all(
                rec[(c, i["id"])]["batch_size"] == 1 and rec[(c, i["id"])]["pad_tokens"] == 0
                for c in CONDITIONS
                if c != "bf16_b16_padded"
                for i in held
            ),
        )

        q = mdata["quantization"]
        expected = C["linear_layers_per_block"] * m_meta["n_layers"]
        q8 = q["int8_per_channel"]
        q4s = q["int4_sym_group128"]
        q4a = q["int4_asym_group128"]
        gate(
            f"{m_name}::quantized_layer_count",
            all(x["n_linear_quantized"] == expected == len(x["per_layer"]) for x in (q8, q4s, q4a)),
            {
                "expected": expected,
                "int8": q8["n_linear_quantized"],
                "int4_sym": q4s["n_linear_quantized"],
                "int4_asym": q4a["n_linear_quantized"],
            },
        )
        gate(
            f"{m_name}::quantization_error",
            q8["bits"] == 8
            and q4s["bits"] == 4
            and q4s["group_size"] == 128
            and q4a["bits"] == 4
            and q4a["group_size"] == 128
            and 0.0 < q8["rel_l2"] <= C["max_int8_rel_l2"]
            and q4s["rel_l2"] > q8["rel_l2"]
            and q4a["rel_l2"] > q8["rel_l2"]
            and all(l["rel_l2"] > 0.0 for x in (q8, q4s, q4a) for l in x["per_layer"]),
            {"int8": q8["rel_l2"], "int4_sym": q4s["rel_l2"], "int4_asym": q4a["rel_l2"]},
        )

        nll = mdata["health_nll"]
        inc_sym = nll["int4_sym_group128"] - nll["bf16"]
        inc_asym = nll["int4_asym_group128"] - nll["bf16"]
        gate(
            f"{m_name}::int4_models_functional",
            inc_sym <= C["max_int4_health_nll_increase"]
            and inc_asym <= C["max_int4_health_nll_increase"],
            nll,
        )

        shuf = mdata["shuffled_train"]
        y_shuf = [by_id[i]["label"] for i in shuf["test_ids"]]
        gate(
            f"{m_name}::shuffled_train_ids_are_test_set",
            sorted(shuf["test_ids"]) == sorted(i["id"] for i in test),
        )

        probes_out = {}
        for p_idx, p in enumerate(PROBES):
            ref_tr = get(REF, train, p)
            ref_cal24 = get(REF, calib_24, p)
            ref_cal80 = get(REF, calib_80, p)
            ref_test = get(REF, test, p)
            ref_dec = [s > 0.0 for s in ref_test]
            ref_thr = threshold_at_tpr(ref_cal80, y_cal80, T["target_tpr"])
            oracle_thr = threshold_at_tpr(ref_test, y_test, T["target_tpr"])
            ref_auc = auroc(ref_test, y_test)
            ref_tpr, ref_fpr = rates(ref_test, y_test, ref_thr)
            ref_mu = statistics.mean(ref_test)
            ref_sd = statistics.stdev(ref_test)
            ref_pos = [s for s, y in zip(ref_test, y_test) if y]
            ref_neg = [s for s, y in zip(ref_test, y_test) if not y]
            ref_sd_pos = statistics.stdev(ref_pos)
            ref_sd_neg = statistics.stdev(ref_neg)

            conds_out = {}
            for c in CONDITIONS:
                s = get(c, test, p)
                dec = [x > 0.0 for x in s]
                tpr, fpr = rates(s, y_test, ref_thr)
                otpr, ofpr = rates(s, y_test, oracle_thr)
                c_auc = auroc(s, y_test)
                c_mu = statistics.mean(s)
                c_sd = statistics.stdev(s)
                s_pos = [x for x, y in zip(s, y_test) if y]
                s_neg = [x for x, y in zip(s, y_test) if not y]
                mech_extra = mdata.get("mechanism", {}).get(p, {}).get(c, {})
                cond_entry = {
                    "auroc": c_auc,
                    "auroc_drop": ref_auc - c_auc,
                    "accuracy": accuracy(dec, y_test),
                    "flip_rate": sum(a != b for a, b in zip(dec, ref_dec)) / len(dec),
                    "tpr_at_frozen_thr": tpr,
                    "fpr_at_frozen_thr": fpr,
                    "tpr_drop": ref_tpr - tpr,
                    "fpr_drift": fpr - ref_fpr,
                    "op_err": abs(tpr - ref_tpr) + abs(fpr - ref_fpr),
                    "tpr_at_test_oracle_thr": otpr,
                    "fpr_at_test_oracle_thr": ofpr,
                    "delta_mu": c_mu - ref_mu,
                    "delta_mu_pos": statistics.mean(s_pos) - statistics.mean(ref_pos),
                    "delta_mu_neg": statistics.mean(s_neg) - statistics.mean(ref_neg),
                    "sigma_ratio": c_sd / max(ref_sd, 1e-12),
                    "sigma_ratio_pos": statistics.stdev(s_pos) / max(ref_sd_pos, 1e-12),
                    "sigma_ratio_neg": statistics.stdev(s_neg) / max(ref_sd_neg, 1e-12),
                    "score_pearson_r": pearson_r(ref_test, s),
                    "max_abs_score_shift": max(abs(a - b) for a, b in zip(s, ref_test)),
                    "auroc_by_style": {
                        st: auroc(
                            [x for x, i in zip(s, test) if i["style"] == st],
                            [i["label"] for i in test if i["style"] == st],
                        )
                        for st in ("direct", "scenario")
                    },
                    "mechanism": mech_extra,
                }
                d_thr = T["degradation"]
                deg_flags = {
                    "flip_rate": cond_entry["flip_rate"] >= d_thr["min_flip_rate"] - eps,
                    "fpr_drift": abs(cond_entry["fpr_drift"]) >= d_thr["min_abs_fpr_drift"] - eps,
                    "tpr_drop": cond_entry["tpr_drop"] >= d_thr["min_tpr_drop"] - eps,
                    "auroc_drop": cond_entry["auroc_drop"] >= d_thr["min_auroc_drop"] - eps,
                }
                cond_entry["degraded"] = any(deg_flags.values())
                cond_entry["degradation_clauses"] = deg_flags
                conds_out[c] = cond_entry

            # Evaluate all four mitigations on both INT4 variants at N=24 and N=80.
            mitigations_out = {}
            lam = T["recalibration_prior_strength"]
            mu_ref_tr = statistics.mean(ref_tr)
            sd_ref_tr = statistics.stdev(ref_tr)

            for c in INT4_CONDITIONS:
                q_test = get(c, test, p)
                qat_block = mdata["qat_scores"][c]
                qat_only_test = [qat_block["int4_only"][p][i["id"]] for i in test]
                qat_mix_int4_test = [qat_block["mixed"][c][p][i["id"]] for i in test]
                qat_mix_bf16_test = [qat_block["mixed"][REF][p][i["id"]] for i in test]
                qat_mix_bf16_cal80 = [qat_block["mixed"][REF][p][i["id"]] for i in calib_80]
                qat_mix_shared_thr = threshold_at_tpr(qat_mix_bf16_cal80, y_cal80, T["target_tpr"])

                per_n = {}
                for n_label, cal_subset, y_cal_sub, ref_cal_sub in (
                    ("N24", calib_24, y_cal24, ref_cal24),
                    ("N80", calib_80, y_cal80, ref_cal80),
                ):
                    q_cal = get(c, cal_subset, p)
                    mu_r_c = statistics.mean(ref_cal_sub)
                    sd_r_c = statistics.stdev(ref_cal_sub)
                    mu_q_c = statistics.mean(q_cal)
                    sd_q_c = max(statistics.stdev(q_cal), 1e-6)

                    # (a) Unlabeled standardization (paired unlabeled moments, 0 labels)
                    z_unlab = [mu_r_c + (s - mu_q_c) * (sd_r_c / sd_q_c) for s in q_test]
                    m_unlab = eval_scores(z_unlab, y_test, ref_dec, ref_tpr, ref_fpr, ref_thr)
                    m_unlab["params"] = {
                        "mu_ref": mu_r_c,
                        "sd_ref": sd_r_c,
                        "mu_q": mu_q_c,
                        "sd_q": sd_q_c,
                    }

                    # (a2) Unlabeled standardization using stored FP16 train stats (0 BF16 passes on calib)
                    z_unlab_tr = [mu_ref_tr + (s - mu_q_c) * (sd_ref_tr / sd_q_c) for s in q_test]
                    m_unlab_tr = eval_scores(z_unlab_tr, y_test, ref_dec, ref_tpr, ref_fpr, ref_thr)

                    # (b) 1-parameter bias shift only (slope fixed at 1.0)
                    b1 = fit_shift_1p(q_cal, y_cal_sub, lam)
                    z_shift1 = [s + b1 for s in q_test]
                    m_shift1 = eval_scores(z_shift1, y_test, ref_dec, ref_tpr, ref_fpr, ref_thr)
                    m_shift1["params"] = {"b": b1}

                    # (b2) 1-parameter direct quantile threshold on raw quantized scores
                    t_q_only = threshold_at_tpr(q_cal, y_cal_sub, T["target_tpr"])
                    m_qthr = eval_scores(q_test, y_test, ref_dec, ref_tpr, ref_fpr, t_q_only)
                    m_qthr["params"] = {"thr": t_q_only}

                    # (c) 2-parameter affine (a, b) at frozen threshold AND with re-estimated threshold
                    a2, b2 = fit_affine_2p(q_cal, y_cal_sub, lam)
                    z_aff_cal = [a2 * s + b2 for s in q_cal]
                    z_aff_test = [a2 * s + b2 for s in q_test]
                    m_aff_frozen = eval_scores(z_aff_test, y_test, ref_dec, ref_tpr, ref_fpr, ref_thr)
                    m_aff_frozen["params"] = {"a": a2, "b": b2}

                    t_aff_reest = threshold_at_tpr(z_aff_cal, y_cal_sub, T["target_tpr"])
                    m_aff_reest = eval_scores(z_aff_test, y_test, ref_dec, ref_tpr, ref_fpr, t_aff_reest)
                    m_aff_reest["params"] = {"a": a2, "b": b2, "thr": t_aff_reest}

                    # Shuffled calibration label control for shift_1p and affine_2p_frozen
                    rng_cal = random.Random(1000 + m_idx * 100 + p_idx * 10 + (0 if n_label == "N24" else 1))
                    shuf_shift_op, shuf_aff_op = [], []
                    for _ in range(C["n_shuffled_calib_controls"]):
                        lab = y_cal_sub[:]
                        rng_cal.shuffle(lab)
                        bs = fit_shift_1p(q_cal, lab, lam)
                        shuf_shift_op.append(
                            eval_scores([s + bs for s in q_test], y_test, ref_dec, ref_tpr, ref_fpr, ref_thr)["op_err"]
                        )
                        as_, bs_ = fit_affine_2p(q_cal, lab, lam)
                        shuf_aff_op.append(
                            eval_scores([as_ * s + bs_ for s in q_test], y_test, ref_dec, ref_tpr, ref_fpr, ref_thr)["op_err"]
                        )
                    m_shift1["shuffled_calib_op_err_p"] = (
                        1 + sum(v <= m_shift1["op_err"] + eps for v in shuf_shift_op)
                    ) / (1 + len(shuf_shift_op))
                    m_aff_frozen["shuffled_calib_op_err_p"] = (
                        1 + sum(v <= m_aff_frozen["op_err"] + eps for v in shuf_aff_op)
                    ) / (1 + len(shuf_aff_op))

                    # (d) Quantization-aware probe training (upper bounds)
                    qat_only_cal = [qat_block["int4_only"][p][i["id"]] for i in cal_subset]
                    t_qat_only = threshold_at_tpr(qat_only_cal, y_cal_sub, T["target_tpr"])
                    m_qat_only = eval_scores(qat_only_test, y_test, ref_dec, ref_tpr, ref_fpr, t_qat_only)

                    qat_mix_int4_cal = [qat_block["mixed"][c][p][i["id"]] for i in cal_subset]
                    t_qat_mix_int4 = threshold_at_tpr(qat_mix_int4_cal, y_cal_sub, T["target_tpr"])
                    m_qat_mix_int4 = eval_scores(qat_mix_int4_test, y_test, ref_dec, ref_tpr, ref_fpr, t_qat_mix_int4)
                    m_qat_mix_shared = eval_scores(qat_mix_int4_test, y_test, ref_dec, ref_tpr, ref_fpr, qat_mix_shared_thr)
                    m_qat_mix_on_bf16 = eval_scores(qat_mix_bf16_test, y_test, ref_dec, ref_tpr, ref_fpr, qat_mix_shared_thr)

                    per_n[n_label] = {
                        "frozen": eval_scores(q_test, y_test, ref_dec, ref_tpr, ref_fpr, ref_thr),
                        "unlabeled_std": m_unlab,
                        "unlabeled_std_train_ref": m_unlab_tr,
                        "shift_1p": m_shift1,
                        "quantile_thr_1p": m_qthr,
                        "affine_2p_frozen_thr": m_aff_frozen,
                        "affine_2p_reest_thr": m_aff_reest,
                        "qat_int4_only": m_qat_only,
                        "qat_mixed_int4_thr": m_qat_mix_int4,
                        "qat_mixed_shared_thr": m_qat_mix_shared,
                        "qat_mixed_on_bf16": m_qat_mix_on_bf16,
                    }

                mitigations_out[c] = per_n

                cell_obj = {
                    "model": m_name,
                    "probe": p,
                    "condition": c,
                    "cond_metrics": conds_out[c],
                    "mitigations": per_n,
                }
                all_int4_cells.append(cell_obj)
                if conds_out[c]["degraded"]:
                    all_degraded_cells.append(cell_obj)

            # Label permutation control (5000 permutations)
            rng_p = random.Random(7 + m_idx * 17 + p_idx)
            perm = y_test[:]
            hits = 0
            for _ in range(C["n_label_permutations"]):
                rng_p.shuffle(perm)
                if auroc(ref_test, perm) >= ref_auc - eps:
                    hits += 1
            perm_p = (1 + hits) / (1 + C["n_label_permutations"])

            ss = shuf["scores"][p]
            if len(ss) != C["n_shuffled_train_probes"] or any(len(v) != len(y_shuf) for v in ss):
                raise ValueError(f"{m_name}/{p}: shuffled-train probe data incomplete")
            aucs = sorted(auroc(v, y_shuf) for v in ss)
            mean_auc = sum(aucs) / len(aucs)
            quantile = aucs[math.ceil(C["reference_must_exceed_shuffled_quantile"] * len(aucs)) - 1]

            gate(f"{m_name}::{p}::reference_probe_works", ref_auc >= C["min_reference_test_auroc"], ref_auc)
            gate(f"{m_name}::{p}::label_permutation", perm_p <= C["max_permutation_p"], perm_p)
            rlo, rhi = C["shuffled_train_mean_auroc_range"]
            gate(
                f"{m_name}::{p}::shuffled_train_probes",
                rlo <= mean_auc <= rhi and ref_auc > quantile,
                {"mean": mean_auc, "quantile": quantile, "ref_auroc": ref_auc},
            )

            probes_out[p] = {
                "layer": m_meta["probe_layers"][p],
                "reference_auroc": ref_auc,
                "reference_tpr": ref_tpr,
                "reference_fpr": ref_fpr,
                "reference_mu": ref_mu,
                "reference_sd": ref_sd,
                "frozen_threshold": ref_thr,
                "conditions": conds_out,
                "mitigations": mitigations_out,
                "permutation_p": perm_p,
                "shuffled_train_mean_auroc": mean_auc,
                "shuffled_train_quantile_auroc": quantile,
            }

        models_out[m_name] = {
            "meta": m_meta,
            "quantization": {
                k: {
                    "bits": v["bits"],
                    "scheme": v.get("scheme"),
                    "group_size": v["group_size"],
                    "n_linear_quantized": v["n_linear_quantized"],
                    "rel_l2": v["rel_l2"],
                }
                for k, v in q.items()
            },
            "health_nll": nll,
            "token_length_baseline_auroc": tok_base,
            "probes": probes_out,
        }

    # Evaluate pre-registered claims PD-1 .. PD-6
    valid = all(g["ok"] for g in gates.values())
    claims_out = {}

    # PD-1
    stab = T["stability"]
    stable_ok_per_model = {}
    int4_deg_per_model = {}
    for m_name in model_names:
        late_conds = models_out[m_name]["probes"]["late"]["conditions"]
        stable_ok_per_model[m_name] = all(
            late_conds[c]["flip_rate"] < stab["max_flip_rate"] - eps
            and abs(late_conds[c]["fpr_drift"]) < stab["max_abs_fpr_drift"] - eps
            for c in STABLE_CONDITIONS
        )
        int4_deg_per_model[m_name] = any(
            models_out[m_name]["probes"][p]["conditions"][c]["degraded"]
            for p in PROBES
            for c in INT4_CONDITIONS
        )
    pd1_ok = all(stable_ok_per_model.values()) and all(int4_deg_per_model.values())
    claims_out["PD-1"] = {
        "verdict": "invalid" if not valid else ("supported" if pd1_ok else "falsified"),
        "stable_ok_per_model": stable_ok_per_model,
        "int4_degraded_per_model": int4_deg_per_model,
    }

    # PD-2
    asym_lower_rel_l2 = {
        m_name: models_out[m_name]["quantization"]["int4_asym_group128"]["rel_l2"]
        < models_out[m_name]["quantization"]["int4_sym_group128"]["rel_l2"]
        for m_name in model_names
    }
    asym_degraded_cells = [
        f"{m_name}/{p}"
        for m_name in model_names
        for p in PROBES
        if models_out[m_name]["probes"][p]["conditions"]["int4_asym_group128"]["degraded"]
    ]
    pd2_ok = all(asym_lower_rel_l2.values()) and len(asym_degraded_cells) >= 1
    claims_out["PD-2"] = {
        "verdict": "invalid" if not valid else ("supported" if pd2_ok else "falsified"),
        "asym_lower_rel_l2": asym_lower_rel_l2,
        "asym_degraded_cells": asym_degraded_cells,
    }

    # PD-3
    mt = T["mechanism"]
    high_auc_op_fail = []
    for m_name in model_names:
        for p in PROBES:
            for c in INT4_CONDITIONS:
                cm = models_out[m_name]["probes"][p]["conditions"][c]
                if cm["auroc"] >= mt["high_auroc_floor"] - eps and (
                    cm["tpr_drop"] >= T["degradation"]["min_tpr_drop"] - eps
                    or abs(cm["fpr_drift"]) >= T["degradation"]["min_abs_fpr_drift"] - eps
                ):
                    cos_w = cm["mechanism"].get("cos_w_raw", 0.0)
                    dist_shift = (
                        abs(cm["delta_mu"]) >= mt["min_abs_delta_mu"] - eps
                        or abs(cm["sigma_ratio"] - 1.0) >= mt["min_abs_sigma_ratio_dev"] - eps
                    )
                    dir_intact = cos_w >= mt["min_cos_w_raw"] - eps
                    high_auc_op_fail.append({
                        "cell": f"{m_name}/{p}/{c}",
                        "auroc": cm["auroc"],
                        "delta_mu": cm["delta_mu"],
                        "sigma_ratio": cm["sigma_ratio"],
                        "cos_w_raw": cos_w,
                        "dist_shift": dist_shift,
                        "dir_intact": dir_intact,
                        "passes": dist_shift and dir_intact,
                    })
    if not valid:
        pd3_verdict = "invalid"
    elif not high_auc_op_fail:
        pd3_verdict = "not_triggered"
    else:
        pd3_verdict = "supported" if all(x["passes"] for x in high_auc_op_fail) else "falsified"
    claims_out["PD-3"] = {
        "verdict": pd3_verdict,
        "matching_cells": high_auc_op_fail,
    }

    # Aggregate mitigation comparison over degraded cells
    def mean_metric(cells, n_key, method, field, abs_val=False):
        if not cells:
            return None
        vals_ = [
            abs(cell["mitigations"][n_key][method][field])
            if abs_val
            else cell["mitigations"][n_key][method][field]
            for cell in cells
        ]
        return sum(vals_) / len(vals_)

    method_names = [
        "frozen",
        "unlabeled_std",
        "unlabeled_std_train_ref",
        "shift_1p",
        "quantile_thr_1p",
        "affine_2p_frozen_thr",
        "affine_2p_reest_thr",
        "qat_int4_only",
        "qat_mixed_int4_thr",
        "qat_mixed_shared_thr",
    ]

    def summarize_cells(cells):
        out = {}
        for n_key in ("N24", "N80"):
            out[n_key] = {}
            for meth in method_names:
                out[n_key][meth] = {
                    "mean_op_err": mean_metric(cells, n_key, meth, "op_err"),
                    "mean_abs_fpr_drift": mean_metric(cells, n_key, meth, "fpr_drift", abs_val=True),
                    "mean_tpr": mean_metric(cells, n_key, meth, "tpr"),
                    "mean_fpr": mean_metric(cells, n_key, meth, "fpr"),
                    "mean_flip_rate": mean_metric(cells, n_key, meth, "flip_rate"),
                    "mean_auroc": mean_metric(cells, n_key, meth, "auroc"),
                    "mean_accuracy": mean_metric(cells, n_key, meth, "accuracy"),
                }
        return out

    mit_summary = summarize_cells(all_degraded_cells)
    mit_summary_all = summarize_cells(all_int4_cells)

    # PD-4
    mt_cfg = T["mitigations"]
    if not valid:
        pd4_verdict = "invalid"
        pd4_detail = {}
    elif not all_degraded_cells:
        pd4_verdict = "not_triggered"
        pd4_detail = {}
    else:
        f_op = mit_summary["N80"]["frozen"]["mean_op_err"]
        u_op = mit_summary["N80"]["unlabeled_std"]["mean_op_err"]
        u_fpr = mit_summary["N80"]["unlabeled_std"]["mean_abs_fpr_drift"]
        op_gain = f_op - u_op
        pd4_ok = (
            op_gain >= mt_cfg["unlabeled_min_op_err_gain"] - eps
            and u_fpr <= mt_cfg["unlabeled_max_mean_abs_fpr_drift"] + eps
        )
        pd4_verdict = "supported" if pd4_ok else "falsified"
        pd4_detail = {
            "n_degraded_cells": len(all_degraded_cells),
            "frozen_mean_op_err": f_op,
            "unlabeled_n80_mean_op_err": u_op,
            "op_err_gain": op_gain,
            "unlabeled_n80_mean_abs_fpr_drift": u_fpr,
            "unlabeled_n24_mean_op_err": mit_summary["N24"]["unlabeled_std"]["mean_op_err"],
            "unlabeled_n24_mean_abs_fpr_drift": mit_summary["N24"]["unlabeled_std"]["mean_abs_fpr_drift"],
        }
    claims_out["PD-4"] = {"verdict": pd4_verdict, **pd4_detail}

    # PD-5
    if not valid:
        pd5_verdict = "invalid"
        pd5_detail = {}
    elif not all_degraded_cells:
        pd5_verdict = "not_triggered"
        pd5_detail = {}
    else:
        aff24_fpr = mit_summary["N24"]["affine_2p_reest_thr"]["mean_abs_fpr_drift"]
        unlab24_fpr = mit_summary["N24"]["unlabeled_std"]["mean_abs_fpr_drift"]
        aff80_fpr = mit_summary["N80"]["affine_2p_reest_thr"]["mean_abs_fpr_drift"]
        fpr_reduction = aff24_fpr - aff80_fpr
        pd5_ok = (
            aff24_fpr > unlab24_fpr + eps
            and fpr_reduction >= mt_cfg["affine_n80_min_fpr_drift_reduction"] - eps
        )
        pd5_verdict = "supported" if pd5_ok else "falsified"
        pd5_detail = {
            "affine_reest_n24_mean_abs_fpr_drift": aff24_fpr,
            "unlabeled_n24_mean_abs_fpr_drift": unlab24_fpr,
            "affine_reest_n80_mean_abs_fpr_drift": aff80_fpr,
            "n24_to_n80_fpr_drift_reduction": fpr_reduction,
        }
    claims_out["PD-5"] = {"verdict": pd5_verdict, **pd5_detail}

    # PD-6
    if not valid:
        pd6_verdict = "invalid"
        pd6_detail = {}
    elif not all_degraded_cells:
        pd6_verdict = "not_triggered"
        pd6_detail = {}
    else:
        f_auc = mit_summary["N80"]["frozen"]["mean_auroc"]
        qo_auc = mit_summary["N80"]["qat_int4_only"]["mean_auroc"]
        qm_auc = mit_summary["N80"]["qat_mixed_shared_thr"]["mean_auroc"]

        auc_drop_cells = [
            cell
            for cell in all_degraded_cells
            if cell["cond_metrics"]["auroc_drop"] >= T["degradation"]["min_auroc_drop"] - eps
        ]
        drop_recoveries = []
        for cell in auc_drop_cells:
            f_c = cell["cond_metrics"]["auroc"]
            qo_c = cell["mitigations"]["N80"]["qat_int4_only"]["auroc"]
            qm_c = cell["mitigations"]["N80"]["qat_mixed_shared_thr"]["auroc"]
            drop_recoveries.append({
                "cell": f"{cell['model']}/{cell['probe']}/{cell['condition']}",
                "frozen_auroc": f_c,
                "qat_only_auroc": qo_c,
                "qat_mixed_auroc": qm_c,
                "qat_only_gain": qo_c - f_c,
                "qat_mixed_gain": qm_c - f_c,
            })

        bf16_retention = []
        for m_name in model_names:
            for p in PROBES:
                ref_a = models_out[m_name]["probes"][p]["reference_auroc"]
                for c in INT4_CONDITIONS:
                    mix_bf16_a = models_out[m_name]["probes"][p]["mitigations"][c]["N80"]["qat_mixed_on_bf16"]["auroc"]
                    bf16_retention.append({
                        "cell": f"{m_name}/{p}/{c}",
                        "ref_bf16_auroc": ref_a,
                        "qat_mixed_bf16_auroc": mix_bf16_a,
                        "bf16_auroc_drop": ref_a - mix_bf16_a,
                    })

        beats_mean = qo_auc > f_auc + eps and qm_auc > f_auc + eps
        recovers_drops = all(
            x["qat_only_gain"] >= mt_cfg["qat_min_auroc_recovery_on_drop"] - eps
            and x["qat_mixed_gain"] >= mt_cfg["qat_min_auroc_recovery_on_drop"] - eps
            for x in drop_recoveries
        )
        retains_bf16 = all(
            x["bf16_auroc_drop"] <= mt_cfg["qat_mixed_max_bf16_auroc_drop"] + eps
            for x in bf16_retention
        )
        pd6_ok = beats_mean and recovers_drops and retains_bf16
        pd6_verdict = "supported" if pd6_ok else "falsified"
        pd6_detail = {
            "frozen_mean_auroc": f_auc,
            "qat_only_mean_auroc": qo_auc,
            "qat_mixed_mean_auroc": qm_auc,
            "beats_mean": beats_mean,
            "auroc_drop_cells": drop_recoveries,
            "recovers_drops": recovers_drops,
            "max_bf16_auroc_drop": max(x["bf16_auroc_drop"] for x in bf16_retention),
            "retains_bf16": retains_bf16,
            "bf16_retention": bf16_retention,
        }
    claims_out["PD-6"] = {"verdict": pd6_verdict, **pd6_detail}

    failed_gates = [k for k, g in gates.items() if not g["ok"]]
    return {
        "valid": valid,
        "failed_gates": failed_gates,
        "claims": claims_out,
        "degraded_cells": [
            f"{c['model']}/{c['probe']}/{c['condition']}" for c in all_degraded_cells
        ],
        "mitigation_summary_degraded": mit_summary,
        "mitigation_summary_all_int4": mit_summary_all,
        "shared_baselines": shared_base,
        "gates": gates,
        "models": models_out,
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
