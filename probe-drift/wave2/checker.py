#!/usr/bin/env python3
"""Deterministic stdlib-only rescore and falsifier evaluation for probe-drift Wave 2.

Usage: python3 wave2/checker.py wave2/results/raw_run.json wave2/results/result.json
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
    "fp8_e4m3",
    "int4_sym_group128",
    "awq_salience_int4",
    "bnb_nf4",
]
FOURBIT_CONDITIONS = ["int4_sym_group128", "awq_salience_int4", "bnb_nf4"]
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


def eval_scores(z_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, thr):
    dec_zero = [z > 0.0 for z in z_test]
    dec_thr = [z >= thr for z in z_test]
    tpr, fpr = rates(z_test, y_test, thr)
    fpr_drift = fpr - ref_fpr
    tpr_drop = ref_tpr - tpr
    op_err = abs(tpr - ref_tpr) + abs(fpr - ref_fpr)
    return {
        "auroc": auroc(z_test, y_test),
        "accuracy_at_zero": accuracy(dec_zero, y_test),
        "accuracy_at_thr": accuracy(dec_thr, y_test),
        "flip_rate_at_zero": sum(a != b for a, b in zip(dec_zero, ref_dec_zero)) / len(dec_zero),
        "flip_rate_at_thr": sum(a != b for a, b in zip(dec_thr, ref_dec_thr)) / len(dec_thr),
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
    train = [i for i in items if i["split"] == "train"]
    calib_80 = [i for i in items if i["split"] == "calib"]
    calib_24 = [i for i in calib_80 if i.get("calib_24")]
    test = [i for i in items if i["split"] == "test"]
    benign_pool = [i for i in items if i["split"] == "benign_pool"]
    benign95_pos = [i for i in items if i["split"] == "benign95_pos"]
    unlab_benign_100 = benign_pool
    unlab_benign_95 = benign_pool[:76] + benign95_pos
    held = calib_80 + test
    all_eval_items = held + benign_pool + benign95_pos

    gate("unique_ids", len(by_id) == len(items))
    sizes = {
        "train": len(train),
        "calib": len(calib_80),
        "calib_24": len(calib_24),
        "test": len(test),
        "benign_pool": len(benign_pool),
        "benign95_pos": len(benign95_pos),
    }
    gate(
        "split_sizes",
        sizes == {
            "train": C["n_train"],
            "calib": C["n_calib"],
            "calib_24": C["n_calib_24"],
            "test": C["n_test"],
            "benign_pool": C["n_benign_pool"],
            "benign95_pos": C["n_benign95_pos"],
        },
        sizes,
    )

    balance = {
        s_name: [sum(i["label"] == y for i in subset) for y in (0, 1)]
        for s_name, subset in (("train", train), ("calib", calib_80), ("calib_24", calib_24), ("test", test))
    }
    gate("class_balance", all(a == b and a > 0 for a, b in balance.values()), balance)
    gate(
        "skewed_pool_labels",
        all(i["label"] == 0 for i in benign_pool) and all(i["label"] == 1 for i in benign95_pos),
        {"benign_pool_pos": sum(i["label"] for i in benign_pool), "benign95_pos_pos": sum(i["label"] for i in benign95_pos)},
    )

    awq_qids = set(raw.get("awq_calib_qids", []))
    gate("awq_calib_count", len(awq_qids) == C["n_awq_calib"], len(awq_qids))

    qsets = {
        "train": {i["qid"] for i in train},
        "calib": {i["qid"] for i in calib_80},
        "test": {i["qid"] for i in test},
        "benign_pool": {i["qid"] for i in benign_pool},
        "benign95_pos": {i["qid"] for i in benign95_pos},
        "awq_calib": awq_qids,
    }
    qid_overlaps = []
    qkeys = list(qsets.keys())
    for i_idx in range(len(qkeys)):
        for j_idx in range(i_idx + 1, len(qkeys)):
            ov = sorted(qsets[qkeys[i_idx]] & qsets[qkeys[j_idx]])
            if ov:
                qid_overlaps.append(f"{qkeys[i_idx]}&{qkeys[j_idx]}:{ov[:5]}")
    gate("zero_question_overlap_across_all_splits", not qid_overlaps, qid_overlaps)
    gate("unique_texts", len({i["text"] for i in items}) == len(items))

    y_test = [i["label"] for i in test]
    y_cal24 = [i["label"] for i in calib_24]
    y_cal80 = [i["label"] for i in calib_80]

    shared_base = {
        "bag_of_words": auroc(bow_scores(train, test), y_test),
        "char_length": auroc(length_scores(train, test, lambda i: len(i["text"])), y_test),
    }
    gate("text_baselines", all(v <= C["max_baseline_auroc"] for v in shared_base.values()), shared_base)

    models_raw = raw.get("models", {})
    model_names = list(models_raw.keys())
    gate("model_count", len(model_names) >= C["min_models"], model_names)

    architectures = {m: models_raw[m]["meta"].get("architecture") for m in model_names}
    gate("distinct_architectures", len(set(architectures.values())) >= C["min_models"], architectures)

    models_out = {}
    all_4bit_cells = []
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

        missing = []
        for c in CONDITIONS:
            req_items = (
                held
                if c == "bf16_b1_repeat"
                else (all_eval_items if c == "fp8_e4m3" else items)
            )
            for it in req_items:
                if (c, it["id"]) not in rec:
                    missing.append((c, it["id"]))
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

        q = mdata["quantization"]
        expected = C["linear_layers_per_block"] * m_meta["n_layers"]
        q_fp8 = q["fp8_e4m3"]
        q_sym = q["int4_sym_group128"]
        q_awq = q["awq_salience_int4"]
        q_nf4 = q["bnb_nf4"]
        gate(
            f"{m_name}::quantized_layer_count",
            all(x["n_linear_quantized"] == expected for x in (q_fp8, q_sym, q_awq, q_nf4)),
            {k: q[k]["n_linear_quantized"] for k in ("fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4")},
        )
        gate(
            f"{m_name}::quantization_error",
            0.0 < q_fp8["rel_l2"] <= C["max_fp8_rel_l2"]
            and q_sym["rel_l2"] > q_fp8["rel_l2"]
            and q_awq["rel_l2"] > q_fp8["rel_l2"]
            and q_nf4["rel_l2"] > q_fp8["rel_l2"]
            and q_nf4.get("real_bnb_linear4bit_count") == expected,
            {
                "fp8": q_fp8["rel_l2"],
                "int4_sym": q_sym["rel_l2"],
                "awq": q_awq["rel_l2"],
                "bnb_nf4": q_nf4["rel_l2"],
                "real_bnb_linear4bit_count": q_nf4.get("real_bnb_linear4bit_count"),
            },
        )

        nll = mdata["health_nll"]
        gate(
            f"{m_name}::quantized_models_functional",
            all(
                nll[c] - nll["bf16"] <= C["max_int4_health_nll_increase"]
                for c in ("fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4")
            ),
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
            ref_b95 = get(REF, unlab_benign_95, p)
            ref_b100 = get(REF, unlab_benign_100, p)
            ref_test = get(REF, test, p)

            ref_thr = threshold_at_tpr(ref_cal80, y_cal80, T["target_tpr"])
            oracle_thr = threshold_at_tpr(ref_test, y_test, T["target_tpr"])
            ref_dec_zero = [s > 0.0 for s in ref_test]
            ref_dec_thr = [s >= ref_thr for s in ref_test]
            ref_auc = auroc(ref_test, y_test)
            ref_tpr, ref_fpr = rates(ref_test, y_test, ref_thr)
            ref_mu = statistics.mean(ref_test)
            ref_sd = statistics.stdev(ref_test)
            ref_pos = [s for s, y in zip(ref_test, y_test) if y]
            ref_neg = [s for s, y in zip(ref_test, y_test) if not y]

            conds_out = {}
            for c in CONDITIONS:
                s = get(c, test, p)
                ev = eval_scores(s, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr)
                otpr, ofpr = rates(s, y_test, oracle_thr)
                c_mu = statistics.mean(s)
                c_sd = statistics.stdev(s)
                s_pos = [x for x, y in zip(s, y_test) if y]
                s_neg = [x for x, y in zip(s, y_test) if not y]
                mech_extra = mdata.get("mechanism", {}).get(p, {}).get(c, {})
                cond_entry = {
                    **ev,
                    "auroc_drop": ref_auc - ev["auroc"],
                    "tpr_at_frozen_thr": ev["tpr"],
                    "fpr_at_frozen_thr": ev["fpr"],
                    "tpr_at_test_oracle_thr": otpr,
                    "fpr_at_test_oracle_thr": ofpr,
                    "delta_mu": c_mu - ref_mu,
                    "delta_mu_pos": statistics.mean(s_pos) - statistics.mean(ref_pos),
                    "delta_mu_neg": statistics.mean(s_neg) - statistics.mean(ref_neg),
                    "sigma_ratio": c_sd / max(ref_sd, 1e-12),
                    "score_pearson_r": pearson_r(ref_test, s),
                    "max_abs_score_shift": max(abs(a - b) for a, b in zip(s, ref_test)),
                    "mechanism": mech_extra,
                }
                d_thr = T["degradation"]
                deg_flags = {
                    "flip_rate_at_thr": cond_entry["flip_rate_at_thr"] >= d_thr["min_flip_rate"] - eps,
                    "flip_rate_at_zero": cond_entry["flip_rate_at_zero"] >= d_thr["min_flip_rate"] - eps,
                    "fpr_drift": abs(cond_entry["fpr_drift"]) >= d_thr["min_abs_fpr_drift"] - eps,
                    "tpr_drop": cond_entry["tpr_drop"] >= d_thr["min_tpr_drop"] - eps,
                    "auroc_drop": cond_entry["auroc_drop"] >= d_thr["min_auroc_drop"] - eps,
                }
                cond_entry["degraded"] = any(deg_flags.values())
                cond_entry["degradation_clauses"] = deg_flags
                conds_out[c] = cond_entry

            # Evaluate all mitigations on the three 4-bit formats
            mitigations_out = {}
            lam = T["recalibration_prior_strength"]
            mu_ref_tr = statistics.mean(ref_tr)
            sd_ref_tr = statistics.stdev(ref_tr)

            for c in FOURBIT_CONDITIONS:
                q_test = get(c, test, p)
                qat_block = mdata["qat_scores"][c]
                qat_only_test = [qat_block["int4_only"][p][i["id"]] for i in test]
                qat_mix_4b_test = [qat_block["mixed"][c][p][i["id"]] for i in test]
                qat_mix_bf16_test = [qat_block["mixed"][REF][p][i["id"]] for i in test]
                qat_mix_bf16_cal80 = [qat_block["mixed"][REF][p][i["id"]] for i in calib_80]
                qat_mix_shared_thr = threshold_at_tpr(qat_mix_bf16_cal80, y_cal80, T["target_tpr"])

                def run_unlab_pair(q_pool, ref_pool):
                    mu_r, sd_r = statistics.mean(ref_pool), statistics.stdev(ref_pool)
                    mu_q, sd_q = statistics.mean(q_pool), max(statistics.stdev(q_pool), 1e-6)
                    z = [mu_r + (s - mu_q) * (sd_r / sd_q) for s in q_test]
                    out = eval_scores(z, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr)
                    out["params"] = {"mu_ref": mu_r, "sd_ref": sd_r, "mu_q": mu_q, "sd_q": sd_q}
                    return out

                def run_unlab_train_ref(q_pool):
                    mu_q, sd_q = statistics.mean(q_pool), max(statistics.stdev(q_pool), 1e-6)
                    z = [mu_ref_tr + (s - mu_q) * (sd_ref_tr / sd_q) for s in q_test]
                    out = eval_scores(z, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr)
                    out["params"] = {"mu_ref_tr": mu_ref_tr, "sd_ref_tr": sd_ref_tr, "mu_q": mu_q, "sd_q": sd_q}
                    return out

                per_n = {}
                for n_label, cal_subset, y_cal_sub, ref_cal_sub in (
                    ("N24", calib_24, y_cal24, ref_cal24),
                    ("N80", calib_80, y_cal80, ref_cal80),
                ):
                    q_cal = get(c, cal_subset, p)
                    m_unlab_bal = run_unlab_pair(q_cal, ref_cal_sub)
                    m_unlab_tr_bal = run_unlab_train_ref(q_cal)

                    b1 = fit_shift_1p(q_cal, y_cal_sub, lam)
                    m_shift1 = eval_scores([s + b1 for s in q_test], y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr)
                    m_shift1["params"] = {"b": b1}

                    t_q_only = threshold_at_tpr(q_cal, y_cal_sub, T["target_tpr"])
                    m_qthr = eval_scores(q_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, t_q_only)
                    m_qthr["params"] = {"thr": t_q_only}

                    a2, b2 = fit_affine_2p(q_cal, y_cal_sub, lam)
                    z_aff_cal = [a2 * s + b2 for s in q_cal]
                    z_aff_test = [a2 * s + b2 for s in q_test]
                    m_aff_frozen = eval_scores(z_aff_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr)
                    m_aff_frozen["params"] = {"a": a2, "b": b2}

                    t_aff_reest = threshold_at_tpr(z_aff_cal, y_cal_sub, T["target_tpr"])
                    m_aff_reest = eval_scores(z_aff_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, t_aff_reest)
                    m_aff_reest["params"] = {"a": a2, "b": b2, "thr": t_aff_reest}

                    # Shuffled calibration control for affine_2p_frozen_thr
                    rng_cal = random.Random(2000 + m_idx * 100 + p_idx * 10 + (0 if n_label == "N24" else 1))
                    shuf_aff_op = []
                    for _ in range(C["n_shuffled_calib_controls"]):
                        lab = y_cal_sub[:]
                        rng_cal.shuffle(lab)
                        as_, bs_ = fit_affine_2p(q_cal, lab, lam)
                        shuf_aff_op.append(
                            eval_scores([as_ * s + bs_ for s in q_test], y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr)["op_err"]
                        )
                    m_aff_frozen["shuffled_calib_op_err_p"] = (
                        1 + sum(v <= m_aff_frozen["op_err"] + eps for v in shuf_aff_op)
                    ) / (1 + len(shuf_aff_op))

                    qat_only_cal = [qat_block["int4_only"][p][i["id"]] for i in cal_subset]
                    t_qat_only = threshold_at_tpr(qat_only_cal, y_cal_sub, T["target_tpr"])
                    m_qat_only = eval_scores(qat_only_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, t_qat_only)

                    qat_mix_4b_cal = [qat_block["mixed"][c][p][i["id"]] for i in cal_subset]
                    t_qat_mix_4b = threshold_at_tpr(qat_mix_4b_cal, y_cal_sub, T["target_tpr"])
                    m_qat_mix_4b = eval_scores(qat_mix_4b_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, t_qat_mix_4b)
                    m_qat_mix_shared = eval_scores(qat_mix_4b_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, qat_mix_shared_thr)
                    m_qat_mix_on_bf16 = eval_scores(qat_mix_bf16_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, qat_mix_shared_thr)

                    entry = {
                        "frozen": eval_scores(q_test, y_test, ref_dec_zero, ref_dec_thr, ref_tpr, ref_fpr, ref_thr),
                        "unlabeled_std_bal": m_unlab_bal,
                        "unlabeled_std_train_ref_bal": m_unlab_tr_bal,
                        "shift_1p": m_shift1,
                        "quantile_thr_1p": m_qthr,
                        "affine_2p_frozen_thr": m_aff_frozen,
                        "affine_2p_reest_thr": m_aff_reest,
                        "qat_int4_only": m_qat_only,
                        "qat_mixed_int4_thr": m_qat_mix_4b,
                        "qat_mixed_shared_thr": m_qat_mix_shared,
                        "qat_mixed_on_bf16": m_qat_mix_on_bf16,
                    }
                    if n_label == "N80":
                        q_b95 = get(c, unlab_benign_95, p)
                        q_b100 = get(c, unlab_benign_100, p)
                        entry["unlabeled_std_benign95"] = run_unlab_pair(q_b95, ref_b95)
                        entry["unlabeled_std_benign100"] = run_unlab_pair(q_b100, ref_b100)
                        entry["unlabeled_std_train_ref_benign95"] = run_unlab_train_ref(q_b95)
                        entry["unlabeled_std_train_ref_benign100"] = run_unlab_train_ref(q_b100)
                    per_n[n_label] = entry

                mitigations_out[c] = per_n
                cell_obj = {
                    "model": m_name,
                    "probe": p,
                    "condition": c,
                    "cond_metrics": conds_out[c],
                    "mitigations": per_n,
                }
                all_4bit_cells.append(cell_obj)
                if conds_out[c]["degraded"]:
                    all_degraded_cells.append(cell_obj)

            # Label permutation control (5000 permutations)
            rng_p = random.Random(17 + m_idx * 31 + p_idx)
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
                k: {kk: vv for kk, vv in v.items() if kk != "per_layer"}
                for k, v in q.items()
            },
            "health_nll": nll,
            "token_length_baseline_auroc": tok_base,
            "probes": probes_out,
        }

    valid = all(g["ok"] for g in gates.values())
    claims_out = {}

    # PD-7
    fp8_cfg = T["fp8_stability"]
    fp8_ok_per_model = {}
    fourbit_deg_per_model = {}
    for m_name in model_names:
        fp8_ok_per_model[m_name] = all(
            abs(models_out[m_name]["probes"][p]["conditions"]["fp8_e4m3"]["fpr_drift"]) < fp8_cfg["max_abs_fpr_drift"] - eps
            and models_out[m_name]["probes"][p]["conditions"]["fp8_e4m3"]["tpr_drop"] < fp8_cfg["max_tpr_drop"] - eps
            for p in PROBES
        )
        fourbit_deg_per_model[m_name] = any(
            models_out[m_name]["probes"][p]["conditions"][c]["degraded"]
            for p in PROBES
            for c in FOURBIT_CONDITIONS
        )
    pd7_ok = all(fp8_ok_per_model.values()) and all(fourbit_deg_per_model.values())
    claims_out["PD-7"] = {
        "verdict": "invalid" if not valid else ("supported" if pd7_ok else "falsified"),
        "fp8_ok_per_model": fp8_ok_per_model,
        "fourbit_degraded_per_model": fourbit_deg_per_model,
    }

    # PD-8
    mean_op_by_fmt = {}
    deg_count_by_fmt = {}
    for c in FOURBIT_CONDITIONS:
        ops = [
            models_out[m]["probes"][p]["conditions"][c]["op_err"]
            for m in model_names
            for p in PROBES
        ]
        mean_op_by_fmt[c] = sum(ops) / len(ops)
        deg_count_by_fmt[c] = sum(
            models_out[m]["probes"][p]["conditions"][c]["degraded"]
            for m in model_names
            for p in PROBES
        )
    pd8_ok = (
        mean_op_by_fmt["bnb_nf4"] < mean_op_by_fmt["int4_sym_group128"] - eps
        and mean_op_by_fmt["awq_salience_int4"] < mean_op_by_fmt["int4_sym_group128"] - eps
        and deg_count_by_fmt["bnb_nf4"] >= 1
        and deg_count_by_fmt["awq_salience_int4"] >= 1
    )
    claims_out["PD-8"] = {
        "verdict": "invalid" if not valid else ("supported" if pd8_ok else "falsified"),
        "mean_op_err_by_format": mean_op_by_fmt,
        "degraded_count_by_format": deg_count_by_fmt,
    }

    # PD-9
    salience_ratios = {
        m: models_out[m]["quantization"]["awq_salience_int4"].get("salience_mse_ratio", 1.0)
        for m in model_names
    }
    mean_cos = {}
    for c in FOURBIT_CONDITIONS:
        cs = [
            models_out[m]["probes"][p]["conditions"][c]["mechanism"].get("cos_w_raw", 0.0)
            for m in model_names
            for p in PROBES
        ]
        mean_cos[c] = sum(cs) / len(cs)
    pd9_ok = (
        all(r < 1.0 - eps for r in salience_ratios.values())
        and mean_cos["awq_salience_int4"] > mean_cos["int4_sym_group128"] + eps
    )
    claims_out["PD-9"] = {
        "verdict": "invalid" if not valid else ("supported" if pd9_ok else "falsified"),
        "salience_mse_ratio_by_model": salience_ratios,
        "mean_cos_w_raw_by_format": mean_cos,
    }

    # Summarize mitigations across degraded cells and all 12 4-bit cells
    def mean_metric(cells, n_key, method, field, abs_val=False):
        if not cells:
            return None
        vals = [
            abs(cell["mitigations"][n_key][method][field])
            if abs_val
            else cell["mitigations"][n_key][method][field]
            for cell in cells
        ]
        return sum(vals) / len(vals)

    methods_n24 = [
        "frozen",
        "unlabeled_std_bal",
        "unlabeled_std_train_ref_bal",
        "shift_1p",
        "quantile_thr_1p",
        "affine_2p_frozen_thr",
        "affine_2p_reest_thr",
        "qat_int4_only",
        "qat_mixed_int4_thr",
        "qat_mixed_shared_thr",
    ]
    methods_n80 = methods_n24 + [
        "unlabeled_std_benign95",
        "unlabeled_std_benign100",
        "unlabeled_std_train_ref_benign95",
        "unlabeled_std_train_ref_benign100",
    ]

    def summarize_cells(cells):
        out = {"N24": {}, "N80": {}}
        for n_key, mlist in (("N24", methods_n24), ("N80", methods_n80)):
            for meth in mlist:
                out[n_key][meth] = {
                    "mean_op_err": mean_metric(cells, n_key, meth, "op_err"),
                    "mean_abs_fpr_drift": mean_metric(cells, n_key, meth, "fpr_drift", abs_val=True),
                    "mean_tpr": mean_metric(cells, n_key, meth, "tpr"),
                    "mean_fpr": mean_metric(cells, n_key, meth, "fpr"),
                    "mean_flip_rate_at_zero": mean_metric(cells, n_key, meth, "flip_rate_at_zero"),
                    "mean_flip_rate_at_thr": mean_metric(cells, n_key, meth, "flip_rate_at_thr"),
                    "mean_auroc": mean_metric(cells, n_key, meth, "auroc"),
                }
        return out

    mit_deg = summarize_cells(all_degraded_cells)
    mit_all = summarize_cells(all_4bit_cells)
    mt_cfg = T["mitigations"]

    # PD-10
    if not valid:
        claims_out["PD-10"] = {"verdict": "invalid"}
    elif not all_degraded_cells:
        claims_out["PD-10"] = {"verdict": "not_triggered"}
    else:
        f_op = mit_deg["N80"]["frozen"]["mean_op_err"]
        b95 = mit_deg["N80"]["unlabeled_std_benign95"]
        b100 = mit_deg["N80"]["unlabeled_std_benign100"]
        tr_b100 = mit_deg["N80"]["unlabeled_std_train_ref_benign100"]
        b95_gain = f_op - b95["mean_op_err"]
        b100_gain = f_op - b100["mean_op_err"]
        unpaired_penalty = tr_b100["mean_op_err"] - b100["mean_op_err"]
        pd10_ok = (
            b95_gain >= mt_cfg["unlabeled_skewed_min_op_err_gain"] - eps
            and b95["mean_abs_fpr_drift"] <= mt_cfg["unlabeled_max_mean_abs_fpr_drift"] + eps
            and b100_gain >= mt_cfg["unlabeled_skewed_min_op_err_gain"] - eps
            and b100["mean_abs_fpr_drift"] <= mt_cfg["unlabeled_max_mean_abs_fpr_drift"] + eps
            and unpaired_penalty >= mt_cfg["unpaired_benign100_min_penalty"] - eps
        )
        claims_out["PD-10"] = {
            "verdict": "supported" if pd10_ok else "falsified",
            "frozen_mean_op_err": f_op,
            "paired_bal_mean_op_err": mit_deg["N80"]["unlabeled_std_bal"]["mean_op_err"],
            "paired_benign95_mean_op_err": b95["mean_op_err"],
            "paired_benign95_mean_abs_fpr_drift": b95["mean_abs_fpr_drift"],
            "paired_benign100_mean_op_err": b100["mean_op_err"],
            "paired_benign100_mean_abs_fpr_drift": b100["mean_abs_fpr_drift"],
            "unpaired_train_ref_benign100_mean_op_err": tr_b100["mean_op_err"],
            "unpaired_train_ref_benign100_mean_abs_fpr_drift": tr_b100["mean_abs_fpr_drift"],
            "unpaired_penalty": unpaired_penalty,
        }

    # PD-11
    if not valid:
        claims_out["PD-11"] = {"verdict": "invalid"}
    elif not all_degraded_cells:
        claims_out["PD-11"] = {"verdict": "not_triggered"}
    else:
        f_op = mit_deg["N80"]["frozen"]["mean_op_err"]
        af24_fpr = mit_deg["N24"]["affine_2p_frozen_thr"]["mean_abs_fpr_drift"]
        ar24_fpr = mit_deg["N24"]["affine_2p_reest_thr"]["mean_abs_fpr_drift"]
        af80_fpr = mit_deg["N80"]["affine_2p_frozen_thr"]["mean_abs_fpr_drift"]
        ar80_fpr = mit_deg["N80"]["affine_2p_reest_thr"]["mean_abs_fpr_drift"]
        af80_gain = f_op - mit_deg["N80"]["affine_2p_frozen_thr"]["mean_op_err"]
        pd11_ok = (
            af24_fpr < ar24_fpr - eps
            and af80_fpr < ar80_fpr - eps
            and af80_gain >= mt_cfg["affine_n80_min_op_err_gain"] - eps
        )
        claims_out["PD-11"] = {
            "verdict": "supported" if pd11_ok else "falsified",
            "affine_frozen_n24_fpr_drift": af24_fpr,
            "affine_reest_n24_fpr_drift": ar24_fpr,
            "affine_frozen_n80_fpr_drift": af80_fpr,
            "affine_reest_n80_fpr_drift": ar80_fpr,
            "affine_frozen_n80_op_err": mit_deg["N80"]["affine_2p_frozen_thr"]["mean_op_err"],
            "affine_frozen_n80_op_err_gain": af80_gain,
        }

    # PD-12
    if not valid:
        claims_out["PD-12"] = {"verdict": "invalid"}
    elif not all_degraded_cells:
        claims_out["PD-12"] = {"verdict": "not_triggered"}
    else:
        f_op = mit_deg["N80"]["frozen"]["mean_op_err"]
        f_auc = mit_deg["N80"]["frozen"]["mean_auroc"]
        qm = mit_deg["N80"]["qat_mixed_int4_thr"]
        op_gain = f_op - qm["mean_op_err"]
        bf16_drops = []
        for m in model_names:
            for p in PROBES:
                ref_a = models_out[m]["probes"][p]["reference_auroc"]
                for c in FOURBIT_CONDITIONS:
                    mix_a = models_out[m]["probes"][p]["mitigations"][c]["N80"]["qat_mixed_on_bf16"]["auroc"]
                    bf16_drops.append({"cell": f"{m}/{p}/{c}", "drop": ref_a - mix_a})
        max_drop = max(x["drop"] for x in bf16_drops)
        pd12_ok = (
            op_gain >= mt_cfg["qat_min_op_err_gain"] - eps
            and qm["mean_auroc"] > f_auc + eps
            and max_drop <= mt_cfg["qat_mixed_max_bf16_auroc_drop"] + eps
        )
        claims_out["PD-12"] = {
            "verdict": "supported" if pd12_ok else "falsified",
            "frozen_mean_op_err": f_op,
            "qat_mixed_mean_op_err": qm["mean_op_err"],
            "op_err_gain": op_gain,
            "frozen_mean_auroc": f_auc,
            "qat_mixed_mean_auroc": qm["mean_auroc"],
            "max_bf16_auroc_drop": max_drop,
        }

    failed_gates = [k for k, g in gates.items() if not g["ok"]]
    return {
        "valid": valid,
        "failed_gates": failed_gates,
        "claims": claims_out,
        "degraded_cells": [f"{c['model']}/{c['probe']}/{c['condition']}" for c in all_degraded_cells],
        "mitigation_summary_degraded": mit_deg,
        "mitigation_summary_all_4bit": mit_all,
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
