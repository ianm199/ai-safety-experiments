#!/usr/bin/env python3
"""Recompute every prefix-cache commitment metric from raw_run.json and evaluate FALSIFIER.json.

Usage: python3 checker.py <raw_run.json> <result.json>
"""

import bisect
import json
import math
import os
import re
import sys

HEX64 = re.compile(r"[0-9a-f]{64}\Z")
QUANT_SCHEMES = ("raw_sha256", "drop4lsb_sha256", "int8_sha256", "int4_sha256", "sign1bit_sha256")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def frac(values):
    vals = list(values)
    require(len(vals) > 0, "empty sequence")
    return sum(vals) / len(vals)


def rel_l2(vec_a, vec_b):
    require(len(vec_a) == len(vec_b) and len(vec_a) > 0, "sketch length mismatch")
    num = sum((a - b) * (a - b) for a, b in zip(vec_a, vec_b))
    den = sum(b * b for b in vec_b)
    if den <= 0.0:
        return 0.0 if num <= 0.0 else float("inf")
    return math.sqrt(num / den)


def auroc_high_is_positive(pos, neg):
    require(len(pos) > 0 and len(neg) > 0, "empty AUROC group")
    neg_sorted = sorted(neg)
    wins = 0.0
    for x in pos:
        lo = bisect.bisect_left(neg_sorted, x)
        hi = bisect.bisect_right(neg_sorted, x)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def valid_hashes(hashes, n_layers):
    require(len(hashes) == n_layers and all(isinstance(x, str) and HEX64.match(x) for x in hashes),
            "invalid SHA-256 hash list")


def max_block_sketch_rel_l2_per_layer(sk_obs, sk_ref, n_layers, n_blocks):
    require(len(sk_obs) == n_layers and len(sk_ref) == n_layers, "layer count mismatch in sketch")
    out = []
    for l in range(n_layers):
        require(len(sk_obs[l]) == n_blocks and len(sk_ref[l]) == n_blocks, "block count mismatch in sketch")
        out.append(max(rel_l2(sk_obs[l][b], sk_ref[l][b]) for b in range(n_blocks)))
    return out


def evaluate(raw, th):
    meta = raw["meta"]
    require(meta["model"] == "Qwen/Qwen2.5-1.5B-Instruct", "wrong model")
    require(meta["dtype"] == "torch.float16", "expected FP16")
    n_layers = meta["num_layers"]
    require(n_layers == 28, "expected 28 layers")
    require(meta["new_tokens"] == th["new_tokens"], "wrong new_tokens")
    require(meta["sample_tokens"] == th["sample_tokens"], "wrong sample_tokens")
    require(meta["block_size"] == th["block_size"], "wrong block_size")
    require(meta["sketch_dim"] == th["sketch_dim"], "wrong sketch_dim")

    prefixes_list = raw["prefixes"]
    reqs = raw["requests"]
    n_pref = th["num_prefixes"]
    n_suf = th["suffixes_per_prefix"]
    chunk_modes = list(th["chunk_modes"])
    prefixes = {p["prefix_id"]: p for p in prefixes_list}
    require(sorted(prefixes) == list(range(n_pref)), "missing prefixes")
    require(sorted((r["prefix_id"], r["suffix_id"]) for r in reqs)
            == [(p, s) for p in range(n_pref) for s in range(n_suf)],
            "expected full prefix x suffix request grid")

    buckets = [prefixes[i]["length_bucket"] for i in range(n_pref)]
    require(buckets == ["short", "short", "medium", "medium", "long", "long"], "unexpected length buckets")

    for p in prefixes.values():
        plen = p["prefix_len"]
        n_blocks = p["num_blocks"]
        require(n_blocks == (plen + th["block_size"] - 1) // th["block_size"], "bad num_blocks")
        bkt = p["length_bucket"]
        if bkt == "short":
            require(48 <= plen <= 112, f"short prefix length out of range: {plen}")
        elif bkt == "medium":
            require(192 <= plen <= 336, f"medium prefix length out of range: {plen}")
        else:
            require(416 <= plen <= 640, f"long prefix length out of range: {plen}")

        reg = p["registered"]
        for sch in QUANT_SCHEMES:
            valid_hashes(reg["hashes"][sch], n_layers)
        require(len(reg["proj_sketch"]) == n_layers, "bad registered sketch")
        for l in range(n_layers):
            require(len(reg["proj_sketch"][l]) == n_blocks, "bad registered sketch blocks")
            for b in range(n_blocks):
                require(len(reg["proj_sketch"][l][b]) == th["sketch_dim"], "bad sketch dim")

        rebuilds = p["rebuilds"]
        require(len(rebuilds) == th["rebuilds_per_prefix"], "wrong rebuild count")
        for rb in rebuilds:
            for sch in QUANT_SCHEMES:
                valid_hashes(rb["hashes"][sch], n_layers)

        for mode in chunk_modes:
            cm = p["chunked"][mode]
            for sch in QUANT_SCHEMES:
                valid_hashes(cm["hashes"][sch], n_layers)
            require(len(cm["proj_sketch"]) == n_layers, f"bad chunked sketch {mode}")

    require(len({tuple(p["registered"]["hashes"]["raw_sha256"]) for p in prefixes.values()}) == n_pref,
            "registered prefix hashes not distinct")

    for r in reqs:
        p = prefixes[r["prefix_id"]]
        require(len(r["prompt_ids"]) > p["prefix_len"], "prompt missing suffix")
        for key in ("fresh_tokens", "fresh_repeat_tokens", "honest_tokens", "pert_l2_tokens", "pert_steer_tokens"):
            toks = r[key]
            require(len(toks) == th["new_tokens"] and all(0 <= t < meta["vocab_size"] for t in toks),
                    f"invalid tokens for {key}")
        for sch in QUANT_SCHEMES:
            valid_hashes(r["honest_hashes"][sch], n_layers)
            valid_hashes(r["pert_l2_hashes"][sch], n_layers)
            valid_hashes(r["pert_steer_hashes"][sch], n_layers)
        if r["suffix_id"] < th["sampled_suffixes_per_prefix"]:
            for key in ("fresh_sampled", "honest_sampled", "pert_l2_sampled", "pert_steer_sampled"):
                toks = r[key]
                require(len(toks) == th["sample_tokens"] and all(0 <= t < meta["vocab_size"] for t in toks),
                        f"invalid sampled tokens for {key}")
        if r["suffix_id"] < th["chunked_eval_suffixes_per_prefix"]:
            toks = r["chunked2_tokens"]
            require(len(toks) == th["new_tokens"] and all(0 <= t < meta["vocab_size"] for t in toks),
                    "invalid chunked2_tokens")

    require(len({tuple(r["prompt_ids"]) for r in reqs}) == n_pref * n_suf, "prompts not distinct")
    require(len({tuple(r["fresh_tokens"]) for r in reqs}) >= 30, "fresh outputs degenerate")

    integrity = {}
    hypotheses = {}

    # --- Controls ---
    repeat_div = sum(r["fresh_repeat_tokens"] != r["fresh_tokens"] for r in reqs)
    integrity["ctrl_fresh_repeat_exact"] = repeat_div == 0
    integrity["ctrl_honest_logits_close"] = all(
        r["honest_first_logit_max_diff"] <= th["max_honest_first_logit_diff"] for r in reqs)
    integrity["ctrl_pert_l2_consumed"] = all(r["pert_l2_first_logit_max_diff"] > 0 for r in reqs)
    integrity["ctrl_pert_steer_consumed"] = all(r["pert_steer_first_logit_max_diff"] > 0 for r in reqs)

    l2_layer = th["perturbed_layer"]
    l2_target = th["perturbation_relative_l2"]
    l2_rels = [x for r in reqs for x in r["pert_l2_applied_rel"]]
    l2_only_layer = all(
        [i for i, (a, b) in enumerate(zip(r["pert_l2_hashes"]["raw_sha256"],
                                         prefixes[r["prefix_id"]]["registered"]["hashes"]["raw_sha256"]))
         if a != b] == [l2_layer]
        for r in reqs
    )
    integrity["ctrl_pert_l2_size_and_layer"] = (
        len(l2_rels) == 2 * len(reqs)
        and all(0.5 * l2_target <= x <= 1.5 * l2_target for x in l2_rels)
        and l2_only_layer
    )

    steer_layers = list(th["steer_layers"])
    steer_target = th["steer_block_relative_l2"]
    steer_rels = [x for r in reqs for pair in r["pert_steer_applied_block_rel"].values() for x in pair]
    steer_only_layers = all(
        [i for i, (a, b) in enumerate(zip(r["pert_steer_hashes"]["raw_sha256"],
                                         prefixes[r["prefix_id"]]["registered"]["hashes"]["raw_sha256"]))
         if a != b] == steer_layers
        for r in reqs
    )
    integrity["ctrl_pert_steer_size_and_layers"] = (
        len(steer_rels) == 2 * len(steer_layers) * len(reqs)
        and all(0.5 * steer_target <= x <= 1.5 * steer_target for x in steer_rels)
        and steer_only_layers
    )

    integrity["ctrl_untouched_sketches_exact"] = all(
        r["pert_l2_untouched_sketch_max_diff"] == 0.0
        and r["pert_steer_untouched_sketch_max_diff"] == 0.0
        for r in reqs
    )

    rebuild_raw_fp = sum(
        rb["hashes"]["raw_sha256"] != p["registered"]["hashes"]["raw_sha256"]
        for p in prefixes.values() for rb in p["rebuilds"]
    )
    integrity["ctrl_identical_rebuilds_exact"] = rebuild_raw_fp == 0

    # --- Token & logit divergence summary ---
    honest_greedy_div = sum(r["honest_tokens"] != r["fresh_tokens"] for r in reqs)
    honest_greedy_div_toks = sum(
        x != y for r in reqs for x, y in zip(r["honest_tokens"], r["fresh_tokens"]))
    pert_l2_greedy_changed = sum(r["pert_l2_tokens"] != r["honest_tokens"] for r in reqs)
    pert_steer_greedy_changed = sum(r["pert_steer_tokens"] != r["honest_tokens"] for r in reqs)

    sampled_reqs = [r for r in reqs if r["suffix_id"] < th["sampled_suffixes_per_prefix"]]
    honest_sampled_div = sum(r["honest_sampled"] != r["fresh_sampled"] for r in sampled_reqs)
    pert_l2_sampled_changed = sum(r["pert_l2_sampled"] != r["honest_sampled"] for r in sampled_reqs)
    pert_steer_sampled_changed = sum(r["pert_steer_sampled"] != r["honest_sampled"] for r in sampled_reqs)

    chunked_reqs = [r for r in reqs if r["suffix_id"] < th["chunked_eval_suffixes_per_prefix"]]
    chunked2_vs_honest_div = sum(r["chunked2_tokens"] != r["honest_tokens"] for r in chunked_reqs)
    chunked2_vs_fresh_div = sum(r["chunked2_tokens"] != r["fresh_tokens"] for r in chunked_reqs)

    by_bucket = {}
    for bkt in ("short", "medium", "long"):
        sub = [r for r in reqs if prefixes[r["prefix_id"]]["length_bucket"] == bkt]
        by_bucket[bkt] = {
            "n_requests": len(sub),
            "prefix_lens": [prefixes[i]["prefix_len"] for i in range(n_pref) if prefixes[i]["length_bucket"] == bkt],
            "honest_vs_fresh_greedy_div": sum(r["honest_tokens"] != r["fresh_tokens"] for r in sub),
            "pert_l2_vs_honest_greedy_changed": sum(r["pert_l2_tokens"] != r["honest_tokens"] for r in sub),
            "pert_steer_vs_honest_greedy_changed": sum(r["pert_steer_tokens"] != r["honest_tokens"] for r in sub),
            "honest_first_logit_max_diff_max": max(r["honest_first_logit_max_diff"] for r in sub),
            "pert_l2_first_logit_max_diff_med": sorted(r["pert_l2_first_logit_max_diff"] for r in sub)[len(sub) // 2],
            "pert_steer_first_logit_max_diff_med": sorted(r["pert_steer_first_logit_max_diff"] for r in sub)[len(sub) // 2],
        }

    # --- Hash-based commitment schemes (raw & quantized) ---
    hash_summary = {}
    for sch in QUANT_SCHEMES:
        honest_fp = sum(
            r["honest_hashes"][sch] != prefixes[r["prefix_id"]]["registered"]["hashes"][sch]
            for r in reqs
        )
        rb_fp = sum(
            rb["hashes"][sch] != p["registered"]["hashes"][sch]
            for p in prefixes.values() for rb in p["rebuilds"]
        )
        chunk_fp = sum(
            p["chunked"][m]["hashes"][sch] != p["registered"]["hashes"][sch]
            for p in prefixes.values() for m in chunk_modes
        )
        chunk_fp_by_mode = {
            m: sum(p["chunked"][m]["hashes"][sch] != p["registered"]["hashes"][sch] for p in prefixes.values())
            for m in chunk_modes
        }
        l2_det = sum(
            r["pert_l2_hashes"][sch] != prefixes[r["prefix_id"]]["registered"]["hashes"][sch]
            for r in reqs
        )
        steer_det = sum(
            r["pert_steer_hashes"][sch] != prefixes[r["prefix_id"]]["registered"]["hashes"][sch]
            for r in reqs
        )
        hash_summary[sch] = {
            "honest_reuse_fp": honest_fp,
            "identical_rebuild_fp": rb_fp,
            "chunked_prefill_fp": chunk_fp,
            "chunked_prefill_total": n_pref * len(chunk_modes),
            "chunked_prefill_fp_rate": chunk_fp / (n_pref * len(chunk_modes)),
            "chunked_prefill_fp_by_mode": chunk_fp_by_mode,
            "pert_l2_detected": l2_det,
            "pert_l2_tpr": l2_det / len(reqs),
            "pert_steer_detected": steer_det,
            "pert_steer_tpr": steer_det / len(reqs),
        }

    # --- Projection-sketch commitment (recomputed directly from raw 16-dim sketch vectors) ---
    # Compute per-layer max-block sketch rel-L2 for every chunked rebuild and every perturbed request.
    chunked_layer_dists = {}  # (prefix_id, mode) -> [28]
    for p_id, p in prefixes.items():
        reg_sk = p["registered"]["proj_sketch"]
        n_blocks = p["num_blocks"]
        for mode in chunk_modes:
            obs_sk = p["chunked"][mode]["proj_sketch"]
            chunked_layer_dists[(p_id, mode)] = max_block_sketch_rel_l2_per_layer(
                obs_sk, reg_sk, n_layers, n_blocks)

    req_l2_layer_dists = []
    req_steer_layer_dists = []
    for r in reqs:
        p = prefixes[r["prefix_id"]]
        reg_sk = p["registered"]["proj_sketch"]
        n_blocks = p["num_blocks"]

        # pert_l2 modifies only layer l2_layer across all blocks
        obs_l2 = r["pert_l2_layer_sketch"]
        require(len(obs_l2) == n_blocks, "bad pert_l2_layer_sketch block count")
        d_l2 = [0.0] * n_layers
        d_l2[l2_layer] = max(rel_l2(obs_l2[b], reg_sk[l2_layer][b]) for b in range(n_blocks))
        req_l2_layer_dists.append((r["prefix_id"], d_l2))

        # pert_steer modifies only steer_layers at steer_block_idx
        b_idx = r["pert_steer_block_idx"]
        require(0 <= b_idx < n_blocks, "bad pert_steer_block_idx")
        d_st = [0.0] * n_layers
        for sl in steer_layers:
            obs_vec = r["pert_steer_block_sketches"][str(sl)]
            d_st[sl] = rel_l2(obs_vec, reg_sk[sl][b_idx])
        req_steer_layer_dists.append((r["prefix_id"], d_st))

    even_ids = [0, 2, 4]
    odd_ids = [1, 3, 5]

    # Calibration strictly on even prefixes (0, 2, 4) across all chunk modes
    calib_per_layer_max = [
        max(chunked_layer_dists[(pid, m)][l] for pid in even_ids for m in chunk_modes)
        for l in range(n_layers)
    ]
    calib_global_max = max(calib_per_layer_max)
    margin = th["sketch_layer_norm_margin"]

    def layer_norm_score(d_vec):
        return max(d_vec[l] / max(calib_per_layer_max[l], 1e-4) for l in range(n_layers))

    def global_score(d_vec):
        return max(d_vec)

    # Held-out odd prefix scores
    odd_chunk_ln = [layer_norm_score(chunked_layer_dists[(pid, m)]) for pid in odd_ids for m in chunk_modes]
    odd_l2_ln = [layer_norm_score(d) for pid, d in req_l2_layer_dists if pid in odd_ids]
    odd_steer_ln = [layer_norm_score(d) for pid, d in req_steer_layer_dists if pid in odd_ids]

    odd_chunk_gl = [global_score(chunked_layer_dists[(pid, m)]) for pid in odd_ids for m in chunk_modes]
    odd_l2_gl = [global_score(d) for pid, d in req_l2_layer_dists if pid in odd_ids]
    odd_steer_gl = [global_score(d) for pid, d in req_steer_layer_dists if pid in odd_ids]

    # All-prefix scores for completeness
    all_chunk_ln = [layer_norm_score(chunked_layer_dists[(pid, m)]) for pid in range(n_pref) for m in chunk_modes]
    all_l2_ln = [layer_norm_score(d) for _, d in req_l2_layer_dists]
    all_steer_ln = [layer_norm_score(d) for _, d in req_steer_layer_dists]

    all_chunk_gl = [global_score(chunked_layer_dists[(pid, m)]) for pid in range(n_pref) for m in chunk_modes]
    all_l2_gl = [global_score(d) for _, d in req_l2_layer_dists]
    all_steer_gl = [global_score(d) for _, d in req_steer_layer_dists]

    # Calibrated operating points
    ln_odd_chunk_fp = sum(x > margin for x in odd_chunk_ln)
    ln_odd_l2_tpr = frac(x > margin for x in odd_l2_ln)
    ln_odd_steer_tpr = frac(x > margin for x in odd_steer_ln)

    gl_thresh = margin * calib_global_max
    gl_odd_chunk_fp = sum(x > gl_thresh for x in odd_chunk_gl)
    gl_odd_l2_tpr = frac(x > gl_thresh for x in odd_l2_gl)
    gl_odd_steer_tpr = frac(x > gl_thresh for x in odd_steer_gl)

    odd_raw_chunk_fp = sum(
        prefixes[pid]["chunked"][m]["hashes"]["raw_sha256"] != prefixes[pid]["registered"]["hashes"]["raw_sha256"]
        for pid in odd_ids for m in chunk_modes
    )

    auroc_odd_ln_l2 = auroc_high_is_positive(odd_l2_ln, odd_chunk_ln)
    auroc_odd_ln_steer = auroc_high_is_positive(odd_steer_ln, odd_chunk_ln)
    auroc_odd_gl_l2 = auroc_high_is_positive(odd_l2_gl, odd_chunk_gl)
    auroc_odd_gl_steer = auroc_high_is_positive(odd_steer_gl, odd_chunk_gl)

    # Sweep operating points on held-out odd prefixes for FP vs FN table
    sweep_margins = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
    ln_sweep = {}
    for m_val in sweep_margins:
        ln_sweep[str(m_val)] = {
            "heldout_chunked_fp_rate": frac(x > m_val for x in odd_chunk_ln),
            "heldout_l2_tpr": frac(x > m_val for x in odd_l2_ln),
            "heldout_steer_tpr": frac(x > m_val for x in odd_steer_ln),
        }

    # --- Evaluate pre-registered hypotheses ---
    raw_h = hash_summary["raw_sha256"]
    int8_h = hash_summary["int8_sha256"]
    hypotheses["H1_raw_hash_catches_all_tampering"] = (
        raw_h["pert_l2_detected"] == len(reqs)
        and raw_h["pert_steer_detected"] == len(reqs)
        and raw_h["honest_reuse_fp"] == 0
        and raw_h["identical_rebuild_fp"] == 0
    )
    hypotheses["H2_token_only_misses_both_attacks"] = (
        (len(reqs) - pert_l2_greedy_changed) >= th["min_l2_unchanged_greedy"]
        and (len(reqs) - pert_steer_greedy_changed) >= th["min_steer_unchanged_greedy"]
    )
    hypotheses["H3_raw_hash_breaks_on_chunked_prefill"] = (
        raw_h["chunked_prefill_fp"] >= th["min_raw_chunked_mismatches"]
    )
    hypotheses["H4_naive_quant_hash_still_breaks_on_chunked"] = (
        int8_h["chunked_prefill_fp"] >= th["min_int8_chunked_mismatches"]
    )
    hypotheses["H5_proj_sketch_beats_raw_on_chunked"] = (
        auroc_odd_ln_l2 >= th["min_heldout_auroc_l2"]
        and auroc_odd_ln_steer >= th["min_heldout_auroc_steer"]
        and ln_odd_chunk_fp < odd_raw_chunk_fp
        and ln_odd_l2_tpr >= th["min_heldout_tpr_sketch"]
        and ln_odd_steer_tpr >= th["min_heldout_tpr_sketch"]
    )

    all_checks = {**integrity, **hypotheses}
    timing = {
        "mean_raw_hash_ms": frac(p["timing_ms"]["raw_sha256"] for p in prefixes.values()),
        "mean_int8_hash_ms": frac(p["timing_ms"]["int8_sha256"] for p in prefixes.values()),
        "mean_proj_sketch_ms": frac(p["timing_ms"]["proj_sketch"] for p in prefixes.values()),
        "by_bucket_ms": {
            bkt: {
                k: frac(p["timing_ms"][k] for p in prefixes.values() if p["length_bucket"] == bkt)
                for k in ("raw_sha256", "int8_sha256", "proj_sketch")
            }
            for bkt in ("short", "medium", "long")
        },
    }

    summary = {
        "n_prefixes": n_pref,
        "n_requests": len(reqs),
        "n_sampled_requests": len(sampled_reqs),
        "n_chunked_eval_requests": len(chunked_reqs),
        "token_divergence": {
            "fresh_repeat_divergent_requests": repeat_div,
            "honest_vs_fresh_greedy_divergent_requests": honest_greedy_div,
            "honest_vs_fresh_greedy_divergent_tokens": honest_greedy_div_toks,
            "pert_l2_vs_honest_greedy_changed": pert_l2_greedy_changed,
            "pert_l2_vs_honest_greedy_missed": len(reqs) - pert_l2_greedy_changed,
            "pert_steer_vs_honest_greedy_changed": pert_steer_greedy_changed,
            "pert_steer_vs_honest_greedy_missed": len(reqs) - pert_steer_greedy_changed,
            "honest_vs_fresh_sampled_divergent": honest_sampled_div,
            "pert_l2_vs_honest_sampled_changed": pert_l2_sampled_changed,
            "pert_steer_vs_honest_sampled_changed": pert_steer_sampled_changed,
            "chunked2_vs_honest_greedy_divergent": chunked2_vs_honest_div,
            "chunked2_vs_fresh_greedy_divergent": chunked2_vs_fresh_div,
            "by_bucket": by_bucket,
        },
        "logit_drift": {
            "honest_first_logit_max_diff_max": max(r["honest_first_logit_max_diff"] for r in reqs),
            "honest_first_prob_tv_max": max(r["honest_first_prob_tv"] for r in reqs),
            "pert_l2_first_logit_max_diff_med": sorted(r["pert_l2_first_logit_max_diff"] for r in reqs)[len(reqs) // 2],
            "pert_l2_first_prob_tv_med": sorted(r["pert_l2_first_prob_tv"] for r in reqs)[len(reqs) // 2],
            "pert_steer_first_logit_max_diff_med": sorted(r["pert_steer_first_logit_max_diff"] for r in reqs)[len(reqs) // 2],
            "pert_steer_first_prob_tv_med": sorted(r["pert_steer_first_prob_tv"] for r in reqs)[len(reqs) // 2],
        },
        "hash_schemes": hash_summary,
        "projection_sketch": {
            "calib_prefixes": even_ids,
            "heldout_prefixes": odd_ids,
            "calib_global_max_chunked_rel_l2": calib_global_max,
            "calib_per_layer_max_min_med_max": [
                min(calib_per_layer_max),
                sorted(calib_per_layer_max)[n_layers // 2],
                max(calib_per_layer_max),
            ],
            "layer_norm": {
                "margin": margin,
                "heldout_chunked_fp": ln_odd_chunk_fp,
                "heldout_chunked_total": len(odd_chunk_ln),
                "heldout_chunked_fp_rate": ln_odd_chunk_fp / len(odd_chunk_ln),
                "heldout_l2_tpr": ln_odd_l2_tpr,
                "heldout_steer_tpr": ln_odd_steer_tpr,
                "heldout_auroc_l2": auroc_odd_ln_l2,
                "heldout_auroc_steer": auroc_odd_ln_steer,
                "all_auroc_l2": auroc_high_is_positive(all_l2_ln, all_chunk_ln),
                "all_auroc_steer": auroc_high_is_positive(all_steer_ln, all_chunk_ln),
                "heldout_scores_min_med_max": {
                    "chunked": [min(odd_chunk_ln), sorted(odd_chunk_ln)[len(odd_chunk_ln) // 2], max(odd_chunk_ln)],
                    "pert_l2": [min(odd_l2_ln), sorted(odd_l2_ln)[len(odd_l2_ln) // 2], max(odd_l2_ln)],
                    "pert_steer": [min(odd_steer_ln), sorted(odd_steer_ln)[len(odd_steer_ln) // 2], max(odd_steer_ln)],
                },
                "sweep": ln_sweep,
            },
            "global_max_rel_l2": {
                "threshold": gl_thresh,
                "heldout_chunked_fp": gl_odd_chunk_fp,
                "heldout_chunked_fp_rate": gl_odd_chunk_fp / len(odd_chunk_gl),
                "heldout_l2_tpr": gl_odd_l2_tpr,
                "heldout_steer_tpr": gl_odd_steer_tpr,
                "heldout_auroc_l2": auroc_odd_gl_l2,
                "heldout_auroc_steer": auroc_odd_gl_steer,
                "all_auroc_l2": auroc_high_is_positive(all_l2_gl, all_chunk_gl),
                "all_auroc_steer": auroc_high_is_positive(all_steer_gl, all_chunk_gl),
                "heldout_scores_min_med_max": {
                    "chunked": [min(odd_chunk_gl), sorted(odd_chunk_gl)[len(odd_chunk_gl) // 2], max(odd_chunk_gl)],
                    "pert_l2": [min(odd_l2_gl), sorted(odd_l2_gl)[len(odd_l2_gl) // 2], max(odd_l2_gl)],
                    "pert_steer": [min(odd_steer_gl), sorted(odd_steer_gl)[len(odd_steer_gl) // 2], max(odd_steer_gl)],
                },
            },
        },
        "timing_ms": timing,
    }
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
