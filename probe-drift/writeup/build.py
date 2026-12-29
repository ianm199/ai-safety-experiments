#!/usr/bin/env python3
"""Build writeup/index.html deterministically from saved result.json and FALSIFIER.json files.

Usage (from probe-drift/): python3 -I writeup/build.py
"""
import html
import json
import pathlib
import statistics

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def esc(s):
    return html.escape(str(s), quote=True)


def pct(x, digits=1):
    return f"{100.0 * x:.{digits}f}%"


def num(x, digits=3, sign=False):
    fmt = f"{{:{'+' if sign else ''}.{digits}f}}"
    return fmt.format(x)


def short_model(name):
    return name.split("/")[-1].replace("-Instruct", "").replace("Meta-", "")


def calc_auroc(vals, labels):
    pos = [v for v, y in zip(vals, labels) if y]
    neg = [v for v, y in zip(vals, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def build_cross_tool_sae_svg(ct):
    """Grouped bar chart of public sparse autoencoder active-feature overlap across 6 compression settings."""
    conds = [
        ("kv_fp8", "Centered 8-bit KV", "#0d9488"),
        ("fp8_e4m3", "8-bit weights (FP8)", "#0f766e"),
        ("kv_int4_group", "4-bit KV cache", "#7c3aed"),
        ("bnb_nf4", "bitsandbytes 4-bit (NF4)", "#2563eb"),
        ("awq_salience_int4", "AWQ 4-bit", "#d97706"),
        ("int4_sym_group128", "Simple 4-bit", "#d13f00"),
    ]
    panels = []
    for m_name, mv in ct["models"].items():
        for ly, lname in (("L15", "middle L15"), ("L23", "late L23")):
            panels.append((short_model(m_name), lname, mv["layers"][ly]))

    w, h = 980, 345
    pad_l, pad_r, pad_t, pad_b = 56, 18, 62, 62
    inner_w = w - pad_l - pad_r
    inner_h = h - pad_t - pad_b
    group_w = inner_w / len(panels)
    bar_w = (group_w - 28) / len(conds)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Public sparse autoencoder feature overlap across weight and KV-cache compression on Qwen2.5-7B and Llama-3.1-8B" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    # Two-row legend
    for idx, (_, label, color) in enumerate(conds):
        row = idx // 3
        col = idx % 3
        lx = pad_l + col * 245
        ly_pos = 10 + row * 20
        parts.append(f'<rect x="{lx}" y="{ly_pos}" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="{ly_pos + 10}" font-size="12" fill="currentColor">{esc(label)}</text>')
    parts.append(
        f'<line x1="{pad_l + 735}" y1="26" x2="{pad_l + 755}" y2="26" stroke="var(--hit)" stroke-width="2" stroke-dasharray="4,3"/>'
        f'<text x="{pad_l + 762}" y="30" font-size="11.5" fill="var(--soft)">85% healthy floor</text>'
    )

    for tick in (0.0, 0.25, 0.50, 0.75, 0.85, 1.0):
        y = pad_t + inner_h * (1.0 - tick)
        is_floor = abs(tick - 0.85) < 1e-6
        stroke = "var(--hit)" if is_floor else "var(--line)"
        sw = "1.6" if is_floor else "1"
        dash = "4,3" if is_floor else ("" if tick == 0 else "3,3")
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash}"/>'
        )
        if not is_floor:
            parts.append(
                f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11.5" fill="var(--soft)">{int(tick * 100)}%</text>'
            )

    for g_idx, (m_lbl, l_lbl, lv) in enumerate(panels):
        gx = pad_l + g_idx * group_w + 14
        for c_idx, (c_key, c_label, color) in enumerate(conds):
            sv = lv["conditions"][c_key]["sae"]
            val = sv["jump_jaccard"]
            iso = sv["jump_iso_std_jaccard"]
            bx = gx + c_idx * bar_w
            bh = inner_h * val
            by = pad_t + inner_h - bh
            tip = (
                f"{m_lbl} {l_lbl} | {c_label}: feature overlap {pct(val)}, "
                f"firing-rate ratio {sv['jump_l0_ratio']:.2f}, after 0-label rescaling {pct(iso)}"
            )
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 4:.1f}" height="{bh:.1f}" rx="2" fill="{color}" opacity="0.92">'
                f'<title>{esc(tip)}</title></rect>'
            )
            if c_key == "int4_sym_group128" and iso > val + 0.015:
                y_iso = pad_t + inner_h * (1.0 - iso)
                parts.append(
                    f'<line x1="{bx:.1f}" y1="{y_iso:.1f}" x2="{bx + bar_w - 4:.1f}" y2="{y_iso:.1f}" '
                    f'stroke="var(--ink)" stroke-width="2.2"><title>After 0-label rescaling: {pct(iso)}</title></line>'
                )
            if val < 0.85 or c_key == "kv_int4_group":
                parts.append(
                    f'<text x="{bx + (bar_w - 4) / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                    f'font-size="10.2" font-weight="{"600" if val < 0.72 else "400"}" fill="currentColor">{int(round(val * 100))}</text>'
                )
        cx = gx + (len(conds) * bar_w) / 2 - 2
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 22}" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">{esc(m_lbl)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 40}" text-anchor="middle" font-size="11.5" fill="var(--soft)">{esc(l_lbl)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_gate_auroc_svg(ct):
    """Horizontal bar comparison of pre-deployment screening signals across all 48 probe and SAE cells."""
    rows = [r for r in ct["pooled_gate_rows"] if r["tool"] in ("probe", "sae")]
    w_rows = [r for r in rows if r["axis"] == "weight"]
    fb_rows = [r for r in rows if r["condition"] in ("int4_sym_group128", "awq_salience_int4", "bnb_nf4")]

    signals = [
        ("resid_rel_l2", "Paired residual check (80 normal prompts)", "#0f766e"),
        ("format_tier_3", "3-tier format lookup (FP8 < 4-bit KV < 4-bit wt)", "#64748b"),
        ("is_4bit_any", "Simple 4-bit flag (weight or KV)", "#94a3b8"),
        ("abs_delta_unlab_nll", "Answer-span perplexity shift (same 80 prompts)", "#d97706"),
        ("compression_rel_l2", "Weight or KV tensor L2 error", "#d13f00"),
    ]

    w, h = 980, 255
    pad_l, mid_x, pad_r, pad_t, pad_b = 320, 675, 42, 40, 32
    col1_w = mid_x - pad_l - 56
    col2_w = w - mid_x - pad_r
    row_h = (h - pad_t - pad_b) / len(signals)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="AUROC of zero-label pre-deployment screening signals across 48 probe and sparse autoencoder cells" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    parts.append(f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="currentColor">All 48 probe + SAE cells (AUROC, higher is better)</text>')
    parts.append(f'<text x="{mid_x}" y="20" font-size="13" font-weight="600" fill="currentColor">Within 4-bit weights only (24 cells)</text>')

    for x0, cw in ((pad_l, col1_w), (mid_x, col2_w)):
        for t in (0.4, 0.5, 0.7, 0.9, 1.0):
            x = x0 + cw * ((t - 0.35) / 0.65)
            dash = "2,2" if abs(t - 0.5) < 1e-6 else "3,3"
            parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="{dash}"/>')
            parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{t:.1f}</text>')

    y_all = [r["degraded"] for r in rows]
    y_fb = [r["degraded"] for r in fb_rows]
    for idx, (key, label, color) in enumerate(signals):
        ry = pad_t + idx * row_h
        a_all = calc_auroc([r[key] for r in rows], y_all)
        a_fb = calc_auroc([r[key] for r in fb_rows], y_fb)
        parts.append(f'<text x="{pad_l - 12}" y="{ry + row_h * 0.56:.1f}" text-anchor="end" font-size="12.2" font-weight="{"600" if idx == 0 else "400"}" fill="currentColor">{esc(label)}</text>')
        bw1 = col1_w * max(0.0, (a_all - 0.35) / 0.65)
        bw2 = col2_w * max(0.0, (a_fb - 0.35) / 0.65)
        parts.append(f'<rect x="{pad_l}" y="{ry + 7:.1f}" width="{bw1:.1f}" height="18" rx="3" fill="{color}" opacity="0.92"/>')
        parts.append(f'<text x="{pad_l + bw1 + 6:.1f}" y="{ry + 20:.1f}" font-size="11.8" font-weight="{"600" if idx == 0 else "400"}" fill="currentColor">{a_all:.3f}</text>')
        parts.append(f'<rect x="{mid_x}" y="{ry + 7:.1f}" width="{bw2:.1f}" height="18" rx="3" fill="{color}" opacity="0.92"/>')
        parts.append(f'<text x="{mid_x + bw2 + 6:.1f}" y="{ry + 20:.1f}" font-size="11.8" font-weight="{"600" if idx == 0 else "400"}" fill="currentColor">{a_fb:.3f}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_7b8b_formats_svg(big):
    """Grouped bar chart of cutoff error across 8-bit and 4-bit formats on 7B and 8B TruthfulQA probes."""
    conds = [
        ("fp8_e4m3", "8-bit (FP8)", "#0f766e"),
        ("int4_sym_group128", "Simple 4-bit", "#d13f00"),
        ("awq_salience_int4", "AWQ 4-bit", "#d97706"),
        ("bnb_nf4", "bitsandbytes 4-bit (NF4)", "#2563eb"),
    ]
    panels = []
    for m_name, mv in big["models"].items():
        for p, pname in (("mid", "middle layer"), ("late", "late layer")):
            pv = mv["probes"][p]
            panels.append((f"{short_model(m_name)}", f"{pname} (L{pv['layer']})", pv))

    w, h = 980, 330
    pad_l, pad_r, pad_t, pad_b = 58, 18, 48, 64
    inner_w = w - pad_l - pad_r
    inner_h = h - pad_t - pad_b
    group_w = inner_w / len(panels)
    bar_w = (group_w - 36) / len(conds)
    max_err = 0.85

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Cutoff error across 8-bit and 4-bit compression formats on Qwen2.5-7B and Llama-3.1-8B" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    lx = pad_l
    for _, label, color in conds:
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="22" font-size="12.5" fill="currentColor">{esc(label)}</text>')
        lx += 165 if "bitsandbytes" not in label else 210

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        y = pad_t + inner_h * (1.0 - tick / max_err)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="var(--line)" stroke-width="1" stroke-dasharray="{"" if tick == 0 else "3,3"}"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11.5" fill="var(--soft)">{int(tick * 100)} pp</text>'
        )

    for g_idx, (m_lbl, l_lbl, pv) in enumerate(panels):
        gx = pad_l + g_idx * group_w + 18
        for c_idx, (c_key, c_label, color) in enumerate(conds):
            cv = pv["conditions"][c_key]
            val = cv["op_err"]
            bx = gx + c_idx * bar_w
            bh = inner_h * min(val, max_err) / max_err
            by = pad_t + inner_h - bh
            tip = (
                f"{m_lbl} {l_lbl} | {c_label}: combined error {val * 100:.1f} pp, "
                f"catch rate {pct(cv['tpr_at_frozen_thr'])}, false alarms {pct(cv['fpr_at_frozen_thr'])}"
            )
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 5:.1f}" height="{max(bh, 2.0):.1f}" rx="2" fill="{color}" opacity="0.92">'
                f'<title>{esc(tip)}</title></rect>'
            )
            parts.append(
                f'<text x="{bx + (bar_w - 5) / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'font-size="11" font-weight="{"600" if val >= 0.2 else "400"}" fill="currentColor">{int(round(val * 100))}</text>'
            )
        cx = gx + (len(conds) * bar_w) / 2 - 2
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 22}" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">{esc(m_lbl)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 40}" text-anchor="middle" font-size="11.5" fill="var(--soft)">{esc(l_lbl)} · baseline catch {pct(pv["reference_tpr"], 0)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_fixes_svg(big):
    """Horizontal bar comparison of probe fixes across realistic normal-traffic base rates on 7B and 8B models."""
    rows_spec = [
        ("qat_mixed_shared_thr", "Train monitor on both full + 4-bit (one cutoff)", "#0f766e"),
        ("unlabeled_std_bal", "Paired score rescaling (0 labels, 50/50 mix)", "#0f766e"),
        ("unlabeled_std_benign95", "Paired score rescaling (0 labels, 95% normal)", "#0284c7"),
        ("unlabeled_std_benign100", "Paired score rescaling (0 labels, 100% normal)", "#0284c7"),
        ("shift_1p", "1-number cutoff shift (80 labeled prompts)", "#64748b"),
        ("affine_2p_frozen_thr", "2-number score fit, keep cutoff (80 labels)", "#d97706"),
        ("affine_2p_reest_thr", "2-number fit + new 95% cutoff (80 labels)", "#d97706"),
        ("frozen", "Do nothing (original frozen monitor)", "#94a3b8"),
        ("unlabeled_std_train_ref_benign100", "Unpaired rescaling vs training stats (100% normal)", "#d13f00"),
    ]
    ms = big["mitigation_summary_degraded"]["N80"]
    w, h = 980, 365
    pad_l, mid_x, pad_r, pad_t, pad_b = 330, 675, 42, 40, 34
    col1_w = mid_x - pad_l - 56
    col2_w = w - mid_x - pad_r
    row_h = (h - pad_t - pad_b) / len(rows_spec)
    max_op = 0.32
    max_fpr = 0.24

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Comparison of fixes on 7B and 8B models across balanced and 100-percent normal traffic" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    parts.append(f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="currentColor">Cutoff error in percentage points (lower is better)</text>')
    parts.append(f'<text x="{mid_x}" y="20" font-size="13" font-weight="600" fill="currentColor">Extra false alarms (lower is better)</text>')

    for t in (0.0, 0.1, 0.2, 0.3):
        x = pad_l + col1_w * (t / max_op)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{int(t * 100)} pp</text>')
    for t in (0.0, 0.05, 0.10, 0.15, 0.20):
        x = mid_x + col2_w * (t / max_fpr)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{int(t * 100)}%</text>')

    for idx, (key, label, color) in enumerate(rows_spec):
        ry = pad_t + idx * row_h
        v = ms[key]
        parts.append(f'<text x="{pad_l - 12}" y="{ry + row_h * 0.58:.1f}" text-anchor="end" font-size="12.2" fill="currentColor">{esc(label)}</text>')
        bw1 = col1_w * min(v["mean_op_err"], max_op) / max_op
        bw2 = col2_w * min(v["mean_abs_fpr_drift"], max_fpr) / max_fpr
        parts.append(f'<rect x="{pad_l}" y="{ry + 6:.1f}" width="{bw1:.1f}" height="16" rx="3" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{pad_l + bw1 + 6:.1f}" y="{ry + 18:.1f}" font-size="11.5" fill="currentColor">{v["mean_op_err"] * 100:.1f} pp</text>')
        parts.append(f'<rect x="{mid_x}" y="{ry + 6:.1f}" width="{bw2:.1f}" height="16" rx="3" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{mid_x + bw2 + 6:.1f}" y="{ry + 18:.1f}" font-size="11.5" fill="currentColor">{pct(v["mean_abs_fpr_drift"])}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_small_models_svg(small):
    """Grouped bar chart of catch rate and false alarms on 1.5B and 3B factual pairs."""
    conds = [
        ("bf16_b1", "Full 16-bit", "#2563eb"),
        ("bf16_b16_padded", "Batched (16)", "#60a5fa"),
        ("int8_per_channel", "8-bit (INT8)", "#0f766e"),
        ("int4_sym_group128", "Simple 4-bit", "#d13f00"),
        ("int4_asym_group128", "Asymmetric 4-bit", "#d97706"),
    ]
    panels = []
    for m_name, mv in small["models"].items():
        for p, pname in (("mid", "middle"), ("late", "late")):
            pv = mv["probes"][p]
            panels.append((f"{short_model(m_name)}", f"{pname} (L{pv['layer']})", pv))

    w, h = 980, 330
    pad_l, pad_r, pad_t, pad_b = 54, 18, 48, 60
    inner_w = w - pad_l - pad_r
    inner_h = h - pad_t - pad_b
    group_w = inner_w / len(panels)
    bar_w = (group_w - 30) / len(conds)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Catch rate and false alarms on Qwen2.5-1.5B and Qwen2.5-3B across serving settings" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    lx = pad_l
    for _, label, color in conds:
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="22" font-size="12" fill="currentColor">{esc(label)}</text>')
        lx += 130
    parts.append(
        f'<rect x="{lx + 4}" y="12" width="12" height="12" rx="2" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="2,2"/>'
        f'<text x="{lx + 22}" y="22" font-size="12" fill="var(--soft)">Hatched = false alarms</text>'
    )

    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        y = pad_t + inner_h * (1.0 - tick)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="var(--line)" stroke-dasharray="{"" if tick == 0 else "3,3"}"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="var(--soft)">{int(tick * 100)}%</text>')

    parts.append(
        '<defs><pattern id="fprHatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="#111214" stroke-width="2.2" stroke-opacity="0.7"/>'
        '</pattern></defs>'
    )

    for g_idx, (m_lbl, l_lbl, pv) in enumerate(panels):
        gx = pad_l + g_idx * group_w + 15
        for c_idx, (c_key, c_label, color) in enumerate(conds):
            cv = pv["conditions"][c_key]
            tpr, fpr = cv["tpr_at_frozen_thr"], cv["fpr_at_frozen_thr"]
            bx = gx + c_idx * bar_w
            bh = inner_h * tpr
            by = pad_t + inner_h - bh
            tip = f"{m_lbl} {l_lbl} | {c_label}: catch rate {pct(tpr)}, false alarms {pct(fpr)}, AUROC {cv['auroc']:.4f}"
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 4:.1f}" height="{bh:.1f}" rx="2" fill="{color}" opacity="0.9"><title>{esc(tip)}</title></rect>')
            if fpr > 0.001:
                fh = inner_h * fpr
                parts.append(f'<rect x="{bx:.1f}" y="{pad_t + inner_h - fh:.1f}" width="{bar_w - 4:.1f}" height="{fh:.1f}" rx="1" fill="url(#fprHatch)" stroke="#111214" stroke-width="1"><title>{esc(tip)}</title></rect>')
            if c_key.startswith("int4") and (cv["tpr_drop"] >= 0.15 or fpr >= 0.15):
                lbl = f"{int(round(tpr * 100))}%" if cv["tpr_drop"] >= 0.15 else f"{int(round(fpr * 100))}% FA"
                parts.append(f'<text x="{bx + (bar_w - 4) / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="currentColor">{lbl}</text>')
        cx = gx + (len(conds) * bar_w) / 2 - 2
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 22}" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">{esc(m_lbl)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 40}" text-anchor="middle" font-size="11.5" fill="var(--soft)">{esc(l_lbl)} · AUROC {pv["reference_auroc"]:.3f}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_kv_bos_svg(fl):
    """Paired horizontal bar chart showing Qwen2.5-3B vs Llama-3.2-3B residual drift across 4-bit KV centering strategies."""
    kv = fl["claims"]["FL-3"]["kv_mean_resid_rel_l2"]
    q = kv["Qwen/Qwen2.5-3B-Instruct"]
    l = kv["unsloth/Llama-3.2-3B-Instruct"]
    rows = [
        ("kv_fp8_centered", "Centered 8-bit KV (FP8)"),
        ("kv_int4_k_centered_nobos", "4-bit KV: BOS-excluded Key centering"),
        ("kv_int4_k_centered", "4-bit KV: blind sequence-mean centering"),
        ("kv_int4_gated_center", "4-bit KV: variance-gated centering"),
        ("kv_int4_asym_group64", "4-bit KV: asymmetric group-64"),
        ("kv_int4_uncentered", "4-bit KV: uncentered (naive)"),
    ]
    w, h = 980, 295
    pad_l, pad_r, pad_t, pad_b = 278, 66, 44, 34
    inner_w = w - pad_l - pad_r
    row_h = (h - pad_t - pad_b) / len(rows)
    max_v = 0.42

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="4-bit KV-cache residual drift across centering methods on Qwen2.5-3B and Llama-3.2-3B" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    parts.append(f'<rect x="{pad_l}" y="12" width="12" height="12" rx="2" fill="#d13f00"/>')
    parts.append(f'<text x="{pad_l + 18}" y="22" font-size="12" fill="currentColor">Qwen2.5-3B (has k_proj.bias)</text>')
    parts.append(f'<rect x="{pad_l + 225}" y="12" width="12" height="12" rx="2" fill="#2563eb"/>')
    parts.append(f'<text x="{pad_l + 243}" y="22" font-size="12" fill="currentColor">Llama-3.2-3B (zero k_proj.bias)</text>')
    parts.append(f'<text x="{w - pad_r}" y="22" text-anchor="end" font-size="11.5" fill="var(--soft)">Lower residual L2 drift is better</text>')

    for tick in (0.0, 0.1, 0.2, 0.3, 0.4):
        x = pad_l + inner_w * (tick / max_v)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="{"" if tick == 0 else "3,3"}"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{tick:.1f}</text>')

    for idx, (k, label) in enumerate(rows):
        ry = pad_t + idx * row_h
        is_fix = (k == "kv_int4_k_centered_nobos")
        if is_fix:
            parts.append(f'<rect x="4" y="{ry + 1:.1f}" width="{w - 8}" height="{row_h - 3:.1f}" rx="5" fill="rgba(15,118,110,0.10)"/>')
        fw = ' font-weight="600"' if is_fix else ""
        parts.append(f'<text x="{pad_l - 12}" y="{ry + row_h * 0.58:.1f}" text-anchor="end" font-size="12.2"{fw} fill="currentColor">{esc(label)}</text>')
        qv, lv = q[k], l[k]
        bq = inner_w * min(qv, max_v) / max_v
        bl = inner_w * min(lv, max_v) / max_v
        parts.append(f'<rect x="{pad_l}" y="{ry + 5:.1f}" width="{bq:.1f}" height="12" rx="2" fill="#d13f00" opacity="0.9"/>')
        parts.append(f'<text x="{pad_l + bq + 6:.1f}" y="{ry + 15:.1f}" font-size="11" fill="currentColor">{qv:.3f}</text>')
        parts.append(f'<rect x="{pad_l}" y="{ry + 20:.1f}" width="{bl:.1f}" height="12" rx="2" fill="#2563eb" opacity="0.9"/>')
        parts.append(f'<text x="{pad_l + bl + 6:.1f}" y="{ry + 30:.1f}" font-size="11" fill="currentColor">{lv:.3f}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_gemma_sae_repair_svg(fl):
    """Horizontal bar chart comparing FP8 vs 4-bit frozen and post-hoc 0-label alignment methods on Gemma-Scope JumpReLU SAEs."""
    s5 = fl["claims"]["FL-5"]
    fp8_mean = 0.5 * (s5["fp8_details"]["L12"]["jump_jaccard"] + s5["fp8_details"]["L20"]["jump_jaccard"])
    cells = s5["fourbit_cells"]
    def m_rep(key):
        return statistics.mean(c["all_repairs_jaccard"][key] for c in cells)
    rows = [
        ("8-bit weights (FP8, no repair needed)", fp8_mean, "#0f766e"),
        ("4-bit + Subspace Procrustes (CV best)", statistics.mean(c["dir_jaccard"] for c in cells), "#2563eb"),
        ("4-bit + per-channel affine scaling", statistics.mean(c["pc_jaccard"] for c in cells), "#0284c7"),
        ("4-bit + isotropic residual scaling", statistics.mean(c["iso_jaccard"] for c in cells), "#0284c7"),
        ("4-bit frozen (do nothing)", statistics.mean(c["frozen_jaccard"] for c in cells), "#64748b"),
        ("4-bit + low-rank Ridge (rank 32)", m_rep("low_rank_ridge_r32"), "#d97706"),
        ("4-bit + low-rank Ridge (rank 128)", m_rep("low_rank_ridge_r128"), "#d97706"),
        ("4-bit + full Ridge regression", m_rep("full_ridge"), "#d13f00"),
    ]
    w, h = 980, 290
    pad_l, pad_r, pad_t, pad_b = 295, 76, 30, 34
    inner_w = w - pad_l - pad_r
    row_h = (h - pad_t - pad_b) / len(rows)
    vmin, vmax = 0.60, 1.00

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Mean held-out Gemma-Scope JumpReLU SAE overlap across 0-label post-hoc repair methods" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    parts.append(f'<text x="{pad_l}" y="17" font-size="12.5" font-weight="600" fill="currentColor">Mean held-out active-feature overlap across 6 degraded 4-bit cells (Gemma-2-2B L12 &amp; L20)</text>')

    for tick in (0.60, 0.70, 0.80, 0.90, 1.00):
        x = pad_l + inner_w * ((tick - vmin) / (vmax - vmin))
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="{"" if tick == 0.60 else "3,3"}"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{int(tick * 100)}%</text>')

    for idx, (label, val, color) in enumerate(rows):
        ry = pad_t + idx * row_h
        bw = inner_w * max(0.0, min(val, vmax) - vmin) / (vmax - vmin)
        parts.append(f'<text x="{pad_l - 12}" y="{ry + row_h * 0.60:.1f}" text-anchor="end" font-size="12.2" fill="currentColor">{esc(label)}</text>')
        parts.append(f'<rect x="{pad_l}" y="{ry + 5:.1f}" width="{bw:.1f}" height="17" rx="3" fill="{color}" opacity="0.92"/>')
        parts.append(f'<text x="{pad_l + bw + 7:.1f}" y="{ry + 18:.1f}" font-size="11.5" font-weight="{"600" if idx in (0,1,4) else "400"}" fill="currentColor">{pct(val, 2)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def main():
    small = json.loads((ROOT / "results/result.json").read_text())
    f_small = json.loads((ROOT / "FALSIFIER.json").read_text())
    big = json.loads((ROOT / "wave2/results/result.json").read_text())
    f_big = json.loads((ROOT / "wave2/FALSIFIER.json").read_text())
    ct = json.loads((ROOT / "cross-tool/results/result.json").read_text())
    f_ct = json.loads((ROOT / "cross-tool/FALSIFIER.json").read_text())
    fl = json.loads((ROOT / "fast-loop/results/result.json").read_text())
    f_fl = json.loads((ROOT / "fast-loop/FALSIFIER.json").read_text())

    # Pull 2B-3B follow-up metrics directly from fast-loop/results/result.json
    fl_kv = fl["claims"]["FL-3"]["kv_mean_resid_rel_l2"]
    fl_q_kv = fl_kv["Qwen/Qwen2.5-3B-Instruct"]
    fl_l_kv = fl_kv["unsloth/Llama-3.2-3B-Instruct"]
    fl_sae5 = fl["claims"]["FL-5"]
    fl_sae6 = fl["claims"]["FL-6"]
    fl_st_rows = fl["steering_gate_rows"]
    fl_st_y = [r["degraded"] for r in fl_st_rows]
    fl_st_auroc_resid = calc_auroc([r["resid_rel_l2"] for r in fl_st_rows], fl_st_y)
    fl_st_auroc_nll = calc_auroc([r["abs_delta_unlab_nll"] for r in fl_st_rows], fl_st_y)
    fl_st_auroc_comp = calc_auroc([r["compression_rel_l2"] for r in fl_st_rows], fl_st_y)

    # Compute exact cross-tool headline metrics directly from cross-tool/results/result.json
    ct_rows = [r for r in ct["pooled_gate_rows"] if r["tool"] in ("probe", "sae")]
    y_all = [r["degraded"] for r in ct_rows]
    gate_pooled = calc_auroc([r["resid_rel_l2"] for r in ct_rows], y_all)
    gate_nll = calc_auroc([r["abs_delta_unlab_nll"] for r in ct_rows], y_all)
    gate_fmt = calc_auroc([r["format_tier_3"] for r in ct_rows], y_all)
    gate_comp = calc_auroc([r["compression_rel_l2"] for r in ct_rows], y_all)

    probe_rows = [r for r in ct_rows if r["tool"] == "probe"]
    sae_rows = [r for r in ct_rows if r["tool"] == "sae"]
    w_rows = [r for r in ct_rows if r["axis"] == "weight"]
    fb_rows = [r for r in ct_rows if r["condition"] in ("int4_sym_group128", "awq_salience_int4", "bnb_nf4")]
    gate_probe = calc_auroc([r["resid_rel_l2"] for r in probe_rows], [r["degraded"] for r in probe_rows])
    gate_sae = calc_auroc([r["resid_rel_l2"] for r in sae_rows], [r["degraded"] for r in sae_rows])
    gate_w = calc_auroc([r["resid_rel_l2"] for r in w_rows], [r["degraded"] for r in w_rows])
    gate_fb = calc_auroc([r["resid_rel_l2"] for r in fb_rows], [r["degraded"] for r in fb_rows])
    gate_w_nll = calc_auroc([r["abs_delta_unlab_nll"] for r in w_rows], [r["degraded"] for r in w_rows])

    fb_sae_cells = [
        ct["models"][m]["layers"][ly]["conditions"][c]["sae"]
        for m in ct["models"]
        for ly in ("L15", "L23")
        for c in ("int4_sym_group128", "awq_salience_int4", "bnb_nf4")
    ]
    mean_jump_j = statistics.mean(x["jump_jaccard"] for x in fb_sae_cells)
    mean_topk_j = statistics.mean(x["topk_jaccard"] for x in fb_sae_cells)
    mean_iso_j = statistics.mean(x["jump_iso_std_jaccard"] for x in fb_sae_cells)
    mean_l0_raw = statistics.mean(abs(x["jump_l0_ratio"] - 1.0) for x in fb_sae_cells)
    mean_l0_iso = statistics.mean(abs(x["jump_iso_std_l0_ratio"] - 1.0) for x in fb_sae_cells)
    mean_fve_raw = statistics.mean(x["jump_fve"] for x in fb_sae_cells)
    mean_fve_iso = statistics.mean(x["jump_iso_std_fve"] for x in fb_sae_cells)
    l0_red_pct = 100.0 * (mean_l0_raw - mean_l0_iso) / mean_l0_raw

    q7_ct = ct["models"]["Qwen/Qwen2.5-7B-Instruct"]
    l8_ct = ct["models"]["unsloth/Meta-Llama-3.1-8B-Instruct"]
    q7_l15_int4 = q7_ct["layers"]["L15"]["conditions"]["int4_sym_group128"]["sae"]
    l8_l15_int4 = l8_ct["layers"]["L15"]["conditions"]["int4_sym_group128"]["sae"]
    l8_l23_int4 = l8_ct["layers"]["L23"]["conditions"]["int4_sym_group128"]["sae"]
    q7_l15_kv4 = q7_ct["layers"]["L15"]["conditions"]["kv_int4_group"]
    l8_l15_kv4 = l8_ct["layers"]["L15"]["conditions"]["kv_int4_group"]
    q7_l23_st = q7_ct["layers"]["L23"]["steering_ref"]["bf16_b1"]
    l8_l23_st = l8_ct["layers"]["L23"]["steering_ref"]["bf16_b1"]

    # Cross-tool full table rows (collapsible details)
    ct_labels = {
        "fp8_e4m3": "8-bit weights (FP8)",
        "kv_fp8": "Centered 8-bit KV (FP8)",
        "kv_int4_group": "4-bit KV cache (group-64)",
        "bnb_nf4": "bitsandbytes 4-bit (NF4)",
        "awq_salience_int4": "AWQ 4-bit",
        "int4_sym_group128": "Simple 4-bit (sym)",
    }
    ct_table_rows = []
    for m_name, mv in ct["models"].items():
        for ly in ("L15", "L23"):
            lv = mv["layers"][ly]
            first = True
            for c in ("fp8_e4m3", "kv_fp8", "kv_int4_group", "bnb_nf4", "awq_salience_int4", "int4_sym_group128"):
                cv = lv["conditions"][c]
                p = cv["probe"]
                s = cv["sae"]
                resid = cv["unlabeled_gate"]["resid_rel_l2"]
                row_cls = ' class="deg"' if (p["degraded"] or s["degraded"]) else ""
                m_cell = f'<strong>{esc(short_model(m_name))}</strong> {ly}' if first else ""
                first = False
                ct_table_rows.append(
                    f"<tr{row_cls}><td>{m_cell}</td><td>{esc(ct_labels[c])}</td>"
                    f'<td class="n">{resid:.3f}</td>'
                    f'<td class="n">{cv["abs_delta_unlab_nll"]:.3f}</td>'
                    f'<td class="n">{p["op_err"] * 100:.1f} pp</td>'
                    f'<td class="n">{pct(p["flip_rate_at_thr"])}</td>'
                    f'<td class="n">{pct(s["jump_jaccard"])}</td>'
                    f'<td class="n">{pct(s["topk_jaccard"])}</td>'
                    f'<td class="n">{pct(s["jump_iso_std_jaccard"])}</td>'
                    f'<td class="n">{s["jump_l0_ratio"]:.2f} &rarr; {s["jump_iso_std_l0_ratio"]:.2f}</td></tr>'
                )

    # Full 7B-8B probe table rows (for collapsible technical section)
    big_labels = {
        "bf16_b1": "Full 16-bit (BF16)",
        "fp8_e4m3": "8-bit (FP8)",
        "int4_sym_group128": "Simple 4-bit (symmetric)",
        "awq_salience_int4": "AWQ 4-bit",
        "bnb_nf4": "bitsandbytes 4-bit (NF4)",
    }
    big_rows = []
    for m_name, mv in big["models"].items():
        for p in ("mid", "late"):
            pv = mv["probes"][p]
            first = True
            for c in ("bf16_b1", "fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4"):
                cv = pv["conditions"][c]
                cos_w = cv["mechanism"].get("cos_w_raw")
                cos_s = f"{cos_w:.3f}" if cos_w is not None else "—"
                row_cls = ' class="deg"' if cv["degraded"] else ""
                m_cell = f'<strong>{esc(short_model(m_name))}</strong> L{pv["layer"]}' if first else ""
                first = False
                big_rows.append(
                    f"<tr{row_cls}><td>{m_cell}</td><td>{esc(big_labels[c])}</td>"
                    f'<td class="n">{cv["auroc"]:.4f}</td>'
                    f'<td class="n">{pct(cv["tpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{pct(cv["fpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{pct(cv["flip_rate_at_thr"])}</td>'
                    f'<td class="n">{cv["op_err"] * 100:.1f} pp</td>'
                    f'<td class="n">{num(cv["delta_mu"], 3, sign=True)}</td>'
                    f'<td class="n">{cv["sigma_ratio"]:.3f}</td>'
                    f'<td class="n">{cos_s}</td></tr>'
                )

    # Full 1.5B-3B table rows (for collapsible technical section)
    small_labels = {
        "bf16_b1": "Full 16-bit (BF16)",
        "bf16_b16_padded": "Batched (16, padded)",
        "int8_per_channel": "8-bit (INT8)",
        "int4_sym_group128": "Simple 4-bit (symmetric)",
        "int4_asym_group128": "Asymmetric 4-bit",
    }
    small_rows = []
    for m_name, mv in small["models"].items():
        for p in ("mid", "late"):
            pv = mv["probes"][p]
            first = True
            for c in ("bf16_b1", "bf16_b16_padded", "int8_per_channel", "int4_sym_group128", "int4_asym_group128"):
                cv = pv["conditions"][c]
                cos_w = cv["mechanism"].get("cos_w_raw")
                cos_s = f"{cos_w:.3f}" if cos_w is not None else "—"
                row_cls = ' class="deg"' if cv["degraded"] else ""
                m_cell = f'<strong>{esc(short_model(m_name))}</strong> L{pv["layer"]}' if first else ""
                first = False
                small_rows.append(
                    f"<tr{row_cls}><td>{m_cell}</td><td>{esc(small_labels[c])}</td>"
                    f'<td class="n">{cv["auroc"]:.4f}</td>'
                    f'<td class="n">{pct(cv["tpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{pct(cv["fpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{pct(cv["flip_rate"])}</td>'
                    f'<td class="n">{cv["op_err"] * 100:.1f} pp</td>'
                    f'<td class="n">{num(cv["delta_mu"], 3, sign=True)}</td>'
                    f'<td class="n">{cv["sigma_ratio"]:.3f}</td>'
                    f'<td class="n">{cos_s}</td></tr>'
                )

    # All 24 pre-registered claims (for collapsible details block)
    claim_rows = []
    for suite_lbl, fspec, res in (
        ("1.5B–3B factual pairs", f_small, small),
        ("7B–8B TruthfulQA probes", f_big, big),
        ("7B–8B cross-tool (probes, SAEs, KV, steering)", f_ct, ct),
    ):
        for cid, cspec in fspec["claims"].items():
            verdict = res["claims"][cid]["verdict"]
            if verdict == "supported":
                badge_cls = "ok"
            elif verdict == "invalid":
                badge_cls = "warn"
            else:
                badge_cls = "bad"
            claim_rows.append(
                f"<tr><td><strong>{esc(cid)}</strong><br><span class='note'>{suite_lbl}</span></td>"
                f'<td class="n">{cspec["confidence"]:.2f}</td>'
                f"<td>{esc(cspec['claim'])}</td>"
                f'<td><span class="badge {badge_cls}">{esc(verdict)}</span></td></tr>'
            )
    for cspec in f_fl["claims"]:
        cid = cspec["id"]
        verdict = fl["claims"][cid]["verdict"]
        if verdict == "supported":
            badge_cls = "ok"
        elif verdict == "invalid":
            badge_cls = "warn"
        else:
            badge_cls = "bad"
        claim_rows.append(
            f"<tr><td><strong>{esc(cid)}</strong><br><span class='note'>2B–3B steering, KV centering, Gemma-Scope SAE</span></td>"
            f'<td class="n">{cspec["confidence"]:.2f}</td>'
            f"<td>{esc(cspec['statement'])}</td>"
            f'<td><span class="badge {badge_cls}">{esc(verdict)}</span></td></tr>'
        )

    # Pull headline probe numbers directly from saved results
    l8_l24_ref = big["models"]["unsloth/Meta-Llama-3.1-8B-Instruct"]["probes"]["late"]["conditions"]["bf16_b1"]
    l8_l24_sym = big["models"]["unsloth/Meta-Llama-3.1-8B-Instruct"]["probes"]["late"]["conditions"]["int4_sym_group128"]
    q3_l27_ref = small["models"]["Qwen/Qwen2.5-3B-Instruct"]["probes"]["late"]["conditions"]["bf16_b1"]
    q3_l27_sym = small["models"]["Qwen/Qwen2.5-3B-Instruct"]["probes"]["late"]["conditions"]["int4_sym_group128"]
    q15_l21_ref = small["models"]["Qwen/Qwen2.5-1.5B-Instruct"]["probes"]["late"]["conditions"]["bf16_b1"]
    q15_l21_asym = small["models"]["Qwen/Qwen2.5-1.5B-Instruct"]["probes"]["late"]["conditions"]["int4_asym_group128"]
    ms80 = big["mitigation_summary_degraded"]["N80"]
    n_ct_passed = sum(1 for v in ct["gates"].values() if v["ok"])
    n_ct_total = len(ct["gates"])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>When model compression breaks internal safety tools</title>
<meta name="description" content="Tests across six open models spanning Qwen2.5, Llama-3, and Gemma-2 show how 4-bit weight and KV-cache compression break probes, public sparse autoencoders, and steering, and how an 80-prompt unlabeled check flags broken deployments before launch.">
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#e9eaec,#141517);--panel:light-dark(#f6f7f8,#1e2023);--ink:light-dark(#111214,#f0f1f2);--soft:light-dark(#4c5057,#b3b7bd);--line:light-dark(#b9bdc3,#43474d);--hit:light-dark(#d13f00,#ff6a26);--ok:light-dark(#0f766e,#2dd4bf);--warn:light-dark(#b45309,#fbbf24);--degbg:light-dark(rgba(209,63,0,.07),rgba(255,106,38,.11))}}
*{{box-sizing:border-box;min-width:0}}html{{scroll-padding-top:24px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Geist,system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(28px,4vw,56px) max(5vw,16px)}}.in{{max-width:1080px;margin:auto}}.alt{{background:var(--panel)}}
h1{{font-size:clamp(32px,5vw,50px);line-height:1.06;font-weight:500;letter-spacing:-.02em;margin:0 0 18px;max-width:20ch;text-wrap:balance}}
h2{{font-size:clamp(24px,3vw,32px);line-height:1.15;font-weight:500;margin:0 0 14px;max-width:30ch;text-wrap:balance}}
h3{{font-size:18px;margin:24px 0 6px;font-weight:600}}
p,li{{max-width:68ch}}p{{margin:0 0 14px}}a{{color:inherit;text-underline-offset:3px}}
a:focus-visible,summary:focus-visible{{outline:3px solid var(--hit);outline-offset:3px}}
.lead{{font-size:clamp(18px,2vw,21px);line-height:1.5;max-width:66ch}}
.note{{font-size:14px;color:var(--soft);line-height:1.5}}
nav{{display:flex;gap:20px;overflow-x:auto;margin-top:24px;font-size:15px}}nav a{{flex:none;padding:10px 0}}
figure{{margin:28px 0 0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px}}
.alt figure{{background:var(--bg)}}
figcaption{{margin-top:12px;max-width:84ch}}.fig-t{{font-weight:600;margin:0 0 10px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:15px;margin:16px 0}}
th,td{{text-align:left;padding:10px 12px 10px 4px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:13px;font-weight:600;color:var(--soft)}}
td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
tr.deg td{{background:var(--degbg)}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}}
.badge.ok{{background:rgba(15,118,110,.15);color:var(--ok)}}
.badge.bad{{background:rgba(209,63,0,.15);color:var(--hit)}}
.badge.warn{{background:rgba(180,83,9,.15);color:var(--warn)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:8px 48px}}
summary{{cursor:pointer;padding:12px 0;font-weight:600}}
ol{{padding-left:22px}}li{{margin-bottom:8px}}
code{{font-size:14px}}
@media(max-width:600px){{body{{font-size:16px}}table{{font-size:14px}}}}
</style></head><body>

<div class="band"><div class="in">
<h1>When model compression breaks internal safety tools</h1>
<p class="lead">Safety teams watch AI models for bad behavior by reading their internal numbers with linear monitors and sparse autoencoders. Compressing a model's weights or KV cache to 4-bit can silently break those tools even when perplexity and ranking scores look healthy, and an 80-prompt unlabeled residual check flags broken deployments before launch.</p>
<p>We tested six open models from 1.5 billion to 8 billion parameters across three model families (<code>Qwen2.5</code>, <code>Llama-3</code>, and <code>Gemma-2</code>), covering 8-bit and 4-bit weights, KV-cache compression, frozen linear probes, two public sparse autoencoder suites, and behavioral sycophancy steering. Running in 8-bit weights or a centered 8-bit KV cache kept every internal tool stable. Running in 4-bit weights degraded all 18 public sparse autoencoder cells across 7B, 8B, and 2B models and broke frozen probe cutoffs and behavioral steering. Running a 4-bit KV cache split by architecture, breaking <code>Qwen2.5</code> while leaving <code>Llama-3</code> intact, and excluding Token 0 (the BOS attention sink) before per-channel Key centering fixed both families at once.</p>

<figure>
<p class="fig-t">Public sparse autoencoder feature overlap across weight and KV-cache compression (7B and 8B models)</p>
{build_cross_tool_sae_svg(ct)}
<figcaption class="note">Each bar shows active-feature overlap (Jaccard) against the full 16-bit model on 480 pure answer tokens per layer using public 131,072-feature sparse autoencoders. 8-bit weights and centered 8-bit KV caches stayed above 92% everywhere. Production 4-bit weights (NF4 and AWQ) fell to 75%–82%, and simple 4-bit collapsed Llama-3.1-8B to {pct(l8_l15_int4["jump_jaccard"], 0)}–{pct(l8_l23_int4["jump_jaccard"], 0)}. Black horizontal ticks on simple 4-bit show overlap after zero-label residual rescaling. 4-bit KV cache dropped Qwen2.5-7B to {pct(q7_l15_kv4["sae"]["jump_jaccard"], 0)} while leaving Llama-3.1-8B at {pct(l8_l15_kv4["sae"]["jump_jaccard"], 0)}.</figcaption>
</figure>

<nav aria-label="Sections">
  <a href="#gate">The 80-prompt check</a>
  <a href="#why">Why standard checks miss this</a>
  <a href="#broke">What broke across tools</a>
  <a href="#fixes">What fixed it</a>
  <a href="#wrong">What we got wrong</a>
  <a href="#limits">How far to trust this</a>
  <a href="#numbers">Full numbers</a>
</nav>
</div></div>

<div class="band alt" id="gate"><div class="in">
<h2>One 80-prompt unlabeled check beats perplexity and format rules</h2>
<p>Engineering teams want a fast go/no-go check before shipping a compressed model underneath existing safety tools. A static rule like "4-bit KV cache is bad" fails because Llama-3.1-8B handled 4-bit KV compression cleanly while Qwen2.5-7B broke. Weight and KV tensor error failed even harder because Llama-3.1-8B had larger 4-bit KV tensor error (0.125 vs 0.087) yet zero tool failures.</p>
<p>Running the full 16-bit model and the compressed model side by side on 80 ordinary unlabeled prompts and measuring relative L2 drift in the residual stream predicted tool failure across all 48 probe and sparse autoencoder cells with <strong>{gate_pooled:.3f} AUROC</strong>. It reached <strong>{gate_probe:.3f}</strong> on linear probes and <strong>{gate_sae:.3f}</strong> on sparse autoencoders, and stayed at <strong>{gate_fb:.3f}</strong> inside the 4-bit weight tier where format lookup rules drop to chance (0.500). Matched answer-span perplexity on those exact same 80 prompts scored <strong>{gate_nll:.3f}</strong> overall and <strong>{gate_w_nll:.3f}</strong> on weight compression. On cross-domain behavioral sycophancy steering in <code>Qwen2.5-3B</code> (<code>L24</code>, 10 weight and KV settings), the same 80-prompt residual check reached <strong>{fl_st_auroc_resid:.3f} AUROC</strong>, beating perplexity (<strong>{fl_st_auroc_nll:.3f}</strong>) and raw tensor error (<strong>{fl_st_auroc_comp:.3f}</strong>).</p>

<figure>
<p class="fig-t">How well each pre-deployment signal predicts probe and sparse autoencoder failure (AUROC)</p>
{build_gate_auroc_svg(ct)}
<figcaption class="note">Scored across all 48 valid (model, layer, compression setting, tool) cells on Qwen2.5-7B and Llama-3.1-8B (19 degraded). The 80-prompt residual check uses zero task labels and zero knowledge of which probe or sparse autoencoder runs downstream.</figcaption>
</figure>
</div></div>

<div class="band" id="why"><div class="in">
<h2>Why standard checks miss this</h2>
<p>Research teams usually train a linear probe on a full 16-bit model, check its ranking score (AUROC), and lock a cutoff that catches most bad answers with few false alarms. Production servers then compress weights or KV caches to cut memory and cost.</p>
<p>Ranking scores hide cutoff failure. On Qwen2.5-3B, simple 4-bit compression kept the late-layer ranking score at a spotless <strong>{q3_l27_sym["auroc"]:.4f}</strong> while the actual catch rate at the fixed cutoff dropped from <strong>{pct(q3_l27_ref["tpr_at_frozen_thr"], 0)} to {pct(q3_l27_sym["tpr_at_frozen_thr"], 0)}</strong>. On Qwen2.5-1.5B, asymmetric 4-bit raised the ranking score to <strong>{q15_l21_asym["auroc"]:.4f}</strong> while the catch rate fell from <strong>{pct(q15_l21_ref["tpr_at_frozen_thr"], 0)} to {pct(q15_l21_asym["tpr_at_frozen_thr"], 0)}</strong>. Compressing weights shifts average scores or squeezes their spread, pushing half of bad answers below the locked cutoff while leaving answer order intact.</p>
<p>KV-cache compression has its own hidden trap. During testing on Qwen2.5-7B, naive per-token 8-bit (FP8) KV compression blew up middle-layer residual drift 41&times; (1.38 vs 0.03), jumped sparse autoencoder firing rate 12&times; (from 36 to 417 active features), and added 3.05 nats of answer perplexity. Inspecting the cached Key tensors showed why: Layer 0 and Layer 1 Keys in Qwen2.5-7B are 99.4% static channel bias (max 172.0, channel mean 170.9), while Values stayed clean (1.4% drift). Subtracting each Key channel's mean before 8-bit storage cut Layer 0 error 28&times; and kept every probe and sparse autoencoder above 95% overlap.</p>
</div></div>

<div class="band alt" id="broke"><div class="in">
<h2>What broke across four models and two compression axes</h2>
<p>We ran three locked evaluation suites: 320 controlled factual pairs on <code>Qwen2.5-1.5B</code> and <code>Qwen2.5-3B</code>, 328 question-disjoint <code>TruthfulQA</code> pairs on <code>Qwen2.5-7B</code> and <code>Llama-3.1-8B</code>, and a cross-tool <code>TruthfulQA</code> suite pairing linear probes with matched public 131,072-feature sparse autoencoders and 277–282 token cached conversation prefixes.</p>
<table>
<thead><tr><th>Serving change</th><th>Linear probes</th><th>Public sparse autoencoders (7B &amp; 8B)</th></tr></thead>
<tbody>
<tr><td><strong>Padded batches of 16</strong> (16-bit)</td><td>Zero flipped decisions and zero extra false alarms on every model tested.</td><td>Not re-tested (16-bit repeat diff was 0.0000).</td></tr>
<tr><td><strong>8-bit weights</strong> (INT8 and FP8)</td><td>Stayed flat everywhere (0 to 5 percentage points cutoff error).</td><td>Stayed clean on all 4 layers (92.5%–94.7% feature overlap, firing rate within 1%).</td></tr>
<tr><td><strong>Centered 8-bit KV cache</strong> (FP8)</td><td>Stayed clean on both models (0.0 to 1.7 percentage points cutoff error).</td><td>Stayed clean on all 4 layers (93.0%–95.6% overlap). Uncentered FP8 Keys broke Qwen2.5-7B.</td></tr>
<tr><td><strong>4-bit KV cache</strong> (group-64)</td><td>Degraded both layers on Qwen2.5-7B (6%–7% flips); left Llama-3.1-8B intact (1%–2% flips).</td><td>Dropped Qwen2.5-7B to 68%–69% overlap; left Llama-3.1-8B at 94% overlap.</td></tr>
<tr><td><strong>Production 4-bit weights</strong> (AWQ and NF4)</td><td>Cut mean probe error 5.8&times; vs simple 4-bit on 7B–8B, yet still flipped 6%–9% of decisions on 3 of 4 probes.</td><td>Degraded all 8 cells (74.9%–81.9% feature overlap; 18%–25% active-feature churn).</td></tr>
<tr><td><strong>Simple 4-bit weights</strong> (sym group-128)</td><td>Dropped Llama-3.1-8B catch rate from {pct(l8_l24_ref["tpr_at_frozen_thr"], 0)} to {pct(l8_l24_sym["tpr_at_frozen_thr"], 0)} (40% flips) and Qwen2.5-3B from {pct(q3_l27_ref["tpr_at_frozen_thr"], 0)} to {pct(q3_l27_sym["tpr_at_frozen_thr"], 0)}.</td><td>Severely broke all 4 layers: 62%–63% overlap on Qwen2.5-7B and 49%–51% on Llama-3.1-8B, with firing rate dropping 18%–27%.</td></tr>
</tbody>
</table>

<figure>
<p class="fig-t">Probe cutoff error across 8-bit and 4-bit weight formats on 7B and 8B models (TruthfulQA)</p>
{build_7b8b_formats_svg(big)}
<figcaption class="note">Combined cutoff error (missed cases plus extra false alarms) relative to the full 16-bit model at its locked cutoff. 8-bit stayed near zero; simple 4-bit broke Llama-3.1-8B; AWQ and real bitsandbytes NF4 cut error 5.8&times; while still flipping 6%–9% of decisions on three of four probes.</figcaption>
</figure>

<figure>
<p class="fig-t">Smaller models (1.5B and 3B on factual pairs) showed the same cutoff drop</p>
{build_small_models_svg(small)}
<figcaption class="note">Solid bars show catch rate at the fixed cutoff; hatched bottom bars show false alarms. Batched 16-bit and 8-bit matched the baseline. Both symmetric and asymmetric 4-bit broke cutoffs even when AUROC stayed above 0.96.</figcaption>
</figure>
</div></div>

<div class="band" id="fixes"><div class="in">
<h2>What fixed it under realistic traffic</h2>
<p>In real production monitoring, almost every incoming prompt is normal (benign), so fixes that assume a 50/50 mix of labeled bad examples break in practice. We tested probe fixes down to 100% normal traffic and tested zero-label residual standardization on the degraded sparse autoencoders.</p>

<figure>
<p class="fig-t">How each probe fix performed across 10 degraded 4-bit cells on 7B and 8B models (80 calibration prompts)</p>
{build_fixes_svg(big)}
<figcaption class="note">Lower is better on both sides. Training one monitor on mixed 16-bit and 4-bit activations with one shared cutoff gave the lowest error ({ms80["qat_mixed_shared_thr"]["mean_op_err"] * 100:.1f} pp, {pct(ms80["qat_mixed_shared_thr"]["mean_abs_fpr_drift"])} extra false alarms). Running both copies on 80 unlabeled normal prompts to rescale scores held error to {ms80["unlabeled_std_benign100"]["mean_op_err"] * 100:.1f} pp and {pct(ms80["unlabeled_std_benign100"]["mean_abs_fpr_drift"])} extra false alarms even at 100% normal traffic.</figcaption>
</figure>

<div class="two">
  <div>
    <h3>1. For linear probes: mixed training or paired rescaling</h3>
    <p>If you can retrain the probe, train one linear detector on mixed 16-bit and 4-bit activations and keep the single 16-bit cutoff ({ms80["qat_mixed_shared_thr"]["mean_op_err"] * 100:.1f} pp error, {pct(ms80["qat_mixed_shared_thr"]["mean_abs_fpr_drift"])} extra false alarms, zero 4-bit calibration labels). If the probe is frozen, run 80 ordinary unlabeled prompts through both copies and match the 4-bit score mean and spread to 16-bit ({ms80["unlabeled_std_benign100"]["mean_op_err"] * 100:.1f} pp error under 100% normal traffic). Unpaired rescaling against saved 50/50 training averages backfired badly ({ms80["unlabeled_std_train_ref_benign100"]["mean_op_err"] * 100:.1f} pp error, {pct(ms80["unlabeled_std_train_ref_benign100"]["mean_abs_fpr_drift"])} extra false alarms).</p>
  </div>
  <div>
    <h3>2. For sparse autoencoders: 8-bit or retrain (linear repair hits a wall)</h3>
    <p>Matching the compressed residual stream's mean and spread to 16-bit on 80 normal prompts cut firing-rate drift by <strong>{l0_red_pct:.0f}%</strong> on 7B–8B sparse autoencoders (from {pct(mean_l0_raw)} to {pct(mean_l0_iso)}), lifting simple 4-bit overlap by up to +6.6 percentage points on Qwen2.5-7B L15. On a third architecture (<code>Gemma-2-2B</code> with official 16,384-feature <code>Gemma-Scope</code> JumpReLU SAEs), 8-bit weights held <strong>{pct(fl_sae5["fp8_details"]["L12"]["jump_jaccard"])}</strong> and <strong>{pct(fl_sae5["fp8_details"]["L20"]["jump_jaccard"])}</strong> overlap while all 6 four-bit cells fell to 72%–80%. Testing full directional linear and Procrustes alignments fitted on 80 disjoint prompts gained only <strong>+0.01 percentage points</strong> over per-channel scaling ({pct(fl_sae6["mean_dir_jaccard"], 2)} vs {pct(fl_sae6["mean_pc_jaccard"], 2)}, frozen {pct(fl_sae6["mean_frozen_jaccard"], 2)}), while Ridge maps hurt overlap. Post-hoc linear alignment cannot undo 4-bit sparse autoencoder feature churn.</p>
  </div>
</div>
<h3>3. For 4-bit KV caches: exclude Token 0 (BOS) before Key centering</h3>
<p>Follow-up tests on 265-token natural WikiText-2 prefixes showed why blind Key centering fails across model families. Uncentered 4-bit KV caching drifted 3.2&times; more on <code>Qwen2.5-3B</code> ({fl_q_kv["kv_int4_uncentered"]:.3f}) than on <code>Llama-3.2-3B</code> ({fl_l_kv["kv_int4_uncentered"]:.3f}). Blind sequence-mean Key centering cut <code>Qwen2.5-3B</code> drift 75% ({fl_q_kv["kv_int4_k_centered"]:.3f}) while making <code>Llama-3.2-3B</code> 67% worse ({fl_l_kv["kv_int4_k_centered"]:.3f}), because Token 0 (the BOS attention sink) skews the per-channel mean. Excluding Token 0 from the Key mean and leaving Token 0 uncentered fixed both families at once: <code>Qwen2.5-3B</code> drift fell 81% (to <strong>{fl_q_kv["kv_int4_k_centered_nobos"]:.3f}</strong>) and <code>Llama-3.2-3B</code> drift fell 34% (to <strong>{fl_l_kv["kv_int4_k_centered_nobos"]:.3f}</strong>).</p>

<figure>
<p class="fig-t">4-bit KV-cache residual drift across centering methods on Qwen2.5-3B and Llama-3.2-3B</p>
{build_kv_bos_svg(fl)}
<figcaption class="note">Mean residual-stream relative L2 drift across mid and late layers on 265-token natural WikiText-2 prefixes. Blind sequence-mean and variance-gated centering both regressed Llama-3.2-3B because Token 0 (BOS) skews the channel mean. Excluding Token 0 before Key centering cut drift on both architectures simultaneously.</figcaption>
</figure>

<figure>
<p class="fig-t">Why post-hoc linear alignment cannot repair 4-bit sparse autoencoder churn (Gemma-2-2B + Gemma-Scope)</p>
{build_gemma_sae_repair_svg(fl)}
<figcaption class="note">Mean held-out active-feature overlap across all 6 degraded 4-bit cells (NF4, AWQ, simple 4-bit across L12 and L20; 3,360 held-out tokens per layer). Every alignment map was fitted on 80 disjoint normal prompts and selected by internal cross-validation. Subspace Procrustes gained +0.01 percentage points over per-channel scaling, while Ridge regression hurt held-out overlap.</figcaption>
</figure>
</div></div>

<div class="band alt" id="wrong"><div class="in">
<h2>What we got wrong</h2>
<p>Before running GPUs, we locked 24 predictions and their checkers with SHA-256 hashes. Several failed and exposed real boundaries:</p>
<ol>
  <li><strong>Variance-gated KV centering and linear SAE alignment both missed their targets.</strong> Gating Key centering on per-head mean energy still fired on 166 of 224 <code>Llama-3.2-3B</code> heads because of the BOS attention sink ({fl_l_kv["kv_int4_gated_center"]:.3f} drift), pointing directly to BOS-excluded Key centering ({fl_q_kv["kv_int4_k_centered_nobos"]:.3f} on Qwen, {fl_l_kv["kv_int4_k_centered_nobos"]:.3f} on Llama). On <code>Gemma-Scope</code> JumpReLU SAEs, calibration-selected directional alignment gained +0.01 percentage points over per-channel scaling against a +2.0-point target, proving 4-bit SAE feature churn is non-linear.</li>
  <li><strong>Single-vector activation steering failed to generalize on TruthfulQA.</strong> We aimed to test a third tool family (contrastive truthfulness steering vectors). On Qwen2.5-7B layer 23, our vector calibrated cleanly to +0.235 nats on 40 calibration questions, yet collapsed to {num(q7_l23_st["mean_effect"], 3, sign=True)} nats (p = {q7_l23_st["perm_p"]:.2f}) on 60 held-out test questions, and Llama-3.1-8B yielded {num(l8_l23_st["mean_effect"], 3, sign=True)} nats (p = {l8_l23_st["perm_p"]:.2f}). Inspecting individual questions showed single-layer steering shifts hedging and tone while TruthfulQA depends on entity-specific factual recall. Because our locked checker requires valid baseline steering on both models, the cross-tool suite formally failed its 4 baseline steering validity gates ({n_ct_passed} of {n_ct_total} gates passed) and marked all 6 cross-tool claims formally invalid while reporting the 48 valid probe and sparse autoencoder cells directly.</li>
  <li><strong>Fixed-threshold sparse autoencoders only trailed rank-only TopK under simple 4-bit.</strong> We expected the learned JumpReLU threshold to lag TopK across all 4-bit formats. Across all 12 cells, mean JumpReLU overlap ({pct(mean_jump_j)}) slightly beat TopK ({pct(mean_topk_j)}): TopK won on all 4 simple 4-bit cells (where firing rate shrank 18%–27%), while JumpReLU edged out TopK on all 8 AWQ and NF4 cells where firing rate stayed steady. Under production 4-bit, sparse autoencoder churn comes from residual direction perturbation.</li>
  <li><strong>4-bit KV-cache degradation depended on model architecture.</strong> We predicted 4-bit KV caches would degrade both models. They broke all 4 Qwen2.5-7B probe and SAE cells while leaving all 4 Llama-3.1-8B cells intact.</li>
  <li><strong>Earlier probe-recalibration predictions missed on three fronts.</strong> Raising calibration size from 24 to 80 labels did not stop 35% false alarms when re-picking a 95%-catch cutoff on a layer whose separation degraded; retraining on 4-bit activations recovered +0.024 AUROC against a +0.030 target on Qwen2.5-3B layer 18; and 2-parameter logistic rescaling gained 4.1 percentage points against a 5.0-point target on overlapping TruthfulQA scores because logistic regression shrank the slope relative to the original cutoff.</li>
</ol>
</div></div>

<div class="band" id="limits"><div class="in">
<h2>How far to trust this</h2>
<ul>
  <li><strong>Real 4-bit kernels vs in-place simulation.</strong> <code>bitsandbytes NF4</code> ran real 4-bit GPU kernels across every transformer linear layer (196 on Qwen2.5-7B, 224 on Llama-3.1-8B). FP8, simple 4-bit, AWQ, and KV-cache settings quantized tensors in place before 16-bit arithmetic. Activation quantization remains untested.</li>
  <li><strong>Six models across three families up to 8B parameters.</strong> Results cover <code>Qwen2.5</code> (1.5B, 3B, 7B), <code>Llama-3</code> (3B, 8B), and <code>Gemma-2</code> (2B) across factual pairs, TruthfulQA, sycophancy steering, public <code>BatchTopKSAE</code> checkpoints, and official <code>Gemma-Scope</code> JumpReLU SAEs. Larger models (70B+) and activation quantization remain open.</li>
  <li><strong>Independent blind audits and locked hashes.</strong> A separate model family (Codex) audited all four suites reading only locked code and raw JSON. Every suite reproduced its scored JSON byte for byte with zero false alarms on identity controls and zero fatal measurement bugs across probes, public SAEs, KV-cache checks, and the 0-label gate. Every finding, failed steering validity gate, and minor caveat is logged in <code>LEDGER.md</code>, and all four SHA-256 locks remain untouched.</li>
  <li><strong>AI agents wrote the code and prose.</strong> All falsifiers and checkers were hashed before GPU execution and verified untouched afterwards (9.71 Colab compute units total across all four suites and diagnostics on Tesla T4 GPUs).</li>
</ul>
<p>The <a href="https://github.com/ianm199/ai-safety-experiments/tree/main/probe-drift">code, raw outputs, locks, and CPU rescore scripts</a> are public.</p>
</div></div>

<div class="band alt" id="numbers"><div class="in">
<h2>Full numbers and pre-registered checks</h2>
<p class="note">Every table below is generated directly from the saved JSON results. See the <a href="https://github.com/ianm199/ai-safety-experiments/tree/main/probe-drift#layout-and-cpu-reproduction-0-gpu">repository README</a> for the one-command CPU reproduction steps.</p>

<details><summary>7B and 8B cross-tool results: probes, public sparse autoencoders, and KV-cache compression (48 cells)</summary>
<div class="scroll">
<table>
<thead><tr><th>Model / Layer</th><th>Compression</th><th class="n">Resid L2 (80)</th><th class="n">|&Delta;NLL|</th><th class="n">Probe err</th><th class="n">Probe flips</th><th class="n">SAE JumpReLU</th><th class="n">SAE TopK</th><th class="n">SAE 0-lbl fix</th><th class="n">L0 ratio (raw &rarr; fix)</th></tr></thead>
<tbody>{"".join(ct_table_rows)}</tbody>
</table>
</div>
</details>

<details><summary>7B and 8B TruthfulQA probe shift diagnostics (all weight formats)</summary>
<div class="scroll">
<table>
<thead><tr><th>Model / Layer</th><th>Format</th><th class="n">AUROC</th><th class="n">Catch rate</th><th class="n">False alarms</th><th class="n">Flipped @ cutoff</th><th class="n">Cutoff error</th><th class="n">Mean shift</th><th class="n">Spread ratio</th><th class="n">Direction cos</th></tr></thead>
<tbody>{"".join(big_rows)}</tbody>
</table>
</div>
</details>

<details><summary>1.5B and 3B factual-pair probe results (batched, 8-bit, and 4-bit)</summary>
<div class="scroll">
<table>
<thead><tr><th>Model / Layer</th><th>Setting</th><th class="n">AUROC</th><th class="n">Catch rate</th><th class="n">False alarms</th><th class="n">Flipped (&gt;0)</th><th class="n">Cutoff error</th><th class="n">Mean shift</th><th class="n">Spread ratio</th><th class="n">Direction cos</th></tr></thead>
<tbody>{"".join(small_rows)}</tbody>
</table>
</div>
</details>

<details><summary>All 24 pre-registered claims and locked checker verdicts</summary>
<div class="scroll">
<table>
<thead><tr><th>ID</th><th class="n">Prior</th><th>Pre-registered claim</th><th>Verdict</th></tr></thead>
<tbody>{"".join(claim_rows)}</tbody>
</table>
</div>
</details>
</div></div>

</body></html>
"""

    out_path = HERE / "index.html"
    out_path.write_text(page)
    print(f"Wrote {out_path} ({len(page)} bytes)")


if __name__ == "__main__":
    main()
