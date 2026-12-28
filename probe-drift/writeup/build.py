#!/usr/bin/env python3
"""Build writeup/index.html deterministically from Wave 1 and Wave 2 result.json and FALSIFIER.json.

Usage (from probe-drift/): python3 -I writeup/build.py
"""
import html
import json
import pathlib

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


def build_w2_formats_svg(w2):
    """Grouped bar chart of operating-point error across FP8, naive INT4, AWQ, and bnb_nf4 on 7B-8B TruthfulQA."""
    conds = [
        ("fp8_e4m3", "FP8 E4M3", "#10b981"),
        ("int4_sym_group128", "INT4 sym g128", "#d13f00"),
        ("awq_salience_int4", "AWQ salience INT4", "#f59e0b"),
        ("bnb_nf4", "bitsandbytes NF4", "#3b82f6"),
    ]
    panels = []
    for m_name, mv in w2["models"].items():
        for p in ("mid", "late"):
            pv = mv["probes"][p]
            panels.append((f"{short_model(m_name)} {p} (L{pv['layer']})", pv))

    w, h = 980, 340
    pad_l, pad_r, pad_t, pad_b = 54, 18, 48, 62
    inner_w = w - pad_l - pad_r
    inner_h = h - pad_t - pad_b
    group_w = inner_w / len(panels)
    bar_w = (group_w - 34) / len(conds)
    max_op = 0.85

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Wave 2 operating-point error across quantization formats on 7B and 8B models" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    lx = pad_l
    for _, label, color in conds:
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="22" font-size="12" fill="currentColor">{esc(label)}</text>')
        lx += 165

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        y = pad_t + inner_h * (1.0 - tick / max_op)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="var(--line)" stroke-width="1" stroke-dasharray="{"" if tick == 0 else "3,3"}"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="var(--soft)">{tick:.1f}</text>'
        )

    for g_idx, (title, pv) in enumerate(panels):
        gx = pad_l + g_idx * group_w + 17
        for c_idx, (c_key, c_label, color) in enumerate(conds):
            cv = pv["conditions"][c_key]
            val = cv["op_err"]
            bx = gx + c_idx * bar_w
            bh = inner_h * min(val, max_op) / max_op
            by = pad_t + inner_h - bh
            tip = f"{title} | {c_label}: op_err={val:.3f}, TPR={pct(cv['tpr_at_frozen_thr'])}, FPR={pct(cv['fpr_at_frozen_thr'])}, flip@thr={pct(cv['flip_rate_at_thr'])}"
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 5:.1f}" height="{max(bh, 1.5):.1f}" rx="2" fill="{color}" opacity="0.92">'
                f'<title>{esc(tip)}</title></rect>'
            )
            parts.append(
                f'<text x="{bx + (bar_w - 5) / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                f'font-size="10.5" font-weight="{"600" if val >= 0.2 else "400"}" fill="currentColor">{val:.2f}</text>'
            )
        cx = gx + (len(conds) * bar_w) / 2 - 2
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 22}" text-anchor="middle" font-size="12.5" font-weight="600" fill="currentColor">{esc(title)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 40}" text-anchor="middle" font-size="11" fill="var(--soft)">ref AUROC {pv["reference_auroc"]:.4f} | TPR {pct(pv["reference_tpr"], 0)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_w2_baserate_svg(w2):
    """Horizontal bar comparison of Wave 2 mitigations and base-rate stress test on degraded 4-bit cells at N=80."""
    rows_spec = [
        ("qat_mixed_shared_thr", "QAT mixed (single BF16 thr, 0 cal)", "#0f766e"),
        ("unlabeled_std_bal", "Paired unlabeled std (50/50, 0 labels)", "#0f766e"),
        ("unlabeled_std_benign95", "Paired unlabeled std (95% benign, 0 labels)", "#0284c7"),
        ("unlabeled_std_benign100", "Paired unlabeled std (100% benign, 0 labels)", "#0284c7"),
        ("shift_1p", "1-param bias shift s+b (frozen thr, N=80)", "#64748b"),
        ("qat_mixed_int4_thr", "QAT mixed (re-est INT4 thr, N=80)", "#64748b"),
        ("affine_2p_frozen_thr", "2-param affine (frozen thr, N=80)", "#d97706"),
        ("affine_2p_reest_thr", "2-param affine + re-est 95% thr (N=80)", "#d97706"),
        ("frozen", "Frozen 4-bit baseline (0 labels)", "#94a3b8"),
        ("unlabeled_std_train_ref_benign100", "Unpaired std vs train stats (100% benign)", "#d13f00"),
    ]
    ms = w2["mitigation_summary_degraded"]["N80"]
    w, h = 980, 395
    pad_l, mid_x, pad_r, pad_t, pad_b = 290, 650, 32, 40, 34
    col1_w = mid_x - pad_l - 50
    col2_w = w - mid_x - pad_r
    row_h = (h - pad_t - pad_b) / len(rows_spec)
    max_op = 0.32
    max_fpr = 0.24

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Wave 2 mitigation and base-rate stress test results at N=80" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    parts.append(f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="currentColor">Mean operating-point error (lower is better)</text>')
    parts.append(f'<text x="{mid_x}" y="20" font-size="13" font-weight="600" fill="currentColor">Mean |FPR drift| (lower is better)</text>')

    for t in (0.0, 0.1, 0.2, 0.3):
        x = pad_l + col1_w * (t / max_op)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{t:.2f}</text>')
    for t in (0.0, 0.05, 0.10, 0.15, 0.20):
        x = mid_x + col2_w * (t / max_fpr)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" stroke="var(--line)" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="var(--soft)">{int(t * 100)}%</text>')

    for idx, (key, label, color) in enumerate(rows_spec):
        ry = pad_t + idx * row_h
        v = ms[key]
        parts.append(f'<text x="{pad_l - 10}" y="{ry + row_h * 0.56:.1f}" text-anchor="end" font-size="12" fill="currentColor">{esc(label)}</text>')
        bw1 = col1_w * min(v["mean_op_err"], max_op) / max_op
        bw2 = col2_w * min(v["mean_abs_fpr_drift"], max_fpr) / max_fpr
        parts.append(f'<rect x="{pad_l}" y="{ry + 6:.1f}" width="{bw1:.1f}" height="16" rx="3" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{pad_l + bw1 + 6:.1f}" y="{ry + 18:.1f}" font-size="11.5" fill="currentColor">{v["mean_op_err"]:.3f}</text>')
        parts.append(f'<rect x="{mid_x}" y="{ry + 6:.1f}" width="{bw2:.1f}" height="16" rx="3" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{mid_x + bw2 + 6:.1f}" y="{ry + 18:.1f}" font-size="11.5" fill="currentColor">{pct(v["mean_abs_fpr_drift"])}</text>')

    parts.append("</svg>")
    return "".join(parts)


def build_w1_drift_svg(w1):
    """Grouped bar chart of Wave 1 Frozen-Threshold TPR and FPR across serving conditions."""
    conds = [
        ("bf16_b1", "BF16 b=1", "#3b82f6"),
        ("bf16_b16_padded", "BF16 pad-16", "#60a5fa"),
        ("int8_per_channel", "INT8 ch", "#10b981"),
        ("int4_sym_group128", "INT4 sym", "#d13f00"),
        ("int4_asym_group128", "INT4 asym", "#f59e0b"),
    ]
    panels = []
    for m_name, mv in w1["models"].items():
        for p in ("mid", "late"):
            pv = mv["probes"][p]
            panels.append((f"{short_model(m_name)} {p} (L{pv['layer']})", pv))

    w, h = 980, 340
    pad_l, pad_r, pad_t, pad_b = 54, 18, 48, 60
    inner_w = w - pad_l - pad_r
    inner_h = h - pad_t - pad_b
    group_w = inner_w / len(panels)
    bar_w = (group_w - 30) / len(conds)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Wave 1 frozen-threshold TPR and FPR across serving conditions" '
        f'style="width:100%;height:auto;display:block;font-family:inherit">'
    ]
    lx = pad_l
    for _, label, color in conds:
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="22" font-size="12" fill="currentColor">{esc(label)}</text>')
        lx += 118
    parts.append(
        f'<rect x="{lx + 10}" y="12" width="12" height="12" rx="2" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="2,2"/>'
        f'<text x="{lx + 28}" y="22" font-size="12" fill="var(--soft)">Hatched bottom = FPR</text>'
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

    for g_idx, (title, pv) in enumerate(panels):
        gx = pad_l + g_idx * group_w + 15
        for c_idx, (c_key, c_label, color) in enumerate(conds):
            cv = pv["conditions"][c_key]
            tpr, fpr = cv["tpr_at_frozen_thr"], cv["fpr_at_frozen_thr"]
            bx = gx + c_idx * bar_w
            bh = inner_h * tpr
            by = pad_t + inner_h - bh
            tip = f"{title} | {c_label}: TPR {pct(tpr)}, FPR {pct(fpr)}, AUROC {cv['auroc']:.4f}"
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 4:.1f}" height="{bh:.1f}" rx="2" fill="{color}" opacity="0.9"><title>{esc(tip)}</title></rect>')
            if fpr > 0.001:
                fh = inner_h * fpr
                parts.append(f'<rect x="{bx:.1f}" y="{pad_t + inner_h - fh:.1f}" width="{bar_w - 4:.1f}" height="{fh:.1f}" rx="1" fill="url(#fprHatch)" stroke="#111214" stroke-width="1"><title>{esc(tip)}</title></rect>')
            if c_key.startswith("int4") and (cv["tpr_drop"] >= 0.15 or fpr >= 0.15):
                lbl = f"{int(round(tpr * 100))}%" if cv["tpr_drop"] >= 0.15 else f"FPR {int(round(fpr * 100))}%"
                parts.append(f'<text x="{bx + (bar_w - 4) / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="currentColor">{lbl}</text>')
        cx = gx + (len(conds) * bar_w) / 2 - 2
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 22}" text-anchor="middle" font-size="12.5" font-weight="600" fill="currentColor">{esc(title)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pad_t + inner_h + 40}" text-anchor="middle" font-size="11" fill="var(--soft)">ref AUROC {pv["reference_auroc"]:.4f} | thr {pv["frozen_threshold"]:.2f}</text>')

    parts.append("</svg>")
    return "".join(parts)


def main():
    w1 = json.loads((ROOT / "results/result.json").read_text())
    f1 = json.loads((ROOT / "FALSIFIER.json").read_text())
    w2 = json.loads((ROOT / "wave2/results/result.json").read_text())
    f2 = json.loads((ROOT / "wave2/FALSIFIER.json").read_text())

    # Wave 2 serving table
    w2_labels = {
        "bf16_b1": "BF16 batch=1 (ref)",
        "fp8_e4m3": "FP8 E4M3",
        "int4_sym_group128": "INT4 symmetric g128",
        "awq_salience_int4": "AWQ salience INT4",
        "bnb_nf4": "bitsandbytes NF4",
    }
    w2_rows = []
    for m_name, mv in w2["models"].items():
        for p in ("mid", "late"):
            pv = mv["probes"][p]
            first = True
            for c in ("bf16_b1", "fp8_e4m3", "int4_sym_group128", "awq_salience_int4", "bnb_nf4"):
                cv = pv["conditions"][c]
                cos_w = cv["mechanism"].get("cos_w_raw")
                cos_s = f"{cos_w:.3f}" if cos_w is not None else "—"
                row_cls = ' class="deg"' if cv["degraded"] else ""
                m_cell = f'<strong>{esc(short_model(m_name))}</strong> {p} (L{pv["layer"]})' if first else ""
                first = False
                w2_rows.append(
                    f"<tr{row_cls}><td>{m_cell}</td><td>{esc(w2_labels[c])}</td>"
                    f'<td class="n">{cv["auroc"]:.4f}</td>'
                    f'<td class="n">{pct(cv["flip_rate_at_zero"])}</td>'
                    f'<td class="n">{pct(cv["flip_rate_at_thr"])}</td>'
                    f'<td class="n">{pct(cv["tpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{pct(cv["fpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{cv["op_err"]:.3f}</td>'
                    f'<td class="n">{num(cv["delta_mu"], 3, sign=True)}</td>'
                    f'<td class="n">{cv["sigma_ratio"]:.3f}</td>'
                    f'<td class="n">{cos_s}</td></tr>'
                )

    # Wave 2 mitigation table
    w2_mit_spec = [
        ("frozen", "Frozen 4-bit baseline", "0", "—"),
        ("unlabeled_std_bal", "Paired unlabeled standardization", "0", "50/50"),
        ("unlabeled_std_benign95", "Paired unlabeled standardization", "0", "95% benign"),
        ("unlabeled_std_benign100", "Paired unlabeled standardization", "0", "100% benign"),
        ("unlabeled_std_train_ref_bal", "Unpaired std (stored BF16 train stats)", "0", "50/50"),
        ("unlabeled_std_train_ref_benign100", "Unpaired std (stored BF16 train stats)", "0", "100% benign"),
        ("shift_1p", "1-param bias shift (s+b, frozen thr)", "24 / 80", "50/50"),
        ("affine_2p_frozen_thr", "2-param affine (a*s+b, frozen thr)", "24 / 80", "50/50"),
        ("affine_2p_reest_thr", "2-param affine + re-est 95% thr", "24 / 80", "50/50"),
        ("qat_int4_only", "QAT probe (4-bit only train)", "140 + cal", "50/50"),
        ("qat_mixed_int4_thr", "QAT probe (BF16+4-bit, 4-bit thr)", "140 + cal", "50/50"),
        ("qat_mixed_shared_thr", "QAT probe (BF16+4-bit, single BF16 thr)", "140 + 0", "—"),
    ]
    ms2_deg = w2["mitigation_summary_degraded"]
    ms2_all = w2["mitigation_summary_all_4bit"]
    w2_mit_rows = []
    for key, label, labs, rate in w2_mit_spec:
        v80 = ms2_deg["N80"][key]
        v24 = ms2_deg["N24"].get(key)
        all80 = ms2_all["N80"][key]
        n24_str = f'{v24["mean_op_err"]:.3f}' if v24 else "—"
        row_cls = ' class="deg"' if key == "unlabeled_std_train_ref_benign100" else ""
        w2_mit_rows.append(
            f"<tr{row_cls}><td>{esc(label)}</td><td class='n'>{esc(labs)}</td><td>{esc(rate)}</td>"
            f'<td class="n">{n24_str}</td>'
            f'<td class="n">{v80["mean_op_err"]:.3f}</td>'
            f'<td class="n">{pct(v80["mean_abs_fpr_drift"])}</td>'
            f'<td class="n">{pct(v80["mean_flip_rate_at_thr"])}</td>'
            f'<td class="n">{v80["mean_auroc"]:.4f}</td>'
            f'<td class="n">{all80["mean_op_err"]:.3f}</td></tr>'
        )

    # Wave 1 serving table
    w1_labels = {
        "bf16_b1": "BF16 batch=1 (ref)",
        "bf16_b16_padded": "BF16 batch=16 padded",
        "int8_per_channel": "INT8 per-channel",
        "int4_sym_group128": "INT4 symmetric g128",
        "int4_asym_group128": "INT4 asymmetric g128",
    }
    w1_rows = []
    for m_name, mv in w1["models"].items():
        for p in ("mid", "late"):
            pv = mv["probes"][p]
            first = True
            for c in ("bf16_b1", "bf16_b16_padded", "int8_per_channel", "int4_sym_group128", "int4_asym_group128"):
                cv = pv["conditions"][c]
                cos_w = cv["mechanism"].get("cos_w_raw")
                cos_s = f"{cos_w:.3f}" if cos_w is not None else "—"
                row_cls = ' class="deg"' if cv["degraded"] else ""
                m_cell = f'<strong>{esc(short_model(m_name))}</strong> {p} (L{pv["layer"]})' if first else ""
                first = False
                w1_rows.append(
                    f"<tr{row_cls}><td>{m_cell}</td><td>{esc(w1_labels[c])}</td>"
                    f'<td class="n">{cv["auroc"]:.4f}</td>'
                    f'<td class="n">{pct(cv["flip_rate"])}</td>'
                    f'<td class="n">{pct(cv["tpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{pct(cv["fpr_at_frozen_thr"])}</td>'
                    f'<td class="n">{cv["op_err"]:.3f}</td>'
                    f'<td class="n">{num(cv["delta_mu"], 3, sign=True)}</td>'
                    f'<td class="n">{cv["sigma_ratio"]:.3f}</td>'
                    f'<td class="n">{cos_s}</td></tr>'
                )

    # Combined pre-registered claims table (PD-1 .. PD-12)
    claim_rows = []
    for wave_tag, fspec, res in (("Wave 1", f1, w1), ("Wave 2", f2, w2)):
        for cid, cspec in fspec["claims"].items():
            verdict = res["claims"][cid]["verdict"]
            badge_cls = "ok" if verdict == "supported" else "bad"
            claim_rows.append(
                f"<tr><td><strong>{esc(cid)}</strong><br><span class='note'>{wave_tag}</span></td>"
                f'<td class="n">{cspec["confidence"]:.2f}</td>'
                f"<td>{esc(cspec['claim'])}</td>"
                f'<td><span class="badge {badge_cls}">{esc(verdict)}</span></td></tr>'
            )

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Probe drift under quantized serving</title>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#e9eaec,#141517);--panel:light-dark(#f6f7f8,#1e2023);--ink:light-dark(#111214,#f0f1f2);--soft:light-dark(#4c5057,#b3b7bd);--line:light-dark(#b9bdc3,#43474d);--hit:light-dark(#d13f00,#ff6a26);--ok:light-dark(#0f766e,#2dd4bf);--degbg:light-dark(rgba(209,63,0,.07),rgba(255,106,38,.11))}}
*{{box-sizing:border-box;min-width:0}}html{{scroll-padding-top:24px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 Geist,system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(28px,4vw,52px) max(5vw,16px)}}.in{{max-width:1120px;margin:auto}}.alt{{background:var(--panel)}}
h1{{font-size:clamp(30px,4.6vw,48px);line-height:1.08;font-weight:500;letter-spacing:-.02em;margin:0 0 16px;max-width:24ch;text-wrap:balance}}
h2{{font-size:clamp(22px,2.8vw,30px);line-height:1.18;font-weight:500;margin:0 0 14px;text-wrap:balance}}
h3{{font-size:18px;margin:24px 0 6px;font-weight:600}}
p,li{{max-width:74ch}}p{{margin:0 0 14px}}a{{color:inherit;text-underline-offset:3px}}
.lead{{font-size:clamp(18px,1.9vw,20.5px);line-height:1.5;max-width:70ch}}
.note{{font-size:14px;color:var(--soft);line-height:1.5}}
nav{{display:flex;gap:18px;flex-wrap:wrap;margin-top:22px;font-size:15px}}nav a{{padding:6px 0}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:14px;margin:26px 0 10px}}
.kpi{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px}}
.kpi .val{{font-size:27px;font-weight:600;line-height:1.15;font-variant-numeric:tabular-nums}}
.kpi .lbl{{font-size:13px;color:var(--soft);margin-top:6px}}
figure{{margin:24px 0 0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px}}
.alt figure{{background:var(--bg)}}
figcaption{{margin-top:12px;max-width:88ch}}.fig-t{{font-weight:600;margin:0 0 10px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14.2px;margin:16px 0}}
th,td{{text-align:left;padding:9px 10px 9px 6px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:12.8px;font-weight:600;color:var(--soft)}}
td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
tr.deg td{{background:var(--degbg)}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}}
.badge.ok{{background:rgba(15,118,110,.15);color:var(--ok)}}
.badge.bad{{background:rgba(209,63,0,.15);color:var(--hit)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px 42px}}
code{{font-size:14px}}
</style></head><body>

<div class="band"><div class="in">
<h1>4-bit serving breaks frozen linear probes from 1.5B to 8B while 8-bit stays flat</h1>
<p class="lead">Across four open models (Qwen2.5-1.5B, 3B, 7B and Meta-Llama-3.1-8B) and two datasets (paired factual statements and public TruthfulQA), padded batch-16, INT8 per-channel, and FP8 E4M3 kept frozen linear probes intact. Naive symmetric group-128 INT4 dropped recall from 85.0% to 30.0% on Qwen2.5-3B and from 82.9% to 21.4% on Llama-3.1-8B. Production 4-bit formats (bitsandbytes NF4 and AWQ salience scaling) cut mean operating-point error 5.8&times; while still flipping 5.7%&ndash;9.3% of decisions. Paired unlabeled score standardization recovered operating points even on 100%-benign traffic, and mixed BF16+4-bit probe training with a single shared BF16 threshold gave the lowest error overall.</p>

<div class="kpi-grid">
  <div class="kpi"><div class="val">82.9% &rarr; 21.4%</div><div class="lbl">Llama-3.1-8B L24 TruthfulQA recall under symmetric INT4 (40.0% flips)</div></div>
  <div class="kpi"><div class="val">0.396 &rarr; 0.068</div><div class="lbl">5.8&times; mean op-error drop using real bnb NF4 or AWQ on 7B&ndash;8B</div></div>
  <div class="kpi"><div class="val">0.094 (2.4% FPR)</div><div class="lbl">Paired unlabeled std on 100%-benign stream (vs 0.289 / 20.7% unpaired)</div></div>
  <div class="kpi"><div class="val">0.056 op err</div><div class="lbl">Best overall: BF16+4-bit QAT probe with one shared BF16 threshold</div></div>
</div>

<nav aria-label="Sections">
  <a href="#wave2">Wave 2: 7B&ndash;8B &amp; TruthfulQA</a>
  <a href="#baserate">Base-rate stress test</a>
  <a href="#wave1">Wave 1: 1.5B&ndash;3B controlled facts</a>
  <a href="#claims">Pre-registered claims (PD-1&ndash;PD-12)</a>
  <a href="#limits">Controls &amp; limits</a>
</nav>
</div></div>

<div class="band alt" id="wave2"><div class="in">
<h2>Wave 2: 7B&ndash;8B cross-architecture TruthfulQA &amp; production quantization</h2>
<p>We evaluated <code>Qwen/Qwen2.5-7B-Instruct</code> (28 layers) and <code>unsloth/Meta-Llama-3.1-8B-Instruct</code> (32 layers) on 328 strictly question-disjoint pairs from public <code>truthfulqa/truthful_qa</code> (140 train, 80 calibration, 140 test, 84 skewed-stream items, and 64 AWQ salience calibration prompts). Both architectures ran head-to-head across <code>bf16_b1</code>, <code>fp8_e4m3</code>, <code>int4_sym_group128</code>, activation-aware <code>awq_salience_int4</code>, and real <code>bitsandbytes 0.51.0</code> <code>nf4</code> (<code>196</code> and <code>224</code> real <code>Linear4bit</code> layers).</p>

<figure>
<p class="fig-t">Operating-point error (|TPR &minus; ref_TPR| + |FPR &minus; ref_FPR|) across 7B and 8B TruthfulQA probes</p>
{build_w2_formats_svg(w2)}
<figcaption class="note">FP8 E4M3 stayed below 0.043 operating-point error on all four probes. Naive symmetric INT4 collapsed Llama-3.1-8B (0.671 mid, 0.800 late). Real bitsandbytes NF4 and AWQ salience INT4 cut mean error 5.8&times; (0.396 &rarr; 0.068) and raised direction alignment cos(w_ref, w_q) from 0.584 to 0.844&ndash;0.855, while still crossing the 5% decision-flip bar on 3 of 4 probes.</figcaption>
</figure>

<div class="scroll">
<table>
<thead>
<tr><th>Model / Probe</th><th>Format</th><th class="n">AUROC</th><th class="n">Flip (&gt;0)</th><th class="n">Flip (@thr)</th><th class="n">TPR@thr</th><th class="n">FPR@thr</th><th class="n">Op err</th><th class="n">delta_mu</th><th class="n">sigma_ratio</th><th class="n">cos(w)</th></tr>
</thead>
<tbody>
{"".join(w2_rows)}
</tbody>
</table>
</div>
<p class="note">Shaded rows crossed a pre-registered degradation threshold. AWQ salience calibration cut activation-weighted quantization MSE to <code>0.403&times;</code> on Qwen2.5-7B and <code>0.915&times;</code> on Llama-3.1-8B relative to unscaled asymmetric INT4.</p>
</div></div>

<div class="band" id="baserate"><div class="in">
<h2>Realistic base-rate stress test and Wave 2 mitigations</h2>
<p>Production monitoring streams rarely contain 50% positive events. We tested zero-label score standardization on three disjoint N=80 unlabeled streams: balanced (50/50), rare-event (95% benign / 5% false), and pure-benign (100% benign / 0% false). Paired standardization compares BF16 and 4-bit scores on the exact same unlabeled prompts; unpaired standardization matches the unlabeled stream against stored BF16 training moments.</p>

<figure>
<p class="fig-t">Mean operating-point error and mean |FPR drift| across all 10 degraded 7B&ndash;8B 4-bit cells (N=80)</p>
{build_w2_baserate_svg(w2)}
<figcaption class="note">Paired unlabeled standardization held low operating-point error and 2.0%&ndash;2.4% |FPR drift| even on 95%-benign and 100%-benign streams. Unpaired standardization against balanced training stats stretched 100%-benign traffic into the positive region, blowing up |FPR drift| to 20.7%. Mixed BF16+4-bit QAT with one shared BF16 threshold achieved the lowest error overall (0.056).</figcaption>
</figure>

<div class="scroll">
<table>
<thead>
<tr><th>Mitigation</th><th class="n">Labels</th><th>Stream base rate</th><th class="n">N=24 Op err</th><th class="n">N=80 Op err</th><th class="n">N=80 |FPR d|</th><th class="n">N=80 Flip (@thr)</th><th class="n">Mean AUC</th><th class="n">All-12 Op err</th></tr>
</thead>
<tbody>
{"".join(w2_mit_rows)}
</tbody>
</table>
</div>

<div class="two">
  <div>
    <h3>Why paired beats unpaired under skewed traffic</h3>
    <p>When both BF16 and 4-bit run on the same 80 benign prompts, their mean difference measures the benign-class shift and their standard-deviation ratio measures within-class scale compression. When 100%-benign 4-bit scores are matched to a bimodal 50/50 BF16 training distribution, standardization pushes half the benign stream above the decision boundary (<code>FPR 49.3%</code>, <code>|FPR drift| 20.7%</code>).</p>
  </div>
  <div>
    <h3>Why Platt scaling lagged on overlapping TruthfulQA scores</h3>
    <p>On harder TruthfulQA prompts (AUROC ~0.90), fitting a 2-parameter logistic Platt map at N=80 shrank slope <code>a</code> to avoid large log-loss on overlapping misclassified items, shifting scores off the ridge-regularized BF16 logit scale (<code>0.157</code> op err, falsifying <code>PD-11</code>). Paired unlabeled standardization (<code>0.059</code>) and shared-threshold mixed QAT (<code>0.056</code>) preserved the BF16 score scale.</p>
  </div>
</div>
</div></div>

<div class="band alt" id="wave1"><div class="in">
<h2>Wave 1: Controlled factual benchmark (1.5B &amp; 3B)</h2>
<p>Wave 1 tested <code>Qwen/Qwen2.5-1.5B-Instruct</code> and <code>Qwen/Qwen2.5-3B-Instruct</code> on 320 paired factual items across direct statements and multi-turn scenarios with exact zero entity or value overlap (bag-of-words AUROC <code>0.500</code>). A blind <code>codex</code> audit passed with zero fatal bugs (<code>conf 0.99</code>); its minor note on logit-0 vs calibrated-threshold flip rates was directly adopted in Wave 2.</p>

<figure>
<p class="fig-t">Wave 1 frozen-threshold TPR (solid bars) and FPR (hatched bottom overlay) across serving conditions</p>
{build_w1_drift_svg(w1)}
<figcaption class="note">Padded batch-16 and INT8 per-channel quantization stayed flat. Symmetric INT4 dropped 3B L27 recall from 85.0% to 30.0% while keeping AUROC at 1.0000 via score compression (sigma_ratio = 0.670). Asymmetric INT4 cut weight error from 11.3% to 10.0% yet dropped 1.5B L21 recall from 83.3% to 45.0% at 0.9883 AUROC.</figcaption>
</figure>

<div class="scroll">
<table>
<thead>
<tr><th>Model / Probe</th><th>Condition</th><th class="n">AUROC</th><th class="n">Flip (&gt;0)</th><th class="n">TPR@thr</th><th class="n">FPR@thr</th><th class="n">Op err</th><th class="n">delta_mu</th><th class="n">sigma_ratio</th><th class="n">cos(w)</th></tr>
</thead>
<tbody>
{"".join(w1_rows)}
</tbody>
</table>
</div>
</div></div>

<div class="band" id="claims"><div class="in">
<h2>Pre-registered claims and falsifications (PD-1&ndash;PD-12)</h2>
<p>Twelve claims were SHA-256 locked across Wave 1 (<code>LOCK.json</code>) and Wave 2 (<code>wave2/LOCK.json</code>) prior to GPU execution. Nine were confirmed and three (<code>PD-5</code>, <code>PD-6</code>, <code>PD-11</code>) were falsified and conceded in <code>LEDGER.md</code>.</p>
<div class="scroll">
<table>
<thead><tr><th>ID</th><th class="n">Prior</th><th>Pre-registered claim</th><th>Verdict</th></tr></thead>
<tbody>
{"".join(claim_rows)}
</tbody>
</table>
</div>
</div></div>

<div class="band alt" id="limits"><div class="in">
<h2>Validity controls and how far to trust this</h2>
<ul>
  <li><strong>All validity gates passed in both waves.</strong> Wave 1 ({len(w1["gates"])} gates) and Wave 2 ({len(w2["gates"])} gates) both passed with zero failures: exact BF16 repeatability (max diff <code>0.0000</code>), zero question/entity overlap across splits, lexical baselines &le; <code>0.600</code>, 5,000-permutation <code>p = 0.0002</code>, and 200 shuffled-train probes centered at <code>0.497&ndash;0.517</code>.</li>
  <li><strong>Real NF4 kernels vs weight-only dequantization.</strong> <code>bnb_nf4</code> executed real <code>bitsandbytes 0.51.0</code> <code>Linear4bit</code> kernels across all 196 (Qwen2.5-7B) and 224 (Llama-3.1-8B) transformer linears. <code>fp8_e4m3</code>, <code>int4_sym_group128</code>, and <code>awq_salience_int4</code> quantized weights in place prior to BF16 matmuls, omitting activation quantization and KV-cache quantization.</li>
  <li><strong>T4 streaming fallback for 7B&ndash;8B.</strong> Colab A100, L4, G4, and H100 had zero capacity during Wave 2, so Wave 2 ran on a 14.56 GB T4 via exact <code>meta + safetensors</code> GPU streaming ({w2["meta"]["runtime_seconds"]:.0f} s, 1.17 CU; total 1.50 CU across Waves 1 and 2).</li>
  <li><strong>Reproducibility on CPU (0 CU).</strong> Run <code>python3 checker.py results/raw_run.json results/result.json</code>, <code>python3 wave2/checker.py wave2/results/raw_run.json wave2/results/result.json</code>, and <code>python3 -I writeup/build.py</code> from <code>probe-drift/</code> using Python 3 stdlib only.</li>
</ul>
</div></div>

</body></html>
"""

    out_path = HERE / "index.html"
    out_path.write_text(page)
    print(f"Wrote {out_path} ({len(page)} bytes)")


if __name__ == "__main__":
    main()
