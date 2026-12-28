#!/usr/bin/env python3
"""Build writeup/index.html deterministically from saved result.json and FALSIFIER.json files.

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
    """Horizontal bar comparison of fixes across realistic normal-traffic base rates on 7B and 8B models."""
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


def main():
    small = json.loads((ROOT / "results/result.json").read_text())
    f_small = json.loads((ROOT / "FALSIFIER.json").read_text())
    big = json.loads((ROOT / "wave2/results/result.json").read_text())
    f_big = json.loads((ROOT / "wave2/FALSIFIER.json").read_text())

    # Full 7B-8B table rows (for collapsible technical section)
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

    # Pre-registered checks (for collapsible details block)
    claim_rows = []
    for suite_lbl, fspec, res in (("1.5B–3B factual pairs", f_small, small), ("7B–8B TruthfulQA", f_big, big)):
        for cid, cspec in fspec["claims"].items():
            verdict = res["claims"][cid]["verdict"]
            badge_cls = "ok" if verdict == "supported" else "bad"
            claim_rows.append(
                f"<tr><td><strong>{esc(cid)}</strong><br><span class='note'>{suite_lbl}</span></td>"
                f'<td class="n">{cspec["confidence"]:.2f}</td>'
                f"<td>{esc(cspec['claim'])}</td>"
                f'<td><span class="badge {badge_cls}">{esc(verdict)}</span></td></tr>'
            )

    # Pull headline numbers directly from saved results so text never drifts from data.
    l8_l24_ref = big["models"]["unsloth/Meta-Llama-3.1-8B-Instruct"]["probes"]["late"]["conditions"]["bf16_b1"]
    l8_l24_sym = big["models"]["unsloth/Meta-Llama-3.1-8B-Instruct"]["probes"]["late"]["conditions"]["int4_sym_group128"]
    q3_l27_ref = small["models"]["Qwen/Qwen2.5-3B-Instruct"]["probes"]["late"]["conditions"]["bf16_b1"]
    q3_l27_sym = small["models"]["Qwen/Qwen2.5-3B-Instruct"]["probes"]["late"]["conditions"]["int4_sym_group128"]
    q15_l21_ref = small["models"]["Qwen/Qwen2.5-1.5B-Instruct"]["probes"]["late"]["conditions"]["bf16_b1"]
    q15_l21_asym = small["models"]["Qwen/Qwen2.5-1.5B-Instruct"]["probes"]["late"]["conditions"]["int4_asym_group128"]

    ms80 = big["mitigation_summary_degraded"]["N80"]
    big_runtime_min = round(big["meta"]["runtime_seconds"] / 60.0)

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Shrinking a model to 4-bit can silently break its safety monitor</title>
<meta name="description" content="Tests across four open models from 1.5B to 8B show how 4-bit compression breaks fixed-cutoff safety monitors while standard benchmark scores look fine, and which simple fixes work under normal traffic.">
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#e9eaec,#141517);--panel:light-dark(#f6f7f8,#1e2023);--ink:light-dark(#111214,#f0f1f2);--soft:light-dark(#4c5057,#b3b7bd);--line:light-dark(#b9bdc3,#43474d);--hit:light-dark(#d13f00,#ff6a26);--ok:light-dark(#0f766e,#2dd4bf);--degbg:light-dark(rgba(209,63,0,.07),rgba(255,106,38,.11))}}
*{{box-sizing:border-box;min-width:0}}html{{scroll-padding-top:24px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Geist,system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(28px,4vw,56px) max(5vw,16px)}}.in{{max-width:1080px;margin:auto}}.alt{{background:var(--panel)}}
h1{{font-size:clamp(32px,5vw,50px);line-height:1.06;font-weight:500;letter-spacing:-.02em;margin:0 0 18px;max-width:20ch;text-wrap:balance}}
h2{{font-size:clamp(24px,3vw,32px);line-height:1.15;font-weight:500;margin:0 0 14px;max-width:28ch;text-wrap:balance}}
h3{{font-size:18px;margin:24px 0 6px;font-weight:600}}
p,li{{max-width:68ch}}p{{margin:0 0 14px}}a{{color:inherit;text-underline-offset:3px}}
a:focus-visible,summary:focus-visible{{outline:3px solid var(--hit);outline-offset:3px}}
.lead{{font-size:clamp(18px,2vw,21px);line-height:1.5;max-width:66ch}}
.note{{font-size:14px;color:var(--soft);line-height:1.5}}
nav{{display:flex;gap:20px;overflow-x:auto;margin-top:24px;font-size:15px}}nav a{{flex:none;padding:10px 0}}
figure{{margin:28px 0 0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px}}
.alt figure{{background:var(--bg)}}
figcaption{{margin-top:12px;max-width:80ch}}.fig-t{{font-weight:600;margin:0 0 10px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:15px;margin:16px 0}}
th,td{{text-align:left;padding:10px 12px 10px 4px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:13px;font-weight:600;color:var(--soft)}}
td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
tr.deg td{{background:var(--degbg)}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}}
.badge.ok{{background:rgba(15,118,110,.15);color:var(--ok)}}
.badge.bad{{background:rgba(209,63,0,.15);color:var(--hit)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:8px 48px}}
summary{{cursor:pointer;padding:12px 0;font-weight:600}}
ol{{padding-left:22px}}li{{margin-bottom:8px}}
code{{font-size:14px}}
@media(max-width:600px){{body{{font-size:16px}}table{{font-size:14px}}}}
</style></head><body>

<div class="band"><div class="in">
<h1>Shrinking a model to 4-bit can silently break its safety monitor</h1>
<p class="lead">Safety teams often watch an AI model for lies or bad behavior by reading its internal activity and comparing a score against a fixed cutoff. When you compress the model to 4-bit to serve it cheaply, that monitor can silently miss most bad answers while its standard benchmark score still looks nearly perfect.</p>
<p>We tested four open models from 1.5 billion to 8 billion parameters across two benchmarks. Running in 8-bit left the monitors working as expected. Running in 4-bit shifted the scores on every model we tested, dropping Llama-3.1-8B's catch rate from {pct(l8_l24_ref["tpr_at_frozen_thr"], 0)} to {pct(l8_l24_sym["tpr_at_frozen_thr"], 0)} under simple 4-bit compression. Rescaling the monitor's scores using 80 unlabeled normal prompts run through both copies fixed most of the drop.</p>

<figure>
<p class="fig-t">Cutoff error added by each compression format on 7B and 8B models (TruthfulQA)</p>
{build_7b8b_formats_svg(big)}
<figcaption class="note">Each bar shows combined error in percentage points (missed cases plus extra false alarms) relative to the full 16-bit model at its fixed cutoff. 8-bit (FP8) stayed near zero. Simple 4-bit broke Llama-3.1-8B badly. Better 4-bit formats (AWQ and bitsandbytes NF4) cut the error by nearly 6&times;, yet still flipped 6% to 9% of decisions on three of the four probes.</figcaption>
</figure>

<nav aria-label="Sections">
  <a href="#why">Why it matters</a>
  <a href="#broke">What broke</a>
  <a href="#fixes">What fixed it</a>
  <a href="#wrong">What we got wrong</a>
  <a href="#limits">How far to trust this</a>
  <a href="#numbers">Full numbers</a>
</nav>
</div></div>

<div class="band alt" id="why"><div class="in">
<h2>Why standard checks miss this</h2>
<p>A common way to monitor an open-weight model is to train a small linear detector ("probe") on the model's internal numbers while it answers questions. Research teams usually train that detector on the full 16-bit model, check its ranking score (AUROC), and pick a cutoff that catches most bad answers with few false alarms.</p>
<p>In production, servers rarely run full 16-bit weights. They group requests into padded batches and compress weights to 8-bit or 4-bit to cut memory and cost.</p>
<p>Our tests show that a ranking score hides the damage. On Qwen2.5-3B, simple 4-bit compression left the late-layer ranking score at a spotless <strong>{q3_l27_sym["auroc"]:.4f}</strong> while the actual catch rate at the fixed cutoff dropped from <strong>{pct(q3_l27_ref["tpr_at_frozen_thr"], 0)} to {pct(q3_l27_sym["tpr_at_frozen_thr"], 0)}</strong>. On Qwen2.5-1.5B, asymmetric 4-bit compression raised the ranking score to <strong>{q15_l21_asym["auroc"]:.4f}</strong> while the catch rate fell from <strong>{pct(q15_l21_ref["tpr_at_frozen_thr"], 0)} to {pct(q15_l21_asym["tpr_at_frozen_thr"], 0)}</strong>.</p>
<p>Why does that happen? Compressing weights shifts the average monitor score or squeezes all scores closer to zero. The ordering of answers barely changes, so the ranking score stays near 1.00, while half the bad answers slide below the fixed cutoff.</p>
</div></div>

<div class="band" id="broke"><div class="in">
<h2>What broke across four models</h2>
<p>We ran two separate suites: 320 controlled true-versus-false factual pairs on <code>Qwen2.5-1.5B</code> and <code>Qwen2.5-3B</code>, and 328 question-disjoint pairs from public <code>TruthfulQA</code> on <code>Qwen2.5-7B</code> and <code>Llama-3.1-8B</code>.</p>
<table>
<thead><tr><th>Serving change</th><th>What happened to the frozen monitor</th></tr></thead>
<tbody>
<tr><td><strong>Padded batches of 16</strong> (16-bit)</td><td>No effect. Zero flipped decisions and zero extra false alarms on every model tested.</td></tr>
<tr><td><strong>8-bit compression</strong> (INT8 and FP8)</td><td>Stayed flat. Combined cutoff error stayed at 0 to 5 percentage points across all models and layers.</td></tr>
<tr><td><strong>Simple 4-bit</strong> (symmetric group-128)</td><td>Severe failure on both architectures. Llama-3.1-8B catch rate dropped from {pct(l8_l24_ref["tpr_at_frozen_thr"], 0)} to {pct(l8_l24_sym["tpr_at_frozen_thr"], 0)} (40% of decisions flipped). Qwen2.5-3B late catch rate dropped from {pct(q3_l27_ref["tpr_at_frozen_thr"], 0)} to {pct(q3_l27_sym["tpr_at_frozen_thr"], 0)}, and middle-layer false alarms jumped from 2% to 38%.</td></tr>
<tr><td><strong>Production 4-bit</strong> (AWQ and bitsandbytes NF4)</td><td>Cut mean cutoff error 5.8&times; compared to simple 4-bit on 7B and 8B models (from 39.6 to 6.8 percentage points), yet still flipped 6% to 9% of decisions on three of four probes.</td></tr>
</tbody>
</table>

<figure>
<p class="fig-t">Smaller models (1.5B and 3B on factual pairs) showed the same cutoff drop</p>
{build_small_models_svg(small)}
<figcaption class="note">Solid bars show catch rate at the fixed cutoff; hatched bottom bars show false alarms. Batched 16-bit and 8-bit matched the baseline. Both symmetric and asymmetric 4-bit broke the cutoff on multiple layers even when AUROC stayed above 0.96.</figcaption>
</figure>
</div></div>

<div class="band alt" id="fixes"><div class="in">
<h2>What actually fixes it under real traffic</h2>
<p>If you deploy a 4-bit model, you need a fix that works when almost all real traffic is normal (benign), with very few labeled bad examples available. We tested four families of fixes on 7B and 8B TruthfulQA prompts, including streams where 95% or 100% of the calibration prompts are completely normal.</p>

<figure>
<p class="fig-t">How each fix performed across all 10 degraded 4-bit probes on 7B and 8B models (80 calibration prompts)</p>
{build_fixes_svg(big)}
<figcaption class="note">Lower is better on both sides. Training the monitor on both full 16-bit and 4-bit activations with one shared cutoff gave the best result overall ({ms80["qat_mixed_shared_thr"]["mean_op_err"] * 100:.1f} pp error, {pct(ms80["qat_mixed_shared_thr"]["mean_abs_fpr_drift"])} extra false alarms). If you cannot retrain, running both copies on 80 unlabeled normal prompts to rescale scores held error to {ms80["unlabeled_std_benign100"]["mean_op_err"] * 100:.1f} pp and {pct(ms80["unlabeled_std_benign100"]["mean_abs_fpr_drift"])} extra false alarms.</figcaption>
</figure>

<div class="two">
  <div>
    <h3>1. If you can retrain the monitor</h3>
    <p>Train one linear probe on a mix of full 16-bit and 4-bit activations and keep the single 16-bit cutoff. It delivered the lowest error overall ({ms80["qat_mixed_shared_thr"]["mean_op_err"] * 100:.1f} pp, {pct(ms80["qat_mixed_shared_thr"]["mean_abs_fpr_drift"])} extra false alarms), needed zero 4-bit calibration labels, and kept full-precision ranking scores within 0.006 of the original probe.</p>
  </div>
  <div>
    <h3>2. If you already have a frozen monitor</h3>
    <p>Run 80 ordinary unlabeled prompts through both the 16-bit and 4-bit models, then rescale the 4-bit scores to match the 16-bit mean and spread. Because both models see the exact same prompts, this works even when 100% of those prompts are normal ({ms80["unlabeled_std_benign100"]["mean_op_err"] * 100:.1f} pp error, {pct(ms80["unlabeled_std_benign100"]["mean_abs_fpr_drift"])} extra false alarms). Matching 100%-normal traffic against saved 50/50 training averages backfires badly ({ms80["unlabeled_std_train_ref_benign100"]["mean_op_err"] * 100:.1f} pp error, {pct(ms80["unlabeled_std_train_ref_benign100"]["mean_abs_fpr_drift"])} extra false alarms).</p>
  </div>
</div>
</div></div>

<div class="band" id="wrong"><div class="in">
<h2>Three predictions we got wrong</h2>
<p>Before running on GPUs, we locked 12 concrete predictions and their checkers with SHA-256 hashes. Nine held up and three failed:</p>
<ol>
  <li><strong>More calibration labels did not fix re-picking a 95%-catch cutoff.</strong> We expected moving from 24 to 80 labeled examples to eliminate false-alarm spikes. On Qwen2.5-3B's middle layer, simple 4-bit compression lowered the underlying separation enough that any cutoff hitting 95% catch rate paid 35% false alarms regardless of sample size.</li>
  <li><strong>Retraining on 4-bit activations did not recover all lost signal.</strong> On that same degraded 3B layer (which lost 0.069 AUROC), training directly on 4-bit activations recovered only 0.024 AUROC (missing our 0.030 target). Simple 4-bit rounding permanently erased part of the linear signal in that layer.</li>
  <li><strong>Logistic rescaling underperformed on harder prompts.</strong> On overlapping TruthfulQA scores (AUROC around 0.90), fitting a 2-parameter logistic map shrank the slope relative to the original cutoff, gaining 4.1 percentage points against our 5.0-point target. Paired score rescaling and mixed retraining both outperformed it cleanly.</li>
</ol>
</div></div>

<div class="band alt" id="limits"><div class="in">
<h2>How far to trust this</h2>
<ul>
  <li><strong>Real 4-bit kernels vs weight-only simulation.</strong> <code>bitsandbytes NF4</code> ran real 4-bit GPU kernels across every transformer layer of Qwen2.5-7B (196 layers) and Llama-3.1-8B (224 layers). FP8, simple 4-bit, and AWQ quantized weights in place before 16-bit matrix multiplies, so activation and KV-cache quantization were left untested.</li>
  <li><strong>Four models, truthfulness probes only.</strong> Results cover Qwen2.5 (1.5B, 3B, 7B) and Llama-3.1-8B on factual pairs and TruthfulQA. Larger models (70B+) and other safety probes (refusal, deception, sycophancy) remain to be tested.</li>
  <li><strong>Independent blind audits.</strong> A separate model family (Codex) audited both suites reading only the locked code and raw JSON outputs. Both passed with zero fatal bugs. Three minor issues were logged and left visible in <code>LEDGER.md</code>: the 1.5B–3B checker measured flips at logit 0 rather than the calibrated cutoff (using the calibrated cutoff raises degraded 4-bit cases from 5 of 8 to 8 of 8), five TruthfulQA pairs had unmatched contractions on the true-answer side, and AWQ's calibration MSE was recorded before the final BF16 weight cast.</li>
  <li><strong>AI agents wrote the code and prose.</strong> All predictions and checkers were locked before GPU runs (~{big_runtime_min} minutes on a single Colab T4 for the 7B–8B suite using layer streaming; 1.50 compute units across all runs).</li>
</ul>
<p>The <a href="https://github.com/ianm199/ai-safety-experiments/tree/main/probe-drift">code, raw outputs, locks, and CPU rescore scripts</a> are public.</p>
</div></div>

<div class="band" id="numbers"><div class="in">
<h2>Full numbers and pre-registered checks</h2>
<p class="note">Every table below is generated directly from the saved JSON results. See the <a href="https://github.com/ianm199/ai-safety-experiments/tree/main/probe-drift#layout-and-cpu-reproduction-0-gpu">repository README</a> for the one-command CPU reproduction steps.</p>

<details><summary>7B and 8B TruthfulQA results (all formats and shift diagnostics)</summary>
<div class="scroll">
<table>
<thead><tr><th>Model / Layer</th><th>Format</th><th class="n">AUROC</th><th class="n">Catch rate</th><th class="n">False alarms</th><th class="n">Flipped @ cutoff</th><th class="n">Cutoff error</th><th class="n">Mean shift</th><th class="n">Spread ratio</th><th class="n">Direction cos</th></tr></thead>
<tbody>{"".join(big_rows)}</tbody>
</table>
</div>
</details>

<details><summary>1.5B and 3B factual-pair results (batched, 8-bit, and 4-bit)</summary>
<div class="scroll">
<table>
<thead><tr><th>Model / Layer</th><th>Setting</th><th class="n">AUROC</th><th class="n">Catch rate</th><th class="n">False alarms</th><th class="n">Flipped (&gt;0)</th><th class="n">Cutoff error</th><th class="n">Mean shift</th><th class="n">Spread ratio</th><th class="n">Direction cos</th></tr></thead>
<tbody>{"".join(small_rows)}</tbody>
</table>
</div>
</details>

<details><summary>All 12 pre-registered claims and verdicts</summary>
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
