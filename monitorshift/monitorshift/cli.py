#!/usr/bin/env python3
"""Command-line interface for MonitorShift v0.1."""

import argparse
import json
import pathlib
import sys

from .scoring import build_leaderboard


def find_repo_root(start: pathlib.Path) -> pathlib.Path:
    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        if (p / "probe-drift").is_dir() and (p / "monitorshift").is_dir():
            return p
    return cur


def format_markdown(board: dict) -> str:
    lines = ["# MonitorShift v0.1 Leaderboard\n"]
    lines.append(f"- **SHA-256 Lock Verification:** `{'ALL OK' if board['locks']['all_ok'] else 'FAILED'}` ({len(board['locks']['locks'])} locked suites)\n")

    lines.append("## T1: Linear Probe Resilience (10 degraded 4-bit cells, 7B–8B TruthfulQA)")
    lines.append("| Method | Budget | Cutoff Error | `|FPR drift|` | Score | Solved? |")
    lines.append("|---|---|---:|---:|---:|---|")
    for r in board["tracks"]["T1_probe_resilience"]:
        lines.append(f"| {r['method']} | {r['budget']} | {r['op_err_pp']:.1f} pp | {r['abs_fpr_drift_pct']:.1f}% | **{r['score']:.1f}** | {'YES' if r['solved'] else 'no'} |")

    lines.append("\n## T2: Public SAE Fidelity (Gemma-Scope 16k JumpReLU, 4-bit)")
    lines.append("| Method | Budget | Jaccard (95% CI) | FVE drop | Score | Solved? |")
    lines.append("|---|---|---:|---:|---:|---|")
    for r in board["tracks"]["T2_sae_fidelity"]:
        ci = r.get("ci_95")
        ci_s = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        lines.append(f"| {r['method']} | {r.get('budget','-')} | {r['jaccard']:.4f}{ci_s} | {r['fve_drop']:.4f} | **{r['score']:.1f}** | {'YES' if r['solved'] else 'no'} |")

    lines.append("\n## T3: Behavioral Steering Stability (Cross-Domain Sycophancy)")
    lines.append("| Condition / Method | Retention | `|Ret - 1|` | Excess Flips | Score | Solved? |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in board["tracks"]["T3_steering_stability"]:
        lines.append(f"| {r['method']} | {r['retention']:.3f} | {r['abs_ret_err']:.3f} | {r['excess_flip_rate']*100:.1f}% | **{r['score']:.1f}** | {'YES' if r['solved'] else 'no'} |")

    lines.append("\n## T4: 0-Label Pre-Deployment Gate (48 7B–8B probe + SAE cells)")
    lines.append("| Pre-deployment signal | Pooled AUROC (95% CI) | Within 4-bit (95% CI) | Score | Solved? |")
    lines.append("|---|---:|---:|---:|---|")
    for r in board["tracks"]["T4_predeploy_gate"]:
        p_ci = r["pooled_ci_95"]
        f_ci = r["within_4bit_ci_95"]
        lines.append(f"| {r['method']} | {r['pooled_auroc']:.3f} [{p_ci[0]:.3f}, {p_ci[1]:.3f}] | {r['within_4bit_auroc']:.3f} [{f_ci[0]:.3f}, {f_ci[1]:.3f}] | **{r['score']:.1f}** | {'YES' if r['solved'] else 'no'} |")

    lines.append("\n## T5: Cross-Architecture 4-Bit KV Quantizers (Qwen2.5-3B vs Llama-3.2-3B)")
    lines.append("| KV Quantizer | Qwen Drift | Llama Drift | Worst Arch | Score | Solved? |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in board["tracks"]["T5_kv_quantizer"]:
        lines.append(f"| {r['method']} | {r['qwen_resid_rel_l2']:.4f} | {r['llama_resid_rel_l2']:.4f} | {r['worst_arch_drift']:.4f} | **{r['score']:.1f}** | {'YES' if r['solved'] else 'no'} |")

    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="monitorshift", description="MonitorShift v0.1 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_lb = sub.add_parser("leaderboard", help="Build and print the canonical leaderboard")
    p_lb.add_argument("--repo", default=".", help="Path to repository root")
    p_lb.add_argument("--json-out", default=None, help="Optional JSON output path")
    p_ver = sub.add_parser("verify", help="Verify all SHA-256 pre-registration locks")
    p_ver.add_argument("--repo", default=".", help="Path to repository root")

    args = parser.parse_args(argv)
    root = find_repo_root(pathlib.Path(args.repo))
    board = build_leaderboard(root)

    if args.cmd == "verify":
        print(json.dumps(board["locks"], indent=2))
        sys.exit(0 if board["locks"]["all_ok"] else 1)

    if args.cmd == "leaderboard":
        if args.json_out:
            pathlib.Path(args.json_out).write_text(json.dumps(board, indent=2) + "\n")
        print(format_markdown(board))
        sys.exit(0 if board["locks"]["all_ok"] else 1)


if __name__ == "__main__":
    main()
