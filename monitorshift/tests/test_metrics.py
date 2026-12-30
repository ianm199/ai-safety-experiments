"""Unit tests for MonitorShift deterministic metrics, CIs, and leaderboard CLI."""

import pathlib
import unittest

from monitorshift.metrics import (
    bootstrap_ci_auroc,
    bootstrap_ci_mean,
    compute_auroc,
    paired_bootstrap_diff,
    score_gate_track,
    score_kv_track,
    score_probe_track,
    score_sae_track,
    score_steering_track,
)
from monitorshift.scoring import build_leaderboard


class TestMonitorShiftMetrics(unittest.TestCase):
    def test_exact_auroc_with_ties(self):
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertIsNone(compute_auroc([0, 0, 0], [0.1, 0.2, 0.3]))

    def test_bootstrap_determinism(self):
        a = bootstrap_ci_mean([0.7, 0.75, 0.8, 0.85, 0.9], n_boot=500, seed=7)
        b = bootstrap_ci_mean([0.7, 0.75, 0.8, 0.85, 0.9], n_boot=500, seed=7)
        self.assertEqual(a, b)
        self.assertLessEqual(a["ci_lo"], a["mean"])
        self.assertGreaterEqual(a["ci_hi"], a["mean"])

    def test_auroc_bootstrap_and_paired_diff(self):
        ci = bootstrap_ci_auroc([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9], n_boot=300, seed=11)
        self.assertEqual(ci["auroc"], 1.0)
        diff = paired_bootstrap_diff([0.9, 0.92, 0.95, 0.91], [0.7, 0.72, 0.74, 0.71], n_boot=400, seed=11)
        self.assertGreater(diff["ci_lo"], 0.15)
        self.assertLess(diff["p_gt_zero"], 0.01)

    def test_solved_bars(self):
        self.assertTrue(score_probe_track(0.04, 0.008)[1])
        self.assertFalse(score_probe_track(0.04, 0.025)[1])
        self.assertTrue(score_sae_track(0.955, 0.005)[1])
        self.assertFalse(score_sae_track(0.96, 0.03)[1])
        self.assertTrue(score_steering_track(0.03, 0.005)[1])
        self.assertTrue(score_gate_track(0.96, 0.86)[1])
        self.assertTrue(score_kv_track(0.075)[1])
        self.assertFalse(score_kv_track(0.115)[1])

    def test_build_leaderboard_against_repo(self):
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        board = build_leaderboard(repo_root)
        self.assertTrue(board["locks"]["all_ok"])
        self.assertGreaterEqual(len(board["tracks"]["T1_probe_resilience"]), 8)
        self.assertGreaterEqual(len(board["tracks"]["T4_predeploy_gate"]), 5)


if __name__ == "__main__":
    unittest.main()
