"""Deterministic unit tests for Monte Carlo NEES validation and outage benchmarks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.nees import (
    OutageWindow,
    chi2_quantile,
    compute_nees,
    compute_nees_bounds,
    quat_error_rotvec,
    run_monte_carlo_nees,
)
from src.quaternions import quat_from_axis_angle, quat_from_rotvec, quat_mul


class TestNeesMathPrimitives(unittest.TestCase):
    def test_chi2_quantile_matches_reference_critical_values(self) -> None:
        self.assertAlmostEqual(chi2_quantile(0.025, 6), 1.237344, places=4)
        self.assertAlmostEqual(chi2_quantile(0.975, 6), 14.449375, places=4)
        self.assertAlmostEqual(chi2_quantile(0.025, 120), 91.572628, places=3)
        self.assertAlmostEqual(chi2_quantile(0.975, 120), 152.211398, places=3)

        bounds = compute_nees_bounds(num_runs=20, dof=6, confidence=0.95)
        self.assertAlmostEqual(bounds.lower, 91.5726 / 20.0, places=3)
        self.assertAlmostEqual(bounds.upper, 152.2114 / 20.0, places=3)

    def test_quat_error_rotvec_round_trip_and_double_cover(self) -> None:
        q_est = quat_from_axis_angle((0.3, -0.7, 0.5), 1.1)
        d_true = (0.04, -0.025, 0.06)
        q_true = quat_mul(q_est, quat_from_rotvec(d_true))
        recovered = quat_error_rotvec(q_est, q_true)
        for a, b in zip(recovered, d_true):
            self.assertAlmostEqual(a, b, places=11)

        # Negated quaternion represents the same physical attitude.
        q_true_neg = (-q_true[0], -q_true[1], -q_true[2], -q_true[3])
        recovered_neg = quat_error_rotvec(q_est, q_true_neg)
        for a, b in zip(recovered_neg, d_true):
            self.assertAlmostEqual(a, b, places=11)

    def test_compute_nees_correlated_matrix_and_rejects_non_spd(self) -> None:
        cov = [
            [4.0, 1.0],
            [1.0, 3.0],
        ]
        # Analytical inverse: (1/11) * [[3, -1], [-1, 4]]
        # For e = [2, -1]: e^T P^-1 e = (1/11) * (2*(6+1) + (-1)*(-2-4)) = 20/11
        val = compute_nees([2.0, -1.0], cov)
        self.assertAlmostEqual(val, 20.0 / 11.0, places=12)

        with self.assertRaises(ValueError):
            compute_nees([1.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])


class TestMonteCarloNeesAndOutage(unittest.TestCase):
    def test_calibrated_mekf_passes_nees_consistency_and_is_deterministic(self) -> None:
        rep_a = run_monte_carlo_nees(
            num_runs=40,
            duration_s=50.0,
            dt_s=0.2,
            base_seed=100,
            q_scale=1.0,
        )
        rep_b = run_monte_carlo_nees(
            num_runs=40,
            duration_s=50.0,
            dt_s=0.2,
            base_seed=100,
            q_scale=1.0,
        )

        self.assertEqual(rep_a.to_json(), rep_b.to_json())
        self.assertTrue(rep_a.consistent_6d, f"6D NEES {rep_a.steady_state_mean_nees_6d} outside {rep_a.bounds_6d}")
        self.assertTrue(rep_a.consistent_att, f"Att NEES {rep_a.steady_state_mean_nees_att} outside {rep_a.bounds_3d}")
        self.assertTrue(rep_a.consistent_bias, f"Bias NEES {rep_a.steady_state_mean_nees_bias} outside {rep_a.bounds_3d}")
        self.assertGreater(rep_a.axis_3sigma_containment_pct, 99.0)
        self.assertGreater(rep_a.fraction_in_bounds_6d, 0.85)

    def test_large_initial_error_shows_linearization_transient_then_recovers(self) -> None:
        report = run_monte_carlo_nees(
            num_runs=40,
            duration_s=50.0,
            dt_s=0.2,
            base_seed=100,
            initial_att_std_deg=5.0,
            q_scale=1.0,
        )
        early_peak = max(s.mean_nees_6d for s in report.timeseries if 1.0 <= s.t_s <= 6.0)
        self.assertGreater(early_peak, report.bounds_6d.upper)
        self.assertTrue(report.consistent_6d)
        self.assertLess(report.steady_state_rms_att_deg, 0.05)

    def test_overconfident_filter_fails_nees_upper_bound(self) -> None:
        report = run_monte_carlo_nees(
            num_runs=25,
            duration_s=40.0,
            dt_s=0.2,
            base_seed=7,
            q_scale=0.01,
        )
        self.assertFalse(report.consistent_6d)
        self.assertGreater(report.steady_state_mean_nees_6d, report.bounds_6d.upper)

    def test_star_tracker_outage_grows_uncertainty_and_recovers(self) -> None:
        window = OutageWindow(start_s=20.0, end_s=35.0)
        report = run_monte_carlo_nees(
            num_runs=25,
            duration_s=60.0,
            dt_s=0.2,
            base_seed=21,
            outages=(window,),
            recovery_threshold_deg=0.25,
        )
        self.assertEqual(len(report.outage_metrics), 1)
        om = report.outage_metrics[0]

        pre = [s for s in report.timeseries if 12.0 <= s.t_s < 20.0]
        during = [s for s in report.timeseries if window.contains(s.t_s)]
        self.assertGreater(during[-1].mean_sigma3_att_deg, pre[-1].mean_sigma3_att_deg)
        self.assertGreater(om.peak_sigma3_att_deg, pre[-1].mean_sigma3_att_deg)
        self.assertTrue(om.recovered)
        self.assertIsNotNone(om.recovery_time_s)
        self.assertLessEqual(om.recovery_time_s, 5.0)
        self.assertTrue(report.consistent_6d)

    def test_cli_nees_and_outage_modes(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "nees.json"
            proc_json = subprocess.run(
                [
                    sys.executable, "-m", "src.cli",
                    "--mode", "nees",
                    "--runs", "16",
                    "--duration-s", "30",
                    "--format", "json",
                    "--out", str(out_json),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_json.returncode, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["num_runs"], 16)
            self.assertIn("bounds_6d", payload)

            proc_md = subprocess.run(
                [
                    sys.executable, "-m", "src.cli",
                    "--mode", "outage",
                    "--runs", "12",
                    "--duration-s", "45",
                    "--outage-start", "15",
                    "--outage-end", "25",
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_md.returncode, 0)
            self.assertIn("Star-Tracker Outage Metrics", proc_md.stdout)


if __name__ == "__main__":
    unittest.main()
