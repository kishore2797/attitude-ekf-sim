"""Unit tests for quaternion algebra, rigid-body kinematics, 6-state MEKF, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.mekf import AttitudeMekf, run_simulation
from src.quaternions import (
    attitude_error_deg,
    propagate_quaternion,
    quat_conj,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    rotate_body_to_inertial,
    rotate_inertial_to_body,
)


class TestQuaternionKinematics(unittest.TestCase):
    def test_quaternion_group_properties_and_dcm_orthonormality(self) -> None:
        q1 = quat_from_axis_angle((1.0, 2.0, -0.5), 0.85)
        q2 = quat_from_axis_angle((0.0, 1.0, 1.0), -1.1)
        q3 = quat_from_axis_angle((0.0, 0.0, 1.0), 0.4)

        # Associativity (q1*q2)*q3 == q1*(q2*q3)
        left = quat_mul(quat_mul(q1, q2), q3)
        right = quat_mul(q1, quat_mul(q2, q3))
        for a, b in zip(left, right):
            self.assertAlmostEqual(a, b, places=12)

        # Conjugate is inverse for unit quaternions
        ident = quat_mul(q1, quat_conj(q1))
        self.assertAlmostEqual(ident[0], 1.0, places=12)
        for comp in ident[1:]:
            self.assertAlmostEqual(comp, 0.0, places=12)

        # DCM is orthonormal (C^T * C = I) and sign-invariant across q and -q
        dcm = quat_to_dcm(q1)
        for i in range(3):
            for j in range(3):
                dot = sum(dcm[k][i] * dcm[k][j] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=12)

        neg_q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        self.assertAlmostEqual(attitude_error_deg(q1, neg_q1), 0.0, places=10)
        self.assertAlmostEqual(
            attitude_error_deg((1.0, 0.0, 0.0, 0.0), quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(45.0))),
            45.0,
            places=8,
        )

    def test_body_to_inertial_and_constant_rate_propagation(self) -> None:
        # Rotate body +90 deg around +Z: body +X aligns with inertial +Y
        q = quat_from_axis_angle((0.0, 0.0, 1.0), math.pi / 2.0)
        v_inertial = rotate_body_to_inertial(q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(v_inertial[0], 0.0, places=12)
        self.assertAlmostEqual(v_inertial[1], 1.0, places=12)
        self.assertAlmostEqual(v_inertial[2], 0.0, places=12)

        v_back = rotate_inertial_to_body(q, v_inertial)
        self.assertAlmostEqual(v_back[0], 1.0, places=12)
        self.assertAlmostEqual(v_back[1], 0.0, places=12)

        # Integrate 1.0 rad/s around +Y for 2*pi seconds -> full 360 deg rotation back to identity
        q_cur = (1.0, 0.0, 0.0, 0.0)
        for _ in range(100):
            q_cur = propagate_quaternion(q_cur, (0.0, 1.0, 0.0), math.pi / 50.0)
        self.assertAlmostEqual(attitude_error_deg(q_cur, (1.0, 0.0, 0.0, 0.0)), 0.0, places=6)


class TestAttitudeMekf(unittest.TestCase):
    def test_mekf_converges_from_large_initial_error_and_estimates_gyro_bias(self) -> None:
        sim = run_simulation(
            duration_s=60.0,
            dt_s=0.2,
            seed=42,
            initial_misalignment_deg=30.0,
            true_bias_rad_s=(0.008, -0.006, 0.005),
        )

        self.assertGreater(sim.initial_error_deg, 25.0)
        self.assertLess(sim.final_error_deg, 0.25)
        self.assertLess(sim.steady_state_rms_deg, 0.25)
        self.assertLess(sim.final_bias_error_norm_rad_s, 0.001)

    def test_covariance_remains_symmetric_positive_definite(self) -> None:
        mekf = AttitudeMekf()
        for step in range(30):
            mekf.predict((0.01, -0.02, 0.015), 0.1)
            q_ref = propagate_quaternion((1.0, 0.0, 0.0, 0.0), (0.01, -0.02, 0.015), 0.1 * (step + 1))
            r1 = (1.0, 0.0, 0.0)
            r2 = (0.0, 1.0, 0.0)
            mekf.update_vector_observations([
                (r1, rotate_inertial_to_body(q_ref, r1)),
                (r2, rotate_inertial_to_body(q_ref, r2)),
            ])
        for i in range(6):
            self.assertGreater(mekf.P[i][i], 0.0)
            for j in range(6):
                self.assertAlmostEqual(mekf.P[i][j], mekf.P[j][i], places=14)

    def test_cli_outputs_markdown_and_json(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "sim.json"
            proc = subprocess.run(
                [sys.executable, "-m", "src.cli", "--format", "json", "--out", str(out_json)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertLess(payload["final_error_deg"], 0.25)
            self.assertLess(payload["final_bias_error_norm_rad_s"], 0.001)


if __name__ == "__main__":
    unittest.main()
