"""6-state Multiplicative Extended Kalman Filter (MEKF) for spacecraft attitude & gyro bias."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import random
from typing import Iterable, List, Tuple

from .quaternions import (
    Quat,
    Vec3,
    attitude_error_deg,
    propagate_quaternion,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    rotate_inertial_to_body,
)

Matrix = List[List[float]]


def _mat_eye(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _mat_zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _mat_add(a: Matrix, b: Matrix) -> Matrix:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _mat_sub(a: Matrix, b: Matrix) -> Matrix:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _mat_transpose(a: Matrix) -> Matrix:
    return [[a[j][i] for j in range(len(a))] for i in range(len(a[0]))]


def _mat_mul(a: Matrix, b: Matrix) -> Matrix:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    out = _mat_zeros(rows, cols)
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            if aik == 0.0:
                continue
            for j in range(cols):
                out[i][j] += aik * b[k][j]
    return out


def _mat_inv_3x3(m: Matrix) -> Matrix:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = (
        a * (e * i - f * h)
        - b * (d * i - f * g)
        + c * (d * h - e * g)
    )
    if abs(det) < 1e-30:
        raise ValueError("Singular 3x3 innovation covariance matrix")
    inv_det = 1.0 / det
    return [
        [(e * i - f * h) * inv_det, (c * h - b * i) * inv_det, (b * f - c * e) * inv_det],
        [(f * g - d * i) * inv_det, (a * i - c * g) * inv_det, (c * d - a * f) * inv_det],
        [(d * h - e * g) * inv_det, (b * g - a * h) * inv_det, (a * e - b * d) * inv_det],
    ]


def _skew(v: Vec3) -> Matrix:
    x, y, z = v
    return [
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ]


def _symmetrize(m: Matrix) -> Matrix:
    n = len(m)
    return [[0.5 * (m[i][j] + m[j][i]) for j in range(n)] for i in range(n)]


@dataclass(frozen=True)
class SimulationSample:
    """Telemetry sample at one simulation step."""

    t_s: float
    attitude_error_deg: float
    bias_error_norm_rad_s: float
    sigma_3_att_deg: float
    estimated_bias_rad_s: Vec3


@dataclass(frozen=True)
class SimulationResult:
    """Complete deterministic MEKF attitude & gyro bias convergence report."""

    duration_s: float
    dt_s: float
    initial_error_deg: float
    final_error_deg: float
    steady_state_rms_deg: float
    true_bias_rad_s: Vec3
    final_estimated_bias_rad_s: Vec3
    final_bias_error_norm_rad_s: float
    samples: list[SimulationSample] = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)


class AttitudeMekf:
    """6-state Multiplicative EKF estimating unit quaternion attitude and 3-axis gyro bias."""

    def __init__(
        self,
        initial_quat: Quat = (1.0, 0.0, 0.0, 0.0),
        initial_bias_rad_s: Vec3 = (0.0, 0.0, 0.0),
        initial_att_std_rad: float = math.radians(30.0),
        initial_bias_std_rad_s: float = 0.02,
        gyro_arw_sigma: float = 2e-4,
        gyro_rrw_sigma: float = 5e-5,
    ) -> None:
        self.q_hat: Quat = quat_normalize(initial_quat)
        self.bias_hat: Vec3 = tuple(float(v) for v in initial_bias_rad_s)
        self.gyro_arw_sigma = gyro_arw_sigma
        self.gyro_rrw_sigma = gyro_rrw_sigma

        self.P: Matrix = _mat_zeros(6, 6)
        att_var = initial_att_std_rad ** 2
        bias_var = initial_bias_std_rad_s ** 2
        for i in range(3):
            self.P[i][i] = att_var
            self.P[i + 3][i + 3] = bias_var

    def predict(self, omega_meas_rad_s: Vec3, dt_s: float) -> Quat:
        """Propagate attitude estimate and 6x6 error covariance using noisy gyro rate."""
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")

        omega_hat: Vec3 = (
            omega_meas_rad_s[0] - self.bias_hat[0],
            omega_meas_rad_s[1] - self.bias_hat[1],
            omega_meas_rad_s[2] - self.bias_hat[2],
        )
        self.q_hat = propagate_quaternion(self.q_hat, omega_hat, dt_s)

        # Continuous dynamics F = [[-skew(omega_hat), -I3], [0, 0]]
        f_mat = _mat_zeros(6, 6)
        neg_skew = _skew((-omega_hat[0], -omega_hat[1], -omega_hat[2]))
        for i in range(3):
            for j in range(3):
                f_mat[i][j] = neg_skew[i][j]
            f_mat[i][i + 3] = -1.0

        # Second-order transition matrix Phi = I + F*dt + 0.5*F^2*dt^2
        f2 = _mat_mul(f_mat, f_mat)
        phi = _mat_eye(6)
        half_dt2 = 0.5 * dt_s * dt_s
        for i in range(6):
            for j in range(6):
                phi[i][j] += f_mat[i][j] * dt_s + f2[i][j] * half_dt2

        sv2 = self.gyro_arw_sigma ** 2
        su2 = self.gyro_rrw_sigma ** 2
        q_att = sv2 * dt_s + (su2 * (dt_s ** 3)) / 3.0
        q_cross = -0.5 * su2 * (dt_s ** 2)
        q_bias = su2 * dt_s

        qd = _mat_zeros(6, 6)
        for i in range(3):
            qd[i][i] = q_att
            qd[i][i + 3] = q_cross
            qd[i + 3][i] = q_cross
            qd[i + 3][i + 3] = q_bias

        phi_p_phit = _mat_mul(_mat_mul(phi, self.P), _mat_transpose(phi))
        self.P = _symmetrize(_mat_add(phi_p_phit, qd))
        return self.q_hat

    def update_vector_observations(
        self,
        observations: Iterable[Tuple[Vec3, Vec3]],
        measurement_sigma_rad: float = 1e-3,
    ) -> Quat:
        """Fuse sequential vector star-tracker observations `(r_inertial, z_body)`."""
        if measurement_sigma_rad <= 0:
            raise ValueError("measurement_sigma_rad must be positive")

        r_var = measurement_sigma_rad ** 2
        r_mat = [
            [r_var if i == j else 0.0 for j in range(3)]
            for i in range(3)
        ]

        for r_inertial, z_body in observations:
            b_hat = rotate_inertial_to_body(self.q_hat, r_inertial)
            residual = [
                [z_body[0] - b_hat[0]],
                [z_body[1] - b_hat[1]],
                [z_body[2] - b_hat[2]],
            ]

            # H = [ skew(b_hat) | 0_3x3 ]
            b_skew = _skew(b_hat)
            h_mat = _mat_zeros(3, 6)
            for i in range(3):
                for j in range(3):
                    h_mat[i][j] = b_skew[i][j]

            h_t = _mat_transpose(h_mat)
            s_mat = _mat_add(_mat_mul(_mat_mul(h_mat, self.P), h_t), r_mat)
            s_inv = _mat_inv_3x3(s_mat)
            k_gain = _mat_mul(_mat_mul(self.P, h_t), s_inv)

            dx = _mat_mul(k_gain, residual)
            d_theta: Vec3 = (dx[0][0], dx[1][0], dx[2][0])
            d_bias: Vec3 = (dx[3][0], dx[4][0], dx[5][0])

            # Joseph-form covariance update for numerical stability and PSD preservation
            i_minus_kh = _mat_sub(_mat_eye(6), _mat_mul(k_gain, h_mat))
            term1 = _mat_mul(_mat_mul(i_minus_kh, self.P), _mat_transpose(i_minus_kh))
            term2 = _mat_mul(_mat_mul(k_gain, r_mat), _mat_transpose(k_gain))
            self.P = _symmetrize(_mat_add(term1, term2))

            self.q_hat = quat_normalize(quat_mul(self.q_hat, quat_from_rotvec(d_theta)))
            self.bias_hat = (
                self.bias_hat[0] + d_bias[0],
                self.bias_hat[1] + d_bias[1],
                self.bias_hat[2] + d_bias[2],
            )

        return self.q_hat

    def attitude_3sigma_deg(self) -> float:
        trace_att = max(0.0, self.P[0][0] + self.P[1][1] + self.P[2][2])
        return math.degrees(3.0 * math.sqrt(trace_att))


def _norm_vec(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def run_simulation(
    duration_s: float = 60.0,
    dt_s: float = 0.2,
    seed: int = 42,
    star_update_every: int = 2,
    initial_misalignment_deg: float = 30.0,
    true_bias_rad_s: Vec3 = (0.008, -0.006, 0.005),
) -> SimulationResult:
    """Run a deterministic spacecraft MEKF simulation with noisy gyro and dual star vectors."""
    rng = random.Random(seed)
    q_true = quat_normalize(
        quat_from_rotvec((math.radians(initial_misalignment_deg), -0.18, 0.22))
    )
    mekf = AttitudeMekf(
        initial_quat=(1.0, 0.0, 0.0, 0.0),
        initial_bias_rad_s=(0.0, 0.0, 0.0),
        initial_att_std_rad=math.radians(35.0),
        initial_bias_std_rad_s=0.02,
        gyro_arw_sigma=2e-4,
        gyro_rrw_sigma=1e-5,
    )

    star_vectors = [
        _norm_vec((1.0, 0.2, 0.1)),
        _norm_vec((0.1, 0.9, -0.4)),
    ]

    gyro_noise_std = 2e-4
    star_noise_std = 8e-4
    steps = int(round(duration_s / dt_s))
    samples: list[SimulationSample] = []

    def record_sample(t_s: float) -> None:
        att_err = attitude_error_deg(mekf.q_hat, q_true)
        b_err = math.sqrt(sum((mekf.bias_hat[i] - true_bias_rad_s[i]) ** 2 for i in range(3)))
        samples.append(
            SimulationSample(
                t_s=round(t_s, 3),
                attitude_error_deg=round(att_err, 4),
                bias_error_norm_rad_s=round(b_err, 6),
                sigma_3_att_deg=round(mekf.attitude_3sigma_deg(), 4),
                estimated_bias_rad_s=tuple(round(v, 6) for v in mekf.bias_hat),
            )
        )

    record_sample(0.0)
    initial_err = samples[0].attitude_error_deg

    for step in range(1, steps + 1):
        t_s = step * dt_s
        omega_true: Vec3 = (
            0.03 * math.sin(0.15 * t_s),
            -0.025 * math.cos(0.12 * t_s),
            0.02,
        )
        q_true = propagate_quaternion(q_true, omega_true, dt_s)

        omega_meas: Vec3 = (
            omega_true[0] + true_bias_rad_s[0] + rng.gauss(0.0, gyro_noise_std),
            omega_true[1] + true_bias_rad_s[1] + rng.gauss(0.0, gyro_noise_std),
            omega_true[2] + true_bias_rad_s[2] + rng.gauss(0.0, gyro_noise_std),
        )
        mekf.predict(omega_meas, dt_s)

        if step % star_update_every == 0:
            obs = []
            for r_ref in star_vectors:
                z_clean = rotate_inertial_to_body(q_true, r_ref)
                z_noisy = _norm_vec((
                    z_clean[0] + rng.gauss(0.0, star_noise_std),
                    z_clean[1] + rng.gauss(0.0, star_noise_std),
                    z_clean[2] + rng.gauss(0.0, star_noise_std),
                ))
                obs.append((r_ref, z_noisy))
            mekf.update_vector_observations(obs, measurement_sigma_rad=star_noise_std)

        if step % 5 == 0 or step == steps:
            record_sample(t_s)

    tail_start = max(1, (len(samples) * 2) // 3)
    tail_errors = [s.attitude_error_deg for s in samples[tail_start:]]
    rms_tail = math.sqrt(sum(e * e for e in tail_errors) / len(tail_errors))
    last = samples[-1]

    return SimulationResult(
        duration_s=duration_s,
        dt_s=dt_s,
        initial_error_deg=initial_err,
        final_error_deg=last.attitude_error_deg,
        steady_state_rms_deg=round(rms_tail, 4),
        true_bias_rad_s=true_bias_rad_s,
        final_estimated_bias_rad_s=last.estimated_bias_rad_s,
        final_bias_error_norm_rad_s=last.bias_error_norm_rad_s,
        samples=samples,
    )
