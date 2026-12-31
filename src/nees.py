"""Monte Carlo NEES covariance-realism validation and star-tracker outage benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import random
from typing import Sequence

from .mekf import AttitudeMekf, Matrix
from .quaternions import (
    Quat,
    Vec3,
    attitude_error_deg,
    propagate_quaternion,
    quat_conj,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    rotate_inertial_to_body,
)


def _norm_vec(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n <= 0.0:
        raise ValueError("Cannot normalize zero-length vector")
    return (v[0] / n, v[1] / n, v[2] / n)


def quat_error_rotvec(q_est: Quat, q_true: Quat) -> Vec3:
    """Return body-frame rotation vector d_theta such that q_true = q_est * exp(0.5 * d_theta)."""
    q_err = quat_mul(quat_conj(quat_normalize(q_est)), quat_normalize(q_true))
    # Enforce shortest-path hemisphere (w >= 0) for quaternion double cover.
    if q_err[0] < 0.0:
        q_err = (-q_err[0], -q_err[1], -q_err[2], -q_err[3])

    w = min(1.0, max(-1.0, q_err[0]))
    vx, vy, vz = q_err[1], q_err[2], q_err[3]
    v_norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if v_norm < 1e-10:
        scale = 2.0 / w if w > 1e-12 else 2.0
        return (vx * scale, vy * scale, vz * scale)
    angle = 2.0 * math.atan2(v_norm, w)
    scale = angle / v_norm
    return (vx * scale, vy * scale, vz * scale)


def _cholesky(mat: Matrix) -> Matrix:
    """Compute lower-triangular Cholesky factor L such that mat = L * L^T."""
    n = len(mat)
    if n == 0 or any(len(row) != n for row in mat):
        raise ValueError("Matrix must be non-empty and square")

    chol = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            sym_val = 0.5 * (mat[i][j] + mat[j][i])
            s = sym_val - sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("Covariance matrix is not positive definite")
                chol[i][j] = math.sqrt(s)
            else:
                chol[i][j] = s / chol[j][j]
    return chol


def compute_nees(error: Sequence[float], cov: Matrix) -> float:
    """Compute Normalized Estimation Error Squared (NEES) = e^T * P^-1 * e."""
    n = len(error)
    if len(cov) != n or any(len(row) != n for row in cov):
        raise ValueError("Error vector and covariance matrix dimensions must match")

    chol = _cholesky(cov)
    # Forward-solve L * y = e so that e^T * (L * L^T)^-1 * e = ||y||_2^2.
    y = [0.0 for _ in range(n)]
    for i in range(n):
        s = error[i] - sum(chol[i][k] * y[k] for k in range(i))
        y[i] = s / chol[i][i]
    return sum(val * val for val in y)


def _regularized_gamma_p(a: float, x: float, max_iter: int = 400, tol: float = 1e-13) -> float:
    """Lower regularized incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a)."""
    if a <= 0.0:
        raise ValueError("Gamma shape parameter a must be positive")
    if x <= 0.0:
        return 0.0

    log_prefactor = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # Series representation for x < a + 1.
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(max_iter):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * tol:
                break
        return min(1.0, max(0.0, total * math.exp(log_prefactor)))

    # Lentz continued fraction for upper regularized gamma Q(a, x) = 1 - P(a, x).
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, max_iter + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= tol:
            break
    q_val = math.exp(log_prefactor) * h
    return min(1.0, max(0.0, 1.0 - q_val))


def chi2_quantile(prob: float, df: int) -> float:
    """Inverse CDF (quantile) of the chi-square distribution with `df` degrees of freedom."""
    if not (0.0 < prob < 1.0):
        raise ValueError("prob must lie strictly inside (0, 1)")
    if df <= 0:
        raise ValueError("df must be a positive integer")

    a = 0.5 * df
    low = 0.0
    # Start upper bracket well above mean using variance heuristic.
    high = max(2.0, df + 8.0 * math.sqrt(2.0 * df) + 20.0)
    while _regularized_gamma_p(a, 0.5 * high) < prob:
        high *= 2.0

    for _ in range(120):
        mid = 0.5 * (low + high)
        cdf = _regularized_gamma_p(a, 0.5 * mid)
        if cdf < prob:
            low = mid
        else:
            high = mid
        if high - low <= 1e-11 * max(1.0, mid):
            break
    return 0.5 * (low + high)


@dataclass(frozen=True)
class OutageWindow:
    """Time interval [start_s, end_s] where star-tracker updates are unavailable."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if self.end_s <= self.start_s:
            raise ValueError("OutageWindow end_s must be greater than start_s")

    def contains(self, t_s: float) -> bool:
        return self.start_s <= t_s <= self.end_s


@dataclass(frozen=True)
class NeesBounds:
    """Two-sided chi-square acceptance interval for ensemble-averaged NEES."""

    dof: int
    num_runs: int
    confidence: float
    lower: float
    upper: float

    def contains(self, mean_nees: float) -> bool:
        return self.lower <= mean_nees <= self.upper


def compute_nees_bounds(num_runs: int, dof: int, confidence: float = 0.95) -> NeesBounds:
    """Compute exact two-sided chi-square bounds for average NEES over `num_runs` trials."""
    if num_runs <= 0:
        raise ValueError("num_runs must be positive")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")

    alpha = 1.0 - confidence
    total_df = num_runs * dof
    lower = chi2_quantile(0.5 * alpha, total_df) / num_runs
    upper = chi2_quantile(1.0 - 0.5 * alpha, total_df) / num_runs
    return NeesBounds(
        dof=dof,
        num_runs=num_runs,
        confidence=confidence,
        lower=round(lower, 4),
        upper=round(upper, 4),
    )


@dataclass(frozen=True)
class NeesTimeStep:
    """Ensemble-averaged NEES and attitude statistics at one epoch."""

    t_s: float
    mean_nees_6d: float
    mean_nees_att: float
    mean_nees_bias: float
    rms_att_error_deg: float
    mean_sigma3_att_deg: float
    in_outage: bool


@dataclass(frozen=True)
class OutageMetrics:
    """Transient drift and re-acquisition recovery metrics for one star-tracker outage."""

    start_s: float
    end_s: float
    duration_s: float
    peak_rms_att_error_deg: float
    peak_sigma3_att_deg: float
    mean_nees_during_outage: float
    recovery_threshold_deg: float
    recovery_time_s: float | None
    recovered: bool


@dataclass(frozen=True)
class MonteCarloNeesReport:
    """Complete Monte Carlo covariance-realism and outage benchmark report."""

    num_runs: int
    duration_s: float
    dt_s: float
    base_seed: int
    q_scale: float
    initial_att_std_deg: float
    bounds_6d: NeesBounds
    bounds_3d: NeesBounds
    steady_state_mean_nees_6d: float
    steady_state_mean_nees_att: float
    steady_state_mean_nees_bias: float
    consistent_6d: bool
    consistent_att: bool
    consistent_bias: bool
    fraction_in_bounds_6d: float
    axis_3sigma_containment_pct: float
    steady_state_rms_att_deg: float
    outage_metrics: list[OutageMetrics] = field(default_factory=list)
    timeseries: list[NeesTimeStep] = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)


def _submatrix_3x3(mat: Matrix, offset: int) -> Matrix:
    return [
        [mat[offset + i][offset + j] for j in range(3)]
        for i in range(3)
    ]


def run_monte_carlo_nees(
    num_runs: int = 40,
    duration_s: float = 60.0,
    dt_s: float = 0.2,
    base_seed: int = 100,
    star_update_every: int = 2,
    gyro_arw_sigma: float = 2e-4,
    gyro_rrw_sigma: float = 1e-5,
    star_noise_std: float = 8e-4,
    initial_att_std_deg: float = 1.0,
    initial_bias_std_rad_s: float = 0.005,
    q_scale: float = 1.0,
    confidence: float = 0.95,
    outages: Sequence[OutageWindow] = (),
    recovery_threshold_deg: float = 0.25,
    record_every_steps: int = 5,
) -> MonteCarloNeesReport:
    """Run deterministic Monte Carlo NEES consistency analysis for `AttitudeMekf`.

    True dynamics sample exact discrete increments matching the continuous-time gyro
    ARW and bias RRW stochastic differential equations so that `q_scale=1.0` produces
    theoretically calibrated covariance while `q_scale<1.0` demonstrates overconfidence.
    """
    if num_runs <= 0 or duration_s <= 0.0 or dt_s <= 0.0:
        raise ValueError("num_runs, duration_s, and dt_s must be positive")
    if q_scale <= 0.0:
        raise ValueError("q_scale must be positive")

    steps = int(round(duration_s / dt_s))
    sample_indices = [
        step for step in range(steps + 1)
        if step == 0 or step % record_every_steps == 0 or step == steps
    ]
    n_samples = len(sample_indices)

    sum_nees_6d = [0.0] * n_samples
    sum_nees_att = [0.0] * n_samples
    sum_nees_bias = [0.0] * n_samples
    sum_att_err_sq = [0.0] * n_samples
    sum_sigma3_att = [0.0] * n_samples

    axis_checks_total = 0
    axis_checks_inside = 0

    star_vectors = (
        _norm_vec((1.0, 0.2, 0.1)),
        _norm_vec((0.1, 0.9, -0.4)),
    )

    init_att_std_rad = math.radians(initial_att_std_deg)
    arw_step_std = gyro_arw_sigma / math.sqrt(dt_s)
    rrw_step_std = gyro_rrw_sigma * math.sqrt(dt_s)
    int_bias_scale = gyro_rrw_sigma * (dt_s ** 1.5)
    inv_2sqrt3 = 1.0 / (2.0 * math.sqrt(3.0))

    filter_q_scale_sqrt = math.sqrt(q_scale)

    for run_idx in range(num_runs):
        rng = random.Random(base_seed + run_idx * 9973)

        # Sample true initial attitude & gyro bias from P0 for exact chi-square realism.
        d_theta0: Vec3 = (
            rng.gauss(0.0, init_att_std_rad),
            rng.gauss(0.0, init_att_std_rad),
            rng.gauss(0.0, init_att_std_rad),
        )
        b_true = [
            rng.gauss(0.0, initial_bias_std_rad_s),
            rng.gauss(0.0, initial_bias_std_rad_s),
            rng.gauss(0.0, initial_bias_std_rad_s),
        ]
        q_true = quat_normalize(quat_from_rotvec(d_theta0))

        mekf = AttitudeMekf(
            initial_quat=(1.0, 0.0, 0.0, 0.0),
            initial_bias_rad_s=(0.0, 0.0, 0.0),
            initial_att_std_rad=init_att_std_rad,
            initial_bias_std_rad_s=initial_bias_std_rad_s,
            gyro_arw_sigma=gyro_arw_sigma * filter_q_scale_sqrt,
            gyro_rrw_sigma=gyro_rrw_sigma * filter_q_scale_sqrt,
        )

        sample_pos = 0

        def record(step_idx: int) -> None:
            nonlocal sample_pos, axis_checks_total, axis_checks_inside
            d_theta = quat_error_rotvec(mekf.q_hat, q_true)
            d_bias = (
                b_true[0] - mekf.bias_hat[0],
                b_true[1] - mekf.bias_hat[1],
                b_true[2] - mekf.bias_hat[2],
            )
            err6 = [d_theta[0], d_theta[1], d_theta[2], d_bias[0], d_bias[1], d_bias[2]]

            sum_nees_6d[sample_pos] += compute_nees(err6, mekf.P)
            sum_nees_att[sample_pos] += compute_nees(d_theta, _submatrix_3x3(mekf.P, 0))
            sum_nees_bias[sample_pos] += compute_nees(d_bias, _submatrix_3x3(mekf.P, 3))

            att_deg = attitude_error_deg(mekf.q_hat, q_true)
            sum_att_err_sq[sample_pos] += att_deg * att_deg
            sum_sigma3_att[sample_pos] += mekf.attitude_3sigma_deg()

            if step_idx > 0:
                for i in range(6):
                    axis_checks_total += 1
                    if abs(err6[i]) <= 3.0 * math.sqrt(max(0.0, mekf.P[i][i])):
                        axis_checks_inside += 1
            sample_pos += 1

        record(0)

        for step in range(1, steps + 1):
            t_s = step * dt_s
            omega_true: Vec3 = (
                0.03 * math.sin(0.15 * t_s),
                -0.025 * math.cos(0.12 * t_s),
                0.02,
            )

            # Correlated bias random-walk increment and integrated-bias drift matching Qd.
            b_eff = [0.0, 0.0, 0.0]
            for i in range(3):
                z1 = rng.gauss(0.0, 1.0)
                z2 = rng.gauss(0.0, 1.0)
                db = rrw_step_std * z1
                d_theta_b = int_bias_scale * (0.5 * z1 + inv_2sqrt3 * z2)
                b_eff[i] = b_true[i] + d_theta_b / dt_s
                b_true[i] += db

            q_true = propagate_quaternion(q_true, omega_true, dt_s)
            omega_meas: Vec3 = (
                omega_true[0] + b_eff[0] + rng.gauss(0.0, arw_step_std),
                omega_true[1] + b_eff[1] + rng.gauss(0.0, arw_step_std),
                omega_true[2] + b_eff[2] + rng.gauss(0.0, arw_step_std),
            )
            mekf.predict(omega_meas, dt_s)

            in_outage = any(w.contains(t_s) for w in outages)
            if (not in_outage) and (step % star_update_every == 0):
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

            if sample_pos < n_samples and step == sample_indices[sample_pos]:
                record(step)

    timeseries: list[NeesTimeStep] = []
    for pos, step in enumerate(sample_indices):
        t_s = round(step * dt_s, 3)
        timeseries.append(
            NeesTimeStep(
                t_s=t_s,
                mean_nees_6d=round(sum_nees_6d[pos] / num_runs, 4),
                mean_nees_att=round(sum_nees_att[pos] / num_runs, 4),
                mean_nees_bias=round(sum_nees_bias[pos] / num_runs, 4),
                rms_att_error_deg=round(math.sqrt(sum_att_err_sq[pos] / num_runs), 4),
                mean_sigma3_att_deg=round(sum_sigma3_att[pos] / num_runs, 4),
                in_outage=any(w.contains(t_s) for w in outages),
            )
        )

    bounds_6d = compute_nees_bounds(num_runs=num_runs, dof=6, confidence=confidence)
    bounds_3d = compute_nees_bounds(num_runs=num_runs, dof=3, confidence=confidence)

    # Steady-state window excludes initial transient and active outages.
    ss_samples = [s for s in timeseries if s.t_s >= 0.25 * duration_s and not s.in_outage]
    if not ss_samples:
        ss_samples = timeseries[1:] if len(timeseries) > 1 else timeseries

    ss_nees_6d = sum(s.mean_nees_6d for s in ss_samples) / len(ss_samples)
    ss_nees_att = sum(s.mean_nees_att for s in ss_samples) / len(ss_samples)
    ss_nees_bias = sum(s.mean_nees_bias for s in ss_samples) / len(ss_samples)
    ss_rms_att = math.sqrt(sum(s.rms_att_error_deg ** 2 for s in ss_samples) / len(ss_samples))

    non_zero = timeseries[1:] if len(timeseries) > 1 else timeseries
    in_bounds_count = sum(1 for s in non_zero if bounds_6d.contains(s.mean_nees_6d))
    fraction_in_bounds = in_bounds_count / len(non_zero)
    containment_pct = 100.0 * axis_checks_inside / max(1, axis_checks_total)

    outage_metrics: list[OutageMetrics] = []
    for window in outages:
        during = [s for s in timeseries if window.contains(s.t_s)]
        if not during:
            continue
        peak_err = max(s.rms_att_error_deg for s in during)
        peak_sig3 = max(s.mean_sigma3_att_deg for s in during)
        mean_outage_nees = sum(s.mean_nees_6d for s in during) / len(during)

        after = [s for s in timeseries if s.t_s > window.end_s]
        recovery_time_s: float | None = None
        recovered = False
        for s in after:
            if s.rms_att_error_deg <= recovery_threshold_deg:
                recovery_time_s = round(s.t_s - window.end_s, 3)
                recovered = True
                break

        outage_metrics.append(
            OutageMetrics(
                start_s=window.start_s,
                end_s=window.end_s,
                duration_s=round(window.end_s - window.start_s, 3),
                peak_rms_att_error_deg=round(peak_err, 4),
                peak_sigma3_att_deg=round(peak_sig3, 4),
                mean_nees_during_outage=round(mean_outage_nees, 4),
                recovery_threshold_deg=recovery_threshold_deg,
                recovery_time_s=recovery_time_s,
                recovered=recovered,
            )
        )

    return MonteCarloNeesReport(
        num_runs=num_runs,
        duration_s=duration_s,
        dt_s=dt_s,
        base_seed=base_seed,
        q_scale=q_scale,
        initial_att_std_deg=initial_att_std_deg,
        bounds_6d=bounds_6d,
        bounds_3d=bounds_3d,
        steady_state_mean_nees_6d=round(ss_nees_6d, 4),
        steady_state_mean_nees_att=round(ss_nees_att, 4),
        steady_state_mean_nees_bias=round(ss_nees_bias, 4),
        consistent_6d=bounds_6d.contains(ss_nees_6d),
        consistent_att=bounds_3d.contains(ss_nees_att),
        consistent_bias=bounds_3d.contains(ss_nees_bias),
        fraction_in_bounds_6d=round(fraction_in_bounds, 4),
        axis_3sigma_containment_pct=round(containment_pct, 2),
        steady_state_rms_att_deg=round(ss_rms_att, 4),
        outage_metrics=outage_metrics,
        timeseries=timeseries,
    )


def format_nees_report(report: MonteCarloNeesReport) -> str:
    """Render a Monte Carlo NEES consistency & outage report as Markdown."""
    status_6d = "PASS" if report.consistent_6d else "FAIL"
    status_att = "PASS" if report.consistent_att else "FAIL"
    status_bias = "PASS" if report.consistent_bias else "FAIL"

    lines = [
        "## Attitude MEKF Monte Carlo NEES Report",
        "",
        f"- **Runs:** {report.num_runs} | **Duration:** {report.duration_s:.1f} s "
        f"(`dt = {report.dt_s:.2f} s`) | **q_scale:** `{report.q_scale}`",
        f"- **6D NEES ({int(report.bounds_6d.confidence * 100)}% bounds "
        f"[{report.bounds_6d.lower:.3f}, {report.bounds_6d.upper:.3f}]):** "
        f"`{report.steady_state_mean_nees_6d:.4f}` (**{status_6d}**)",
        f"- **3D Attitude NEES ([{report.bounds_3d.lower:.3f}, {report.bounds_3d.upper:.3f}]):** "
        f"`{report.steady_state_mean_nees_att:.4f}` (**{status_att}**)",
        f"- **3D Bias NEES ([{report.bounds_3d.lower:.3f}, {report.bounds_3d.upper:.3f}]):** "
        f"`{report.steady_state_mean_nees_bias:.4f}` (**{status_bias}**)",
        f"- **6D Epochs Inside Bounds:** {report.fraction_in_bounds_6d * 100:.1f}%",
        f"- **Per-Axis 3-Sigma Containment:** {report.axis_3sigma_containment_pct:.2f}% "
        "(Gaussian reference: 99.73%)",
        f"- **Steady-State RMS Attitude Error:** {report.steady_state_rms_att_deg:.4f} deg",
    ]

    if report.outage_metrics:
        lines.extend([
            "",
            "### Star-Tracker Outage Metrics",
            "",
            "| Window (s) | Duration (s) | Peak RMS Err (deg) | Peak 3-Sigma (deg) | "
            "Mean Outage NEES | Recovery Time (s) |",
            "| :---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for om in report.outage_metrics:
            rec_str = f"{om.recovery_time_s:.1f}" if om.recovered and om.recovery_time_s is not None else "N/R"
            lines.append(
                f"| {om.start_s:.1f}-{om.end_s:.1f} | {om.duration_s:.1f} | "
                f"{om.peak_rms_att_error_deg:.4f} | {om.peak_sigma3_att_deg:.4f} | "
                f"{om.mean_nees_during_outage:.3f} | {rec_str} |"
            )

    lines.extend([
        "",
        "| Time (s) | Outage | NEES 6D | NEES Att | NEES Bias | RMS Err (deg) | 3-Sigma (deg) |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    stride = max(1, len(report.timeseries) // 12)
    selected_idx = set(range(0, len(report.timeseries), stride))
    selected_idx.add(len(report.timeseries) - 1)
    for idx in sorted(selected_idx):
        s = report.timeseries[idx]
        flag = "YES" if s.in_outage else "no"
        lines.append(
            f"| {s.t_s:.1f} | {flag} | {s.mean_nees_6d:.3f} | {s.mean_nees_att:.3f} | "
            f"{s.mean_nees_bias:.3f} | {s.rms_att_error_deg:.4f} | {s.mean_sigma3_att_deg:.4f} |"
        )

    return "\n".join(lines)
