"""Zero-dependency spacecraft quaternion kinematics and 6-state attitude MEKF simulator."""

from .mekf import AttitudeMekf, SimulationResult, SimulationSample, run_simulation
from .nees import (
    MonteCarloNeesReport,
    NeesBounds,
    NeesTimeStep,
    OutageMetrics,
    OutageWindow,
    chi2_quantile,
    compute_nees,
    compute_nees_bounds,
    format_nees_report,
    quat_error_rotvec,
    run_monte_carlo_nees,
)
from .quaternions import (
    attitude_error_deg,
    quat_conj,
    quat_from_axis_angle,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    rotate_body_to_inertial,
    rotate_inertial_to_body,
)

__all__ = [
    "AttitudeMekf",
    "MonteCarloNeesReport",
    "NeesBounds",
    "NeesTimeStep",
    "OutageMetrics",
    "OutageWindow",
    "SimulationResult",
    "SimulationSample",
    "attitude_error_deg",
    "chi2_quantile",
    "compute_nees",
    "compute_nees_bounds",
    "format_nees_report",
    "quat_conj",
    "quat_error_rotvec",
    "quat_from_axis_angle",
    "quat_from_rotvec",
    "quat_mul",
    "quat_normalize",
    "quat_to_dcm",
    "rotate_body_to_inertial",
    "rotate_inertial_to_body",
    "run_monte_carlo_nees",
    "run_simulation",
]
