"""Zero-dependency spacecraft quaternion kinematics and 6-state attitude MEKF simulator."""

from .mekf import AttitudeMekf, SimulationResult, SimulationSample, run_simulation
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
    "SimulationResult",
    "SimulationSample",
    "attitude_error_deg",
    "quat_conj",
    "quat_from_axis_angle",
    "quat_from_rotvec",
    "quat_mul",
    "quat_normalize",
    "quat_to_dcm",
    "rotate_body_to_inertial",
    "rotate_inertial_to_body",
    "run_simulation",
]
