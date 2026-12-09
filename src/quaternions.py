"""Scalar-first Hamilton quaternion algebra and spacecraft rigid-body kinematics."""

from __future__ import annotations

import math
from typing import Tuple

Quat = Tuple[float, float, float, float]
Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]


def quat_normalize(q: Quat) -> Quat:
    """Normalize a scalar-first quaternion `(w, x, y, z)` to unit length."""
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero-norm quaternion")
    inv = 1.0 / norm
    return (w * inv, x * inv, y * inv, z * inv)


def quat_conj(q: Quat) -> Quat:
    """Return quaternion conjugate `(w, -x, -y, -z)` (inverse for unit quaternions)."""
    return (q[0], -q[1], -q[2], -q[3])


def quat_mul(p: Quat, q: Quat) -> Quat:
    """Multiply two scalar-first Hamilton quaternions `p * q`."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return (
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    )


def quat_from_rotvec(rotvec: Vec3) -> Quat:
    """Convert a 3D rotation vector (radians) into a unit quaternion."""
    rx, ry, rz = rotvec
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    half = 0.5 * angle
    if angle < 1e-8:
        scale = 0.5 - (angle * angle) / 48.0
        w = 1.0 - (angle * angle) / 8.0
        return quat_normalize((w, rx * scale, ry * scale, rz * scale))
    s = math.sin(half) / angle
    return (math.cos(half), rx * s, ry * s, rz * s)


def quat_from_axis_angle(axis: Vec3, angle_rad: float) -> Quat:
    """Construct a unit quaternion rotating by `angle_rad` around `axis`."""
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 0.0:
        raise ValueError("Rotation axis must be non-zero")
    inv = angle_rad / norm
    return quat_from_rotvec((ax * inv, ay * inv, az * inv))


def quat_to_dcm(q: Quat) -> Mat3:
    """Convert unit body-to-inertial quaternion `q` to 3x3 Direction Cosine Matrix `C`."""
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def mat3_vec_mul(mat: Mat3, vec: Vec3) -> Vec3:
    return (
        mat[0][0] * vec[0] + mat[0][1] * vec[1] + mat[0][2] * vec[2],
        mat[1][0] * vec[0] + mat[1][1] * vec[1] + mat[1][2] * vec[2],
        mat[2][0] * vec[0] + mat[2][1] * vec[1] + mat[2][2] * vec[2],
    )


def mat3_transpose_vec_mul(mat: Mat3, vec: Vec3) -> Vec3:
    return (
        mat[0][0] * vec[0] + mat[1][0] * vec[1] + mat[2][0] * vec[2],
        mat[0][1] * vec[0] + mat[1][1] * vec[1] + mat[2][1] * vec[2],
        mat[0][2] * vec[0] + mat[1][2] * vec[1] + mat[2][2] * vec[2],
    )


def rotate_body_to_inertial(q: Quat, v_body: Vec3) -> Vec3:
    """Transform a 3-vector from Body frame to Inertial frame using `q`."""
    return mat3_vec_mul(quat_to_dcm(q), v_body)


def rotate_inertial_to_body(q: Quat, v_inertial: Vec3) -> Vec3:
    """Transform a 3-vector from Inertial frame to Body frame using `q`."""
    return mat3_transpose_vec_mul(quat_to_dcm(q), v_inertial)


def propagate_quaternion(q: Quat, omega_body_rad_s: Vec3, dt_s: float) -> Quat:
    """Integrate body-to-inertial attitude quaternion over `dt_s` at constant body rate."""
    wx, wy, wz = omega_body_rad_s
    dq = quat_from_rotvec((wx * dt_s, wy * dt_s, wz * dt_s))
    return quat_normalize(quat_mul(q, dq))


def attitude_error_deg(q_est: Quat, q_true: Quat) -> float:
    """Compute shortest principal rotation angle (degrees) between two attitudes."""
    q_err = quat_mul(quat_conj(quat_normalize(q_est)), quat_normalize(q_true))
    w_clamped = min(1.0, max(-1.0, abs(q_err[0])))
    return math.degrees(2.0 * math.acos(w_clamped))
