"""Cascaded flight controller: velocity loop -> geometric attitude loop on SO(3) -> mixer.

The attitude loop follows Lee, Leok & McClamroch, "Geometric tracking control of a
quadrotor UAV on SE(3)" (CDC 2010), with desired body rate set to zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quad import G, Fleet, cross


@dataclass(frozen=True)
class Gains:
    kv: float = 4.0                      # 1/s, velocity loop
    a_lat_max: float = 6.0               # m/s^2 (tilt limit ~31 deg)
    a_vert_max: float = 5.0              # m/s^2
    kR: tuple = (3.5, 3.5, 1.5)          # N m / rad
    kw: tuple = (0.32, 0.32, 0.20)       # N m s / rad


def velocity_controller(fleet: Fleet, v_cmd: np.ndarray, gains: Gains) -> np.ndarray:
    """Return rotor thrust commands (N,4) that track the velocity command (N,3)."""
    P = fleet.params
    R = fleet.rot()

    # --- outer loop: velocity error -> desired acceleration (saturated) ---
    a_des = gains.kv * (v_cmd - fleet.v)
    lat = np.linalg.norm(a_des[:, :2], axis=1)
    scale = np.minimum(1.0, gains.a_lat_max / np.maximum(lat, 1e-9))
    a_des[:, :2] *= scale[:, None]
    a_des[:, 2] = np.clip(a_des[:, 2], -gains.a_vert_max, gains.a_vert_max)

    force = P.mass * a_des + P.c_drag * fleet.v      # drag feed-forward
    force[:, 2] += P.mass * G

    # --- collective thrust: project desired force on current body z ---
    b3 = R[:, :, 2]
    thrust = np.maximum((force * b3).sum(1), 0.0)

    # --- desired attitude: body z along force, zero yaw ---
    b3d = force / np.linalg.norm(force, axis=1, keepdims=True)
    b1c = np.zeros_like(b3d)
    b1c[:, 0] = 1.0
    b2d = cross(b3d, b1c)
    b2d /= np.linalg.norm(b2d, axis=1, keepdims=True)
    b1d = cross(b2d, b3d)
    Rd = np.stack([b1d, b2d, b3d], axis=2)

    # --- attitude error on SO(3):  e_R = 1/2 vee(Rd^T R - R^T Rd) ---
    E = np.einsum("nji,njk->nik", Rd, R)
    E = E - np.transpose(E, (0, 2, 1))
    e_R = 0.5 * np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], axis=1)

    J = P.J
    tau = -np.asarray(gains.kR) * e_R - np.asarray(gains.kw) * fleet.w + cross(fleet.w, fleet.w * J)

    # --- mixer: wrench -> rotor thrusts, with actuator saturation ---
    wrench = np.concatenate([thrust[:, None], tau], axis=1)
    f_cmd = wrench @ np.linalg.inv(P.allocation).T
    return np.clip(f_cmd, 0.0, P.f_max)
