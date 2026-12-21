"""Vectorised 6-DOF quadrotor rigid-body dynamics.

All N vehicles are integrated at once. State arrays:

    p : (N, 3)  position, world frame, z up            [m]
    v : (N, 3)  velocity, world frame                  [m/s]
    q : (N, 4)  attitude quaternion [w, x, y, z], body -> world
    w : (N, 3)  angular velocity, body frame           [rad/s]
    f : (N, 4)  rotor thrusts (first-order motor lag)  [N]

Equations of motion (per vehicle):

    m v'  = -m g e3 + R(q) e3 * sum(f) - c_d v
    J w'  = tau(f) - w x (J w) - c_w w
    q'    = 1/2 q (x) [0, w]
    f'    = (f_cmd - f) / tau_m
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass(frozen=True)
class QuadParams:
    mass: float = 1.2            # kg
    arm: float = 0.18            # m, hub to rotor
    inertia: tuple = (0.011, 0.011, 0.021)  # kg m^2, principal (body) axes
    radius: float = 0.25         # m, bounding sphere used for contact
    f_max: float = 8.0           # N per rotor  (thrust-to-weight ~2.7)
    k_torque: float = 0.016      # m, rotor drag torque per unit thrust
    tau_motor: float = 0.03      # s, rotor thrust time constant
    c_drag: float = 0.25         # N s/m, linear translational drag
    c_rot_drag: float = 0.002    # N m s/rad, rotational drag

    @property
    def J(self) -> np.ndarray:
        return np.asarray(self.inertia, dtype=float)

    @property
    def allocation(self) -> np.ndarray:
        """4x4 matrix A with [T, tau_x, tau_y, tau_z] = A @ f  (X configuration).

        Rotor layout (body frame, x forward, y left):
            0: front-right (CCW)   1: rear-left (CCW)
            2: front-left  (CW)    3: rear-right (CW)
        """
        a = self.arm / np.sqrt(2.0)
        k = self.k_torque
        return np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-a, a, a, -a],
                [-a, a, -a, a],
                [k, k, -k, -k],
            ]
        )

    @property
    def hover_thrust(self) -> float:
        return self.mass * G / 4.0


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(N,4) unit quaternions [w,x,y,z] -> (N,3,3) rotation matrices (body->world)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cross product for (N,3) arrays (faster than np.cross for small N)."""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _quat_rate(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """q' = 1/2 q (x) [0, w] with w in the body frame."""
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    out = np.empty_like(q)
    out[:, 0] = -qx * wx - qy * wy - qz * wz
    out[:, 1] = qw * wx + qy * wz - qz * wy
    out[:, 2] = qw * wy - qx * wz + qz * wx
    out[:, 3] = qw * wz + qx * wy - qy * wx
    return 0.5 * out


class Fleet:
    """State container and integrator for N quadrotors."""

    def __init__(self, positions: np.ndarray, params: QuadParams | None = None):
        self.params = params or QuadParams()
        n = len(positions)
        self.n = n
        self.p = np.array(positions, dtype=float)
        self.v = np.zeros((n, 3))
        self.q = np.zeros((n, 4))
        self.q[:, 0] = 1.0
        self.w = np.zeros((n, 3))
        self.f = np.full((n, 4), self.params.hover_thrust)
        self._A = self.params.allocation
        self._J = self.params.J

    # ------------------------------------------------------------------ #
    def rot(self) -> np.ndarray:
        return quat_to_rot(self.q)

    def _deriv(self, v, q, w, f, f_cmd):
        P = self.params
        R = quat_to_rot(q)
        thrust = f.sum(axis=1)
        acc = (thrust[:, None] * R[:, :, 2] - P.c_drag * v) / P.mass
        acc[:, 2] -= G
        tau = f @ self._A[1:].T
        wdot = (tau - cross(w, w * self._J) - P.c_rot_drag * w) / self._J
        fdot = (f_cmd - f) / P.tau_motor
        return v, acc, _quat_rate(q, w), wdot, fdot

    def step(self, f_cmd: np.ndarray, dt: float) -> None:
        """Advance all vehicles by dt with RK4 (zero-order hold on f_cmd)."""
        p, v, q, w, f = self.p, self.v, self.q, self.w, self.f
        k1 = self._deriv(v, q, w, f, f_cmd)
        h = 0.5 * dt
        k2 = self._deriv(v + h * k1[1], q + h * k1[2], w + h * k1[3], f + h * k1[4], f_cmd)
        k3 = self._deriv(v + h * k2[1], q + h * k2[2], w + h * k2[3], f + h * k2[4], f_cmd)
        k4 = self._deriv(v + dt * k3[1], q + dt * k3[2], w + dt * k3[3], f + dt * k3[4], f_cmd)
        s = dt / 6.0
        self.p = p + s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        self.v = v + s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        q = q + s * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        self.q = q / np.linalg.norm(q, axis=1, keepdims=True)
        self.w = w + s * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        self.f = f + s * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4])

    # ------------------------------------------------------------------ #
    def kinetic_energy(self) -> np.ndarray:
        """Translational + rotational kinetic energy per vehicle [J]."""
        return 0.5 * self.params.mass * (self.v**2).sum(1) + 0.5 * (self._J * self.w**2).sum(1)
