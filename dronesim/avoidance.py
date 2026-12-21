"""Decentralised collision-avoidance policies.

Every policy maps a preferred velocity (straight at the goal) to a commanded
velocity, using only what each vehicle can sense: noisy position and velocity of
neighbours inside its sensing range. No vehicle knows another's goal.

    none             - fly straight at the goal (baseline)
    potential_field  - artificial potential field: repulsion from close neighbours
    rvo              - sampling-based Reciprocal Velocity Obstacles
                       (van den Berg, Lin & Manocha, ICRA 2008), extended to 3-D
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AvoidanceParams:
    v_max: float = 5.0            # m/s, cruise speed limit
    sense_range: float = 15.0     # m
    sigma_pos: float = 0.05       # m, 1-sigma neighbour position noise
    sigma_vel: float = 0.05       # m/s, 1-sigma neighbour velocity noise
    # potential field
    apf_gain: float = 15.0
    apf_influence: float = 3.0    # m, surface-to-surface distance where repulsion starts
    # RVO
    rvo_margin: float = 0.9       # m, added to the combined radius (covers velocity-tracking lag)
    rvo_horizon: float = 6.0      # s, ignore conflicts further out than this
    rvo_weight: float = 6.0       # m, trade-off: time-to-collision vs deviation
    rvo_dirs: int = 64            # sampled directions (Fibonacci sphere)
    rvo_speeds: tuple = (0.35, 0.7, 1.0)


@dataclass
class Sensed:
    """What each vehicle perceives. rel[i, j] is neighbour j as seen by vehicle i."""

    rel: np.ndarray      # (N,N,3) measured relative position p_j - p_i
    vel: np.ndarray      # (N,N,3) measured neighbour velocity
    visible: np.ndarray  # (N,N) bool, j is airborne, in range, and j != i
    powered: np.ndarray  # (N,) bool, j is under control (can be expected to cooperate)


def sense(p, v, airborne, powered, ap: AvoidanceParams, rng: np.random.Generator) -> Sensed:
    n = len(p)
    rel = p[None, :, :] - p[:, None, :]
    dist = np.linalg.norm(rel, axis=2)
    visible = (dist < ap.sense_range) & airborne[None, :] & ~np.eye(n, dtype=bool)
    rel = rel + rng.normal(0.0, ap.sigma_pos, rel.shape)
    vel = v[None, :, :] + rng.normal(0.0, ap.sigma_vel, rel.shape)
    return Sensed(rel=rel, vel=vel, visible=visible, powered=powered)


def _cap(vec: np.ndarray, vmax: float) -> np.ndarray:
    speed = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec * np.minimum(1.0, vmax / np.maximum(speed, 1e-9))


# ---------------------------------------------------------------------- #
def none(v_pref, v, s: Sensed, radius: float, ap: AvoidanceParams) -> np.ndarray:
    return v_pref.copy()


def potential_field(v_pref, v, s: Sensed, radius: float, ap: AvoidanceParams) -> np.ndarray:
    """Khatib-style repulsion: grad of 1/2 k (1/d - 1/d0)^2 for surface distance d < d0."""
    dist = np.linalg.norm(s.rel, axis=2)
    d = np.maximum(dist - 2.0 * radius, 0.05)
    mag = ap.apf_gain * (1.0 / d - 1.0 / ap.apf_influence) / d**2
    mag = np.where(s.visible & (d < ap.apf_influence), mag, 0.0)
    away = -s.rel / np.maximum(dist, 1e-9)[:, :, None]
    return _cap(v_pref + (mag[:, :, None] * away).sum(axis=1), ap.v_max)


def _fibonacci_sphere(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(1.0 - z * z)
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def rvo(v_pref, v, s: Sensed, radius: float, ap: AvoidanceParams) -> np.ndarray:
    """Pick, per vehicle, the sampled velocity minimising

        cost(v') = w / t_c(v') + |v' - v_pref|

    where t_c is the earliest predicted collision time if this vehicle flies v'.
    Against a powered neighbour the prediction uses the reciprocal relative
    velocity 2v' - v_i - v_j (each vehicle takes half the avoidance effort);
    against an unpowered (falling) one it uses v' - v_j.
    """
    n = len(v)
    dirs = _fibonacci_sphere(ap.rvo_dirs)
    base = np.concatenate([dirs * (f * ap.v_max) for f in ap.rvo_speeds])
    cand = np.concatenate(
        [np.broadcast_to(base, (n,) + base.shape), v_pref[:, None], v[:, None], np.zeros((n, 1, 3))],
        axis=1,
    )  # (N,K,3)

    recip = s.powered.astype(float)[None, None, :, None]                      # (1,1,N,1)
    u = cand[:, :, None, :] - s.vel[:, None, :, :] + recip * (cand[:, :, None, :] - v[:, None, None, :])

    R = 2.0 * radius + ap.rvo_margin
    d = s.rel[:, None, :, :]                                                  # (N,1,N,3)
    a = (u * u).sum(-1)
    b = (d * u).sum(-1)
    c = (s.rel * s.rel).sum(-1)[:, None, :] - R * R                           # (N,1,N)
    disc = b * b - a * c
    closing = b > 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        tc = (b - np.sqrt(np.maximum(disc, 0.0))) / np.maximum(a, 1e-12)
    tc = np.where(closing & (disc > 0.0) & (c > 0.0), tc, np.inf)
    tc = np.where(closing & (c <= 0.0), 0.05, tc)        # already inside the buffer and closing
    tc = np.where(s.visible[:, None, :], tc, np.inf)
    tc_min = tc.min(axis=2)                                                   # (N,K)

    penalty = np.where(tc_min < ap.rvo_horizon, ap.rvo_weight / np.maximum(tc_min, 0.05), 0.0)
    cost = penalty + np.linalg.norm(cand - v_pref[:, None, :], axis=2)
    best = cost.argmin(axis=1)
    return cand[np.arange(n), best]


POLICIES = {"none": none, "potential_field": potential_field, "rvo": rvo}
LABELS = {"none": "No avoidance", "potential_field": "Potential field", "rvo": "Reciprocal velocity obstacles"}
