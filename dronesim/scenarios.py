"""Start/goal generators. Each returns (starts, goals) as (N,3) arrays."""
from __future__ import annotations

import numpy as np


def antipodal(n: int, radius: float = 12.0, altitude: float = 10.0, rng=None, jitter: float = 0.0):
    """N vehicles on a circle, each sent to the diametrically opposite point.

    The standard stress test for multi-agent avoidance: every straight-line path
    passes through the centre at the same time.
    """
    ang = 2.0 * np.pi * np.arange(n) / n
    starts = np.stack([radius * np.cos(ang), radius * np.sin(ang), np.full(n, altitude)], axis=1)
    if rng is not None and jitter > 0.0:
        starts = starts + rng.normal(0.0, jitter, starts.shape)
    goals = starts.copy()
    goals[:, :2] *= -1.0
    return starts, goals


def random_transit(n: int, rng: np.random.Generator, box=(20.0, 20.0, 6.0), altitude: float = 10.0,
                   min_sep: float = 2.0, min_trip: float = 10.0):
    """Random start and goal for each vehicle inside a fixed box.

    The box does not grow with n, so traffic density rises with fleet size.
    Starts are mutually separated by min_sep, as are goals.
    """
    box = np.asarray(box)
    centre = np.array([0.0, 0.0, altitude])

    def sample(existing):
        for _ in range(10_000):
            x = centre + (rng.random(3) - 0.5) * box
            if all(np.linalg.norm(x - e) >= min_sep for e in existing):
                return x
        raise RuntimeError("could not place vehicles; box too small for this fleet")

    starts, goals = [], []
    for _ in range(n):
        s = sample(starts)
        for _ in range(10_000):
            g = sample(goals)
            if np.linalg.norm(g - s) >= min_trip:
                break
        starts.append(s)
        goals.append(g)
    return np.array(starts), np.array(goals)


def crossing(n: int, spacing: float = 2.5, half_length: float = 14.0, altitude: float = 10.0):
    """Two perpendicular streams that meet at the origin at the same time."""
    n_a = (n + 1) // 2
    n_b = n - n_a
    off_a = (np.arange(n_a) - (n_a - 1) / 2) * spacing
    off_b = (np.arange(n_b) - (n_b - 1) / 2) * spacing
    starts = np.concatenate([
        np.stack([np.full(n_a, -half_length), off_a, np.full(n_a, altitude)], axis=1),
        np.stack([off_b, np.full(n_b, -half_length), np.full(n_b, altitude)], axis=1),
    ])
    goals = starts.copy()
    goals[:n_a, 0] *= -1.0
    goals[n_a:, 1] *= -1.0
    return starts, goals
