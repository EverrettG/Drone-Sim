"""Simulation loop, event handling, logging and metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import avoidance as av
from .collision import Contact, ContactParams, resolve_collisions
from .control import Gains, velocity_controller
from .quad import Fleet, QuadParams


@dataclass(frozen=True)
class SimConfig:
    policy: str = "rvo"
    dt: float = 0.005              # s, physics step (200 Hz)
    avoid_dt: float = 0.05         # s, avoidance / guidance update (20 Hz)
    log_dt: float = 0.04           # s, logging (25 Hz)
    t_max: float = 30.0            # s
    kp_goal: float = 1.0           # 1/s, goal-seeking gain
    goal_tol: float = 0.4          # m
    near_miss: float = 0.75        # m, centre distance counted as a near miss
    min_altitude: float = 1.5      # m, guidance floor
    seed: int = 0
    quad: QuadParams = field(default_factory=QuadParams)
    gains: Gains = field(default_factory=Gains)
    contact: ContactParams = field(default_factory=ContactParams)
    avoid: av.AvoidanceParams = field(default_factory=av.AvoidanceParams)


@dataclass
class Result:
    config: SimConfig
    starts: np.ndarray
    goals: np.ndarray
    t: np.ndarray               # (T,)
    p: np.ndarray               # (T,N,3)
    q: np.ndarray               # (T,N,4)
    powered: np.ndarray         # (T,N) bool
    min_sep: np.ndarray         # (T,) closest airborne pair at each log sample
    contacts: list[Contact]
    metrics: dict


def run(starts: np.ndarray, goals: np.ndarray, cfg: SimConfig) -> Result:
    rng = np.random.default_rng(cfg.seed)
    fleet = Fleet(starts, cfg.quad)
    n = fleet.n
    policy = av.POLICIES[cfg.policy]
    radius = cfg.quad.radius

    powered = np.ones(n, dtype=bool)        # under control
    airborne = np.ones(n, dtype=bool)       # not on the ground
    arrived_at = np.full(n, np.nan)
    path_len = np.zeros(n)
    v_cmd = np.zeros((n, 3))

    contacts: list[Contact] = []
    hit_pairs: set[tuple[int, int]] = set()
    near_pairs: set[tuple[int, int]] = set()
    global_min_sep = np.inf
    eye = np.eye(n, dtype=bool)

    avoid_every = max(1, round(cfg.avoid_dt / cfg.dt))
    log_every = max(1, round(cfg.log_dt / cfg.dt))
    n_steps = int(round(cfg.t_max / cfg.dt))
    log_t, log_p, log_q, log_pow, log_sep = [], [], [], [], []

    def log(t, sep):
        log_t.append(t)
        log_p.append(fleet.p.copy())
        log_q.append(fleet.q.copy())
        log_pow.append(powered.copy())
        log_sep.append(sep)

    step_sep = np.inf
    for k in range(n_steps + 1):
        t = k * cfg.dt

        # ---- guidance + avoidance (20 Hz) --------------------------------
        if k % avoid_every == 0:
            to_goal = goals - fleet.p
            dist_goal = np.linalg.norm(to_goal, axis=1, keepdims=True)
            v_pref = to_goal * np.minimum(cfg.kp_goal, cfg.avoid.v_max / np.maximum(dist_goal, 1e-9))
            sensed = av.sense(fleet.p, fleet.v, airborne, powered, cfg.avoid, rng)
            v_cmd = policy(v_pref, fleet.v, sensed, radius, cfg.avoid)
            low = fleet.p[:, 2] < cfg.min_altitude
            v_cmd[low, 2] = np.maximum(v_cmd[low, 2], 0.5)

            newly = powered & np.isnan(arrived_at) & (dist_goal[:, 0] < cfg.goal_tol)
            arrived_at[newly] = t

        if k % log_every == 0:
            log(t, step_sep)

        # ---- termination --------------------------------------------------
        if not (powered & np.isnan(arrived_at)).any() and not (airborne & ~powered).any():
            if k % log_every != 0:
                log(t, step_sep)
            break
        if k == n_steps:
            break

        # ---- flight control (200 Hz) + rigid-body integration ---------------
        f_cmd = velocity_controller(fleet, v_cmd, cfg.gains)
        f_cmd[~powered] = 0.0
        p_prev = fleet.p.copy()
        fleet.step(f_cmd, cfg.dt)
        grounded = ~airborne
        if grounded.any():
            fleet.p[grounded] = p_prev[grounded]
            fleet.v[grounded] = 0.0
            fleet.w[grounded] = 0.0
        en_route = powered & np.isnan(arrived_at)
        path_len[en_route] += np.linalg.norm(fleet.p[en_route] - p_prev[en_route], axis=1)

        # ---- separation metrics + contact resolution -------------------------
        diff = fleet.p[:, None, :] - fleet.p[None, :, :]
        dist = np.sqrt((diff * diff).sum(-1))
        pair_ok = airborne[:, None] & airborne[None, :] & ~eye
        step_sep = dist[pair_ok].min() if pair_ok.any() else np.inf
        global_min_sep = min(global_min_sep, step_sep)
        if step_sep < cfg.near_miss:
            for i, j in zip(*np.nonzero(np.triu((dist < cfg.near_miss) & pair_ok, k=1))):
                near_pairs.add((int(i), int(j)))
            for c in resolve_collisions(fleet, dist, airborne, t + cfg.dt, cfg.contact):
                if (c.i, c.j) not in hit_pairs:
                    hit_pairs.add((c.i, c.j))
                    contacts.append(c)
                if c.disabling:
                    powered[[c.i, c.j]] = False

        # ---- ground impact -----------------------------------------------------
        down = airborne & (fleet.p[:, 2] <= radius)
        if down.any():
            fleet.p[down, 2] = radius
            airborne[down] = False
            powered[down] = False

    lost = ~powered
    done = ~np.isnan(arrived_at) & powered
    straight = np.linalg.norm(goals - starts, axis=1)
    metrics = {
        "policy": cfg.policy,
        "n": n,
        "seed": cfg.seed,
        "collisions": len(hit_pairs),
        "drones_lost": int(lost.sum()),
        "loss_rate": float(lost.mean()),
        "near_misses": len(near_pairs - hit_pairs),
        "min_separation": float(global_min_sep),
        "arrived": int(done.sum()),
        "arrival_rate": float(done.mean()),
        "mean_arrival_time": float(np.mean(arrived_at[done])) if done.any() else float("nan"),
        "path_ratio": float(np.mean(path_len[done] / straight[done])) if done.any() else float("nan"),
        "sim_time": float(log_t[-1]),
    }
    return Result(
        config=cfg,
        starts=np.asarray(starts, dtype=float),
        goals=np.asarray(goals, dtype=float),
        t=np.array(log_t),
        p=np.array(log_p),
        q=np.array(log_q),
        powered=np.array(log_pow),
        min_sep=np.array(log_sep),
        contacts=contacts,
        metrics=metrics,
    )
