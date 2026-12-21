"""Physics and behaviour checks. Run with:  python -m pytest -q"""
import numpy as np
import pytest

from dronesim import ContactParams, Fleet, Gains, QuadParams, SimConfig, run, scenarios
from dronesim.collision import resolve_collisions
from dronesim.control import velocity_controller
from dronesim.quad import G, quat_to_rot

DT = 0.005


def _fly(fleet, v_cmd, seconds):
    for _ in range(int(seconds / DT)):
        fleet.step(velocity_controller(fleet, v_cmd, Gains()), DT)


# ----------------------------------------------------------------- dynamics
def test_free_fall_matches_closed_form():
    fleet = Fleet(np.array([[0.0, 0.0, 100.0]]), QuadParams(c_drag=0.0))
    fleet.f[:] = 0.0
    t = 2.0
    for _ in range(int(t / DT)):
        fleet.step(np.zeros((1, 4)), DT)
    assert fleet.p[0, 2] == pytest.approx(100.0 - 0.5 * G * t**2, abs=1e-9)
    assert fleet.v[0, 2] == pytest.approx(-G * t, abs=1e-9)


def test_torque_free_rotation_conserves_energy_and_momentum():
    """Tumbling body with no thrust or drag: |L| and rotational KE are invariants."""
    P = QuadParams(c_drag=0.0, c_rot_drag=0.0)
    fleet = Fleet(np.array([[0.0, 0.0, 500.0]]), P)
    fleet.f[:] = 0.0
    fleet.w[:] = [3.0, -2.0, 1.5]
    L0 = quat_to_rot(fleet.q)[0] @ (P.J * fleet.w[0])
    E0 = 0.5 * (P.J * fleet.w[0] ** 2).sum()
    for _ in range(int(3.0 / DT)):
        fleet.step(np.zeros((1, 4)), DT)
    L1 = quat_to_rot(fleet.q)[0] @ (P.J * fleet.w[0])
    E1 = 0.5 * (P.J * fleet.w[0] ** 2).sum()
    assert np.allclose(L1, L0, atol=1e-7)
    assert E1 == pytest.approx(E0, rel=1e-7)
    assert np.linalg.norm(fleet.q[0]) == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------ control
def test_hover_holds_position():
    fleet = Fleet(np.array([[1.0, -2.0, 10.0]]))
    _fly(fleet, np.zeros((1, 3)), 3.0)
    assert np.allclose(fleet.p[0], [1.0, -2.0, 10.0], atol=1e-6)
    assert np.allclose(fleet.f[0], fleet.params.hover_thrust, atol=1e-6)


def test_velocity_step_is_tracked():
    fleet = Fleet(np.array([[0.0, 0.0, 10.0]]))
    v_cmd = np.array([[3.0, -2.0, 1.0]])
    _fly(fleet, v_cmd, 4.0)
    assert np.allclose(fleet.v[0], v_cmd[0], atol=0.03)
    assert np.allclose(fleet.w[0], 0.0, atol=1e-3)


def test_recovers_from_large_attitude_upset():
    fleet = Fleet(np.array([[0.0, 0.0, 30.0]]))
    half = np.deg2rad(120.0) / 2
    fleet.q[0] = [np.cos(half), np.sin(half), 0.0, 0.0]   # rolled 120 deg
    _fly(fleet, np.zeros((1, 3)), 5.0)
    assert quat_to_rot(fleet.q)[0, 2, 2] > 0.999          # upright again
    assert np.linalg.norm(fleet.v[0]) < 0.05


# ---------------------------------------------------------------- collisions
def _pair(rng, P):
    fleet = Fleet(np.array([[0.0, 0.0, 10.0], [0.45, 0.05, 10.02]]), P)   # overlapping
    fleet.v[:] = [[2.0, 0.3, -0.2], [-1.5, -0.4, 0.1]]
    fleet.w[:] = rng.normal(0.0, 2.0, (2, 3))
    q = rng.normal(size=(2, 4))
    fleet.q[:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return fleet


def _momenta(fleet):
    P = fleet.params
    R = quat_to_rot(fleet.q)
    lin = P.mass * fleet.v.sum(0)
    ang = sum(P.mass * np.cross(fleet.p[i], fleet.v[i]) + R[i] @ (P.J * fleet.w[i]) for i in range(2))
    return lin, ang


def _collide(fleet, cp):
    dist = np.linalg.norm(fleet.p[:, None] - fleet.p[None], axis=2)
    return resolve_collisions(fleet, dist, np.ones(2, bool), 0.0, cp)


@pytest.mark.parametrize("seed", range(5))
def test_collision_conserves_linear_and_angular_momentum(seed):
    fleet = _pair(np.random.default_rng(seed), QuadParams())
    _collide(fleet, ContactParams(restitution=0.0, friction=0.0))   # positional correction only
    fleet.v[:] = [[2.0, 0.3, -0.2], [-1.5, -0.4, 0.1]]
    lin0, ang0 = _momenta(fleet)
    fleet.p[1] -= 1e-6 * (fleet.p[1] - fleet.p[0])                  # re-establish contact
    contacts = _collide(fleet, ContactParams())
    lin1, ang1 = _momenta(fleet)
    assert len(contacts) == 1
    assert np.allclose(lin1, lin0, atol=1e-12)
    assert np.allclose(ang1, ang0, atol=1e-5)


def test_elastic_frictionless_collision_conserves_energy():
    fleet = _pair(np.random.default_rng(0), QuadParams())
    e0 = fleet.kinetic_energy().sum()
    _collide(fleet, ContactParams(restitution=1.0, friction=0.0))
    assert fleet.kinetic_energy().sum() == pytest.approx(e0, rel=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_inelastic_collision_dissipates_energy(seed):
    fleet = _pair(np.random.default_rng(seed), QuadParams())
    e0 = fleet.kinetic_energy().sum()
    _collide(fleet, ContactParams(restitution=0.3, friction=0.5))
    assert fleet.kinetic_energy().sum() < e0


def test_restitution_sets_rebound_speed():
    fleet = Fleet(np.array([[0.0, 0.0, 10.0], [0.49, 0.0, 10.0]]))
    fleet.v[:] = [[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
    c = _collide(fleet, ContactParams(restitution=0.4, friction=0.0))[0]
    assert c.closing_speed == pytest.approx(3.0)
    assert fleet.v[1, 0] - fleet.v[0, 0] == pytest.approx(0.4 * 3.0)


# ------------------------------------------------------------------ end to end
def test_head_on_without_avoidance_collides_and_both_fall():
    s, g = scenarios.antipodal(2)
    m = run(s, g, SimConfig(policy="none")).metrics
    assert m["collisions"] == 1 and m["drones_lost"] == 2


def test_rvo_resolves_head_on():
    s, g = scenarios.antipodal(2)
    m = run(s, g, SimConfig(policy="rvo")).metrics
    assert m["collisions"] == 0 and m["arrived"] == 2
    assert m["min_separation"] > 2 * QuadParams().radius


def test_potential_field_fails_perfect_head_on():
    """Known limitation, kept as a regression: in an exactly head-on encounter the
    repulsion is collinear with the closing velocity, so there is no sideways
    escape and the pair cannot both get through."""
    s, g = scenarios.antipodal(2)
    m = run(s, g, SimConfig(policy="potential_field")).metrics
    assert m["arrived"] < 2


def test_rvo_clears_eight_way_swap():
    s, g = scenarios.antipodal(8)
    m = run(s, g, SimConfig(policy="rvo", seed=1)).metrics
    assert m["drones_lost"] == 0 and m["arrived"] == 8


def test_runs_are_reproducible():
    s, g = scenarios.random_transit(6, np.random.default_rng(3))
    a = run(s, g, SimConfig(policy="rvo", seed=7))
    b = run(s, g, SimConfig(policy="rvo", seed=7))
    assert np.array_equal(a.p, b.p) and a.metrics == b.metrics
