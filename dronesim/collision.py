"""Contact detection and impulse-based collision response between vehicles.

Each vehicle is a rigid body with a bounding sphere of radius r. For a contact
with unit normal n (from body i to body j) and contact-point offsets r_i, r_j:

    v_rel = (v_j + w_j x r_j) - (v_i + w_i x r_i)
    j_n   = -(1 + e) (v_rel . n) / (1/m_i + 1/m_j)                (normal impulse)
    j_t   = clamp( -(v_rel . t) / k_t , +- mu j_n )                (Coulomb friction)

The tangential impulse acts at the sphere surface, so it produces a torque and the
vehicles leave the contact spinning. Linear momentum is conserved exactly; kinetic
energy is conserved when e = 1 and mu = 0 and dissipated otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quad import Fleet


@dataclass(frozen=True)
class ContactParams:
    restitution: float = 0.3
    friction: float = 0.5
    damage_speed: float = 0.5   # m/s closing speed above which both vehicles are disabled


@dataclass(frozen=True)
class Contact:
    t: float
    i: int
    j: int
    closing_speed: float
    point: tuple
    disabling: bool


def _inv_inertia_world(R: np.ndarray, J: np.ndarray) -> np.ndarray:
    return (R / J) @ R.T


def resolve_collisions(
    fleet: Fleet,
    dist: np.ndarray,
    airborne: np.ndarray,
    t: float,
    cp: ContactParams,
) -> list[Contact]:
    """Detect overlapping bounding spheres and apply impulses in place.

    dist is the (N,N) centre-to-centre distance matrix (computed once per step by
    the caller, which also uses it for separation metrics).
    """
    P = fleet.params
    two_r = 2.0 * P.radius
    ok = airborne[:, None] & airborne[None, :]
    ii, jj = np.nonzero(np.triu((dist < two_r) & ok, k=1))
    if ii.size == 0:
        return []

    contacts: list[Contact] = []
    Rm = fleet.rot()
    J = P.J
    inv_m = 1.0 / P.mass
    for i, j in zip(ii.tolist(), jj.tolist()):
        d = fleet.p[j] - fleet.p[i]
        dn = float(np.linalg.norm(d))
        n = d / dn if dn > 1e-9 else np.array([1.0, 0.0, 0.0])

        # positional correction: remove penetration, split equally (equal masses)
        pen = two_r - dn
        fleet.p[i] -= 0.5 * pen * n
        fleet.p[j] += 0.5 * pen * n

        ri, rj = P.radius * n, -P.radius * n
        Ri, Rj = Rm[i], Rm[j]
        wi, wj = Ri @ fleet.w[i], Rj @ fleet.w[j]          # world-frame body rates
        v_rel = (fleet.v[j] + np.cross(wj, rj)) - (fleet.v[i] + np.cross(wi, ri))
        vn = float(v_rel @ n)
        if vn >= 0.0:      # already separating
            continue

        jn = -(1.0 + cp.restitution) * vn / (2.0 * inv_m)
        impulse = jn * n

        vt_vec = v_rel - vn * n
        vt = float(np.linalg.norm(vt_vec))
        Ii, Ij = _inv_inertia_world(Ri, J), _inv_inertia_world(Rj, J)
        if vt > 1e-9 and cp.friction > 0.0:
            tdir = vt_vec / vt
            k_t = (
                2.0 * inv_m
                + tdir @ np.cross(Ii @ np.cross(ri, tdir), ri)
                + tdir @ np.cross(Ij @ np.cross(rj, tdir), rj)
            )
            jt = max(-vt / k_t, -cp.friction * jn)
            impulse = impulse + jt * tdir

        # equal and opposite impulse: +impulse on j, -impulse on i
        fleet.v[i] -= impulse * inv_m
        fleet.v[j] += impulse * inv_m
        fleet.w[i] += Ri.T @ (Ii @ np.cross(ri, -impulse))
        fleet.w[j] += Rj.T @ (Ij @ np.cross(rj, impulse))

        contacts.append(
            Contact(
                t=t,
                i=i,
                j=j,
                closing_speed=-vn,
                point=tuple(fleet.p[i] + ri),
                disabling=(-vn) > cp.damage_speed,
            )
        )
    return contacts
