"""Synthetic lumped-node systems for the FE-11 friction benchmarks.

All parameter values are **synthetic benchmark values**. None is a measured
outsole, foam or friction property. Each builder returns a
:class:`ContactBenchmarkSystem` plus the consistent initial data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from running_contact_validation.contact.friction_candidates import (
    ContactBenchmarkSystem,
)
from running_contact_validation.contact.ground_motion import GroundMotion


def piecewise_linear(times, values):
    """Driver ``x_d(t)`` and ``x_d'(t)`` for a piecewise-linear profile (constant after the end)."""
    T = np.asarray(times, dtype=float)
    P = np.asarray(values, dtype=float)
    V = np.append(np.diff(P) / np.diff(T), 0.0)

    def drv(t: float) -> tuple[float, float]:
        i = int(min(max(np.searchsorted(T, t, side="right") - 1, 0), T.size - 1))
        return P[i] + V[i] * (t - T[i]), V[i]

    return drv


def block_system(
    m: float,
    k: float,
    c: float,
    normal_load,
    driver=None,
    ground: GroundMotion | None = None,
    tangential_load=None,
) -> ContactBenchmarkSystem:
    """One node of mass ``m`` on the ground (2 dofs).

    * Optional spring ``k`` and dashpot ``c`` in ``x`` to a driver
      ``driver(t) -> (x_d, x_d')`` given in lab coordinates.
    * Downward normal load ``normal_load(t)`` [N]; a negative value pulls the
      block off the ground.
    * Optional prescribed tangential force ``tangential_load(t)`` [N].
    """
    ground = ground or GroundMotion.stationary()
    M = m * np.eye(2)
    K = np.diag([k, 0.0])
    C = np.diag([c, 0.0])

    def f_ext(t: float) -> np.ndarray:
        fx = 0.0
        if driver is not None:
            xd, vd = driver(t)
            fx += k * xd + c * vd
        if tangential_load is not None:
            fx += tangential_load(t)
        return np.array([fx, -normal_load(t)])

    return ContactBenchmarkSystem(
        mass=M,
        damping=C,
        stiffness=K,
        reference_positions=np.zeros(2),
        contact_nodes=np.array([0]),
        external_force=f_ext,
        ground=ground,
    )


def trapezoid_weights(n: int) -> np.ndarray:
    """Nodal weights (sum 1) of the P1 lumped integral on ``n`` equal intervals' nodes."""
    w = np.full(n, 1.0 / (n - 1))
    w[0] = w[-1] = 0.5 / (n - 1)
    return w


def bar_system(
    n_nodes: int,
    length: float,
    EA: float,
    mass: float,
    normal_total: float,
    pull,
    quasi_static: bool = True,
) -> tuple[ContactBenchmarkSystem, np.ndarray]:
    """Axial spring chain on the ground, pulled at its +x end by ``pull(t)`` [N].

    It carries a uniform downward normal load ``normal_total`` [N] distributed
    with trapezoid weights. The chain springs are ``k = EA (n - 1)/L`` (axial,
    x only) and the mass is lumped with the same weights. Returns the system
    and the nodal normal loads ``p`` [N].
    """
    n = 2 * n_nodes
    h = length / (n_nodes - 1)
    k = EA / h
    w = trapezoid_weights(n_nodes)
    p = normal_total * w
    K = np.zeros((n, n))
    for e in range(n_nodes - 1):
        a, b = 2 * e, 2 * (e + 1)
        K[a, a] += k
        K[b, b] += k
        K[a, b] -= k
        K[b, a] -= k
    M = np.diag(np.repeat(mass * w, 2)) if not quasi_static else np.zeros((n, n))
    X = np.zeros(n)
    X[0::2] = np.linspace(0.0, length, n_nodes)

    def f_ext(t: float) -> np.ndarray:
        f = np.zeros(n)
        f[1::2] = -p
        f[-2] = pull(t)
        return f

    sys_ = ContactBenchmarkSystem(
        mass=M,
        damping=np.zeros((n, n)),
        stiffness=K,
        reference_positions=X,
        contact_nodes=np.arange(n_nodes),
        external_force=f_ext,
        ground=GroundMotion.stationary(),
    )
    return sys_, p


@dataclass(frozen=True)
class SoleParameters:
    """Synthetic elastic-foundation sole (benchmark values only)."""

    length: float = 0.25  # m
    mass: float = 0.2  # kg, lumped on the outsole nodes
    k_normal: float = 2.0e5  # N/m, total foundation normal stiffness
    k_shear: float = 6.0e4  # N/m, total foundation shear stiffness
    c_normal: float = 60.0  # N s/m, total
    c_shear: float = 20.0  # N s/m, total
    EA: float = 2.0e4  # N, outsole axial chain
    tau_axial: float = 2.0e-4  # s, Kelvin-Voigt time of the chain (c_a = tau k_a)
    stance: float = 0.2  # s
    clearance: float = 1.0e-3  # m, lowest-point clearance at t = 0 (approx.)
    depth: float = 9.0e-3  # m, peak downward travel of the attachment
    U0: float = 0.4  # m/s, horizontal attachment speed at touchdown
    phi0: float = 0.12  # rad, initial toe-up angle
    origin_height: float = 0.03  # m, attachment origin above the outsole
    rounding: float = 0.02  # smoothing of |sin phi| in the lowest-point lift


def sole_system(
    n_nodes: int, par: SoleParameters | None = None, ground: GroundMotion | None = None
):
    """Outsole node chain on an elastic foundation driven by a rigid attachment.

    Outsole nodes ``X_i = (x_i, 0)`` are joined by axial Kelvin-Voigt elements
    (stiffness ``EA/h``, damping ``tau_axial EA/h``; nonzero viscosity as in
    Section 29). Each
    node is tied to its attachment point ``x_A,i(t) = r(t) + R(phi(t))(X_i - X_O)``
    by springs ``diag(k_s, k_n) w_i`` and dashpots ``diag(c_s, c_n) w_i``. The
    attachment pose is in lab coordinates:

        phi(t) = phi0 cos(pi t/T)
        r(t)   = X_O + (U0 T/pi sin(pi t/T),
                        clearance - H + l(phi) - depth sin(pi t/T))
        l(phi) = H cos(phi) + (L/2) sqrt(sin(phi)^2 + delta^2)

    Here ``l`` is a smooth upper bound of the rigid lift ``H cos(phi) +
    (L/2)|sin(phi)|``, with ``H = origin_height`` and ``delta = rounding``. It
    keeps the lowest outsole point near ``clearance - depth sin(pi t/T)`` (and
    open at ``t = 0``) without a velocity kink at ``phi = 0``.

    The shoe touches down heel first with forward speed ``U0``, rolls to the
    toe, and lifts off with backward speed ``-U0`` at ``t = T``. A treadmill
    ``ground`` adds ``v_g t`` to ``r(t)``. Returns
    ``(system, u0, v0, attachment)`` with the stress-free rigid initial
    placement.
    """
    par = par or SoleParameters()
    ground = ground or GroundMotion.stationary()
    vg = np.asarray(ground.velocity)
    n = 2 * n_nodes
    w = trapezoid_weights(n_nodes)
    xs = np.linspace(0.0, par.length, n_nodes)
    X = np.zeros(n)
    X[0::2] = xs
    XO = np.array([0.5 * par.length, par.origin_height])
    h = par.length / (n_nodes - 1)
    ka = par.EA / h
    K = np.zeros((n, n))
    C = np.zeros((n, n))
    for e in range(n_nodes - 1):
        a, b = 2 * e, 2 * (e + 1)
        for mat, val in ((K, ka), (C, par.tau_axial * ka)):
            mat[a, a] += val
            mat[b, b] += val
            mat[a, b] -= val
            mat[b, a] -= val
    KA = np.zeros(n)
    CA = np.zeros(n)
    KA[0::2], KA[1::2] = par.k_shear * w, par.k_normal * w
    CA[0::2], CA[1::2] = par.c_shear * w, par.c_normal * w
    K += np.diag(KA)
    C += np.diag(CA)
    M = np.diag(np.repeat(par.mass * w, 2))
    T, pi = par.stance, math.pi
    D = X.reshape(-1, 2) - XO

    def attachment(t: float):
        s, c_ = math.sin(pi * t / T), math.cos(pi * t / T)
        phi = par.phi0 * c_
        phid = -par.phi0 * pi / T * s
        H, half, dl = par.origin_height, 0.5 * par.length, par.rounding
        sq = math.sqrt(math.sin(phi) ** 2 + dl * dl)
        lift = H * math.cos(phi) + half * sq
        liftd = phid * (-H * math.sin(phi) + half * math.sin(phi) * math.cos(phi) / sq)
        r = (
            XO
            + np.array([par.U0 * T / pi * s, par.clearance - H + lift - par.depth * s])
            + vg * t
        )
        rd = np.array([par.U0 * c_, liftd - par.depth * pi / T * c_]) + vg
        R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        xa = r + D @ R.T
        rel = xa - r
        va = rd + phid * np.column_stack([-rel[:, 1], rel[:, 0]])
        return xa.reshape(-1), va.reshape(-1), r, phi

    def f_ext(t: float) -> np.ndarray:
        xa, va, _, _ = attachment(t)
        return KA * (xa - X) + CA * va

    sys_ = ContactBenchmarkSystem(
        mass=M,
        damping=C,
        stiffness=K,
        reference_positions=X,
        contact_nodes=np.arange(n_nodes),
        external_force=f_ext,
        ground=ground,
    )
    xa0, va0, _, _ = attachment(0.0)
    return sys_, xa0 - X, va0, attachment
