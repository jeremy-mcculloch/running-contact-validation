"""FE-11: Coulomb friction in the end-to-end shoe FE backend (requires FEniCSx).

Verifies the approved Coulomb law (spec Section 32) in
:class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend`. The
issue #39 acceptance criteria covered here:

* **Frictionless limit.** ``friction=None``, ``FrictionLaw.frictionless()``
  and ``coulomb(0)`` reproduce the FE-10 outputs bitwise.
* **Gross sliding.** Under a prescribed normal compression and steady
  sliding, every active node slips with ``f_x = -mu f_y`` and the total
  satisfies ``F_x = -mu F_y`` (closed form).
* **Exact stick.** A sub-threshold shear keeps every contact node at its
  belt-material position; the traction lies strictly inside the cone.
* **Traction law.** Friction opposes slip; the alpha-level nodal reactions
  satisfy ``|f_x| <= mu f_y``; the cumulative frictional dissipation is
  nonnegative and nondecreasing.
* **Action-reaction and momentum.** Linear and angular momentum balances and
  ground/shoe wrenches are checked with friction acting.
* **Frame consistency.** Moving-belt and stationary-ground results agree
  (Section 27 transformations).
* **Refinement.** Tangential, normal and angular impulses converge under dt
  and mesh refinement on the representative heel strike.

Predeclared tolerances (not tuned after the fact): those of
``test_shoe_fe_model.py`` for momentum; the cone to ``1e-9`` relative; and
the Section 32 reporting tolerance for the tangential impulse, about 1 % of
the gross tangential impulse.

All parameters, including ``mu``, are SYNTHETIC benchmark values. Units: m,
s, kg, N, N m, J.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from shoe_fe_problems import (
    SHOE,
    SHOE_NO_PLATE,
    _motion,
    compression_motion,
    demo_case,
    run,
)

from running_contact_validation.contact.friction_candidates import FrictionLaw
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.dynamics.fe_backend import ShoeFEBackend
from running_contact_validation.dynamics.ground_wrench import nodal_wrench
from running_contact_validation.dynamics.shoe_interface import AttachmentMotion
from running_contact_validation.dynamics.synthetic_shoe import (
    illustrative_definition,
)

MU = 0.6  # synthetic
LIN_TOL = 1e-9
ANG_TOL = 1e-3


class RecordingBackend(ShoeFEBackend):
    """Records the alpha-level nodal reactions and stick/slip/open status per step."""

    def initialize(self, definition, attachment):
        self.raw, self.status = [], []
        return super().initialize(definition, attachment)

    def step(self, t_start, attachment):
        res = super().step(t_start, attachment)
        if res.converged:
            self.raw.append(np.array(res.raw_contact_reaction))
            self.status.append(self.contact_status())
        return res


def impulses(r):
    h = r.step_end - r.step_start
    return {
        "Ix": float(np.sum(r.ground_force[:, 0] * h)),
        "gross": float(np.sum(np.abs(r.ground_force[:, 0]) * h)),
        "Iy": float(np.sum(r.ground_force[:, 1] * h)),
        "MO": float(np.sum(r.ground_moment_origin * h)),
        "MA": float(np.sum(r.ground_moment_attachment * h)),
    }


def shear_after_compression(
    *,
    depth: float,
    displacement: float | None,
    speed: float | None,
    dt: float,
    duration: float = 0.03,
) -> AttachmentMotion:
    """Quasi-static compression (no plate), then a smooth horizontal shear phase.

    The shear is either a smoothstep displacement ``displacement`` over 0.02 s
    followed by a hold, or a smooth start to steady sliding at ``speed``.
    """
    c = compression_motion(
        SHOE_NO_PLATE,
        phi=0.0,
        clearance=5e-4,
        depth=depth,
        ramp=0.05,
        hold=0.01,
        dt=dt,
    )
    T0, Tr, T1 = float(c.time[-1]), 0.02, duration
    n = round((Tr + T1) / dt)
    t = T0 + dt * np.arange(1, n + 1)
    tau = np.clip((t - T0) / Tr, 0.0, 1.0)
    S = tau**3 * (10 - 15 * tau + 6 * tau**2)
    dS = 30 * tau**2 * (1 - tau) ** 2 / Tr
    ddS = 60 * tau * (1 - tau) * (1 - 2 * tau) / Tr**2
    if speed is None:
        x, v, a = displacement * S, displacement * dS, displacement * ddS
    else:
        intS = tau**4 * (2.5 - 3.0 * tau + tau**2)  # int_0^tau S
        x = speed * Tr * intS + speed * np.maximum(t - T0 - Tr, 0.0)
        v, a = speed * S, speed * dS
    a = np.where(tau >= 1.0, 0.0, a)
    y = c.position[-1, 1]
    z = np.zeros_like(t)
    return _motion(
        np.concatenate([c.time, t]),
        np.vstack([c.position, np.column_stack([x, np.full_like(t, y)])]),
        np.vstack([c.velocity, np.column_stack([v, z])]),
        np.vstack([c.acceleration, np.column_stack([a, z])]),
        np.zeros(c.time.size + t.size),
        np.zeros(c.time.size + t.size),
        np.zeros(c.time.size + t.size),
    )


# --------------------------------------------------------------------------
# Frictionless limit (regression to FE-10)
# --------------------------------------------------------------------------


def test_frictionless_options_reproduce_fe10_outputs_bitwise():
    d0, m = demo_case(1, 4e-4, t_end=0.06)
    ref = run(d0, m, ShoeFEBackend(), store_fields=False)
    for fl in (FrictionLaw.frictionless(), FrictionLaw.coulomb(0.0)):
        d, _ = demo_case(1, 4e-4, t_end=0.06, friction=fl)
        r = run(d, m, ShoeFEBackend(), store_fields=False)
        assert np.array_equal(r.ground_force, ref.ground_force)
        assert np.array_equal(r.ground_moment_origin, ref.ground_moment_origin)
        assert np.array_equal(r.attachment_force, ref.attachment_force)
        assert np.all(r.contact_dissipation == 0.0)


# --------------------------------------------------------------------------
# Closed-form sliding and sticking
# --------------------------------------------------------------------------


def test_gross_sliding_gives_minus_mu_times_normal_force():
    d = illustrative_definition(
        SHOE_NO_PLATE, 1, gravity=(0.0, 0.0), friction=FrictionLaw.coulomb(MU)
    )
    m = shear_after_compression(
        depth=3e-3, displacement=None, speed=0.2, dt=5e-4, duration=0.08
    )
    b = RecordingBackend()
    r = run(d, m, b, store_fields=False)
    # The slip front starts at the heel and reaches the toe edge last. Use the
    # steps on which every closed node slips forward.
    st = np.array(b.status)
    raw = np.array(b.raw)
    closed = st > 0
    full = np.all(st != 1, axis=1) & np.any(st == 2, axis=1)
    full_idx = np.flatnonzero(full)
    assert full_idx.size >= 40 and full_idx[-1] == st.shape[0] - 1
    for k in full_idx:
        a = closed[k]
        assert np.all(st[k, a] == 2)
        assert np.allclose(raw[k, a, 0], -MU * raw[k, a, 1], rtol=1e-12, atol=1e-12)
    # total (impulse-consistent) force after the averaging tail has decayed
    last = slice(-20, None)
    Fx, Fy = r.ground_force[last, 0], r.ground_force[last, 1]
    assert np.all(Fy > 10.0)
    assert np.allclose(Fx, -MU * Fy, rtol=1e-6)
    assert r.contact_dissipation[-1] > 0.0


def test_subthreshold_shear_sticks_exactly():
    mu = 2.0  # synthetic, large enough to hold the prescribed shear
    d = illustrative_definition(
        SHOE_NO_PLATE, 1, gravity=(0.0, 0.0), friction=FrictionLaw.coulomb(mu)
    )
    m = shear_after_compression(depth=3e-3, displacement=2e-4, speed=None, dt=5e-4)
    b = RecordingBackend()
    r = run(d, m, b, store_fields=True)
    n0 = round(0.06 / 5e-4)  # start of the shear phase (grid index)
    cn = d.mesh.contact_nodes
    st0 = b.status[n0 - 1]
    held = st0 == 1  # closed at the start of the shear
    assert held.sum() >= 3
    for st in b.status[n0:]:
        assert np.all(st[held] == 1)  # never slip, never open
    ux = r.displacement[:, cn, 0]
    assert np.max(np.abs(ux[n0:, held] - ux[n0, held])) < 1e-15
    Fx, Fy = r.ground_force[-1]
    assert abs(Fx) > 1.0  # the shear is carried by friction
    assert abs(Fx) < mu * Fy
    for raw, st in zip(b.raw[n0:], b.status[n0:], strict=True):
        a = st > 0
        assert np.all(np.abs(raw[a, 0]) <= mu * raw[a, 1] * (1 + 1e-9))
    assert np.max(np.diff(r.contact_dissipation[n0:])) < 1e-15  # stick: no loss


# --------------------------------------------------------------------------
# Representative heel strike: law, balances, energy
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def heel():
    d, m = demo_case(1, 2e-4, friction=FrictionLaw.coulomb(MU))
    b = RecordingBackend()
    r = run(d, m, b, store_fields=True)
    return d, m, b, r


def test_heel_strike_traction_law_and_dissipation(heel):
    d, _, b, r = heel
    raw = np.array(b.raw)
    st = np.array(b.status)
    fy, fx = raw[..., 1], raw[..., 0]
    closed = st > 0
    assert np.any(st == 1) and np.any(st == 2)
    scale = np.max(np.abs(raw))
    assert np.all(np.abs(fx[closed]) <= MU * fy[closed] * (1 + 1e-9) + 1e-12 * scale)
    assert np.all(fx[~closed] == 0.0) and np.all(fy[~closed] == 0.0)
    assert np.all(fy >= -1e-9 * scale)  # friction never makes the normal tensile
    # traction opposes the belt-relative slip of each slipping node
    cn = d.mesh.contact_nodes
    ux = r.displacement[:, cn, 0]
    ds = np.diff(ux, axis=0)  # stationary ground: Delta s = Delta u_x
    slip = st == 2
    assert np.all(fx[slip] * ds[slip] <= 0.0)
    assert np.all(fx[slip] != 0.0)
    D = r.contact_dissipation
    assert np.all(np.diff(D) >= 0.0) and D[-1] > 0.0
    # D_f = sum_slip mu lambda_n |Delta s| (alpha-level), independently recomputed
    D_check = float(np.sum(MU * np.maximum(fy[slip], 0.0) * np.abs(ds[slip])))
    assert D[-1] == pytest.approx(D_check, rel=1e-9)


def test_heel_strike_balances_with_friction(heel):
    _, m, _, r = heel
    lin = np.abs(r.linear_momentum_residual).max(1) / r.momentum_scale
    ang = np.abs(r.angular_momentum_residual) / r.angular_momentum_scale
    assert lin.max() < LIN_TOL
    assert ang.max() < ANG_TOL
    assert np.allclose(r.shoe_on_foot_force, -r.attachment_force, rtol=0, atol=0)
    assert np.allclose(r.interface_power, r.interface_power_rigid, rtol=1e-9, atol=1e-9)
    # friction produces a horizontal force and changes the sagittal moment
    I = impulses(r)
    assert I["Ix"] < -1.0  # the shoe is driven forward: friction brakes it
    d0, m0 = demo_case(1, 2e-4)
    I0 = impulses(run(d0, m0, ShoeFEBackend(), store_fields=False))
    assert abs(I["MA"] - I0["MA"]) > 0.05
    # ground-on-shoe and shoe-on-ground wrenches cancel about any point
    k = int(np.argmax(np.abs(r.ground_force[:, 0])))
    x = r.displacement[k + 1] + np.asarray(heel[0].mesh.nodes)
    x = x[heel[0].mesh.contact_nodes]
    f = np.array(heel[2].raw[k])
    for P in [(0.0, 0.0), tuple(m.position[k + 1]), (0.1, 0.9)]:
        a, b = nodal_wrench(x, f, P), nodal_wrench(x, -f, P)
        assert np.allclose(np.add(a.force, b.force), 0.0, atol=0.0)
        assert a.moment + b.moment == pytest.approx(0.0, abs=1e-12)
    # energy: algorithmic dissipation small against the physical losses
    Dv, Df = r.viscous_dissipation[-1], r.contact_dissipation[-1]
    assert abs(r.algorithmic_dissipation[-1]) < 1e-3 * (Dv + Df)
    assert np.all(r.ground_drive_work == 0.0)  # stationary ground


def test_moving_belt_matches_stationary_ground():
    """Belt at -V: shift the attachment by v_g t; the response is unchanged (Section 27)."""
    V = 2.0
    dt = 4e-4
    d0, m0 = demo_case(1, dt, t_end=0.06, friction=FrictionLaw.coulomb(MU))
    d1, _ = demo_case(
        1,
        dt,
        t_end=0.06,
        friction=FrictionLaw.coulomb(MU),
        ground=GroundMotion.treadmill(V),
    )
    vg = np.array([-V, 0.0])
    m1 = _motion(
        m0.time,
        m0.position + np.outer(m0.time, vg),
        m0.velocity + vg,
        m0.acceleration,
        m0.angle,
        m0.angular_velocity,
        m0.angular_acceleration,
    )
    r0 = run(d0, m0, ShoeFEBackend(), store_fields=False)
    r1 = run(d1, m1, ShoeFEBackend(), store_fields=False)
    Fs = np.max(np.abs(r0.ground_force))
    assert np.allclose(r1.ground_force, r0.ground_force, rtol=0, atol=1e-7 * Fs)
    Ms = np.max(np.abs(r0.ground_moment_attachment))
    assert np.allclose(
        r1.ground_moment_attachment, r0.ground_moment_attachment, rtol=0, atol=1e-7 * Ms
    )
    assert r1.contact_dissipation[-1] == pytest.approx(
        r0.contact_dissipation[-1], rel=1e-6
    )
    h = r1.step_end - r1.step_start
    drive = np.cumsum(r1.ground_force[:, 0] * h * (-V))
    assert r1.ground_drive_work[-1] == pytest.approx(drive[-1], rel=1e-9)
    assert abs(r1.ground_drive_work[-1]) > 0.1  # friction exchanges work with the belt


# --------------------------------------------------------------------------
# Refinement
# --------------------------------------------------------------------------


def test_heel_strike_time_step_convergence():
    res = {}
    for dt in (4e-4, 2e-4, 1e-4):
        d, m = demo_case(1, dt, friction=FrictionLaw.coulomb(MU))
        res[dt] = impulses(run(d, m, ShoeFEBackend(), store_fields=False))
    gross = res[1e-4]["gross"]
    for key in ("Ix", "Iy", "MO", "MA"):
        e1 = abs(res[4e-4][key] - res[2e-4][key])
        e2 = abs(res[2e-4][key] - res[1e-4][key])
        assert e2 <= e1 * (1 + 1e-6), (key, e1, e2)
        ref = gross if key == "Ix" else abs(res[1e-4][key])
        assert e2 < 1e-3 * ref, (key, e2)


def test_heel_strike_mesh_convergence():
    res = {}
    for n in (1, 2, 4):
        d, m = demo_case(n, 2e-4, friction=FrictionLaw.coulomb(MU))
        res[n] = impulses(run(d, m, ShoeFEBackend(), store_fields=False))
    for key in ("Ix", "Iy", "MO"):
        e1 = abs(res[1][key] - res[2][key])
        e2 = abs(res[2][key] - res[4][key])
        assert e2 < 0.6 * e1, (key, e1, e2)
        assert e2 < 1e-2 * max(
            abs(res[4][key]), res[4]["gross"] if key == "Ix" else 0.0
        )


def test_newton_iterations_stay_bounded(heel):
    _, _, _, r = heel
    assert r.newton_iterations.max() <= 10
    assert math.isfinite(r.newton_iterations.mean())


def test_regularized_and_penalty_laws_are_refused_by_the_component():
    from running_contact_validation.dynamics.shoe_interface import (
        InterfaceValidationError,
    )

    with pytest.raises(InterfaceValidationError, match="not approved"):
        illustrative_definition(SHOE, 1, friction=FrictionLaw.regularized(MU, 1e-3))
    with pytest.raises(InterfaceValidationError, match="not approved"):
        illustrative_definition(
            SHOE, 1, friction=FrictionLaw.tangential_penalty(MU, 1e5)
        )
