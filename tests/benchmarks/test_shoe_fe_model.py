"""FE-10: end-to-end shoe FE component model, verification benchmarks (requires FEniCSx).

Runs the DOLFINx backend :class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend`
through the FE-09 driver :func:`~running_contact_validation.dynamics.shoe_component.simulate`.

Verified here (issue #19 acceptance criteria):

* the model assembles foam regions, variable width, hyperfoam + viscosity,
  the tied whole-plate beam and exact contact, and runs end to end;
* force/moment resultants against independent references: the FE-05 static
  SNES-VI solution (quasi-static compression, flat and tilted), closed-form
  rigid-body mechanics (uniform acceleration, free fall, spin) and static
  equilibrium with the closed-form shoe weight (plate case);
* mass is counted once (foam ``int rho b dA`` + plate ``int mu dS``);
* action-reaction, linear/angular momentum and energy balances meet the
  tolerances declared below;
* time-step and mesh convergence on the representative heel-strike case;
* elastic energy, viscous dissipation and (exact-)contact loss reported
  separately; penalty baseline converging to exact contact; treadmill belt
  invariance; failure flagging; the documented demonstration reproduces its
  stored reference values.

Predeclared benchmark tolerances (not tuned after the fact; ``scale`` is the
driver's ``momentum_scale`` / ``angular_momentum_scale``):

==============================================  =====================
linear momentum residual / scale                ``<= 1e-9``
angular momentum residual / scale (gen-alpha)   ``<= 1e-3``, O(dt^2)
attachment constraint residual                  ``<= 1e-13 m``
plate tie residual                              ``<= 1e-13 m``
backend mass vs definition mass                 ``<= 1e-12`` relative
quasi-static force/moment vs SNES-VI reference  ``<= 1e-5`` relative
static equilibrium (plate) ground+attach+weight ``<= 1e-5`` of weight-scaled force
D_alg / viscous dissipation (demo, dt=2e-4 s)   ``<= 1e-3``
==============================================  =====================

All parameters are ILLUSTRATIVE. Units: m, s, kg, N, N m, J.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from shoe_fe_problems import (
    SHOE,
    SHOE_NO_PLATE,
    compression_motion,
    demo_case,
    metrics,
    run,
    spin_motion,
    static_reference,
    uniform_acceleration_motion,
)

from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
)
from running_contact_validation.dynamics.fe_backend import (
    FEBackendSettings,
    ShoeFEBackend,
)
from running_contact_validation.dynamics.shoe_component import simulate
from running_contact_validation.dynamics.shoe_interface import (
    InterfaceValidationError,
    shoe_mass_properties,
)
from running_contact_validation.dynamics.synthetic_shoe import (
    heel_strike_motion,
    illustrative_definition,
)

LIN_TOL = 1e-9
ANG_TOL = 1e-3


@pytest.fixture(scope="module")
def demo():
    """Representative heel strike (plate, two foams, variable width), coarse mesh, dt = 2e-4 s."""
    d, m = demo_case(1, 2e-4)
    b = ShoeFEBackend()
    r = run(d, m, b)
    return d, m, b, r


# --------------------------------------------------------------------------
# Assembly and mass accounting
# --------------------------------------------------------------------------


def test_mass_counted_once(demo):
    d, _, b, r = demo
    mp = shoe_mass_properties(d)
    assert r.backend_mass == pytest.approx(mp.mass, rel=1e-12)
    assert abs(r.mass_mismatch) < 1e-12
    plate_mass = float(b.M[b.ns :, b.ns :][0::3, 0::3].sum())
    assert plate_mass == pytest.approx(mp.plate_mass, rel=1e-13)
    foam_mass = float(b.M[: b.ns, : b.ns][0::2, 0::2].sum())
    assert foam_mass == pytest.approx(mp.foam_mass, rel=1e-12)
    # the foam mass excludes the slot: equals the sum of the region masses
    assert foam_mass == pytest.approx(sum(mp.foam_region_masses.values()), rel=1e-12)
    desc = r.backend
    assert desc["contact_method"] == "exact" and desc["scheme"] == "gen-alpha(rho=0.8)"
    assert "C2" in desc["tie"]


def test_demo_runs_end_to_end_with_all_components(demo):
    d, m, _b, r = demo
    assert r.status.completed and r.status.steps_completed == m.n_samples - 1
    assert r.backend["beam_formulation"] == "corotational_euler_bernoulli"
    assert r.n_active_contact.max() == d.mesh.contact_nodes.size  # full contact at flat
    assert r.ground_force[:, 1].max() > 100.0
    assert (
        r.n_active_contact[-1] == 0
        or r.ground_force[-1, 1] < 1e-3 * r.ground_force[:, 1].max()
    )


# --------------------------------------------------------------------------
# Prescribed rigid motion (closed form)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("with_plate", [True, False])
def test_constant_velocity_motion_is_exactly_rigid(with_plate):
    """Galilean motion (no gravity): stress free, zero reactions, exact attachment."""
    shoe = SHOE if with_plate else SHOE_NO_PLATE
    d = illustrative_definition(shoe, 1, gravity=(0.0, 0.0))
    m = uniform_acceleration_motion((0.0, 0.5), (1.0, 0.2), (0.0, 0.0), 0.3, 1e-4, 40)
    b = ShoeFEBackend()
    r = run(d, m, b)
    # round-off only: W(R) = 0 evaluated in floating point at a finite rotation
    assert np.max(np.abs(r.stored_energy)) < 1e-12 * r.kinetic_energy[0]
    assert np.max(np.abs(r.attachment_force)) < 1e-8
    assert np.all(r.ground_force == 0.0)
    assert np.allclose(
        r.kinetic_energy, 0.5 * r.backend_mass * (1.0 + 0.04), rtol=1e-12
    )
    assert b.tie_residual() < 1e-13
    assert np.max(r.attachment_constraint_residual) < 1e-13


@pytest.mark.parametrize("with_plate", [True, False])
def test_free_fall_with_gravity_has_zero_attachment_reaction(with_plate):
    """Prescribed free fall ``r_ddot = g``: exactly stress free with zero foot reaction."""
    d = illustrative_definition(SHOE if with_plate else SHOE_NO_PLATE, 1)  # gravity on
    g = np.array(d.gravity)
    m = uniform_acceleration_motion((0.1, 0.5), (0.5, 0.0), g, -0.2, 1e-4, 40)
    b = ShoeFEBackend()
    r = run(d, m, b)
    assert np.max(np.abs(r.attachment_force)) < 1e-8 * r.backend_mass * 9.81
    assert np.max(np.abs(r.stored_energy)) < 1e-12 * r.kinetic_energy[-1]
    assert (
        np.max(np.abs(r.linear_momentum_residual).max(1) / r.momentum_scale) < LIN_TOL
    )
    assert b.tie_residual() < 1e-13
    # mechanical energy: kinetic gain = gravity work (no dissipation)
    dK = r.kinetic_energy[-1] - r.kinetic_energy[0]
    assert dK == pytest.approx(r.gravity_work[-1], rel=1e-10)
    assert abs(r.algorithmic_dissipation[-1]) < 1e-10 * abs(dK)


def test_constant_spin_reaction_converges_to_rigid_body_values():
    """Step-average foot reaction = centripetal ``-m omega^2 (x_G,mid - r)``; L balance O(dt^2)."""
    d = illustrative_definition(SHOE, 1, gravity=(0.0, 0.0))
    omega = 10.0
    errs, ang = [], []
    for dt in (2e-4, 1e-4):
        m = spin_motion((0.0, 0.5), omega, 0.0, dt, round(0.02 / dt))
        r = run(d, m, ShoeFEBackend())
        xG_mid = 0.5 * (r.center_of_mass[-2] + r.center_of_mass[-1])
        F_exact = -r.backend_mass * omega**2 * (xG_mid - m.position[-1])
        F = r.attachment_force[-1]
        errs.append(np.linalg.norm(F - F_exact) / np.linalg.norm(F_exact))
        ang.append(
            np.max(np.abs(r.angular_momentum_residual) / r.angular_momentum_scale)
        )
        # the reactions are tiny here; scale by the centripetal force of the whole length
        f_scale = r.backend_mass * omega**2 * SHOE.L
        assert np.max(np.abs(r.linear_momentum_residual)) < LIN_TOL * dt * f_scale
    # both step sizes reproduce the rigid-body reaction to ~1e-6 (the remainder
    # is the decaying elastic start-up vibration, not a time-step error)
    assert max(errs) < 1e-5
    assert ang[0] < ANG_TOL
    assert ang[1] < ang[0] / 3.0  # angular momentum balance: second order (ratio ~4)


# --------------------------------------------------------------------------
# Controlled quasi-static compression vs independent static reference
# --------------------------------------------------------------------------


@pytest.mark.parametrize("phi", [0.0, 0.03])
def test_quasi_static_compression_matches_snes_vi_reference(phi):
    d = illustrative_definition(SHOE_NO_PLATE, 1, gravity=(0.0, 0.0))
    m = compression_motion(
        SHOE_NO_PLATE,
        phi=phi,
        clearance=5e-4,
        depth=4e-3,
        ramp=0.05,
        hold=0.02,
        dt=5e-4,
    )
    r = run(d, m, ShoeFEBackend())
    ref = static_reference(d, m.position[-1], m.angle[-1])
    assert r.n_active_contact[-1] == ref.active
    assert r.ground_force[-1, 1] == pytest.approx(ref.force_y, rel=1e-5)
    assert r.ground_moment_origin[-1] == pytest.approx(ref.moment_origin, rel=1e-5)
    assert r.center_of_pressure[-1, 0] == pytest.approx(
        ref.center_of_pressure_x, abs=1e-7
    )
    assert np.allclose(
        r.attachment_force[-1], ref.attachment_force, atol=1e-5 * ref.force_y
    )
    # action-reaction through the shoe at equilibrium (no gravity)
    F_sum = r.ground_force[-1] + r.attachment_force[-1]
    assert np.max(np.abs(F_sum)) < 1e-5 * ref.force_y
    assert np.allclose(r.shoe_on_foot_force, -r.attachment_force)


def test_plate_quasi_static_equilibrium_with_weight():
    """Ground + attachment + weight balance (force and moment) with the plate and gravity."""
    d = illustrative_definition(SHOE, 1)
    m = compression_motion(
        SHOE, phi=0.02, clearance=5e-4, depth=4e-3, ramp=0.05, hold=0.02, dt=5e-4
    )
    r = run(d, m, ShoeFEBackend())
    mp = shoe_mass_properties(d)
    W = mp.mass * np.array(d.gravity)
    F_sum = r.ground_force[-1] + r.attachment_force[-1] + W
    scale = np.linalg.norm(r.ground_force[-1])
    assert np.max(np.abs(F_sum)) < 1e-5 * scale
    xG = r.center_of_mass[-1]
    M_sum = (
        r.ground_moment_origin[-1]
        + r.attachment_moment_origin[-1]
        + (xG[0] * W[1] - xG[1] * W[0])
    )
    assert abs(M_sum) < 1e-5 * scale * SHOE.L


# --------------------------------------------------------------------------
# Balances in the representative dynamic case
# --------------------------------------------------------------------------


def test_momentum_and_action_reaction_balances(demo):
    _, _, b, r = demo
    lin = np.abs(r.linear_momentum_residual).max(1) / r.momentum_scale
    ang = np.abs(r.angular_momentum_residual) / r.angular_momentum_scale
    assert lin.max() < LIN_TOL
    assert ang.max() < ANG_TOL
    assert np.allclose(r.shoe_on_foot_force, -r.attachment_force, rtol=0, atol=0)
    assert np.allclose(r.interface_power, r.interface_power_rigid, rtol=1e-9, atol=1e-9)
    assert np.max(r.attachment_constraint_residual) < 1e-13
    assert b.tie_residual() < 1e-13
    # the plate-foam interface forces are equal and opposite (Section 28)
    f = b.tie_interface_forces()
    Fs, Fb = f["solid_forces"].sum(0), f["beam_forces"].sum(0)
    assert np.allclose(Fs + Fb, 0.0, atol=1e-9 * max(1.0, np.abs(Fs).max()))
    Ms = np.sum(
        f["solid_points"][:, 0] * f["solid_forces"][:, 1]
        - f["solid_points"][:, 1] * f["solid_forces"][:, 0]
    )
    Mb = (
        np.sum(
            f["beam_points"][:, 0] * f["beam_forces"][:, 1]
            - f["beam_points"][:, 1] * f["beam_forces"][:, 0]
        )
        + f["beam_moments"].sum()
    )
    assert abs(Ms + Mb) < 1e-9 * max(1.0, abs(Ms))


def test_energy_terms_reported_separately_and_closed(demo):
    _, _, _, r = demo
    Dv = r.viscous_dissipation[-1]
    assert np.all(np.diff(r.viscous_dissipation) >= 0.0) and Dv > 0.0
    assert np.all(r.contact_dissipation == 0.0)  # no separate contact damping modeled
    assert np.all(r.contact_stored_energy == 0.0)  # exact contact has no potential
    assert r.stored_energy.max() > 0.1  # foam + plate elastic storage during stance
    # exact contact removes energy at nodal impacts (never adds it)
    assert r.unattributed_contact_loss[-1] > 0.0
    assert abs(r.algorithmic_dissipation[-1]) < 1e-3 * Dv
    # frictionless level ground: no horizontal ground force, no belt work
    assert np.all(r.ground_force[:, 0] == 0.0)
    assert np.all(r.ground_drive_work == 0.0)


def test_time_step_convergence():
    """Impulse-type quantities converge in dt (fixed coarse mesh, loading phase)."""
    res = {}
    for dt in (4e-4, 2e-4, 1e-4):
        d, m = demo_case(1, dt, t_end=0.06)
        res[dt] = metrics(run(d, m, ShoeFEBackend(), store_fields=False))
    for key in ("impulse_y", "angular_impulse_O", "peak_window_force"):
        e1 = abs(res[4e-4][key] - res[2e-4][key])
        e2 = abs(res[2e-4][key] - res[1e-4][key])
        assert e2 < 0.7 * e1 or e2 < 1e-6 * abs(res[1e-4][key]), (key, e1, e2)
        assert e2 < 1e-3 * abs(res[1e-4][key]), (key, e2)
    # unattributed (impact) contact loss decreases with dt
    loss = [res[dt]["unattributed_contact_loss"] for dt in (4e-4, 2e-4, 1e-4)]
    assert loss[0] > loss[1] > loss[2] > 0.0


def test_mesh_convergence():
    """Impulse and peak force converge under uniform refinement (dt fixed)."""
    res = {}
    for n in (1, 2, 4):
        d, m = demo_case(n, 2e-4, t_end=0.06)
        res[n] = metrics(run(d, m, ShoeFEBackend(), store_fields=False))
    for key in ("impulse_y", "peak_window_force"):
        e1 = abs(res[1][key] - res[2][key])
        e2 = abs(res[2][key] - res[4][key])
        assert e2 < 0.75 * e1, (key, e1, e2)
        assert e2 < 2e-3 * abs(res[4][key]), (key, e2)


# --------------------------------------------------------------------------
# Options, baselines and invariances
# --------------------------------------------------------------------------


def test_attachment_rate_options_agree():
    d, m = demo_case(1, 2e-4, t_end=0.06)
    a = metrics(run(d, m, ShoeFEBackend(), store_fields=False))
    b = metrics(
        run(
            d,
            m,
            ShoeFEBackend(FEBackendSettings(attachment_rates="prescribed")),
            store_fields=False,
        )
    )
    assert b["impulse_y"] == pytest.approx(a["impulse_y"], rel=1e-5)
    assert b["peak_window_force"] == pytest.approx(a["peak_window_force"], rel=1e-5)


def test_alpha_level_force_averaging_same_impulse():
    d, m = demo_case(1, 2e-4, t_end=0.06)
    a = run(d, m, ShoeFEBackend(), store_fields=False)
    b = run(
        d,
        m,
        ShoeFEBackend(FEBackendSettings(force_averaging="alpha_level")),
        store_fields=False,
    )
    # identical solution; reported step averages differ only in their attribution
    assert np.allclose(a.center_of_mass, b.center_of_mass, rtol=0, atol=1e-15)
    Ia, Ib = a.ground_impulse.sum(0)[1], b.ground_impulse.sum(0)[1]
    assert Ib == pytest.approx(Ia, rel=1e-3)
    # the momentum identity is exact only for the momentum-consistent averages
    assert (
        np.abs(a.linear_momentum_residual).max(1) / a.momentum_scale
    ).max() < LIN_TOL


def test_treadmill_belt_leaves_frictionless_response_unchanged():
    d0, m = demo_case(1, 4e-4, t_end=0.06)
    d1, _ = demo_case(1, 4e-4, t_end=0.06, ground=GroundMotion.treadmill(3.0))
    r0 = run(d0, m, ShoeFEBackend(), store_fields=False)
    r1 = run(d1, m, ShoeFEBackend(), store_fields=False)
    assert np.array_equal(r0.ground_force, r1.ground_force)
    assert np.array_equal(r0.ground_moment_origin, r1.ground_moment_origin)
    assert np.all(r1.ground_drive_work == 0.0)  # F_x = 0 on level frictionless ground


def test_penalty_baseline_converges_to_exact_contact():
    """Quasi-static compression: penalty -> exact as k_n grows (Section 26)."""
    kw = {
        "phi": 0.02,
        "clearance": 5e-4,
        "depth": 4e-3,
        "ramp": 0.05,
        "hold": 0.02,
        "dt": 5e-4,
    }
    d = illustrative_definition(SHOE, 1)
    m = compression_motion(SHOE, **kw)
    F_exact = run(d, m, ShoeFEBackend()).ground_force[-1, 1]
    errs = []
    for k_n in (2e8, 2e9):  # Pa/m (numerical enforcement parameters)
        dp = illustrative_definition(
            SHOE,
            1,
            contact_method="penalty",
            penalty=NormalPenaltyParameters(k_n, "quadratic", 1e-5),
        )
        rp = run(dp, m, ShoeFEBackend())
        assert rp.contact_stored_energy.max() > 0.0
        errs.append(abs(rp.ground_force[-1, 1] - F_exact) / F_exact)
    assert errs[1] < errs[0] / 5.0
    assert errs[1] < 2e-2


# --------------------------------------------------------------------------
# Failure handling
# --------------------------------------------------------------------------


def test_initial_penetration_is_rejected():
    d = illustrative_definition(SHOE, 1)
    m = heel_strike_motion(SHOE, dt=2e-4, gap0=-1e-3, t_end=0.002)
    with pytest.raises(InterfaceValidationError, match="penetrates"):
        simulate(d, m, ShoeFEBackend())


def test_unconverged_step_is_flagged_not_accepted():
    d, m = demo_case(1, 2e-4, t_end=0.03)
    r = simulate(d, m, ShoeFEBackend(FEBackendSettings(max_iter=2)))
    assert not r.status.completed
    assert r.status.failed_step is not None
    assert r.time.size == r.status.steps_completed + 1


# --------------------------------------------------------------------------
# Documented demonstration reproduces its stored reference values
# --------------------------------------------------------------------------

# Produced by ``python3 scripts/fe10_shoe_study.py demo`` in the pinned
# container (DOLFINx 0.11.0.post0); see docs/shoe_fe_model.md.
DEMO_REFERENCE = {
    "impulse_y": 33.69312803216142,
    "angular_impulse_O": 0.5176971761574475,
    "peak_window_force": 827.7148049104791,
    "viscous_dissipation": 0.8540424617947754,
}


def test_documented_demo_reproduces_reference(demo):
    _, _, _, r = demo
    got = metrics(r)
    for k, v in DEMO_REFERENCE.items():
        # deterministic serial run; the tolerance allows BLAS/compiler round-off
        assert got[k] == pytest.approx(v, rel=1e-7), k
