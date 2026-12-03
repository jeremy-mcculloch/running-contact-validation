"""FE-13 regression tests: the shoe energy diagnostics stay separately reported.

FEniCSx benchmarks (pinned container). They run the unchanged FE-10 backend
through the read-only audit instrumentation of ``energy_audit_problems`` on
illustrative cases (``docs/fe13_energy_audit.md``). Runtime about 2 minutes.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("dolfinx")

import energy_audit_problems as ea
import shoe_fe_problems as sfp

from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.dynamics.energy_audit import LEDGER_TERMS
from running_contact_validation.dynamics.synthetic_shoe import (
    heel_strike_motion,
    illustrative_definition,
)

# FE-10 demonstration ledger (docs/shoe_fe_model.md, docs/fe13_energy_audit.md),
# n = 1, dt = 2e-4 s, with the plate.
DEMO_LEDGER = {
    "viscous_dissipation": 8.540425e-01,
    "unattributed_contact_loss": 5.791776e-03,
    "algorithmic_dissipation": -7.135156e-05,
    "attachment_work": 6.471884e-01,
    "gravity_work": 2.424790e-02,
}


def _run(plate=True, dt=2e-4, eta=300.0, **dkw):
    sh = sfp.SHOE if plate else sfp.SHOE_NO_PLATE
    d = illustrative_definition(sh, 1, eta=eta, **dkw)
    m = heel_strike_motion(sh, dt=dt)
    r, b = ea.audited_run(d, m)
    return r, b, ea.audit_ledger(r, b)


@pytest.fixture(scope="module")
def demo():
    return _run()


def test_audit_reproduces_fe10_demo_ledger(demo):
    _, _, L = demo
    f = L.final()
    for k, ref in DEMO_LEDGER.items():
        assert f[k] == pytest.approx(ref, rel=1e-5, abs=1e-10), k
    assert abs(f["closure_residual"]) < 1e-14


def test_every_term_is_reported_separately(demo):
    _r, _, L = demo
    f = L.final()
    for k in LEDGER_TERMS:
        assert k in f
    # the three loss channels come from different sources and are distinct
    assert f["viscous_dissipation"] > 100 * f["unattributed_contact_loss"] > 0
    assert abs(f["algorithmic_dissipation"]) < 1e-3 * f["viscous_dissipation"]
    assert f["contact_dissipation"] == 0.0  # frictionless
    # stored-energy split: plate + foam = total
    np.testing.assert_allclose(
        L.extra["delta_plate_energy"] + L.extra["delta_foam_energy"],
        L.delta_stored,
        rtol=0,
        atol=1e-14,
    )


def test_frictionless_contact_work_only_on_impact_and_release_steps(demo):
    _, _, L = demo
    f = L.final()
    # persistent exact contact: dy = 0 and f_x = 0, so the work is exactly 0
    assert f["ground_work_persistent"] == 0.0
    w = (
        f["ground_work_impact"]
        + f["ground_work_release"]
        + f["ground_work_persistent"]
        + f["ground_work_open"]
    )
    assert w == pytest.approx(f["ground_work"], rel=1e-12)
    # the impact steps carry the unattributed loss; the momentum-averaging
    # tail (release/open steps) is a 1e-4 correction
    assert -f["ground_work_impact"] == pytest.approx(
        f["unattributed_contact_loss"], rel=1e-4
    )


def test_viscous_integral_not_contaminated_by_spurious_newmark_velocity(demo):
    _, _b, L = demo
    f = L.final()
    # secant-velocity and Newmark-velocity viscous integrals agree: the
    # reversed Newmark velocity of a landed node adds no viscous dissipation
    assert f["viscous_dissipation_secant"] == pytest.approx(
        f["viscous_dissipation"], rel=1e-3
    )
    assert L.extra["max_spurious_normal_velocity"].max() > 0.0  # it is present


def test_impact_events_and_semi_discrete_estimate(demo):
    r, _, L = demo
    f = L.final()
    assert f["impacts"] == r.backend["contact_candidates"]  # one touchdown each
    assert f["reimpacts"] == 0
    assert (
        0.0
        < f["inelastic_impact_loss_first"]
        == pytest.approx(f["inelastic_impact_loss_all"])
    )
    assert f["inelastic_impact_loss_first"] < f["unattributed_contact_loss"]


def test_zero_viscosity_contact_loss_is_not_viscous():
    _, _b, L = _run(plate=False, eta=0.0)
    f = L.final()
    assert f["viscous_dissipation"] == 0.0
    assert f["viscous_dissipation_secant"] == 0.0
    assert f["unattributed_contact_loss"] > 0.0
    assert f["algorithmic_dissipation"] > 0.0
    assert f["inelastic_impact_loss_first"] > 0.0
    assert abs(f["closure_residual"]) < 1e-14


def test_rigid_motion_has_no_loss():
    sh = sfp.SHOE
    d = illustrative_definition(sh, 1, gravity=(0.0, 0.0))
    m = sfp.uniform_acceleration_motion(
        (0.5 * sh.L, sh.H + 0.02), (0.3, -0.2), (0.0, 0.0), 0.05, 2e-4, 50
    )
    r, b = ea.audited_run(d, m)
    f = ea.audit_ledger(r, b).final()
    K0 = float(r.kinetic_energy[0])
    for k in (
        "delta_kinetic",
        "delta_stored",
        "attachment_work",
        "viscous_dissipation",
        "unattributed_contact_loss",
        "algorithmic_dissipation",
    ):
        assert abs(f[k]) < 1e-10 * K0, k


def test_total_loss_converges_in_dt_while_split_does_not():
    tot, lc = [], []
    for dt in (2e-4, 1e-4, 5e-5):
        f = _run(dt=dt)[2].final()
        tot.append(f["total_loss"])
        lc.append(f["unattributed_contact_loss"])
    d_tot = np.abs(np.diff(tot))
    d_lc = np.abs(np.diff(lc))
    assert d_tot[1] < d_tot[0]
    assert d_tot.max() < 1e-3 * tot[-1]
    assert d_lc.max() > 5 * d_tot.max()  # L_c alone moves into W_visc


def test_penalty_contact_energy_reported_as_potential():
    k_n = 2e8
    _r, _b, L = _run(
        dt=1e-4,
        contact_method="penalty",
        penalty=NormalPenaltyParameters(k_n, "quadratic", 1e-5),
    )
    f = L.final()
    # the penalty potential is stored and returned, not reported as dissipation
    assert np.max(L.delta_contact_potential) > 0.0
    assert abs(f["delta_contact_potential"]) < 1e-6 * np.max(L.delta_contact_potential)
    assert f["inelastic_impact_loss_all"] == 0.0  # no exact-contact impacts
    assert abs(f["closure_residual"]) < 1e-14


def test_diagnostics_are_read_only():
    from running_contact_validation.dynamics.fe_backend import FEBackendSettings

    sh = sfp.SHOE
    d = illustrative_definition(sh, 1)
    m = heel_strike_motion(sh, dt=4e-4)
    r_on, _ = ea.audited_run(d, m)
    r_off, _ = ea.audited_run(d, m, FEBackendSettings(energy_diagnostics=False))
    assert "diagnostics" in r_on.extra and "diagnostics" not in r_off.extra
    np.testing.assert_array_equal(r_on.ground_force, r_off.ground_force)
    np.testing.assert_array_equal(r_on.viscous_dissipation, r_off.viscous_dissipation)
    np.testing.assert_array_equal(r_on.kinetic_energy, r_off.kinetic_energy)
