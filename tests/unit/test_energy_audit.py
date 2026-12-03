"""FE-13 energy audit: impact formulas, exact semi-discrete reference, 1D bar, ledger.

Pure NumPy/SciPy (no FEniCSx). Parameters are illustrative.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from energy_audit_systems import ElasticBar, bar_drop

from running_contact_validation.dynamics.energy_audit import (
    LEDGER_TERMS,
    EnergyLedger,
    energy_ledger,
    event_driven_signorini,
    impact_compliance,
    inelastic_impact_loss,
)

# --------------------------------------------------------------------------
# Impact formulas
# --------------------------------------------------------------------------


def _spd(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return A @ A.T + n * np.eye(n)


def test_compliance_unconstrained_equals_inverse_mass():
    M = _spd(6)
    I = [1, 4]
    W = impact_compliance(M, I)
    np.testing.assert_allclose(W, np.linalg.inv(M)[np.ix_(I, I)], rtol=1e-12)


def test_compliance_with_fixed_dofs_and_constraint_matches_nullspace_form():
    M = _spd(7, 1)
    rng = np.random.default_rng(2)
    B = rng.standard_normal((2, 7))
    B[:, 0] = 0.0  # keep the constraint independent of the fixed dof
    fixed, I = [0], [2, 5]
    W = impact_compliance(M, I, fixed_dofs=fixed, constraint_jacobian=B)
    # reference: free dofs, null space of B restricted to them
    free = [1, 2, 3, 4, 5, 6]
    Bf = B[:, free]
    _, _, Vt = np.linalg.svd(Bf)
    Z = Vt[2:].T  # null-space basis of Bf
    Mz = Z.T @ M[np.ix_(free, free)] @ Z
    Minv_c = Z @ np.linalg.solve(Mz, Z.T)
    pos = [free.index(i) for i in I]
    np.testing.assert_allclose(W, Minv_c[np.ix_(pos, pos)], rtol=1e-10, atol=1e-14)


def test_single_dof_inelastic_loss_is_half_meff_v2():
    M = _spd(5, 3)
    W = impact_compliance(M, [3])
    v = -0.7
    meff = 1.0 / np.linalg.inv(M)[3, 3]
    assert inelastic_impact_loss(W, [v]) == pytest.approx(0.5 * meff * v * v, rel=1e-12)
    # separating dof: no impulse, no loss
    assert inelastic_impact_loss(W, [0.2]) == 0.0


def test_inelastic_loss_equals_kinetic_energy_drop_of_moreau_jump():
    M = _spd(8, 4)
    rng = np.random.default_rng(5)
    v = rng.standard_normal(8)
    I = [0, 3, 6]
    v[I] = [-0.5, -0.2, 0.3]  # one dof separating
    W = impact_compliance(M, I)
    loss = inelastic_impact_loss(W, v[I])
    # brute force: enumerate active sets of the LCP
    Minv = np.linalg.inv(M)
    best = None
    for mask in range(1, 8):
        J = [I[k] for k in range(3) if mask >> k & 1]
        WJ = Minv[np.ix_(J, J)]
        lam = -np.linalg.solve(WJ, v[J])
        dv = Minv[:, J] @ lam
        vp = v + dv
        if np.all(lam >= -1e-12) and np.all(vp[I] >= -1e-12):
            best = 0.5 * v @ M @ v - 0.5 * vp @ M @ vp
    assert best is not None
    assert loss == pytest.approx(best, rel=1e-10)


def test_consistent_mass_impact_loss_vanishes_with_refinement():
    losses = [0.5 * ElasticBar(n).effective_mass for n in (10, 20, 40, 80)]
    ratios = np.array(losses[:-1]) / np.array(losses[1:])
    np.testing.assert_allclose(ratios, 2.0, rtol=1e-6)  # O(h)


# --------------------------------------------------------------------------
# Exact semi-discrete reference
# --------------------------------------------------------------------------


def test_event_driven_free_oscillator_without_contact_is_exact():
    # sdof spring, stays above the bound: u = A cos(w t) + 0.01
    m, k = 2.0, 50.0
    w = np.sqrt(k / m)
    sol = event_driven_signorini(
        [[m]], [[k]], [[0.0]], [0.003], [0.0], 0, -1.0, 1.0, n_sub=200
    )
    assert sol.n_impacts == 0
    assert sol.u[0] == pytest.approx(0.003 * np.cos(w), rel=1e-10)
    assert sol.balance_residual == pytest.approx(0.0, abs=1e-14)


def test_event_driven_point_mass_impact_is_perfectly_inelastic():
    # free mass under constant force onto the bound: one impact, then rest
    m, f, g0 = 0.5, -2.0, 1e-3
    sol = event_driven_signorini(
        [[m]], [[0.0]], [[0.0]], [0.0], [0.0], 0, -g0, 0.2, force=[f], n_sub=400
    )
    v_imp = -np.sqrt(2.0 * abs(f) / m * g0)
    assert sol.n_impacts == 1
    assert sol.events[0].approach_velocity == pytest.approx(v_imp, rel=1e-6)
    assert sol.events[0].time == pytest.approx(np.sqrt(2 * g0 * m / abs(f)), rel=1e-6)
    assert sol.v[0] == 0.0 and sol.u[0] == -g0
    assert sol.impact_loss == pytest.approx(abs(f) * g0, rel=1e-6)
    assert abs(sol.balance_residual) < 1e-10


@pytest.mark.parametrize("eta", [0.0, 50.0])
def test_bar_semi_discrete_single_impact_and_closure(eta):
    b = ElasticBar(10, eta=eta)
    ref = b.semi_discrete()
    assert ref.n_impacts == 1
    assert ref.events[0].approach_velocity == pytest.approx(-b.V, rel=1e-9)
    assert ref.impact_loss == pytest.approx(0.5 * b.effective_mass * b.V**2, rel=1e-9)
    assert abs(ref.balance_residual) < 1e-9 * b.E0
    if eta == 0.0:
        assert ref.viscous_dissipation == 0.0


def test_bar_semi_discrete_elastic_rebound_converges_to_continuum():
    # continuum elastic rebound is +V with no loss; the semi-discrete loss is O(h)
    rb = [ElasticBar(n).rebound(ElasticBar(n).semi_discrete().v) for n in (10, 20, 40)]
    loss = [
        ElasticBar(n).semi_discrete().impact_loss / ElasticBar(n).E0 for n in (10, 20)
    ]
    assert rb[0] < rb[1] < rb[2] < 1.0
    assert 1.0 - rb[2] < 0.03
    assert loss[0] / loss[1] == pytest.approx(2.0, rel=1e-6)


# --------------------------------------------------------------------------
# Generalized-alpha 0.8 with exact contact against the exact reference
# --------------------------------------------------------------------------


def test_generalized_alpha_impact_spurious_newmark_velocity():
    # At the landing step v_{n+1} = (g/b) du/dt + (1 - g/b) v_n + ...: the
    # Newmark velocity of the stopped node is reversed (about -0.98 v^-).
    b = ElasticBar(10)
    dt = 6.25e-6
    tr = bar_drop(b, dt)
    act = tr.reaction[:, 0] > 0
    i = int(np.flatnonzero(act)[0])
    assert tr.u[i, 0] == pytest.approx(-b.gap, abs=1e-15)
    assert tr.v[i, 0] > 0.9 * b.V  # reversed, not zero
    # ... so the node releases and impacts again (micro-impact chatter)
    n_imp = int(np.count_nonzero(~act[:-1] & act[1:]))
    assert n_imp > 1


def test_generalized_alpha_elastic_bar_loss_exceeds_semi_discrete_and_is_O_h():
    # eta = 0: the time-discrete loss converges in dt to a scheme-dependent
    # value above the e = 0 semi-discrete loss; both are O(h).
    out = {}
    for n in (10, 20):
        b = ElasticBar(n)
        ref = b.semi_discrete().impact_loss
        tr = bar_drop(b, 6.25e-6)
        loss = tr.energy[0] - tr.energy[-1]
        out[n] = (loss, ref)
        assert loss > 1.2 * ref
        assert tr.viscous_work[-1] == 0.0
    assert out[10][0] / out[20][0] > 1.6


def test_generalized_alpha_viscous_bar_books_impact_loss_as_viscous():
    # eta > 0: total loss and rebound agree with the exact semi-discrete
    # solution, but the e = 0 impact loss appears as extra viscous dissipation.
    b = ElasticBar(20, eta=50.0)
    ref = b.semi_discrete()
    tr = bar_drop(b, 6.25e-6)
    total_ga = tr.energy[0] - tr.energy[-1]
    total_ref = ref.impact_loss + ref.viscous_dissipation
    assert total_ga == pytest.approx(total_ref, rel=5e-3)
    assert b.rebound(tr.v[-1]) == pytest.approx(b.rebound(ref.v), abs=2e-3)
    excess_visc = tr.viscous_work[-1] - ref.viscous_dissipation
    assert excess_visc == pytest.approx(ref.impact_loss, rel=0.1)
    # the constraint work itself carries only part of the impact loss
    assert -tr.contact_work[-1] < 0.6 * ref.impact_loss


# --------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------


class _Resp:
    """Minimal ShoeResponse stand-in with the energy arrays."""

    def __init__(self, rng, K=6):
        t = np.linspace(0.0, 1.0, K)
        self.time = t
        self.kinetic_energy = 1.0 + rng.random(K)
        self.stored_energy = rng.random(K)
        self.contact_stored_energy = np.r_[0.0, rng.random(K - 1)]
        self.viscous_dissipation = np.cumsum(np.r_[0.0, rng.random(K - 1)])
        self.contact_dissipation = np.cumsum(np.r_[0.0, rng.random(K - 1)])
        self.attachment_work = np.cumsum(np.r_[0.0, rng.standard_normal(K - 1)])
        self.ground_work = np.cumsum(np.r_[0.0, rng.standard_normal(K - 1)])
        self.ground_drive_work = np.cumsum(np.r_[0.0, rng.standard_normal(K - 1)])
        self.gravity_work = np.cumsum(np.r_[0.0, rng.standard_normal(K - 1)])
        dK = self.kinetic_energy - self.kinetic_energy[0]
        dV = self.stored_energy - self.stored_energy[0]
        dEc = self.contact_stored_energy - self.contact_stored_energy[0]
        self.algorithmic_dissipation = (
            self.attachment_work
            + self.ground_work
            + self.gravity_work
            - self.viscous_dissipation
            - dK
            - dV
        )
        self.unattributed_contact_loss = -(
            self.ground_work - self.ground_drive_work + dEc + self.contact_dissipation
        )


def test_ledger_identity_and_terms_reported_separately():
    r = _Resp(np.random.default_rng(7))
    L = energy_ledger(r, {"probe": np.arange(6.0)})
    assert isinstance(L, EnergyLedger)
    np.testing.assert_allclose(L.closure_residual, 0.0, atol=1e-13)
    f = L.final()
    for name in LEDGER_TERMS:
        assert name in f
    assert f["probe"] == 5.0
    # each separately reported term is the response's own array
    np.testing.assert_array_equal(L.viscous_dissipation, r.viscous_dissipation)
    np.testing.assert_array_equal(L.contact_dissipation, r.contact_dissipation)
    np.testing.assert_array_equal(L.attachment_work, r.attachment_work)
    assert L.total_loss[-1] == pytest.approx(
        f["viscous_dissipation"]
        + f["contact_dissipation"]
        + f["unattributed_contact_loss"]
        + f["algorithmic_dissipation"]
    )


def test_ledger_rejects_inconsistent_derived_terms():
    r = _Resp(np.random.default_rng(8))
    r.algorithmic_dissipation = r.algorithmic_dissipation + np.r_[0, 0, 0, 0, 0, 1e-6]
    with pytest.raises(ValueError, match="algorithmic_dissipation"):
        energy_ledger(r)
    r = _Resp(np.random.default_rng(8))
    with pytest.raises(ValueError, match="one entry per grid time"):
        energy_ledger(r, {"bad": np.zeros(3)})


def test_ledger_on_rigid_mock_run_closes():
    # FE-09 rigid mock shoe with Hunt-Crossley contact through the real driver
    import shoe_mocks as sm

    from running_contact_validation.dynamics.shoe_component import simulate
    from running_contact_validation.dynamics.shoe_interface import AttachmentMotion

    defn, f = sm.definition(), sm.analytic_motion()
    be = sm.RigidMockShoe(defn, f, sm.analytic_mass())
    mo = AttachmentMotion.from_mapping(sm.sample(f, np.linspace(0.0, 0.05, 201)))
    r = simulate(defn, mo, be)
    L = energy_ledger(r)
    scale = max(1.0, float(np.max(np.abs(L.supplied))))
    assert np.max(np.abs(L.closure_residual)) < 1e-12 * scale
    # the mock models its contact dissipation separately: it is not in L_c
    np.testing.assert_array_equal(L.contact_dissipation, r.contact_dissipation)


def test_sparse_and_dense_mass_give_same_compliance():
    M = _spd(5, 9)
    np.testing.assert_allclose(
        impact_compliance(sp.csr_matrix(M), [0, 2]),
        impact_compliance(M, [0, 2]),
        rtol=1e-13,
    )


def test_driver_records_backend_diagnostics_and_ledger_accumulates_them():
    # a backend that reports diagnostics: the driver keeps one value per grid
    # time (initial value from initialize) and energy_ledger accumulates the
    # increments and splits the stored energy
    import dataclasses

    import shoe_mocks as sm

    from running_contact_validation.dynamics.shoe_component import simulate
    from running_contact_validation.dynamics.shoe_interface import AttachmentMotion

    class DiagMock(sm.RigidMockShoe):
        def initialize(self, definition, attachment):
            res = super().initialize(definition, attachment)
            return dataclasses.replace(
                res, diagnostics={"impacts": 0.0, "plate_energy": 0.25}
            )

        def step(self, t_start, attachment):
            res = super().step(t_start, attachment)
            return dataclasses.replace(
                res, diagnostics={"impacts": 1.0, "plate_energy": 0.5}
            )

    defn, f = sm.definition(), sm.analytic_motion()
    mo = AttachmentMotion.from_mapping(sm.sample(f, np.linspace(0.0, 0.01, 11)))
    r = simulate(defn, mo, DiagMock(defn, f, sm.analytic_mass()))
    d = r.extra["diagnostics"]
    assert d["impacts"].shape == r.time.shape
    np.testing.assert_array_equal(d["impacts"], np.r_[0.0, np.ones(10)])
    L = energy_ledger(r)
    np.testing.assert_array_equal(L.extra["impacts"], np.arange(11.0))
    np.testing.assert_allclose(
        L.extra["delta_plate_energy"], np.r_[0.0, 0.25 * np.ones(10)]
    )
    np.testing.assert_allclose(
        L.extra["delta_plate_energy"] + L.extra["delta_foam_energy"], L.delta_stored
    )


def test_driver_without_diagnostics_has_empty_extra():
    import shoe_mocks as sm

    from running_contact_validation.dynamics.shoe_component import simulate
    from running_contact_validation.dynamics.shoe_interface import AttachmentMotion

    defn, f = sm.definition(), sm.analytic_motion()
    mo = AttachmentMotion.from_mapping(sm.sample(f, np.linspace(0.0, 0.01, 11)))
    r = simulate(defn, mo, sm.RigidMockShoe(defn, f, sm.analytic_mass()))
    assert "diagnostics" not in r.extra
    assert energy_ledger(r).extra == {}
