"""FE-08 benchmarks: candidate implicit integrators on the FEniCSx foam continuum.

Problems (``dynamics_problems.py``): a free-free two-region hyperfoam block
with linear width ``b(X)``, P1 triangles 16x6 (238 dofs), synthetic
parameters. Independent references:

* the lowest elastic mode of ``K0 phi = omega^2 M phi`` (dense SciPy
  eigensolver) and the closed-form amplification-matrix period error of each
  scheme;
* conservation laws of the force-free continuum (linear and angular
  momentum, energy) and the constitutive dissipation integral
  ``int int b D_visc dA dt``;
* finite differences of the assembled internal force (adapter tangent);
* dt / penalty-stiffness refinement and the exact-contact limit for impact.

These verify the candidate schemes and diagnostics; they do not select a
production integrator (spec Section 25.6 item 4). Serial only (SciPy
assembly adapter).
"""

import math

import dynamics_problems as dp
import numpy as np
import pytest
from mpi4py import MPI

from running_contact_validation.solvers.implicit_dynamics import (
    Scheme,
    angular_momentum,
    integrate,
    linear_momentum,
    spectral_properties,
)

pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="FE-08 adapter assembles SciPy matrices (serial)"
)

TRAP = Scheme.average_acceleration()
MID = Scheme.midpoint()
GA8 = Scheme.generalized_alpha(0.8)
GA5 = Scheme.generalized_alpha(0.5)
HHT = Scheme.hht(0.1)


@pytest.fixture(scope="module")
def block():
    return dp.make_block()


@pytest.fixture(scope="module")
def elastic(block):
    sys = dp.system(block)
    w, phi = dp.lowest_modes(sys, 1)
    return sys, w[0], phi[:, 0]


@pytest.fixture(scope="module")
def viscous(block):
    return dp.system(block, dp.ETA)


def test_adapter_tangent_matches_finite_differences(viscous):
    sys = viscous
    rng = np.random.default_rng(1)
    u = 1e-4 * rng.standard_normal(sys.n)
    v = 0.05 * rng.standard_normal(sys.n)
    cu, cv = 0.6, 900.0
    J = sys.tangent(u, v, 0.0, cu, cv)
    w = rng.standard_normal(sys.n)
    h = 1e-7
    fd = cu * (
        sys.internal_force(u + h * 1e-3 * w, v, 0)
        - sys.internal_force(u - h * 1e-3 * w, v, 0)
    ) / (2 * h * 1e-3) + cv * (
        sys.internal_force(u, v + h * w, 0) - sys.internal_force(u, v - h * w, 0)
    ) / (2 * h)
    assert np.linalg.norm(J @ w - fd) < 1e-6 * np.linalg.norm(fd)


def test_mass_matrix_total_mass(block, elastic):
    sys = elastic[0]
    ex = np.zeros(sys.n)
    ex[0::2] = 1.0
    m = ex @ (sys.mass @ ex)
    # Exact: int rho b dA over both regions with linear b (trapezoid in X).
    b_mean = 0.5 * sum(dp.WIDTH)
    exact = b_mean * dp.L * 0.5 * dp.H * (dp.RHO_LOWER + dp.RHO_UPPER)
    assert m == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("scheme", [TRAP, MID, HHT, GA8, GA5], ids=lambda s: s.name)
def test_free_vibration_frequency_converges_as_analysed(elastic, scheme):
    """Numerical frequency of the lowest mode matches the amplification-matrix prediction."""
    sys, w, phi = elastic
    T = 2 * math.pi / w
    errs = []
    for N in (20, 40):
        tr = integrate(sys, scheme, np.zeros(sys.n), 1e-3 * phi, T / N, 4 * N)
        err = dp.modal_frequency(tr, sys, phi, w) / w - 1.0
        pred = (
            1.0 / (1.0 + spectral_properties(scheme, w * T / N)["period_error"]) - 1.0
        )
        assert err == pytest.approx(pred, rel=1e-2)
        errs.append(err)
    assert math.log2(errs[0] / errs[1]) == pytest.approx(2.0, abs=0.1)


@pytest.fixture(scope="module")
def free_flight(elastic):
    sys, w, phi = elastic
    T1 = 2 * math.pi / w
    amp = w * 1.5e-3 / np.abs(phi).max()
    u0, v0 = dp.spin_state(sys, phi, 50.0, (0.5, -0.3), amp)
    runs = {}
    for scheme in (TRAP, MID, GA5):
        for N in (40, 80):
            runs[(scheme.name, N)] = integrate(sys, scheme, u0, v0, T1 / N, 3 * N)
    return sys, v0, runs


def test_free_flight_linear_momentum_exact(free_flight):
    sys, v0, runs = free_flight
    scale = np.abs(sys.mass @ v0).sum()
    for tr in runs.values():
        P = np.array([linear_momentum(sys.mass, v) for v in tr.v])
        assert np.max(np.abs(P - P[0])) < 1e-12 * scale


def test_free_flight_angular_momentum(free_flight):
    sys, _, runs = free_flight
    X = sys.reference_positions

    def drift(tr):
        L = np.array(
            [
                angular_momentum(sys.mass, X, u, v)
                for u, v in zip(tr.u, tr.v, strict=True)
            ]
        )
        return np.max(np.abs(L - L[0])) / abs(L[0])

    # Implicit midpoint conserves L exactly (objective internal forces).
    assert drift(runs[(MID.name, 40)]) < 1e-12
    # Trapezoidal Newmark does not, but the drift converges at second order.
    a, b = drift(runs[(TRAP.name, 40)]), drift(runs[(TRAP.name, 80)])
    assert a > 1e-6
    assert math.log2(a / b) > 1.8


def test_free_flight_energy_behaviour(free_flight):
    _, _, runs = free_flight
    for scheme in (TRAP, MID):
        e = [
            np.max(np.abs(tr.energy - tr.energy[0])) / tr.energy[0]
            for tr in (runs[(scheme.name, 40)], runs[(scheme.name, 80)])
        ]
        assert e[1] < 1e-3
        assert math.log2(e[0] / e[1]) > 1.8
    # Dissipative generalized-alpha: positive numerical damping vanishing faster than dt^2.
    d40 = runs[(GA5.name, 40)].algorithmic_dissipation[-1]
    d80 = runs[(GA5.name, 80)].algorithmic_dissipation[-1]
    assert d40 > 0 and d80 > 0
    assert math.log2(d40 / d80) > 2.0


@pytest.mark.parametrize("scheme", [MID, GA8], ids=lambda s: s.name)
def test_viscous_energy_loss_matches_dissipation_integral(elastic, viscous, scheme):
    _, w, phi = elastic
    sys = viscous
    T1 = 2 * math.pi / w
    amp = w * 1.5e-3 / np.abs(phi).max()
    u0, v0 = dp.spin_state(sys, phi, 50.0, (0.5, -0.3), amp)
    rel, Wv = [], []
    for N in (40, 80):
        tr = integrate(sys, scheme, u0, v0, T1 / N, 3 * N)
        assert np.all(np.diff(tr.viscous_work) >= 0.0)
        loss = tr.energy[0] - tr.energy[-1]
        rel.append(abs(tr.algorithmic_dissipation[-1]) / loss)
        Wv.append(tr.viscous_work[-1] / tr.energy[0])
    assert Wv[1] > 0.1  # substantial physical dissipation
    assert rel[1] < 3e-3
    assert math.log2(rel[0] / rel[1]) > 1.8
    assert Wv[0] == pytest.approx(Wv[1], rel=1e-2)


def _impact(block, enforcement, scheme, dt, kappa=10.0, eta=dp.ETA, T_end=1.5e-3):
    P = dp.impact_problem(block, enforcement, kappa=kappa, eta=eta)
    tr = integrate(P.sys, scheme, P.u0, P.v0, dt, round(T_end / dt), bounds=P.bounds)
    return P, tr, dp.impact_metrics(tr, P)


@pytest.mark.parametrize("scheme", [MID, GA8], ids=lambda s: s.name)
def test_penalty_impact_converges_with_dt(block, scheme):
    m1 = _impact(block, "penalty", scheme, 1e-5)[2]
    m2 = _impact(block, "penalty", scheme, 5e-6)[2]
    assert 0.0 < m2.rebound_ratio < 1.0  # separated, moving upward, lost energy
    assert m1.rebound_ratio == pytest.approx(m2.rebound_ratio, abs=1e-3)
    assert abs(m2.alg_dissipation) < 5e-3
    assert m2.impulse_error < 1e-2
    assert m2.contact_episodes == 1


def test_penalty_to_exact_contact_limit(block):
    """Penetration decreases and the response approaches the exact solution as k_n grows."""
    exact = _impact(block, "exact", MID, 5e-6)[2]
    pen, gaps = [], []
    for kappa in (10.0, 100.0, 1000.0):
        m = _impact(block, "penalty", MID, 5e-6, kappa=kappa)[2]
        pen.append(m.max_penetration)
        gaps.append(abs(m.rebound_ratio - exact.rebound_ratio))
    assert pen[0] > pen[1] > pen[2] > 0.0
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 0.01


@pytest.mark.parametrize("scheme", [MID, GA8], ids=lambda s: s.name)
def test_exact_contact_dynamics(block, scheme):
    P, tr, m = _impact(block, "exact", scheme, 1e-5)
    gap = tr.u[:, P.bounds.dofs] - P.bounds.lower
    lam = tr.reaction
    assert np.all(gap >= -1e-12)
    assert np.all(lam >= -1e-9 * lam.max())
    assert np.max(np.abs(lam * gap)) < 1e-12 * lam.max()
    assert m.contact_work <= 0.0  # the constraint never adds energy
    m2 = _impact(block, "exact", scheme, 5e-6)[2]
    assert m.rebound_ratio == pytest.approx(m2.rebound_ratio, abs=2e-3)


def test_repeatable(block):
    a = _impact(block, "exact", GA8, 2e-5, T_end=4e-4)[1]
    b = _impact(block, "exact", GA8, 2e-5, T_end=4e-4)[1]
    assert np.array_equal(a.u, b.u) and np.array_equal(a.reaction, b.reaction)
