"""FE-08 unit tests: candidate implicit integrators (no FEniCSx).

Independent references: the closed-form amplification matrix of each scheme
(derived separately from the integrator), exact SDOF solutions, finite
differences of the test-system tangents, and conservation laws of central
force spring networks (linear and angular momentum, energy). Nothing here
selects a production integrator (spec Section 25.6 item 4).
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.solvers.implicit_dynamics import (
    BoundConstraint,
    NewtonOptions,
    Scheme,
    StepFailure,
    amplification_matrix,
    angular_momentum,
    integrate,
    linear_momentum,
    spectral_properties,
)

sys.path.insert(0, str(Path(__file__).parent))
from dynamics_systems import LinearSystem, square_network

SECOND_ORDER = [
    Scheme.average_acceleration(),
    Scheme.midpoint(),
    Scheme.hht(0.1),
    Scheme.hht(1.0 / 3.0),
    Scheme.generalized_alpha(0.9),
    Scheme.generalized_alpha(0.5),
    Scheme.generalized_alpha(0.0),
]
ALL = SECOND_ORDER + [Scheme.newmark_damped(0.6)]
OMEGA = 2.0 * math.pi  # rad/s


# --------------------------------------------------------------------------
# Scheme parameters and linear spectral analysis
# --------------------------------------------------------------------------


def test_generalized_alpha_special_cases():
    s1 = Scheme.generalized_alpha(1.0)
    m = Scheme.midpoint()
    assert (s1.alpha_m, s1.alpha_f, s1.beta, s1.gamma) == pytest.approx(
        (m.alpha_m, m.alpha_f, m.beta, m.gamma), abs=1e-15
    )
    for s in SECOND_ORDER:
        assert s.order == 2
    assert Scheme.newmark_damped(0.6).order == 1
    with pytest.raises(ValueError):
        Scheme.hht(0.5)
    with pytest.raises(ValueError):
        Scheme.generalized_alpha(1.2)


@pytest.mark.parametrize(
    "scheme, rho_inf",
    [
        (Scheme.average_acceleration(), 1.0),
        (Scheme.midpoint(), 1.0),
        (Scheme.hht(0.1), 0.9 / 1.1),
        (Scheme.hht(1.0 / 3.0), 0.5),
        (Scheme.generalized_alpha(0.8), 0.8),
        (Scheme.generalized_alpha(0.3), 0.3),
    ],
)
def test_high_frequency_spectral_radius(scheme, rho_inf):
    # Limit Omega -> infinity approached as O(1/Omega) (slower for the
    # defective double root of HHT alpha = 1/3).
    rho = spectral_properties(scheme, 1e9)["rho"]
    assert rho == pytest.approx(rho_inf, abs=1e-4)
    # Unconditional stability over a wide Omega range (linear analysis).
    for W in np.logspace(-2, 4, 60):
        assert spectral_properties(scheme, W)["rho"] <= 1.0 + 1e-12


@pytest.mark.parametrize("scheme", ALL, ids=lambda s: s.name)
def test_integrator_reproduces_amplification_matrix(scheme):
    """N steps of the nonlinear-capable integrator equal A^N exactly (linear SDOF, damped)."""
    xi, dt, N = 0.05, 0.013, 40
    sys1 = LinearSystem([[1.0]], [[OMEGA**2]], [[2 * xi * OMEGA]])
    tr = integrate(sys1, scheme, [0.7], [-0.3], dt, N)
    A = amplification_matrix(scheme, OMEGA * dt, xi)
    y = np.array([0.7, -0.3 * dt, tr.a[0, 0] * dt * dt])
    for _ in range(N):
        y = A @ y
    assert tr.u[-1, 0] == pytest.approx(y[0], rel=1e-9, abs=1e-12)
    assert tr.v[-1, 0] * dt == pytest.approx(y[1], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("scheme", ALL, ids=lambda s: s.name)
def test_sdof_phase_convergence_order(scheme):
    """Free-vibration end-point error converges at the formal order."""
    sys1 = LinearSystem([[1.0]], [[OMEGA**2]])
    errs = []
    for N in (40, 80, 160):
        # End at 2.25 periods (u = cos crosses zero) so the phase error enters
        # linearly rather than quadratically.
        tr = integrate(sys1, scheme, [1.0], [0.0], 1.0 / N, 9 * N // 4)
        errs.append(abs(tr.u[-1, 0] - math.cos(OMEGA * tr.t[-1])))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > scheme.order - 0.15), rates
    if scheme.order == 2:
        assert np.all(rates < 2.3), rates
    else:  # first order: clearly below second order (pre-asymptotic at this N)
        assert np.all(rates < 1.8), rates


@pytest.mark.parametrize("scheme", ALL, ids=lambda s: s.name)
def test_sdof_numerical_damping_matches_analysis(scheme):
    """Energy decay per period equals exp(-4 pi xi_bar) from the amplification analysis."""
    N = 25  # steps per period, Omega = 2 pi / 25
    sys1 = LinearSystem([[1.0]], [[OMEGA**2]])
    tr = integrate(sys1, scheme, [1.0], [0.0], 1.0 / N, 20 * N)
    sp_ = spectral_properties(scheme, OMEGA / N)
    # Energy ratio over 20 periods of the numerical period (sample at the
    # closest step boundaries; the decay is smooth so the error is small).
    decay = tr.energy[-1] / tr.energy[0]
    phase_per_step = (OMEGA / N) / (1.0 + sp_["period_error"])
    expected = math.exp(-2.0 * sp_["xi_bar"] * phase_per_step * 20 * N)
    # Sampled energy carries a small within-period modulation (non-principal
    # roots), so compare to 2 % of the decay itself.
    assert decay == pytest.approx(expected, rel=2e-2, abs=1e-12)
    if scheme.name in ("Newmark-trapezoidal", "midpoint"):
        assert abs(decay - 1.0) < 1e-12  # linear: exactly conservative


def test_linear_damped_energy_audit():
    """Viscous energy loss equals the dissipation integral.

    Linear trapezoidal Newmark and midpoint: exact discrete identity
    ``E_{n+1} - E_n = -dt v_mid^T C v_mid`` (mean-state quadrature), so
    ``D_alg = 0`` to round-off. Generalized-alpha and HHT: the alpha-level
    evaluation of the viscous force perturbs the physical loss at O(dt^2)
    (either sign here, where the modes are well resolved and numerical
    damping is O(Omega^3)), so ``|D_alg|`` converges at second order.
    """
    M = np.diag([1.0, 2.0])
    K = np.array([[300.0, -100.0], [-100.0, 100.0]])
    C = 0.02 * K + 0.1 * M
    sys2 = LinearSystem(M, K, C)
    args = ([0.01, -0.02], [0.0, 0.3])
    for scheme in (Scheme.average_acceleration(), Scheme.midpoint()):
        tr = integrate(sys2, scheme, *args, 4e-3, 125)
        loss = tr.energy[0] - tr.energy[-1]
        assert tr.viscous_work[-1] > 0.5 * tr.energy[0]
        assert abs(tr.algorithmic_dissipation[-1]) < 1e-12 * loss
    for scheme in (Scheme.generalized_alpha(0.5), Scheme.hht(0.1)):
        rel = []
        for dt in (4e-3, 2e-3, 1e-3):
            tr = integrate(sys2, scheme, *args, dt, round(0.5 / dt))
            loss = tr.energy[0] - tr.energy[-1]
            rel.append(abs(tr.algorithmic_dissipation[-1]) / loss)
        assert rel[0] < 1e-3
        assert rel[0] / rel[1] > 3.4 and rel[1] / rel[2] > 3.4


# --------------------------------------------------------------------------
# Nonlinear spring network: momentum and energy
# --------------------------------------------------------------------------


def _spin_state(net, omega=30.0, vel=(0.3, -0.2)):
    X = net.reference_positions.reshape(-1, 2)
    r = X - X.mean(0)
    v0 = (np.column_stack([-r[:, 1], r[:, 0]]) * omega + np.asarray(vel)).reshape(-1)
    u0 = np.zeros(X.size)
    u0[0] = 0.002  # initial deformation
    return u0, v0


def test_spring_network_tangent_matches_finite_differences():
    net = square_network(c=3.0, penalty=NormalPenaltyParameters(1e6, "quadratic", 1e-4))
    rng = np.random.default_rng(0)
    u = rng.normal(scale=2e-3, size=8)
    u[1::2] -= 0.0201  # bottom nodes slightly penetrating y = 0
    v = rng.normal(size=8)
    cu, cv = 0.7, 1.3
    J = net.tangent(u, v, 0.0, cu, cv).toarray()
    h = 1e-7
    for k in range(8):
        e = np.zeros(8)
        e[k] = h
        d = cu * (
            net.internal_force(u + e, v, 0) - net.internal_force(u - e, v, 0)
        ) + cv * (net.internal_force(u, v + e, 0) - net.internal_force(u, v - e, 0))
        assert J[:, k] == pytest.approx(d / (2 * h), rel=1e-5, abs=1e-3)


@pytest.mark.parametrize("scheme", ALL, ids=lambda s: s.name)
def test_free_flight_linear_momentum_exact(scheme):
    net = square_network(c=2.0)
    u0, v0 = _spin_state(net)
    tr = integrate(net, scheme, u0, v0, 2e-4, 200)
    P = np.array([linear_momentum(net.mass, v) for v in tr.v])
    scale = float(np.abs(net.mass @ v0).sum())
    assert np.max(np.abs(P - P[0])) < 1e-12 * scale


def test_free_flight_angular_momentum_midpoint_exact_others_converge():
    X = None
    drifts = {}
    for scheme in (
        Scheme.midpoint(),
        Scheme.average_acceleration(),
        Scheme.generalized_alpha(0.8),
    ):
        d = []
        for dt in (2e-4, 1e-4):
            net = square_network(c=2.0)
            X = net.reference_positions
            u0, v0 = _spin_state(net)
            tr = integrate(net, scheme, u0, v0, dt, int(0.04 / dt))
            L = np.array(
                [angular_momentum(net.mass, X, u, v) for u, v in zip(tr.u, tr.v)]
            )
            d.append(np.max(np.abs(L - L[0])) / abs(L[0]))
        drifts[scheme.name] = d
    assert max(drifts["midpoint"]) < 1e-12
    for name in ("Newmark-trapezoidal", "gen-alpha(rho=0.8)"):
        a, b = drifts[name]
        assert a > 1e-8  # genuinely not conserved by the scheme
        assert np.log2(a / b) > 1.7  # second-order convergence


@pytest.mark.parametrize(
    "scheme", [Scheme.average_acceleration(), Scheme.midpoint()], ids=lambda s: s.name
)
def test_nonlinear_energy_error_converges_second_order(scheme):
    errs = []
    for dt in (2e-4, 1e-4, 5e-5):
        net = square_network()
        u0, v0 = _spin_state(net)
        tr = integrate(net, scheme, u0, v0, dt, int(0.04 / dt))
        errs.append(np.max(np.abs(tr.energy - tr.energy[0])) / tr.energy[0])
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > 1.8), rates


def test_dissipative_scheme_algorithmic_damping_vanishes_with_dt():
    """gen-alpha numerical dissipation is positive and -> 0 as dt -> 0 (no viscosity)."""
    vals = []
    for dt in (2e-4, 1e-4, 5e-5):
        net = square_network()
        u0, v0 = _spin_state(net)
        tr = integrate(net, Scheme.generalized_alpha(0.5), u0, v0, dt, int(0.04 / dt))
        vals.append(tr.algorithmic_dissipation[-1] / tr.energy[0])
    assert all(v > 0 for v in vals)
    assert vals[0] / vals[1] > 3.0 and vals[1] / vals[2] > 3.0


@pytest.mark.parametrize(
    "scheme", [Scheme.average_acceleration(), Scheme.midpoint()], ids=lambda s: s.name
)
def test_viscous_energy_audit_nonlinear(scheme):
    """Energy loss = int D dt + O(dt^2) for the nondissipative schemes."""
    rel = []
    for dt in (2e-4, 1e-4, 5e-5):
        net = square_network(c=4.0)
        u0, v0 = _spin_state(net)
        tr = integrate(net, scheme, u0, v0, dt, int(0.04 / dt))
        assert np.all(np.diff(tr.viscous_work) >= 0.0)
        rel.append(abs(tr.algorithmic_dissipation[-1]) / tr.viscous_work[-1])
    assert rel[-1] < 1e-3
    assert np.log2(rel[0] / rel[1]) > 1.7 and np.log2(rel[1] / rel[2]) > 1.7


# --------------------------------------------------------------------------
# Contact: penalty and exact bounds
# --------------------------------------------------------------------------


def _drop(net):
    v0 = np.zeros(8)
    v0[1::2] = -1.0
    return np.zeros(8), v0


def test_exact_bounds_complementarity():
    net = square_network(c=0.5)
    nodes = np.array([0, 1])
    bounds = BoundConstraint(
        2 * nodes + 1, -net.reference_positions[2 * nodes + 1] - 0.0
    )
    u0, v0 = _drop(net)
    u0[1::2] = 0.0
    for scheme in (
        Scheme.midpoint(),
        Scheme.generalized_alpha(0.8),
        Scheme.average_acceleration(),
    ):
        tr = integrate(net, scheme, u0 + 0.0, v0, 1e-4, 300, bounds=bounds)
        gap = tr.u[:, bounds.dofs] - bounds.lower
        assert np.all(gap >= -1e-12)
        assert np.all(tr.reaction >= -1e-9 * np.abs(tr.reaction).max())
        assert np.max(np.abs(tr.reaction * gap)) < 1e-12
        assert tr.reaction.max() > 0.0  # contact did occur


def test_penalty_drop_conservative_with_resolved_penalty():
    """Penalty potential is part of V: with a resolved penalty frequency E is conserved to O(dt^2)."""
    errs = []
    for dt in (1e-4, 5e-5, 2.5e-5):
        net = square_network(
            penalty=NormalPenaltyParameters(2e5, "quadratic", 1e-4),
            contact_nodes=np.array([0, 1]),
        )
        u0, v0 = _drop(net)
        tr = integrate(net, Scheme.midpoint(), u0, v0, dt, int(0.06 / dt))
        assert tr.potential.max() > 0.0  # contact (penalty energy) did occur
        errs.append(np.max(np.abs(tr.energy - tr.energy[0])) / tr.energy[0])
    assert errs[-1] < 1e-3
    assert errs[0] / errs[2] > 8.0


def test_failure_is_flagged_not_hidden():
    net = square_network()
    u0, v0 = _spin_state(net)
    opts = NewtonOptions(max_iter=1, line_search=False)
    with pytest.raises(StepFailure):
        integrate(net, Scheme.midpoint(), u0, v0, 1e-4, 5, newton=opts)
    tr = integrate(
        net, Scheme.midpoint(), u0, v0, 1e-4, 5, newton=opts, raise_on_failure=False
    )
    assert tr.failed and "did not converge" in tr.failure
    assert tr.t.size == 1  # nothing accepted after the failed step


def test_repeatable_bitwise():
    net = square_network(c=1.0)
    u0, v0 = _spin_state(net)
    a = integrate(net, Scheme.generalized_alpha(0.8), u0, v0, 1e-4, 100)
    b = integrate(net, Scheme.generalized_alpha(0.8), u0, v0, 1e-4, 100)
    assert np.array_equal(a.u, b.u) and np.array_equal(a.v, b.v)
