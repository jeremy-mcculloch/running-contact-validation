"""FE-11 friction candidate benchmarks against independent analytic solutions.

All parameters are synthetic benchmark values (see ``friction_systems.py``).
No production friction law is selected; see ``docs/friction_model_selection.md``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from friction_references import (
    CoulombOscillatorReference,
    bar_partial_slip_continuum,
    bar_partial_slip_discrete,
    sliding_block,
)
from friction_systems import (
    SoleParameters,
    bar_system,
    block_system,
    piecewise_linear,
    sole_system,
)

from running_contact_validation.contact.friction_candidates import (
    OPEN,
    SLIP,
    STICK,
    ContactBenchmarkSystem,
    FrictionLaw,
    FrictionNewtonOptions,
    FrictionStepFailure,
    cone_projection,
    integrate_friction,
    regularized_creep_rate,
    regularized_shape,
    regularized_shape_derivative,
)
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.dynamics.ground_wrench import nodal_wrench
from running_contact_validation.solvers.implicit_dynamics import (
    BoundConstraint,
    NewtonOptions,
    Scheme,
    integrate,
)

MU = 0.5  # synthetic
LAWS = {
    "coulomb": FrictionLaw.coulomb(MU),
    "regularized": FrictionLaw.regularized(MU, 1e-3),
    "penalty": FrictionLaw.tangential_penalty(MU, 1e5),
}


# --------------------------------------------------------------------------
# Pointwise laws and validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["algebraic", "tanh"])
def test_regularized_shape_odd_bounded_and_derivative(shape):
    w = np.linspace(-50, 50, 2001)
    phi = regularized_shape(w, shape)
    assert np.allclose(phi, -regularized_shape(-w, shape), atol=0, rtol=0)
    assert np.all(np.abs(phi) <= 1.0)  # < 1 exactly; tanh rounds to 1 in fp
    assert np.all(np.abs(regularized_shape(np.linspace(-5, 5, 101), shape)) < 1.0)
    assert np.all(np.diff(phi) >= 0)
    assert regularized_shape_derivative(0.0, shape) == pytest.approx(1.0)
    h = 1e-6
    wm = np.linspace(-5, 5, 41)
    fd = (regularized_shape(wm + h, shape) - regularized_shape(wm - h, shape)) / (2 * h)
    assert np.allclose(
        fd, regularized_shape_derivative(wm, shape), rtol=1e-8, atol=1e-10
    )
    q = np.array([-0.9, -0.3, 0.0, 0.5, 0.99])
    v = regularized_creep_rate(q, 2e-3, shape)
    assert np.allclose(regularized_shape(v / 2e-3, shape), q, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError):
        regularized_creep_rate(1.0, 1e-3, shape)


def test_cone_projection():
    assert np.allclose(
        cone_projection([-3.0, -1.0, 0.5, 4.0], 2.0), [-2.0, -1.0, 0.5, 2.0]
    )
    assert cone_projection(1.0, -1.0) == 0.0  # negative radius is an open node


def test_law_validation():
    with pytest.raises(ValueError):
        FrictionLaw("dahl", 0.5)
    with pytest.raises(ValueError):
        FrictionLaw.coulomb(-0.1)
    with pytest.raises(ValueError):
        FrictionLaw("frictionless", 0.3)
    with pytest.raises(ValueError):
        FrictionLaw("regularized", 0.5)
    with pytest.raises(ValueError):
        FrictionLaw.regularized(0.5, 1e-3, shape="atan")
    with pytest.raises(ValueError):
        FrictionLaw("tangential_penalty", 0.5)
    with pytest.raises(ValueError):
        FrictionLaw.coulomb(0.5, provenance="")
    assert FrictionLaw.coulomb(0.5).provenance == "synthetic"


def test_rejects_penetrating_start_and_inadmissible_reaction():
    s = block_system(1.0, 0.0, 0.0, lambda t: 1.0)
    with pytest.raises(ValueError):
        integrate_friction(
            s, LAWS["coulomb"], np.array([0.0, -1e-6]), np.zeros(2), 1e-3, 1
        )
    with pytest.raises(ValueError):  # |lambda_t| > mu lambda_n
        integrate_friction(
            s,
            LAWS["coulomb"],
            np.zeros(2),
            np.zeros(2),
            1e-3,
            1,
            initial_reaction=([1.0], [0.6]),
        )
    with pytest.raises(ValueError):  # vertically moving ground
        block_system(
            1.0, 0.0, 0.0, lambda t: 1.0, ground=GroundMotion(velocity=(0.0, 0.1))
        )


def test_unconverged_step_is_flagged_not_accepted():
    s = block_system(1.0, 0.0, 0.0, lambda t: 10.0)
    opts = FrictionNewtonOptions(max_iter=1)
    with pytest.raises(FrictionStepFailure):
        integrate_friction(
            s,
            LAWS["coulomb"],
            np.zeros(2),
            np.array([1.0, 0.0]),
            1e-3,
            5,
            initial_reaction=([10.0], [-5.0]),
            newton=opts,
        )
    tr = integrate_friction(
        s,
        LAWS["coulomb"],
        np.zeros(2),
        np.array([1.0, 0.0]),
        1e-3,
        5,
        initial_reaction=([10.0], [-5.0]),
        newton=opts,
        raise_on_failure=False,
    )
    assert tr.failed and "did not converge" in tr.failure and tr.t.size == 1


# --------------------------------------------------------------------------
# Pure sliding under prescribed normal load
# --------------------------------------------------------------------------


def test_coulomb_sliding_block_stops_at_analytic_time():
    m, N, v0 = 2.0, 30.0, 1.234  # t* = 0.1645 s lies between grid points
    s = block_system(m, 0.0, 0.0, lambda t: N)
    errs = []
    for dt in (2e-3, 1e-3, 5e-4):
        n = round(0.4 / dt)
        tr = integrate_friction(
            s,
            LAWS["coulomb"],
            np.zeros(2),
            np.array([v0, 0.0]),
            dt,
            n,
            initial_reaction=([N], [-MU * N]),
        )
        x, _, _lam = sliding_block(m, MU, N, v0, tr.t)
        errs.append(np.max(np.abs(tr.u[:, 0] - x)))
        # normal reaction equals the load; no vertical motion
        assert np.allclose(tr.normal_reaction, N, rtol=1e-12)
        assert np.max(np.abs(tr.u[:, 1])) < 1e-14
        # sticks once stopped (well after t*): the position is frozen.
        # The alpha-level reaction keeps the decaying, sign-alternating
        # generalized-alpha tail of the stop event (Section 31); it does not
        # move the block and decays geometrically.
        late = tr.t > 0.25
        assert np.all(tr.status[late] == STICK)
        assert np.max(np.abs(tr.slip_increment[late[1:]])) < 1e-14
        assert np.ptp(tr.u[late, 0]) < 1e-14
        lt_late = tr.tangential_reaction[late, 0]
        assert np.all(np.abs(lt_late) <= MU * N)
        assert abs(tr.tangential_reaction[-1, 0]) < 1e-6 * MU * N
        # dissipation = initial kinetic energy, up to the stop-step error O(dt)
        assert tr.friction_dissipation[-1] == pytest.approx(0.5 * m * v0**2, rel=1e-4)
        assert np.min(np.diff(tr.friction_dissipation)) >= 0.0
    assert errs[-1] < 1e-5
    assert errs[0] / errs[-1] > 2.0  # converges


@pytest.mark.parametrize("name", ["coulomb", "regularized", "penalty"])
def test_steady_driven_sliding_force(name):
    """A stiff driver drags the block at constant speed V: friction -> -mu N phi(V/eps)."""
    law = LAWS[name]
    m, k, c, N, V = 0.5, 2e4, 200.0, 40.0, 0.2
    drv = piecewise_linear([0.0, 1.0], [0.0, V])
    s = block_system(m, k, c, lambda t: N, driver=drv)
    tr = integrate_friction(
        s, law, np.zeros(2), np.zeros(2), 5e-4, 1000, initial_reaction=([N], [0.0])
    )
    late = tr.t > 0.3
    expected = -MU * N
    if law.kind == "regularized":
        expected *= float(regularized_shape(V / law.eps_v, law.shape))
    assert np.allclose(tr.tangential_reaction[late, 0], expected, rtol=1e-9)
    assert np.all(tr.status[late] == SLIP)
    v_late = tr.slip_increment[late[1:]] / tr.dt
    assert np.allclose(v_late, V, rtol=1e-6)


# --------------------------------------------------------------------------
# Stick under a sub-threshold load
# --------------------------------------------------------------------------


def _ramped(F, t_r):
    return lambda t: F * min(t / t_r, 1.0)


def test_coulomb_sticks_exactly_under_subthreshold_load():
    m, N, q = 1.0, 20.0, 0.9
    F = q * MU * N
    s = block_system(m, 0.0, 0.0, lambda t: N, tangential_load=_ramped(F, 0.05))
    tr = integrate_friction(
        s,
        LAWS["coulomb"],
        np.zeros(2),
        np.zeros(2),
        1e-3,
        300,
        initial_reaction=([N], [0.0]),
    )
    assert np.max(np.abs(tr.u[:, 0])) < 1e-15
    assert np.all(tr.status == STICK)
    # the alpha-level reaction balances the load at t_{n+1-af}
    af = tr.scheme.alpha_f
    tf = np.r_[0.0, tr.t[1:] - af * tr.dt]
    assert np.allclose(
        tr.tangential_reaction[:, 0], -F * np.minimum(tf / 0.05, 1.0), atol=1e-12
    )
    assert np.max(np.abs(tr.friction_dissipation)) < 1e-15


@pytest.mark.parametrize("shape", ["algebraic", "tanh"])
def test_regularized_creeps_at_analytic_rate_under_subthreshold_load(shape):
    m, N, q, eps = 1.0, 20.0, 0.6, 1e-3
    F = q * MU * N
    law = FrictionLaw.regularized(MU, eps, shape)
    s = block_system(m, 0.0, 0.0, lambda t: N, tangential_load=lambda t: F)
    tr = integrate_friction(
        s, law, np.zeros(2), np.zeros(2), 1e-3, 1000, initial_reaction=([N], [0.0])
    )
    creep = float(regularized_creep_rate(q, eps, shape))
    late = tr.t[1:] > 0.5
    assert np.allclose(tr.slip_increment[late, 0] / tr.dt, creep, rtol=1e-8)
    assert np.allclose(tr.tangential_reaction[1:][late, 0], -F, rtol=1e-8)
    # unbounded creep: displacement grows linearly instead of sticking
    assert tr.u[-1, 0] == pytest.approx(creep * 1.0, rel=2e-2)


def test_tangential_penalty_sticks_elastically():
    m, N, q, kt = 1.0, 20.0, 0.6, 1e5
    F = q * MU * N
    law = FrictionLaw.tangential_penalty(MU, kt)
    s = block_system(m, 0.0, 0.0, lambda t: N, tangential_load=_ramped(F, 0.05))
    s.damping[0, 0] = 2.0 * np.sqrt(kt * m)  # critically damps the tangential spring
    tr = integrate_friction(
        s, law, np.zeros(2), np.zeros(2), 1e-3, 500, initial_reaction=([N], [0.0])
    )
    assert np.all(tr.status == STICK)
    assert tr.u[-1, 0] == pytest.approx(F / kt, rel=1e-6)  # bounded, = F/k_t
    assert tr.tangential_energy[-1] == pytest.approx(F * F / (2 * kt), rel=1e-6)
    # Elastic stick: the only "dissipation" is the backward-Euler return-map
    # error sum k_t Delta s^2 / 2 >= 0 (first order in dt), not a physical loss.
    E_t = F * F / (2 * kt)
    assert np.min(tr.friction_dissipation) >= -1e-15 * E_t
    assert tr.friction_dissipation[-1] < 0.05 * E_t


# --------------------------------------------------------------------------
# Stick -> slip -> stick, and reversal (event-driven analytic reference)
# --------------------------------------------------------------------------

OSC = {"m": 1.0, "k": 1000.0, "c": 4.0, "mu": MU, "N": 10.0}
OSC_T = [0.0, 0.1, 0.5, 0.9, 1.2]
OSC_X = [0.0, 0.0, 0.04, -0.01, -0.01]
T_END = 1.6


@pytest.fixture(scope="module")
def oscillator_reference():
    return CoulombOscillatorReference(**OSC, times=OSC_T, positions=OSC_X, t_end=T_END)


def _run_oscillator(law, dt, ground=None, shift=None):
    drv = piecewise_linear(OSC_T, OSC_X)
    if shift is not None:  # lab driver = belt driver + v_g t
        base = drv

        def drv(t, base=base):
            x, v = base(t)
            return x + shift * t, v + shift

    s = block_system(
        OSC["m"], OSC["k"], OSC["c"], lambda t: OSC["N"], driver=drv, ground=ground
    )
    v0 = np.zeros(2) if shift is None else np.array([shift, 0.0])
    return integrate_friction(
        s,
        law,
        np.zeros(2),
        v0,
        dt,
        round(T_END / dt),
        initial_reaction=([OSC["N"]], [0.0]),
    )


def test_reference_contains_stick_slip_stick_and_reversal(oscillator_reference):
    kinds = [(p.kind, p.sigma) for p in oscillator_reference.phases]
    assert ("slip", 1.0) in kinds and ("slip", -1.0) in kinds
    i_fwd = kinds.index(("slip", 1.0))
    i_back = kinds.index(("slip", -1.0))
    assert any(k == "stick" for k, _ in kinds[i_fwd:i_back])  # stick between
    assert kinds[-1][0] == "stick"


def test_coulomb_oscillator_converges_to_reference(oscillator_reference):
    ref = oscillator_reference
    tf = np.linspace(0, T_END, 400001)
    lamf = ref.evaluate(tf)[2]
    Iref = np.concatenate([[0], np.cumsum(0.5 * (lamf[1:] + lamf[:-1]) * np.diff(tf))])
    slip = sum(
        abs(ref._slip_state(p, p.t1)[0] - p.x0) for p in ref.phases if p.kind == "slip"
    )
    ex, ei = [], []
    for dt in (1e-3, 2.5e-4):
        tr = _run_oscillator(LAWS["coulomb"], dt)
        x, _, _, slipping = ref.evaluate(tr.t)
        ex.append(np.max(np.abs(tr.u[:, 0] - x)))
        imp = np.concatenate([[0], np.cumsum(tr.force_average[:, 0, 0] * dt)])
        ei.append(np.max(np.abs(imp - np.interp(tr.t, tf, Iref))))
        # stick/slip classification agrees except within a step of events
        assert np.mean((tr.status[:, 0] == SLIP) == slipping) > 0.995
        # dissipation = mu N x (total slip distance)
        assert tr.friction_dissipation[-1] == pytest.approx(
            OSC["mu"] * OSC["N"] * slip, rel=1e-4
        )
        assert np.all(
            np.abs(tr.tangential_reaction) <= OSC["mu"] * OSC["N"] * (1 + 1e-12)
        )
    assert ex[-1] < 5e-7 and ex[0] / ex[-1] > 3.0
    assert ei[-1] < 1e-3 and ei[0] / ei[-1] > 2.0


@pytest.mark.parametrize("name", ["coulomb", "regularized", "penalty"])
def test_friction_opposes_slip_and_dissipation_is_nonnegative(name):
    tr = _run_oscillator(LAWS[name], 5e-4)
    lt, ds = tr.tangential_reaction[1:, 0], tr.slip_increment[:, 0]
    slipping = tr.status[1:, 0] == SLIP
    # traction opposes slip (strictly for Coulomb and penalty slip; regularized always)
    assert np.all(lt[slipping] * ds[slipping] <= 0.0)
    assert np.all(np.abs(lt) <= MU * tr.normal_reaction[1:, 0] * (1 + 1e-12))
    # cumulative dissipation is nondecreasing (per step >= -round-off) and positive
    dD = np.diff(tr.friction_dissipation)
    scale = np.max(np.abs(tr.friction_dissipation))
    assert np.min(dD) >= -1e-12 * scale
    assert tr.friction_dissipation[-1] > 0.0
    # energy audit: algorithmic dissipation is small relative to the friction loss
    assert abs(tr.algorithmic_dissipation[-1]) < 1e-3 * tr.friction_dissipation[-1]


# --------------------------------------------------------------------------
# Belt motion: Galilean / frame consistency
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["coulomb", "regularized", "penalty"])
def test_moving_belt_is_galilean_consistent(name):
    """Treadmill: the lab solution is the stationary one plus the belt motion."""
    law = LAWS[name]
    Vb = 3.0
    belt = GroundMotion.treadmill(Vb)
    ref = _run_oscillator(law, 5e-4)
    lab = _run_oscillator(law, 5e-4, ground=belt, shift=-Vb)
    shift = -Vb * lab.t
    # Agreement to the Newton tolerance. The lab-frame solve carries a 4.8 m
    # belt displacement and a belt-momentum F_ref (Section 29), which sets the
    # round-off and tolerance floor (about 1e-7 N here).
    assert np.allclose(lab.u[:, 0] - shift, ref.u[:, 0], rtol=0, atol=1e-9)
    scale = OSC["mu"] * OSC["N"]
    assert np.allclose(
        lab.tangential_reaction, ref.tangential_reaction, rtol=0, atol=1e-6 * scale
    )
    assert np.allclose(lab.slip_increment, ref.slip_increment, rtol=0, atol=1e-11)
    assert np.array_equal(lab.status, ref.status)
    # belt frame: same dissipation; lab work differs by the belt drive work
    assert lab.friction_dissipation[-1] == pytest.approx(
        ref.friction_dissipation[-1], rel=1e-8
    )
    assert np.allclose(
        lab.belt_work,
        np.cumsum(np.r_[0.0, lab.tangential_reaction[1:, 0]]) * (-Vb) * lab.dt,
        rtol=1e-10,
        atol=1e-12,
    )


def test_block_stuck_to_belt_moves_with_belt_velocity():
    """On a treadmill a sticking node has lab velocity v_g, not zero (Section 6)."""
    Vb, N = 2.5, 20.0
    s = block_system(
        1.0,
        0.0,
        0.0,
        lambda t: N,
        ground=GroundMotion.treadmill(Vb),
        tangential_load=lambda t: 0.3 * MU * N,
    )
    tr = integrate_friction(
        s,
        LAWS["coulomb"],
        np.zeros(2),
        np.array([-Vb, 0.0]),
        1e-3,
        200,
        initial_reaction=([N], [-0.3 * MU * N]),
    )
    assert np.all(tr.status == STICK)
    assert np.allclose(tr.u[:, 0], -Vb * tr.t, atol=1e-13)
    assert np.allclose(tr.v[:, 0], -Vb, atol=1e-10)
    # stationary-ground mistake (zero lab velocity) would be a slip of Vb
    assert np.max(np.abs(tr.slip_increment)) < 1e-14


# --------------------------------------------------------------------------
# Combined normal loading and tangential slip
# --------------------------------------------------------------------------


def test_normal_unloading_triggers_slip_then_liftoff():
    """N(t) = N0 - beta t with constant tangential load F: stick, slip at mu N = F, lift-off at N = 0."""
    m, N0, beta, F = 1.0, 40.0, 200.0, 8.0
    t_s, t_l = (N0 - F / MU) / beta, N0 / beta  # 0.12 s, 0.2 s
    s = block_system(m, 0.0, 0.0, lambda t: N0 - beta * t, tangential_load=lambda t: F)
    dt = 2.5e-4
    tr = integrate_friction(
        s,
        LAWS["coulomb"],
        np.zeros(2),
        np.zeros(2),
        dt,
        round(0.26 / dt),
        initial_reaction=([N0], [-F]),
    )
    t = tr.t

    def x_exact(t):
        t = np.asarray(t)
        x = np.zeros_like(t)
        a = (t > t_s) & (t <= t_l)
        x[a] = MU * beta / (6 * m) * (t[a] - t_s) ** 3
        b = t > t_l
        xl = MU * beta / (6 * m) * (t_l - t_s) ** 3
        vl = MU * beta / (2 * m) * (t_l - t_s) ** 2
        x[b] = xl + vl * (t[b] - t_l) + 0.5 * F / m * (t[b] - t_l) ** 2
        return x

    assert np.max(np.abs(tr.u[:, 0] - x_exact(t))) < 2e-6
    assert np.all(tr.normal_reaction >= 0.0)
    assert np.all(tr.status[t < t_s - 2 * dt] == STICK)
    assert np.all(tr.status[(t > t_s + 2 * dt) & (t < t_l - 2 * dt)] == SLIP)
    late = t > t_l + 2 * dt
    assert np.all(tr.status[late] == OPEN)
    assert np.all(tr.tangential_reaction[late] == 0.0)
    assert np.all(tr.normal_reaction[late] == 0.0)
    assert np.all(tr.u[late, 1] > 0.0)  # separated, never pulled to the ground
    # in slip the friction is exactly at the (decreasing) bound
    sl = (t > t_s + 2 * dt) & (t < t_l - 2 * dt)
    assert np.allclose(
        tr.tangential_reaction[sl, 0], -MU * tr.normal_reaction[sl, 0], rtol=1e-12
    )


@pytest.mark.parametrize("n_nodes", [6, 11, 31])
def test_bar_partial_slip_matches_exact_discrete_solution(n_nodes):
    L, EA, Ntot = 0.2, 5e3, 100.0
    Pmax = 0.6 * MU * Ntot
    s, p = bar_system(n_nodes, L, EA, 0.0, Ntot, pull=lambda t: Pmax * t)
    nsteps = 40
    tr = integrate_friction(
        s,
        LAWS["coulomb"],
        np.zeros(2 * n_nodes),
        np.zeros(2 * n_nodes),
        1.0 / nsteps,
        nsteps,
        quasi_static=True,
        initial_reaction=(p, np.zeros(n_nodes)),
    )
    k = EA / (L / (n_nodes - 1))
    for j in (10, 25, 40):
        P = Pmax * tr.t[j]
        u_ref, lam_ref = bar_partial_slip_discrete(k, p, MU, P)
        assert np.allclose(tr.u[j, 0::2], u_ref, rtol=1e-10, atol=1e-15)
        assert np.allclose(
            tr.tangential_reaction[j], lam_ref, rtol=1e-10, atol=1e-12 * Ntot
        )
        assert np.allclose(tr.normal_reaction[j], p, rtol=1e-12)
        # global tangential balance
        assert tr.tangential_reaction[j].sum() == pytest.approx(-P, rel=1e-12)


def test_bar_partial_slip_recovers_continuum_solution_under_mesh_refinement():
    """End displacement is nodally exact; the slip front converges at O(h)."""
    L, EA, Ntot = 0.2, 5e3, 100.0
    P = 0.6 * MU * Ntot
    a, delta = bar_partial_slip_continuum(EA, MU * Ntot / L, P, L)
    for n_nodes in (11, 21, 41, 81, 161):
        s, p = bar_system(n_nodes, L, EA, 0.0, Ntot, pull=lambda t: P * t)
        tr = integrate_friction(
            s,
            LAWS["coulomb"],
            np.zeros(2 * n_nodes),
            np.zeros(2 * n_nodes),
            0.05,
            20,
            quasi_static=True,
            initial_reaction=(p, np.zeros(n_nodes)),
        )
        assert tr.u[-1, -2] == pytest.approx(delta, rel=1e-11)
        h = L / (n_nodes - 1)
        x = np.linspace(0.0, L, n_nodes)
        slipping = tr.status[-1] == SLIP
        front = x[slipping].min()
        assert abs((L - front) - a) <= h + 1e-12


# --------------------------------------------------------------------------
# Frictionless limit and action-reaction
# --------------------------------------------------------------------------


class _LinearSystem:
    """Adapter of a ContactBenchmarkSystem (with C = 0) for the FE-08 integrator."""

    def __init__(self, s: ContactBenchmarkSystem):
        self.s = s
        self.mass = sp.csr_matrix(s.mass)
        self.reference_positions = s.reference_positions

    def internal_force(self, u, v, t):
        return self.s.stiffness @ u + self.s.damping @ v

    def tangent(self, u, v, t, c_u, c_v):
        return sp.csr_matrix(c_u * self.s.stiffness + c_v * self.s.damping)

    def external_force(self, t):
        return self.s.external_force(t)

    def stored_energy(self, u):
        return 0.5 * float(u @ self.s.stiffness @ u)

    def dissipation_rate(self, u, v):
        return float(v @ self.s.damping @ v)


def test_frictionless_limit_reproduces_fe08_exact_contact_integrator():
    """mu = 0 gives the FE-08/FE-10 frictionless exact-contact time stepping."""
    par = SoleParameters()
    s, u0, v0, _ = sole_system(11, par)
    dt, n = 2e-4, 1000
    scheme = Scheme.generalized_alpha(0.8)
    tr = integrate_friction(s, FrictionLaw.frictionless(), u0, v0, dt, n, scheme=scheme)
    ydofs = 2 * s.contact_nodes + 1
    ref = integrate(
        _LinearSystem(s),
        scheme,
        u0,
        v0,
        dt,
        n,
        bounds=BoundConstraint(ydofs, -s.reference_positions[ydofs]),
        newton=NewtonOptions(rtol=1e-12, atol=1e-12),
    )
    assert np.max(np.abs(tr.u - ref.u)) < 1e-12
    Fy = tr.normal_reaction.sum(axis=1)
    assert np.max(np.abs(Fy - ref.reaction.sum(axis=1))) < 1e-7 * np.max(Fy)
    assert np.all(tr.tangential_reaction == 0.0)
    assert np.max(Fy) > 100.0  # the benchmark really is loaded


def test_action_reaction_and_moment_transfer_with_friction():
    par = SoleParameters()
    s, u0, v0, att = sole_system(21, par)
    dt = 2e-4
    tr = integrate_friction(s, LAWS["coulomb"], u0, v0, dt, round(par.stance / dt))
    j = int(np.argmax(np.abs(tr.tangential_reaction.sum(axis=1))))
    x = s.contact_positions(tr.u[j])
    f = tr.contact_forces(j)
    on_shoe = nodal_wrench(x, f, (0.0, 0.0))
    on_ground = nodal_wrench(x, -f, (0.0, 0.0))
    assert abs(on_shoe.force[0]) > 10.0  # nonzero friction
    for P in [(0.0, 0.0), (0.1, 0.9), tuple(att(tr.t[j])[2])]:
        a, b = on_shoe.about(P), on_ground.about(P)
        assert np.allclose(np.add(a.force, b.force), 0.0, atol=1e-12)
        assert a.moment + b.moment == pytest.approx(0.0, abs=1e-12)
        # friction acting at ground level adds +P_y F_x... about an elevated point
        direct = float(np.sum((x[:, 0] - P[0]) * f[:, 1] - (x[:, 1] - P[1]) * f[:, 0]))
        assert a.moment == pytest.approx(direct, rel=1e-12, abs=1e-12)
    # friction contributes the moment arm of the elevated point
    P = (0.0, 0.9)
    no_fric = nodal_wrench(x, np.column_stack([0 * f[:, 0], f[:, 1]]), P).moment
    assert on_shoe.about(P).moment - no_fric == pytest.approx(
        0.9 * on_shoe.force[0], rel=1e-12
    )


def test_free_bar_linear_momentum_closes_with_step_average_forces():
    """Dynamic bar with friction: sum f_bar (ground + external) dt = Delta p (Section 31)."""
    n_nodes, L, EA, mass, Ntot = 11, 0.2, 5e3, 0.3, 50.0
    s, p = bar_system(
        n_nodes,
        L,
        EA,
        mass,
        Ntot,
        pull=lambda t: 40.0 * np.sin(20 * t),
        quasi_static=False,
    )
    dt, n = 1e-3, 400
    tr = integrate_friction(
        s,
        LAWS["coulomb"],
        np.zeros(2 * n_nodes),
        np.zeros(2 * n_nodes),
        dt,
        n,
        initial_reaction=(p, np.zeros(n_nodes)),
    )
    sc = tr.scheme
    am, af, g = sc.alpha_m, sc.alpha_f, sc.gamma
    fe = np.array(
        [
            s.external_force((1 - af) * t1 + af * t0)
            for t0, t1 in zip(tr.t[:-1], tr.t[1:])
        ]
    )
    fhat = s.external_force(0.0)
    fe_bar = []
    for Fk in fe:
        fh1 = (Fk - am * fhat) / (1 - am)
        fe_bar.append((1 - g) * fhat + g * fh1)
        fhat = fh1
    fe_bar = np.array(fe_bar)
    P = np.array(
        [
            [np.sum(s.mass[0::2, 0::2] @ v[0::2]), np.sum(s.mass[1::2, 1::2] @ v[1::2])]
            for v in tr.v
        ]
    )
    total = tr.force_average.sum(axis=1) + np.column_stack(
        [fe_bar[:, 0::2].sum(1), fe_bar[:, 1::2].sum(1)]
    )
    resid = np.diff(P, axis=0) - dt * total
    assert np.max(np.abs(resid)) < 1e-9 * Ntot * dt
    assert np.any(tr.status == SLIP) and np.any(tr.status == STICK)


# --------------------------------------------------------------------------
# Representative loading path: time-step and mesh refinement
# --------------------------------------------------------------------------


def _sole_impulses(n_nodes, dt, law, ground=None):
    par = SoleParameters()
    s, u0, v0, _ = sole_system(n_nodes, par, ground=ground)
    tr = integrate_friction(s, law, u0, v0, dt, round(par.stance / dt))
    fb = tr.force_average  # (steps, m, 2)
    xm = 0.5 * (
        np.array([s.contact_positions(u) for u in tr.u[:-1]])
        + np.array([s.contact_positions(u) for u in tr.u[1:]])
    )
    Fx = fb[..., 0].sum(1)
    Fy = fb[..., 1].sum(1)
    Mo = np.sum(xm[..., 0] * fb[..., 1] - xm[..., 1] * fb[..., 0], axis=1)
    return np.array([Fx.sum() * dt, Fy.sum() * dt, Mo.sum() * dt]), tr


def test_sole_impulses_converge_under_dt_and_mesh_refinement():
    """Representative heel-to-toe loading path (synthetic sole, Coulomb).

    The normal impulse and the sagittal angular impulse converge
    monotonically under dt and mesh refinement. The net tangential impulse
    (braking minus propulsion) converges only to about 1 % of the gross
    tangential impulse. Marginal stick events near the threshold lock in
    slightly different tangential pre-strain at different dt; this is the
    history dependence of rate-independent Coulomb friction (see
    docs/friction_model_selection.md).
    """
    law = LAWS["coulomb"]
    runs = [_sole_impulses(11, dt, law) for dt in (2e-4, 1e-4, 5e-5)]
    I = np.array([r[0] for r in runs])
    tr = runs[-1][1]
    gross = np.sum(np.abs(tr.force_average[..., 0].sum(1))) * tr.dt
    assert np.any(tr.status == SLIP) and np.any(tr.status == STICK)
    assert I[-1, 0] < 0.0 < np.max(tr.force_average[..., 0].sum(1))  # brake + propel
    d = np.abs(np.diff(I, axis=0))
    assert np.all(d[1, 1:] <= d[0, 1:])
    assert np.all(d[:, 1:] / np.abs(I[-1, 1:]) < 1e-3)
    assert np.ptp(I[:, 0]) < 2e-2 * gross
    mesh = np.array([_sole_impulses(n, 2e-4, law)[0] for n in (11, 21, 41)])
    dm = np.abs(np.diff(mesh, axis=0))
    assert np.all(dm[1, 1:] < 0.5 * dm[0, 1:])  # about second order for F_y, M
    assert np.ptp(mesh[:, 0]) < 2e-2 * gross
    assert tr.newton_iterations.max() <= 10
    # energy audit: algorithmic dissipation small against the physical losses
    assert abs(tr.algorithmic_dissipation[-1]) < 1e-3 * (
        tr.viscous_work[-1] + tr.friction_dissipation[-1]
    )
