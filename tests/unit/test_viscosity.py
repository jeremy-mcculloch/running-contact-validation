"""FE-03 unit tests: NumPy state-free Green-Lagrange strain-rate viscosity.

Approved law (spec Section 25.2)::

    E_dot = (F_dot^T F + F^T F_dot)/2,  S = 2 eta E_dot,  P = F S,  D = S:E_dot.

Independent references used here: time finite differences of ``E(F(t))``
along prescribed motions, central finite differences of the stress (for the
tangents), closed-form cycle integrals of the dissipation for homogeneous
cyclic compression and simple shear, and the rotation-composition identities
of objectivity. All coefficients are SYNTHETIC, ILLUSTRATIVE values (not
identified foam properties). Units: Pa, Pa*s, s, W/m^3, J/m^3.
"""

import math

import numpy as np
import pytest

from running_contact_validation.fe import hyperfoam as nph
from running_contact_validation.fe import viscosity as vis
from running_contact_validation.fe.kinematics import (
    green_lagrange_strain,
    plane_strain_deformation_gradient,
    plane_strain_deformation_gradient_rate,
)
from running_contact_validation.fe.viscosity import (
    FoamViscosityMap,
    ViscosityParameters,
)

ETA = ViscosityParameters(eta=2.5e3)  # Pa*s, synthetic
ELASTIC = nph.HyperfoamParameters(mu=0.8e6, alpha=8.0, beta=0.15)  # synthetic


def rot3(axis, theta):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def rot3_dot(axis, theta, theta_dot):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return theta_dot * (math.cos(theta) * K + math.sin(theta) * K @ K)


def ps(H):
    return plane_strain_deformation_gradient(np.asarray(H, float))


def psr(G):
    return plane_strain_deformation_gradient_rate(np.asarray(G, float))


# (F, F_dot) pairs: compression, shear, combined, general 3D.
STATES = {
    "compress": (ps(np.diag([-0.6, 0.05])), psr(np.diag([-3.0, 0.4]))),
    "shear": (ps([[0.0, 0.8], [0.0, 0.0]]), psr([[0.0, 5.0], [0.0, 0.0]])),
    "compress_shear": (
        ps([[-0.1, 0.5], [0.05, -0.6]]),
        psr([[0.7, -2.0], [1.1, -4.0]]),
    ),
    "general_3d": (
        np.array([[1.1, 0.3, -0.1], [0.05, 0.7, 0.2], [0.1, -0.15, 0.9]]),
        np.array([[0.4, -1.2, 0.3], [2.0, -0.7, 0.1], [-0.5, 0.6, 0.2]]),
    ),
}


# ------------------------------------------------------------ parameters


def test_parameter_validation():
    assert ViscosityParameters(0).eta == 0.0
    assert isinstance(ViscosityParameters(np.int64(3)).eta, float)
    assert math.copysign(1.0, ViscosityParameters(-0.0).eta) == 1.0
    for bad in [-1e-12, -5.0]:
        with pytest.raises(ValueError, match=">= 0"):
            ViscosityParameters(bad)
    for bad in [math.nan, math.inf]:
        with pytest.raises(ValueError, match="finite"):
            ViscosityParameters(bad)
    for bad in [True, "1.0", None, 1j]:
        with pytest.raises(TypeError):
            ViscosityParameters(bad)


def test_viscosity_map():
    m = FoamViscosityMap({3: ETA, 1: ViscosityParameters(0.0)})
    assert list(m) == [1, 3] and len(m) == 2
    assert m[3] is ETA
    with pytest.raises(KeyError, match="foam region 2"):
        m[2]
    with pytest.raises(ValueError, match="at least one"):
        FoamViscosityMap({})
    with pytest.raises(ValueError, match="non-negative integer"):
        FoamViscosityMap({-1: ETA})
    with pytest.raises(ValueError, match="non-negative integer"):
        FoamViscosityMap({True: ETA})
    with pytest.raises(TypeError, match="ViscosityParameters"):
        FoamViscosityMap({0: 1.0})


# ------------------------------------------------------- kinematic rates


def test_plane_strain_rate_embedding():
    G = np.array([[1.0, 2.0], [3.0, 4.0]])
    Fd = plane_strain_deformation_gradient_rate(G)
    assert Fd.shape == (3, 3)
    np.testing.assert_array_equal(Fd[:2, :2], G)
    assert np.all(Fd[2, :] == 0) and np.all(Fd[:, 2] == 0)
    with pytest.raises(ValueError, match="trailing shape"):
        plane_strain_deformation_gradient_rate(np.zeros((3, 3)))


def test_strain_rate_is_time_derivative_of_green_lagrange():
    """E_dot(F, F_dot) equals d/dt E(F(t)) along F(t) = F0 + t F_dot (central FD)."""
    for F0, Fd in STATES.values():
        h = 1e-6
        fd = (
            green_lagrange_strain(F0 + h * Fd) - green_lagrange_strain(F0 - h * Fd)
        ) / (2 * h)
        np.testing.assert_allclose(
            vis.green_lagrange_strain_rate(F0, Fd), fd, atol=1e-8 * np.abs(fd).max()
        )


def test_strain_rate_symmetric_and_shape_checked():
    F, Fd = STATES["general_3d"]
    Ed = vis.green_lagrange_strain_rate(F, Fd)
    np.testing.assert_array_equal(Ed, Ed.T)
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        vis.green_lagrange_strain_rate(np.eye(2), np.eye(2))


# ------------------------------------------------------- limiting cases


@pytest.mark.parametrize("state", list(STATES))
def test_zero_eta_gives_zero_viscous_response(state):
    F, Fd = STATES[state]
    zero = ViscosityParameters(0.0)
    assert np.all(vis.first_piola_kirchhoff_stress(F, Fd, zero) == 0.0)
    assert np.all(vis.second_piola_kirchhoff_stress(F, Fd, zero) == 0.0)
    assert vis.dissipation_density(F, Fd, zero) == 0.0
    # total stress = elastic stress (FE-02) exactly
    P_tot = nph.first_piola_kirchhoff_stress(F, ELASTIC) + (
        vis.first_piola_kirchhoff_stress(F, Fd, zero)
    )
    np.testing.assert_array_equal(P_tot, nph.first_piola_kirchhoff_stress(F, ELASTIC))


@pytest.mark.parametrize("state", list(STATES))
def test_zero_strain_rate_gives_zero_viscous_stress(state):
    F, _ = STATES[state]
    Z = np.zeros((3, 3))
    assert np.all(vis.first_piola_kirchhoff_stress(F, Z, ETA) == 0.0)
    assert vis.dissipation_density(F, Z, ETA) == 0.0


def test_viscous_stress_linear_in_eta_and_rate():
    F, Fd = STATES["compress_shear"]
    P1 = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
    P2 = vis.first_piola_kirchhoff_stress(F, 3.0 * Fd, ETA)
    P3 = vis.first_piola_kirchhoff_stress(F, Fd, ViscosityParameters(2 * ETA.eta))
    np.testing.assert_allclose(P2, 3.0 * P1, rtol=1e-14)
    np.testing.assert_allclose(P3, 2.0 * P1, rtol=1e-14)


def test_small_strain_limit_is_linear_kelvin_voigt():
    """At F = I: sigma_visc = P_visc = 2 eta sym(grad v) (Newtonian, no bulk term
    beyond the coupled form): checks the 2 eta normalization."""
    G = np.array([[0.3, -1.1], [0.4, 0.9]])
    P = vis.first_piola_kirchhoff_stress(np.eye(3), psr(G), ETA)
    np.testing.assert_allclose(P[:2, :2], ETA.eta * (G + G.T), rtol=1e-15)


# ---------------------------------------------- power and dissipation


@pytest.mark.parametrize("state", list(STATES))
def test_power_conjugacy_and_nonnegative_dissipation(state):
    F, Fd = STATES[state]
    P = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
    S = vis.second_piola_kirchhoff_stress(F, Fd, ETA)
    Ed = vis.green_lagrange_strain_rate(F, Fd)
    D = vis.dissipation_density(F, Fd, ETA)
    assert np.sum(P * Fd) == pytest.approx(D, rel=1e-13)
    assert np.sum(S * Ed) == pytest.approx(D, rel=1e-13)
    assert D == pytest.approx(2 * ETA.eta * np.sum(Ed * Ed), rel=1e-14)
    assert D > 0


def test_dissipation_nonnegative_random_states():
    rng = np.random.default_rng(3)
    F = np.eye(3) + 0.4 * rng.standard_normal((2000, 3, 3))
    F = F[np.linalg.det(F) > 0.05]
    Fd = 10.0 * rng.standard_normal(F.shape)
    D = vis.dissipation_density(F, Fd, ETA)
    assert D.shape == F.shape[:1]
    assert np.all(D >= 0)
    P = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
    np.testing.assert_allclose(np.einsum("nij,nij->n", P, Fd), D, rtol=1e-11)


# ---------------------------------------------------------- objectivity


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 2, -0.5)])
def test_pure_rigid_rotation_has_zero_viscous_response(axis):
    """F(t) = Q(t) F0 with F0 = I (pure rotation) and F0 a fixed stretch held
    while rotating: E_dot = 0 -> S = P = 0 and D = 0 at all rates."""
    for F0 in [np.eye(3), STATES["compress_shear"][0]]:
        for theta, omega in [(0.3, 4.0), (2.5, -40.0), (math.pi, 1e3)]:
            F = rot3(axis, theta) @ F0
            Fd = rot3_dot(axis, theta, omega) @ F0
            assert np.abs(vis.green_lagrange_strain_rate(F, Fd)).max() < 1e-12 * abs(
                omega
            )
            P = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
            assert np.abs(P).max() < 1e-12 * ETA.eta * abs(omega)
            assert vis.dissipation_density(F, Fd, ETA) < 1e-22 * ETA.eta * omega**2


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 2, -0.5)])
@pytest.mark.parametrize("state", list(STATES))
def test_superposed_rigid_rotation_objectivity(axis, state):
    """F' = Q(t) F, F_dot' = Q_dot F + Q F_dot: S' = S, P' = Q P, D' = D.
    The (0, 0, 1) axis is the sagittal-plane (plane-strain preserving) case."""
    F, Fd = STATES[state]
    S = vis.second_piola_kirchhoff_stress(F, Fd, ETA)
    P = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
    D = vis.dissipation_density(F, Fd, ETA)
    for theta, omega in [(0.4, 7.0), (2.8, -60.0)]:
        Q, Qd = rot3(axis, theta), rot3_dot(axis, theta, omega)
        np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-14)
        Fp, Fdp = Q @ F, Qd @ F + Q @ Fd
        scale = np.abs(S).max()
        np.testing.assert_allclose(
            vis.second_piola_kirchhoff_stress(Fp, Fdp, ETA), S, atol=1e-12 * scale
        )
        np.testing.assert_allclose(
            vis.first_piola_kirchhoff_stress(Fp, Fdp, ETA), Q @ P, atol=1e-12 * scale
        )
        assert vis.dissipation_density(Fp, Fdp, ETA) == pytest.approx(D, rel=1e-11)


def test_non_objective_rate_counterexample_is_detected():
    """Sanity check that the rotation test is discriminating: the naive rate
    sym(F_dot) is NOT invariant under superposed spin, while E_dot is."""
    F, Fd = STATES["compress_shear"]
    Q, Qd = rot3((0, 0, 1), 0.4), rot3_dot((0, 0, 1), 0.4, 7.0)
    naive = 0.5 * (Fd + Fd.T)
    Fdp = Qd @ F + Q @ Fd
    naive_p = 0.5 * (Fdp + Fdp.T)
    assert np.abs(naive_p - naive).max() > 1.0
    np.testing.assert_allclose(
        vis.green_lagrange_strain_rate(Q @ F, Fdp),
        vis.green_lagrange_strain_rate(F, Fd),
        atol=1e-12,
    )


# ------------------------------------------- tangents vs finite differences


def _basis():
    for k in range(3):
        for l in range(3):
            d = np.zeros((3, 3))
            d[k, l] = 1.0
            yield (k, l), d


@pytest.mark.parametrize("state", list(STATES))
def test_deformation_tangent_matches_fd(state):
    F, Fd = STATES[state]
    h = 1e-6
    for (k, l), d in _basis():
        fd = (
            vis.first_piola_kirchhoff_stress(F + h * d, Fd, ETA)
            - vis.first_piola_kirchhoff_stress(F - h * d, Fd, ETA)
        ) / (2 * h)
        an = vis.stress_increment_deformation(F, Fd, d, ETA)
        scale = max(np.abs(fd).max(), ETA.eta)
        np.testing.assert_allclose(an, fd, atol=1e-8 * scale, err_msg=str((k, l)))


@pytest.mark.parametrize("state", list(STATES))
def test_rate_tangent_matches_fd_and_is_symmetric_psd(state):
    F, Fd = STATES[state]
    V = vis.rate_tangent(F, ETA)
    h = 1e-3  # P is linear in F_dot: central FD exact up to round-off
    for (k, l), d in _basis():
        fd = (
            vis.first_piola_kirchhoff_stress(F, Fd + h * d, ETA)
            - vis.first_piola_kirchhoff_stress(F, Fd - h * d, ETA)
        ) / (2 * h)
        np.testing.assert_allclose(
            vis.stress_increment_rate(F, Fd, d, ETA), fd, atol=1e-9 * ETA.eta
        )
        np.testing.assert_allclose(V[:, :, k, l], fd, atol=1e-9 * ETA.eta)
    M = V.reshape(9, 9)
    np.testing.assert_allclose(M, M.T, atol=1e-12 * ETA.eta)
    assert np.linalg.eigvalsh(M).min() > -1e-10 * ETA.eta
    # linearity: P(F, F_dot) = V : F_dot
    np.testing.assert_allclose(
        np.einsum("iJkL,kL->iJ", V, Fd),
        vis.first_piola_kirchhoff_stress(F, Fd, ETA),
        rtol=1e-12,
        atol=1e-12 * ETA.eta,
    )


# --------------------------------------- cyclic compression and shear


def _cycle(kind, amp, omega, t):
    """Homogeneous plane-strain motion: returns F(t), F_dot(t)."""
    if kind == "compression":
        # lam(t) = 1 - amp (1 - cos wt)/2  (between 1 and 1 - amp)
        lam = 1 - amp * (1 - np.cos(omega * t)) / 2
        lamd = -amp * omega * np.sin(omega * t) / 2
        F = np.zeros(t.shape + (3, 3))
        F[..., 0, 0], F[..., 1, 1], F[..., 2, 2] = 1.0, lam, 1.0
        Fd = np.zeros_like(F)
        Fd[..., 1, 1] = lamd
        return F, Fd
    # simple shear gamma(t) = amp sin wt
    F = np.broadcast_to(np.eye(3), t.shape + (3, 3)).copy()
    F[..., 0, 1] = amp * np.sin(omega * t)
    Fd = np.zeros_like(F)
    Fd[..., 0, 1] = amp * omega * np.cos(omega * t)
    return F, Fd


def _exact_cycle_dissipation(kind, amp, omega, eta):
    """Closed-form int_0^T D dt [J/m^3] over one period T = 2 pi/omega."""
    T = 2 * math.pi / omega
    if kind == "compression":
        # D = 2 eta lam^2 lamd^2; int sin^2 = T/2, int cos sin^2 = 0, int cos^2 sin^2 = T/8
        c, d = 1 - amp / 2, amp / 2
        return 2 * eta * (amp * omega / 2) ** 2 * (c**2 * T / 2 + d**2 * T / 8)
    # E_dot:E_dot = gd^2/2 + g^2 gd^2
    return 2 * eta * (amp**2 * omega**2 * T / 4 + amp**4 * omega**2 * T / 8)


@pytest.mark.parametrize("kind, amp", [("compression", 0.6), ("shear", 0.8)])
@pytest.mark.parametrize("freq", [1.0, 5.0])  # Hz
def test_cyclic_dissipation_nonnegative_and_matches_closed_form(kind, amp, freq):
    omega = 2 * math.pi * freq
    T = 1 / freq
    n = 4000
    t = np.linspace(0.0, T, n + 1)
    F, Fd = _cycle(kind, amp, omega, t)
    D = vis.dissipation_density(F, Fd, ETA)
    assert np.all(D >= 0)
    W_diss = np.trapezoid(D, t)  # periodic integrand: spectrally accurate
    assert W_diss > 0
    assert W_diss == pytest.approx(
        _exact_cycle_dissipation(kind, amp, omega, ETA.eta), rel=1e-12
    )
    # hysteresis loop area of the viscous stress: oint P_visc : dF = int D dt
    P = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
    loop = np.trapezoid(np.einsum("nij,nij->n", P, Fd), t)
    assert loop == pytest.approx(W_diss, rel=1e-12)
    # the elastic stress does no net work over a closed cycle
    Pe = nph.first_piola_kirchhoff_stress(F, ELASTIC)
    W_el = np.trapezoid(np.einsum("nij,nij->n", Pe, Fd), t)
    assert abs(W_el) < 1e-9 * W_diss * ELASTIC.mu / ETA.eta


@pytest.mark.parametrize("kind, amp", [("compression", 0.6), ("shear", 0.8)])
def test_cycle_dissipation_scales_linearly_with_frequency(kind, amp):
    """Documented limitation: state-free Kelvin-Voigt energy loss per cycle at
    fixed amplitude is proportional to frequency (no relaxation spectrum)."""
    w = [
        _exact_cycle_dissipation(kind, amp, 2 * math.pi * f, ETA.eta) for f in (1, 2, 8)
    ]
    assert w[1] / w[0] == pytest.approx(2.0, rel=1e-14)
    assert w[2] / w[0] == pytest.approx(8.0, rel=1e-14)


# -------------------------------------- time-step sensitivity (benchmark only)


@pytest.mark.parametrize("kind, amp", [("compression", 0.6), ("shear", 0.8)])
def test_discrete_rate_time_step_consistency(kind, amp):
    """F_dot approximated from sampled F(t_n) by finite differences converges to
    the exact rate, and the cycle dissipation converges to the closed form, at
    the expected orders. The difference formulas are verification devices
    only; they do NOT select a production time integrator (FE-08)."""
    omega = 2 * math.pi * 2.0
    T = 2 * math.pi / omega
    exact = _exact_cycle_dissipation(kind, amp, omega, ETA.eta)
    err_bd, err_mid, err_P = [], [], []
    for n in (50, 100, 200, 400):
        dt = T / n
        t = np.arange(n + 1) * dt
        F, _ = _cycle(kind, amp, omega, t)
        # backward difference rate at t_{n+1}: first order
        Fd_bd = (F[1:] - F[:-1]) / dt
        D_bd = vis.dissipation_density(F[1:], Fd_bd, ETA)
        err_bd.append(abs(np.sum(D_bd) * dt - exact) / exact)
        # midpoint (F_{n+1/2}, (F_{n+1} - F_n)/dt): second order
        D_mid = vis.dissipation_density(0.5 * (F[1:] + F[:-1]), Fd_bd, ETA)
        err_mid.append(abs(np.sum(D_mid) * dt - exact) / exact)
        # pointwise viscous stress error of the backward-difference rate
        _, Fd_ex = _cycle(kind, amp, omega, t[1:])
        Pd = vis.first_piola_kirchhoff_stress(F[1:], Fd_bd, ETA)
        Pe = vis.first_piola_kirchhoff_stress(F[1:], Fd_ex, ETA)
        err_P.append(np.abs(Pd - Pe).max() / np.abs(Pe).max())
    rate = lambda e: [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]
    assert min(rate(err_P)) > 0.9  # O(dt)
    assert min(rate(err_mid)) > 1.9  # O(dt^2)
    assert err_mid[-1] < 1e-4
    assert err_bd[-1] < 5e-2
    # the dissipation computed from any of these consistent rates is nonnegative
    assert np.all(D_bd >= 0) and np.all(D_mid >= 0)


def test_no_stress_relaxation_under_held_strain():
    """Documented limitation: after a ramp to a fixed strain, the viscous stress
    vanishes as soon as the strain is held; the total stress returns at once to
    the elastic value (no relaxation transient, no memory)."""
    t_ramp = 0.01
    t = np.linspace(0.0, 0.05, 501)
    lam = np.where(t < t_ramp, 1 - 0.5 * t / t_ramp, 0.5)
    lamd = np.where(t < t_ramp, -0.5 / t_ramp, 0.0)
    F = np.broadcast_to(np.eye(3), t.shape + (3, 3)).copy()
    F[:, 1, 1] = lam
    Fd = np.zeros_like(F)
    Fd[:, 1, 1] = lamd
    P_v = vis.first_piola_kirchhoff_stress(F, Fd, ETA)
    hold = t >= t_ramp
    assert np.abs(P_v[~hold, 1, 1]).min() > 0
    assert np.all(P_v[hold] == 0.0)
    P_total = nph.first_piola_kirchhoff_stress(F, ELASTIC) + P_v
    np.testing.assert_array_equal(
        P_total[hold], nph.first_piola_kirchhoff_stress(F[hold], ELASTIC)
    )
