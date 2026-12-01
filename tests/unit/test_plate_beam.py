"""FE-07 unit tests: whole-plate beam candidates (pure NumPy, no FEniCSx).

Independent references: closed-form Euler-Bernoulli / Timoshenko solutions,
``delta = int P/EA dS`` for variable axial rigidity, the exact circle of a
cantilever under an end moment, Mattiasson's (1981) elastica tip values,
central finite differences of energy and internal force, and direct
integration of the line mass. All section values are SYNTHETIC.
Units: m, rad, N, N m, N m^2, kg/m.
"""

import inspect
import math

import numpy as np
import pytest

from running_contact_validation.fe.beam import FORMULATIONS, PlateBeam
from running_contact_validation.fe.plate_section import (
    ConstantProfile,
    PiecewiseLinearProfile,
    PlateSection,
)

L = 0.25  # m, forefoot-length synthetic plate
EA, EI, GA, MU = 1.2e7, 4.0, 1.5e6, 0.35  # N, N m^2, N, kg/m (synthetic)
SEC = PlateSection(EA=EA, EI=EI, mu=MU, GA_s=GA, source="synthetic")
NONLINEAR = ("corotational_euler_bernoulli", "reissner")
LINEAR = ("linear_euler_bernoulli", "linear_timoshenko")
EB = ("linear_euler_bernoulli", "corotational_euler_bernoulli")


def straight(n, length=L, angle=0.0, origin=(0.0, 0.0)):
    s = np.linspace(0.0, length, n)
    return np.asarray(origin) + np.c_[s * math.cos(angle), s * math.sin(angle)]


def arc(n, radius=0.4, sweep=0.6):
    t = np.linspace(-0.5 * sweep, 0.5 * sweep, n)
    return np.c_[radius * np.sin(t), radius * (1 - np.cos(t))]


def solve_linear(beam, f, fixed):
    K = beam.tangent()
    free = np.setdiff1d(np.arange(beam.ndof), fixed)
    q = np.zeros(beam.ndof)
    q[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return q


def newton(beam, f_ext, fixed, steps=10, q0=None, tol=1e-10):
    free = np.setdiff1d(np.arange(beam.ndof), fixed)
    q = np.zeros(beam.ndof) if q0 is None else q0.copy()
    for k in range(1, steps + 1):
        fk = f_ext * k / steps
        for _ in range(50):
            r = beam.internal_force(q) - fk
            if np.linalg.norm(r[free]) <= tol * max(1.0, np.linalg.norm(fk)):
                break
            K = beam.tangent(q)
            dq = np.linalg.solve(K[np.ix_(free, free)], r[free])
            q[free] -= dq
            # round-off floor of the residual is ~ EA * 1e-15; also accept a
            # converged increment
            if np.linalg.norm(dq) <= 1e-13 * (L + np.linalg.norm(q)):
                break
        else:
            raise RuntimeError("Newton did not converge")
    return q


# ----------------------------------------------------------------------
# sectional properties
# ----------------------------------------------------------------------


def test_section_profiles_and_validation():
    p = PiecewiseLinearProfile([0.0, 0.1, 0.2], [1.0, 3.0, 2.0])
    assert p(0.05) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="extrapolation"):
        p(0.3)
    with pytest.raises(ValueError, match="EI"):
        PlateSection(EA=1.0, EI=-1.0, mu=1.0).evaluate([0.0])
    with pytest.raises(ValueError, match="GA_s"):
        PlateSection(EA=1.0, EI=1.0, mu=1.0).shear_rigidity([0.0])
    assert isinstance(SEC.EA, ConstantProfile)


def test_homogeneous_layer_properties():
    E1, G13, rho, bp, h = 60e9, 4e9, 1500.0, 0.08, 2e-3
    s = PlateSection.from_homogeneous_layer(E1, rho, bp, h, G13=G13)
    v = s.evaluate([0.0])
    assert v["EA"][0] == pytest.approx(E1 * bp * h)
    assert v["EI"][0] == pytest.approx(E1 * bp * h**3 / 12)
    assert v["mu"][0] == pytest.approx(rho * bp * h)
    assert s.shear_rigidity([0.0])[0] == pytest.approx(5 / 6 * G13 * bp * h)


def test_no_foam_width_parameter_anywhere():
    """Whole-plate properties: nothing in the beam API accepts a foam width."""
    for obj in (PlateBeam.__init__, PlateSection, PlateBeam.mass_matrix):
        params = inspect.signature(obj).parameters
        assert not any("width" in p or p in ("b", "b_X") for p in params)


# ----------------------------------------------------------------------
# analytic linear benchmarks
# ----------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMULATIONS)
def test_axial_constant_EA_exact(form):
    P = 250.0
    b = PlateBeam(straight(9), SEC, form)
    f = np.zeros(b.ndof)
    f[-3] = P
    q = solve_linear(b, f, [0, 1, 2])
    S = b.S
    np.testing.assert_allclose(q[0::3], P * S / EA, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(b.section_resultants(q)["N"], P, rtol=1e-10)


@pytest.mark.parametrize("form", ("linear_euler_bernoulli", "linear_timoshenko"))
def test_axial_variable_EA_converges(form):
    P = 250.0
    sec = PlateSection(
        EA=PiecewiseLinearProfile([0, L], [1.5e7, 0.5e7]), EI=EI, mu=MU, GA_s=GA
    )
    exact = P * L / (1.0e7) * math.log(3.0) / 1.0  # int P/EA, EA = a - k S
    exact = P * L / (1.5e7 - 0.5e7) * math.log(1.5e7 / 0.5e7)
    errs = []
    for n in (5, 9, 17, 33):
        b = PlateBeam(straight(n), sec, form)
        f = np.zeros(b.ndof)
        f[-3] = P
        errs.append(abs(solve_linear(b, f, [0, 1, 2])[-3] - exact) / exact)
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert errs[-1] < 5e-4
    assert np.all(rates > 1.9)


def test_euler_bernoulli_cantilever_exact_at_nodes():
    P, M0 = -12.0, 0.3
    K_cr0 = PlateBeam(straight(7), SEC, "corotational_euler_bernoulli").tangent()
    for form in ("linear_euler_bernoulli",):
        b = PlateBeam(straight(7), SEC, form)
        np.testing.assert_allclose(b.tangent(), K_cr0, rtol=1e-14, atol=1e-6)
        S = b.S
        f = np.zeros(b.ndof)
        f[-2] = P
        q = solve_linear(b, f, [0, 1, 2])
        np.testing.assert_allclose(
            q[1::3], P * S**2 * (3 * L - S) / (6 * EI), rtol=1e-9
        )
        np.testing.assert_allclose(
            q[2::3], P * S * (2 * L - S) / (2 * EI), rtol=1e-9, atol=1e-15
        )
        res = b.section_resultants(q)
        Sm = 0.5 * (S[1:] + S[:-1])
        np.testing.assert_allclose(res["M"], P * (L - Sm), rtol=1e-8)
        np.testing.assert_allclose(
            res["V"], P, rtol=1e-8
        )  # distal-on-proximal force . a2
        # end moment: uniform curvature
        f = np.zeros(b.ndof)
        f[-1] = M0
        q = solve_linear(b, f, [0, 1, 2])
        np.testing.assert_allclose(q[1::3], M0 * S**2 / (2 * EI), rtol=1e-9)
        np.testing.assert_allclose(b.section_resultants(q)["M"], M0, rtol=1e-9)


def test_euler_bernoulli_uniform_load_exact_at_nodes():
    p = -40.0  # N/m
    b = PlateBeam(straight(6), SEC, "linear_euler_bernoulli")
    q = solve_linear(b, b.distributed_load([0.0, p]), [0, 1, 2])
    S = b.S
    w = p * S**2 * (6 * L**2 - 4 * L * S + S**2) / (24 * EI)
    np.testing.assert_allclose(q[1::3], w, rtol=1e-9)
    assert q[-2] == pytest.approx(p * L**4 / (8 * EI), rel=1e-10)


def test_timoshenko_cantilever_converges_to_shear_deformable_solution():
    P = -12.0
    exact = P * L**3 / (3 * EI) + P * L / GA
    errs = []
    for n in (9, 17, 33, 65):
        b = PlateBeam(straight(n), SEC, "linear_timoshenko")
        f = np.zeros(b.ndof)
        f[-2] = P
        errs.append(abs(solve_linear(b, f, [0, 1, 2])[-2] - exact) / abs(exact))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert errs[-1] < 1e-4 and np.all(rates > 1.9)
    # no shear locking: a very slender case still converges to EB
    sec = PlateSection(EA=EA, EI=EI, mu=MU, GA_s=GA * 1e3)
    b = PlateBeam(straight(65), sec, "linear_timoshenko")
    f = np.zeros(b.ndof)
    f[-2] = P
    assert solve_linear(b, f, [0, 1, 2])[-2] == pytest.approx(
        P * L**3 / (3 * EI), rel=2e-4
    )


def test_timoshenko_pure_moment_exact():
    M0 = 0.3
    b = PlateBeam(straight(5), SEC, "linear_timoshenko")
    f = np.zeros(b.ndof)
    f[-1] = M0
    q = solve_linear(b, f, [0, 1, 2])
    np.testing.assert_allclose(q[2::3], M0 * b.S / EI, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(b.section_resultants(q)["M"], M0, rtol=1e-10)


def test_shear_to_bending_deflection_ratio():
    """Timoshenko minus EB cantilever tip deflection = P L / GA_s (ratio 3 EI/(GA L^2))."""
    P = -12.0
    ga = 2.0e3  # synthetic, deliberately shear-soft so the shear part is resolved
    sec = PlateSection(EA=EA, EI=EI, mu=MU, GA_s=ga)
    tips = {}
    for form in ("linear_euler_bernoulli", "linear_timoshenko"):
        b = PlateBeam(straight(129), sec, form)
        f = np.zeros(b.ndof)
        f[-2] = P
        tips[form] = solve_linear(b, f, [0, 1, 2])[-2]
    ratio = tips["linear_timoshenko"] / tips["linear_euler_bernoulli"] - 1
    assert ratio == pytest.approx(3 * EI / (ga * L**2), rel=1e-3)


# ----------------------------------------------------------------------
# rigid-body modes, patch tests, finite rotation
# ----------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMULATIONS)
@pytest.mark.parametrize("geom", ["straight", "inclined", "arc"])
def test_exactly_three_rigid_modes(form, geom):
    X = {"straight": straight(8), "inclined": straight(8, angle=0.7), "arc": arc(8)}[
        geom
    ]
    b = PlateBeam(X, SEC, form)
    K = b.tangent()
    ev = np.linalg.eigvalsh(K)
    scale = np.abs(ev).max()
    assert np.sum(np.abs(ev) < 1e-10 * scale) == 3
    R = b.infinitesimal_rigid_modes(center=(0.03, -0.01))
    assert np.abs(K @ R).max() < 1e-10 * scale * np.abs(R).max()


@pytest.mark.parametrize("form", NONLINEAR)
@pytest.mark.parametrize("angle", [0.3, 1.2, math.pi, 2.5 * math.pi, -4.0])
def test_finite_rigid_rotation_is_stress_free(form, angle):
    for X in (straight(8), arc(8)):
        b = PlateBeam(X, SEC, form)
        q = b.rigid_motion(angle, (0.1, -0.2), (0.05, 0.02))
        assert abs(b.energy(q)) < 1e-18 * EA
        assert np.abs(b.internal_force(q)).max() < 1e-7
        res = b.section_resultants(q)
        assert max(np.abs(res["N"]).max(), np.abs(res["M"]).max()) < 1e-7


@pytest.mark.parametrize("form", LINEAR)
def test_linear_beam_spurious_force_under_finite_rotation(form):
    """Small-rotation beams generate O(theta^2) spurious strain under rigid rotation."""
    b = PlateBeam(straight(8), SEC, form)
    strains = []
    for angle in (0.05, 0.1, 0.2, 0.4):
        N = b.section_resultants(b.rigid_motion(angle))["N"]
        strains.append(np.abs(N).max() / EA)
        assert strains[-1] == pytest.approx(1 - math.cos(angle), rel=1e-6)
    assert strains[-1] > 0.07  # 23 deg rotation -> 8 % spurious strain


@pytest.mark.parametrize("form", FORMULATIONS)
def test_uniform_strain_patch(form):
    """End displacement only: every element carries N = EA eps, M = 0 (incl. inclined)."""
    eps, ang = 1e-4, 0.4
    X = straight(9, angle=ang)
    b = PlateBeam(X, SEC, form)
    q0 = np.zeros(b.ndof)
    q0[-3] = eps * L * math.cos(ang)
    q0[-2] = eps * L * math.sin(ang)
    fixed = [0, 1, 2, b.ndof - 3, b.ndof - 2]
    if b.is_linear:
        K = b.tangent()
        free = np.setdiff1d(np.arange(b.ndof), fixed)
        q = q0.copy()
        q[free] = -np.linalg.solve(
            K[np.ix_(free, free)], K[np.ix_(free, fixed)] @ q0[fixed]
        )
    else:
        free = np.setdiff1d(np.arange(b.ndof), fixed)
        q = q0.copy()
        for _ in range(20):
            r = b.internal_force(q)
            if np.linalg.norm(r[free]) < 1e-9:
                break
            K = b.tangent(q)
            q[free] -= np.linalg.solve(K[np.ix_(free, free)], r[free])
    res = b.section_resultants(q)
    tol = 1e-8 if b.is_linear else 2e-4  # nonlinear: Green-type measure, O(eps^2)
    np.testing.assert_allclose(res["N"], EA * eps, rtol=tol)
    assert np.abs(res["M"]).max() < 1e-9


@pytest.mark.parametrize("form", NONLINEAR)
def test_end_moment_rolls_cantilever_into_circle(form):
    """M = 2 pi EI / L: exact solution is a closed circle (shear- and stretch-free)."""
    errs = []
    for n in (17, 33, 65):
        b = PlateBeam(straight(n), SEC, form)
        f = np.zeros(b.ndof)
        Mt = 1.5 * math.pi * EI / L  # 270 deg, avoids the self-contact configuration
        f[-1] = Mt
        q = newton(b, f, [0, 1, 2], steps=12)
        th = Mt * L / EI
        tip = b.current_positions(q)[-1]
        exact = np.array([L * math.sin(th) / th, L * (1 - math.cos(th)) / th])
        assert q[-1] == pytest.approx(th, rel=1e-8)
        errs.append(np.linalg.norm(tip - exact) / L)
        np.testing.assert_allclose(b.section_resultants(q)["M"], Mt, rtol=1e-6)
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert errs[-1] < 2e-4 and np.all(rates > 1.8)


@pytest.mark.parametrize("form", NONLINEAR)
def test_elastica_tip_load_matches_mattiasson(form):
    """Cantilever with a transverse dead tip load, P L^2 / EI = 1 and 3 (Mattiasson 1981)."""
    stiff = PlateSection(EA=EA, EI=EI, mu=MU, GA_s=10 * GA)  # shear/stretch < 2e-5 L
    table = {1.0: (0.05643, 0.30172, 0.46135), 3.0: (0.25442, 0.60325, 0.98602)}
    b = PlateBeam(straight(81), stiff, form)
    for k, (uh, wv, phi) in table.items():
        f = np.zeros(b.ndof)
        f[-2] = -k * EI / L**2
        q = newton(b, f, [0, 1, 2], steps=20)
        assert -q[-3] / L == pytest.approx(uh, abs=2e-4)
        assert -q[-2] / L == pytest.approx(wv, abs=2e-4)
        assert -q[-1] == pytest.approx(phi, abs=2e-4)


# ----------------------------------------------------------------------
# consistency of derivatives
# ----------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMULATIONS)
def test_internal_force_and_tangent_match_finite_differences(form):
    rng = np.random.default_rng(3)
    for X in (straight(5, angle=0.3), arc(5)):
        b = PlateBeam(X, SEC, form)
        q = b.rigid_motion(0.9, (0.01, 0.02)) + 2e-3 * rng.standard_normal(b.ndof)
        h = 1e-7
        I = np.eye(b.ndof)
        f_fd = np.array(
            [(b.energy(q + h * e) - b.energy(q - h * e)) / (2 * h) for e in I]
        )
        K_fd = np.array(
            [
                (b.internal_force(q + h * e) - b.internal_force(q - h * e)) / (2 * h)
                for e in I
            ]
        ).T
        f, K = b.internal_force(q), b.tangent(q)
        assert np.abs(f - f_fd).max() < 1e-6 * np.abs(f).max()
        assert np.abs(K - K_fd).max() < 1e-6 * np.abs(K).max()
        assert np.abs(K - K.T).max() < 1e-12 * np.abs(K).max()


# ----------------------------------------------------------------------
# mass and stiffness scaling (whole plate)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("form", FORMULATIONS)
def test_whole_plate_line_mass(form):
    X = arc(13, sweep=0.8)
    length = np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))
    s1 = float(
        np.sum(np.linalg.norm(np.diff(X[:6], axis=0), axis=1))
    )  # station at node 5
    mu = PiecewiseLinearProfile([0.0, s1, length], [0.5, 0.2, 0.3])
    sec = PlateSection(EA=EA, EI=EI, mu=mu, GA_s=GA, j=1e-7)
    b = PlateBeam(X, sec, form)
    # piecewise-linear profile, exact trapezoid areas (independent of Gauss)
    exact = 0.5 * (0.5 + 0.2) * s1 + 0.5 * (0.2 + 0.3) * (length - s1)
    M = b.mass_matrix()
    for comp in (0, 1):
        r = np.zeros(b.ndof)
        r[comp::3] = 1.0
        assert r @ M @ r == pytest.approx(exact, rel=1e-12)
    assert b.total_mass() == pytest.approx(exact, rel=1e-12)
    assert np.abs(M - M.T).max() == 0.0 or np.abs(M - M.T).max() < 1e-16
    assert np.linalg.eigvalsh(M).min() > -1e-14


@pytest.mark.parametrize("form", FORMULATIONS)
def test_stiffness_and_mass_scale_with_whole_plate_properties_only(form):
    X = straight(9)
    b1 = PlateBeam(X, SEC, form)
    b2 = PlateBeam(X, PlateSection(EA=2 * EA, EI=2 * EI, mu=2 * MU, GA_s=2 * GA), form)
    np.testing.assert_allclose(b2.tangent(), 2 * b1.tangent(), rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(
        b2.mass_matrix(), 2 * b1.mass_matrix(), rtol=1e-12, atol=1e-18
    )
