"""FE-05 unit tests: regularized unilateral penalty normal contact (NumPy reference).

Independent checks of the candidate smooth-positive functions ``s(d)``
(``d = -g_n``), the pressure law ``p_n = k_n s(-g_n)``, the rigid-plane gap,
and the analytic inverse used by the FE benchmarks. Parameter values are
synthetic. Units: m, Pa, Pa/m.
"""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from running_contact_validation.contact import normal_penalty as npc
from running_contact_validation.contact.normal_penalty import (
    REGULARIZATIONS,
    NormalPenaltyParameters,
    RigidPlane,
)

EPS = 2.0e-4  # m, synthetic smoothing length
CASES = [("ramp", None)] + [(r, EPS) for r in REGULARIZATIONS if r != "ramp"]
IDS = [c[0] for c in CASES]
D = np.concatenate(
    [
        -np.logspace(-9, 0, 200)[::-1],
        [0.0],
        np.logspace(-9, 0, 200),
        np.linspace(-5 * EPS, 5 * EPS, 2001),
    ]
)


# ----------------------------------------------------------------- parameters


def test_parameter_validation():
    NormalPenaltyParameters(1e9, "ramp")
    NormalPenaltyParameters(1e9, "quadratic", 1e-4)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            NormalPenaltyParameters(bad, "ramp")
    with pytest.raises(ValueError):
        NormalPenaltyParameters(1e9, "cubic", 1e-4)
    with pytest.raises(ValueError):
        NormalPenaltyParameters(1e9, "ramp", 1e-4)
    for reg in ("quadratic", "softplus", "hyperbolic"):
        for bad in (None, 0.0, -1e-4, math.inf):
            with pytest.raises(ValueError):
                NormalPenaltyParameters(1e9, reg, bad)


def test_rigid_plane_gap_and_normalization():
    plane = RigidPlane((0.0, 0.01), (0.0, 2.0))
    assert plane.normal == (0.0, 1.0)
    assert plane.tangent == (1.0, 0.0)
    x = np.array([[0.3, 0.02], [-1.0, 0.0], [0.0, 0.01]])
    np.testing.assert_allclose(plane.gap(x), [0.01, -0.01, 0.0], atol=1e-17)
    np.testing.assert_allclose(plane.penetration(x), [0.0, 0.01, 0.0], atol=1e-17)
    # Inclined plane: gap is the signed distance.
    th = 0.3
    incl = RigidPlane((1.0, 2.0), (-math.sin(th), math.cos(th)))
    p = (
        np.array([1.0, 2.0])
        + 0.7 * np.array(incl.tangent)
        + 0.05 * np.array(incl.normal)
    )
    assert incl.gap(p) == pytest.approx(0.05, abs=1e-15)
    with pytest.raises(ValueError):
        RigidPlane((0.0, 0.0), (0.0, 0.0))
    with pytest.raises(ValueError):
        RigidPlane((0.0, math.nan), (0.0, 1.0))


# --------------------------------------------------------- smooth-positive s(d)


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_nonnegative_finite_monotone(reg, eps):
    """Never tensile: s >= 0 everywhere; nondecreasing in overlap; finite."""
    s = npc.smooth_positive(D, reg, eps)
    assert np.all(np.isfinite(s))
    assert np.all(s >= 0.0)
    order = np.argsort(D)
    assert np.all(np.diff(s[order]) >= 0.0)
    ds = npc.smooth_positive_derivative(D, reg, eps)
    assert np.all((ds >= 0.0) & (ds <= 1.0))


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_separation_behaviour(reg, eps):
    """Compact-support candidates vanish exactly in separation; the others decay."""
    sep = -np.logspace(-9, 0, 50)
    s = npc.smooth_positive(sep, reg, eps)
    if reg in ("ramp", "quadratic"):
        assert np.all(s == 0.0)
        assert npc.smooth_positive(0.0, reg, eps) == 0.0
    elif reg == "softplus":
        assert np.all(s > 0.0) or np.all(s[sep < -700 * eps] == 0.0)
        # exponential tail eps*exp(-g/eps) (relative to leading order)
        g = np.array([5 * EPS, 10 * EPS, 20 * EPS])
        np.testing.assert_allclose(
            npc.smooth_positive(-g, reg, eps),
            eps * np.log1p(np.exp(-g / eps)),
            rtol=1e-15,
        )
        assert npc.smooth_positive(-20 * EPS, reg, eps) < 1e-8 * EPS
    else:  # hyperbolic: algebraic tail eps^2/(4 g)
        assert np.all(s > 0.0)
        g = np.array([10.0, 100.0, 1000.0]) * EPS
        np.testing.assert_allclose(
            npc.smooth_positive(-g, reg, eps), eps**2 / (4 * g), rtol=0.01
        )


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_offset_bounds_and_ramp_limit(reg, eps):
    lo, hi = npc.regularization_bounds(reg, eps)
    err = npc.smooth_positive(D, reg, eps) - np.maximum(D, 0.0)
    tol = 4 * np.spacing(np.maximum(np.abs(D), EPS))  # rounding of d - eps/2 etc.
    assert np.all(err >= lo - tol) and np.all(err <= hi + tol)
    # bound is attained (sharp) at d = 0 or d >= eps
    if reg != "ramp":
        assert max(abs(err.min() - lo), abs(err.max() - hi)) < 1e-3 * eps
    # convergence to the exact positive part as eps -> 0: sup error = O(eps)
    if eps is not None:
        sup = [
            np.max(np.abs(npc.smooth_positive(D, reg, e) - np.maximum(D, 0.0)))
            for e in (EPS, EPS / 10, EPS / 100)
        ]
        np.testing.assert_allclose(
            np.array(sup[1:]) / np.array(sup[:-1]), 0.1, rtol=1e-6
        )


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_derivative_matches_finite_difference(reg, eps):
    d = np.linspace(-4 * EPS, 4 * EPS, 97) + 0.3e-6  # avoid kink points
    if reg == "quadratic":
        d = d[np.abs(d - EPS) > 1e-6]
    h = 1e-9
    fd = (
        npc.smooth_positive(d + h, reg, eps) - npc.smooth_positive(d - h, reg, eps)
    ) / (2 * h)
    np.testing.assert_allclose(
        npc.smooth_positive_derivative(d, reg, eps), fd, atol=1e-6
    )


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_potential_derivative_and_normalization(reg, eps):
    d = np.linspace(-4 * EPS, 4 * EPS, 81) + 0.37e-6
    h = 1e-9
    fd = (
        npc.smooth_positive_potential(d + h, reg, eps)
        - npc.smooth_positive_potential(d - h, reg, eps)
    ) / (2 * h)
    np.testing.assert_allclose(
        fd, npc.smooth_positive(d, reg, eps), atol=1e-9 * EPS + 1e-12
    )
    # Independent quadrature of s from the normalization point.
    for dd in (-2 * EPS, 0.5 * EPS, 3 * EPS):
        lo = {"hyperbolic": 0.0, "softplus": -80 * EPS}.get(reg, min(dd, 0.0) - EPS)
        a, b = min(lo, dd), max(lo, dd)
        kinks = [k for k in (0.0, EPS) if a < k < b] or None
        val = quad(
            lambda t: float(npc.smooth_positive(t, reg, eps)),
            a,
            b,
            points=kinks,
            epsabs=0.0,
            epsrel=1e-13,
            limit=200,
        )[0]
        ref = val if dd >= lo else -val
        assert float(npc.smooth_positive_potential(dd, reg, eps)) == pytest.approx(
            ref, rel=1e-9, abs=1e-14 * EPS**2
        )
    phi = npc.smooth_positive_potential(D, reg, eps)
    assert np.all(np.isfinite(phi))
    if reg != "hyperbolic":
        assert np.all(phi >= 0.0)


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_inverse(reg, eps):
    s = np.logspace(-8, -1, 60) * 1e-2
    d = npc.smooth_positive_inverse(s, reg, eps)
    np.testing.assert_allclose(npc.smooth_positive(d, reg, eps), s, rtol=1e-12)
    with pytest.raises(ValueError):
        npc.smooth_positive_inverse(-1.0, reg, eps)


# ---------------------------------------------------------------- pressure law


@pytest.mark.parametrize("reg,eps", CASES, ids=IDS)
def test_pressure_law_signs_and_scaling(reg, eps):
    params = NormalPenaltyParameters(3.0e9, reg, eps)
    g = -D
    p = npc.contact_pressure(g, params)
    assert np.all(p >= 0.0)
    np.testing.assert_allclose(p, 3.0e9 * npc.smooth_positive(D, reg, eps))
    np.testing.assert_allclose(
        npc.contact_pressure_derivative(g, params),
        3.0e9 * npc.smooth_positive_derivative(D, reg, eps),
    )
    np.testing.assert_allclose(
        npc.penalty_potential(g, params),
        3.0e9 * npc.smooth_positive_potential(D, reg, eps),
    )
    # penetration decreases as k_n increases at fixed pressure: d ~ p/k_n
    pres = 2.0e5
    ks = np.array([1e8, 1e9, 1e10, 1e11])
    dpen = np.array(
        [npc.smooth_positive_inverse(pres / k, reg, eps) for k in ks], dtype=float
    )
    assert np.all(np.diff(dpen) < 0.0)
    if reg == "ramp":
        np.testing.assert_allclose(dpen * ks, pres, rtol=1e-14)


def test_penalty_stiffness_scale_rule():
    assert npc.penalty_stiffness_from_scale(100.0, 1.0e6, 1.0e-3) == pytest.approx(
        1.0e11
    )
    for args in ((0.0, 1e6, 1e-3), (1.0, -1e6, 1e-3), (1.0, 1e6, math.inf)):
        with pytest.raises(ValueError):
            npc.penalty_stiffness_from_scale(*args)
