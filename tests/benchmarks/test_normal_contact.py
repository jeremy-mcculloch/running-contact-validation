"""FE-05 benchmarks: regularized unilateral penalty normal contact (Section 25.3).

Contact law (see ``running_contact_validation.contact.normal_penalty``): gap
``g_n = (X + u - x_p) . n``, nominal pressure ``p_n = k_n s(-g_n) >= 0`` on the
reference contact boundary, weighted by an explicitly specified contact width
``b_c(X)``; ground-on-shoe traction ``p_n n``.

Independent references:

* closed-form resultants for rigid translations (``F = k_n s(delta) int b_c``);
* SciPy adaptive quadrature of the NumPy pressure law for a rigidly rotated
  block in partial contact (quadrature convergence);
* the plane-strain homogeneous uniaxial-stress solution of the NumPy
  hyperfoam reference plus the analytic penalty overlap ``s^{-1}(q/k_n)``
  (compression benchmark separating physical compression from penetration);
* global force and moment balance against the known applied load;
* UFL automatic differentiation and finite differences for the tangent;
* the bilateral frictionless-support (``u_y = 0``) solution as the
  ``k_n -> infinity`` limit;
* a mesh-refinement sequence.

All material, width and penalty values are SYNTHETIC and illustrative.
Units: m, Pa, Pa/m, N, N*m, J.
"""

import math

import numpy as np
import pytest
import ufl
from contact_problems import (
    CONTACT,
    CONTACT_TAG,
    E_REF,
    MIDSOLE,
    PLANE,
    BlockProblem,
    H,
    L,
    assemble_vec,
    facet_tags,
    homogeneous_compression,
    make_domain,
    owned,
)
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
from scipy.integrate import quad

from running_contact_validation.contact import normal_penalty as npc
from running_contact_validation.contact import normal_penalty_ufl as cu
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.fe.variable_width import WidthField, assemble_total
from running_contact_validation.fe.width import ConstantWidth, LinearWidth

K_N = 1.0e10  # Pa/m, synthetic penalty stiffness (~ 13 E_ref / 1 mm)
EPS = 2.0e-6  # m, synthetic smoothing length
CASES = [
    NormalPenaltyParameters(K_N, "ramp"),
    NormalPenaltyParameters(K_N, "quadratic", EPS),
    NormalPenaltyParameters(K_N, "softplus", EPS),
    NormalPenaltyParameters(K_N, "hyperbolic", EPS),
]
IDS = [c.regularization for c in CASES]
CELL_TYPES = [mesh.CellType.triangle, mesh.CellType.quadrilateral]
SERIAL = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="dense/array comparisons written for serial runs"
)
B_C_INT = 0.5 * (CONTACT(0.0) + CONTACT(L)) * L  # int_0^L b_c dX [m^2]
B_C_XINT = quad(lambda X: float(CONTACT(X)) * X, 0.0, L)[0]  # int b_c X dX [m^3]


def space(domain, degree=1):
    return fem.functionspace(domain, ("Lagrange", degree, (2,)))


def boundary(domain, width=CONTACT, degree=4):
    return cu.ContactBoundary(domain, facet_tags(domain), CONTACT_TAG, width, degree)


def rigid(V, theta=0.0, shift=(0.0, 0.0)):
    """Rigid motion u = R(theta) X - X + shift (exactly representable in P1)."""
    c, s = math.cos(theta), math.sin(theta)
    f = fem.Function(V)
    f.interpolate(
        lambda x: np.vstack(
            [
                c * x[0] - s * x[1] - x[0] + shift[0],
                s * x[0] + c * x[1] - x[1] + shift[1],
            ]
        )
    )
    return f


def wavy(V, amp):
    """Nonaffine field: bottom edge partly penetrating, partly separated."""
    f = fem.Function(V)
    f.interpolate(
        lambda x: np.vstack(
            [
                0.3 * amp * np.sin(90 * x[0]) + 0.1 * amp * x[1] / H,
                amp * np.cos(140 * x[0]) * (1 + x[1] / H) - 0.2 * amp,
            ]
        )
    )
    return f


# ------------------------------------------------------------------ inputs


def test_contact_width_is_explicit_and_validated():
    domain = make_domain((12, 4))
    tags = facet_tags(domain)
    midsole = WidthField(domain, MIDSOLE, 4)
    with pytest.raises(TypeError, match="separately specified"):
        cu.ContactBoundary(domain, tags, CONTACT_TAG, midsole, 4)
    with pytest.raises(TypeError):
        cu.ContactBoundary(domain, tags, CONTACT_TAG, 0.08, 4)
    with pytest.raises(ValueError, match="contact width invalid"):
        cu.ContactBoundary(
            domain, tags, CONTACT_TAG, LinearWidth(0.0, 0.05, L / 2, 0.06), 4
        )
    with pytest.raises(ValueError, match="quadrature_degree"):
        cu.ContactBoundary(domain, tags, CONTACT_TAG, CONTACT, 0)
    with pytest.raises(ValueError, match="no facets"):
        cu.ContactBoundary(domain, tags, 99, CONTACT, 4)
    bnd = cu.ContactBoundary(domain, tags, CONTACT_TAG, CONTACT, 4)
    assert bnd.area() == pytest.approx(B_C_INT, rel=1e-13)
    assert bnd.length() == pytest.approx(L, rel=1e-13)


# --------------------------------------------------------------- separation


@pytest.mark.parametrize("params", CASES, ids=IDS)
@pytest.mark.parametrize("g0", [5 * EPS, 1.0e-3])
def test_traction_vanishes_in_separation(params, g0):
    domain = make_domain((12, 4))
    V = space(domain)
    bnd = boundary(domain)
    u = rigid(V, shift=(0.3 * L, g0))
    d = cu.contact_diagnostics(u, PLANE, params, bnd)
    R = owned(
        assemble_vec(
            cu.contact_virtual_work(u, ufl.TestFunction(V), PLANE, params, bnd)
        ),
        V,
    )
    assert d.closed_contact_area == 0.0 and d.max_penetration == 0.0
    assert d.min_gap == pytest.approx(g0, rel=1e-12)
    assert d.tensile_integral == 0.0
    if params.regularization in ("ramp", "quadratic"):
        # compact support: exactly zero traction, residual and energy
        assert d.force == (0.0, 0.0) and d.moment_z == 0.0
        assert np.all(R == 0.0)
        assert d.penalty_energy == 0.0
        assert d.center_of_pressure is None
    else:
        # documented regularization tail: p = k_n s(-g0) > 0, all of it "separated"
        p_ref = float(npc.contact_pressure(g0, params))
        assert p_ref > 0.0
        assert d.normal_force == pytest.approx(p_ref * B_C_INT, rel=1e-12)
        assert d.separated_force == pytest.approx(d.normal_force, rel=1e-14)
        assert d.force[0] == 0.0
        if g0 >= 1e-3:
            tail = {"softplus": 1e-30, "hyperbolic": 1.1 * EPS**2 / (4 * g0)}
            assert p_ref <= params.k_n * tail[params.regularization]


# ------------------------------------------------------- rigid resultants


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("params", CASES, ids=IDS)
def test_uniform_penetration_resultants(params, cell_type):
    """Rigid translation u = (c, -delta): closed-form force, moment, COP, energy."""
    delta, c = 3.0e-5, 4.0e-3
    domain = make_domain((10, 3), cell_type)
    V = space(domain)
    bnd = boundary(domain)
    u = rigid(V, shift=(c, -delta))
    ref = (0.01, -0.002)
    d = cu.contact_diagnostics(u, PLANE, params, bnd, reference_point=ref)
    p = params.k_n * float(
        npc.smooth_positive(delta, params.regularization, params.eps)
    )
    F = p * B_C_INT
    assert d.force[0] == pytest.approx(0.0, abs=1e-14 * F)
    assert d.normal_force == pytest.approx(F, rel=1e-12)
    assert d.tangential_force == pytest.approx(0.0, abs=1e-14 * F)
    # M_z = int b_c p ((x - r)_x n_y - (x - r)_y n_x) with x = X + c
    M = p * (B_C_XINT + (c - ref[0]) * B_C_INT)
    assert d.moment_z == pytest.approx(M, rel=1e-12)
    assert d.center_of_pressure[0] == pytest.approx(ref[0] + M / F, rel=1e-12)
    assert d.center_of_pressure[1] == 0.0
    assert d.max_penetration == pytest.approx(delta, rel=1e-12)
    assert d.mean_penetration == pytest.approx(delta, rel=1e-12)
    assert d.closed_contact_area == pytest.approx(B_C_INT, rel=1e-12)
    assert d.closed_contact_length == pytest.approx(L, rel=1e-12)
    assert d.min_pressure == pytest.approx(p, rel=1e-12)
    assert d.boundary_stretch_range == pytest.approx((1.0, 1.0), abs=1e-14)
    if params.regularization != "softplus":
        phi = float(
            npc.smooth_positive_potential(delta, params.regularization, params.eps)
        )
        assert d.penalty_energy == pytest.approx(params.k_n * phi * B_C_INT, rel=1e-12)
    # The midsole width b(X) would give a different (wrong) force: b_c is used.
    b_mid = 0.5 * (MIDSOLE(0.0) + MIDSOLE(L)) * L
    assert abs(p * b_mid - d.normal_force) > 0.1 * d.normal_force


def _rotation_reference(params, theta, delta0, b_c):
    """Quadrature reference for u = R(theta)X - X + (0, -delta0) on the bottom edge."""
    c, s = math.cos(theta), math.sin(theta)
    xc = delta0 / s  # reference X where the bottom edge crosses the plane

    def p(X):
        return float(npc.contact_pressure(X * s - delta0, params))

    opts = {"points": [xc], "epsabs": 0.0, "epsrel": 1e-13, "limit": 400}
    F = quad(lambda X: float(b_c(X)) * p(X), 0.0, L, **opts)[0]
    M = quad(lambda X: float(b_c(X)) * p(X) * X * c, 0.0, L, **opts)[0]
    return F, M


@pytest.mark.parametrize("params", CASES[:2], ids=IDS[:2])
def test_partial_contact_quadrature_convergence(params):
    """Rigid rotation in partial contact: pressure kink inside an element.

    The gap is represented exactly (affine), so the only error is boundary
    quadrature of the C0 (ramp) / C1 (quadratic) pressure across the
    contact edge. Gauss quadrature integrates the smooth extension of the
    pressure past the kink, so the error is O(h^2) but depends on the kink
    position within its element and is not monotone in ``h``; we check the
    O(h^2) envelope and the fine-mesh error.
    """
    theta, xc = 2.0e-3, L / math.e
    delta0 = xc * math.sin(theta)
    F_ref, M_ref = _rotation_reference(params, theta, delta0, CONTACT)
    errs, hs = [], []
    for n in (8, 16, 32, 64, 128):
        domain = make_domain((n, 2))
        V = space(domain)
        u = rigid(V, theta=theta, shift=(0.0, -delta0))
        d = cu.contact_diagnostics(u, PLANE, params, boundary(domain, degree=2))
        errs.append(max(abs(d.normal_force / F_ref - 1), abs(d.moment_z / M_ref - 1)))
        hs.append(L / n)
        assert d.closed_contact_length == pytest.approx(xc, abs=L / n)
    errs, hs = np.array(errs), np.array(hs)
    assert np.all(errs <= 2.0 * (hs / xc) ** 2), errs
    assert errs[-1] < 3e-5 and errs[-1] < 0.05 * errs[0], errs


# --------------------------------------------------------- non-tensile


@pytest.mark.parametrize("params", CASES, ids=IDS)
@pytest.mark.parametrize(
    "plane",
    [PLANE, RigidPlane((0.0, -1.0e-3), (-math.sin(0.2), math.cos(0.2)))],
    ids=["level", "inclined"],
)
def test_normal_traction_never_tensile(params, plane):
    """Arbitrary large mixed contact/separation fields: compressive only.

    For P1 the basis functions are nonnegative, so every nodal contact force
    ``f_i = int b_c p_n N_i n dS_0`` must be a nonnegative multiple of ``n``.
    """
    domain = make_domain((30, 3))
    V = space(domain)
    bnd = boundary(domain)
    nvec, tvec = np.array(plane.normal), np.array(plane.tangent)
    for amp in (1e-6, 1e-4, 2e-3):
        u = wavy(V, amp)
        d = cu.contact_diagnostics(u, plane, params, bnd)
        assert d.tensile_integral == 0.0
        assert d.min_pressure >= 0.0
        f = -owned(
            assemble_vec(
                cu.contact_virtual_work(u, ufl.TestFunction(V), plane, params, bnd)
            ),
            V,
        ).reshape(-1, 2)
        fn, ft = f @ nvec, f @ tvec
        scale = max(np.abs(f).max(), 1e-300)
        assert np.all(fn >= -1e-14 * scale)
        assert np.all(np.abs(ft) <= 1e-14 * scale)
        assert d.normal_force >= 0.0
        if amp >= 1e-4:
            assert d.closed_contact_area > 0.0


# ------------------------------------------------------------- tangent


@SERIAL
@pytest.mark.parametrize("params", CASES, ids=IDS)
def test_contact_tangent_consistency(params):
    domain = make_domain((16, 3))
    V = space(domain)
    bnd = boundary(domain)
    u = wavy(V, 2e-5)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    R = cu.contact_virtual_work(u, v, PLANE, params, bnd)
    K = cu.tangent_form(u, du, v, PLANE, params, bnd)

    def dense(form):
        A = assemble_matrix(fem.form(form))
        A.assemble()
        return A.convert("dense").getDenseArray()

    Km = dense(K)
    Kad = dense(ufl.derivative(R, u, du))
    scale = np.abs(Km).max()
    assert scale > 0.0
    np.testing.assert_allclose(Km, Kad, atol=1e-12 * scale)
    np.testing.assert_allclose(Km, Km.T, atol=1e-12 * scale)
    assert np.linalg.eigvalsh(0.5 * (Km + Km.T)).min() >= -1e-10 * scale

    rng = np.random.default_rng(5)
    w = rng.standard_normal(u.x.array.size) * 1e-6
    u0 = u.x.array.copy()
    if params.regularization != "ramp":  # FD only for C1 laws
        h = 1e-4
        vals = []
        for sgn in (1, -1):
            u.x.array[:] = u0 + sgn * h * w
            vals.append(owned(assemble_vec(R), V))
        u.x.array[:] = u0
        fd = (vals[0] - vals[1]) / (2 * h)
        np.testing.assert_allclose(fd, Km @ w, atol=1e-6 * np.abs(Km @ w).max())
    if params.regularization != "softplus":
        # R_c is the first variation of the penalty energy
        E = cu.penalty_energy(u, PLANE, params, bnd)
        h = 1e-4
        vals = []
        for sgn in (1, -1):
            u.x.array[:] = u0 + sgn * h * w
            vals.append(assemble_total(E))
        u.x.array[:] = u0
        Rw = float(owned(assemble_vec(R), V) @ w)
        assert (vals[0] - vals[1]) / (2 * h) == pytest.approx(Rw, rel=1e-6)


# ------------------------------------------------ compression benchmark


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("params", CASES, ids=IDS)
def test_homogeneous_compression_balances_known_load(params, cell_type):
    """Hyperfoam block under a uniform nominal top load q on a frictionless rigid plane.

    With ``b_c = b`` (passed explicitly) the exact solution is homogeneous:
    plane-strain uniaxial stress ``P_22 = -q``, ``P_11 = 0`` (NumPy hyperfoam
    reference) plus a rigid sink by the penalty overlap ``s^{-1}(q/k_n)``.
    This separates physical foam compression from regularization
    penetration exactly.
    """
    q = 1.0e5
    pb = BlockProblem(
        (12, 4),
        params,
        contact_width=MIDSOLE,
        load=lambda x: q + 0 * x[0],
        cell_type=cell_type,
    )
    pb.solve([0.25, 0.5, 0.75, 1.0])
    d = pb.diagnostics()
    W = pb.applied_force()
    lam1, lam2 = homogeneous_compression(q)
    delta = float(
        npc.smooth_positive_inverse(q / params.k_n, params.regularization, params.eps)
    )
    assert W == pytest.approx(q * 0.5 * (MIDSOLE(0.0) + MIDSOLE(L)) * L, rel=1e-13)
    assert d.normal_force == pytest.approx(W, rel=1e-10)
    assert abs(d.force[0]) <= 1e-12 * W
    assert abs(pb.support_reaction_x()) <= 1e-9 * W
    assert d.moment_z == pytest.approx(-pb.applied_moment(), rel=1e-10)
    assert d.max_penetration == pytest.approx(delta, rel=1e-8)
    assert d.min_pressure == pytest.approx(q, rel=1e-8)
    assert d.max_pressure == pytest.approx(q, rel=1e-8)
    # total top displacement = physical compression + penalty penetration
    physical = (lam2 - 1.0) * H
    assert pb.top_corner_uy() == pytest.approx(physical - delta, rel=1e-9)
    assert abs(delta) < 1e-2 * abs(physical)
    assert d.boundary_stretch_range == pytest.approx((lam1, lam1), rel=1e-9)
    if params.regularization in ("ramp", "quadratic"):
        assert d.separated_force == 0.0


@pytest.mark.parametrize("params", CASES[:2], ids=IDS[:2])
def test_eccentric_load_force_and_moment_balance(params):
    """Off-centre patch load, b_c != b, single-node horizontal support.

    The contact resultant must balance the known applied force and its
    moment about a stated point (current configuration), and the horizontal
    support reaction must vanish (frictionless contact, vertical load).
    """
    q0 = 1.2e5
    pb = BlockProblem(
        (24, 6), params, load=lambda x: np.where(x[0] > 0.5 * L, q0, 0.0), support="pin"
    )
    pb.solve([0.2, 0.4, 0.6, 0.8, 1.0])
    for ref in ((0.0, 0.0), (0.7 * L, 0.01)):
        d = pb.diagnostics(reference_point=ref)
        W = pb.applied_force()
        assert d.normal_force == pytest.approx(W, rel=1e-9)
        assert abs(d.force[0]) <= 1e-12 * W
        assert d.moment_z == pytest.approx(
            -pb.applied_moment(ref), rel=1e-9, abs=1e-9 * W * L
        )
        assert d.moment_z == pytest.approx(
            (d.center_of_pressure[0] - ref[0]) * d.normal_force,
            rel=1e-12,
            abs=1e-12 * W * L,
        )
    assert abs(pb.support_reaction_x()) <= 1e-8 * W
    # resultant acts in the loaded half; contact width differs from midsole width
    assert 0.5 * L < d.center_of_pressure[0] < L
    assert d.tensile_integral == 0.0


# ------------------------------------------- penalty and mesh convergence


def _graded(x):
    return 0.8e5 * (0.5 + x[0] / L)


@pytest.mark.parametrize("reg,eps", [("ramp", None), ("quadratic", EPS)])
def test_penalty_convergence_and_conditioning(reg, eps):
    """Penetration decreases with k_n and the solution converges to the
    bilateral (u_y = 0) frictionless-support limit; the Jacobian condition
    number grows with k_n."""
    ref = BlockProblem(
        (24, 8), NormalPenaltyParameters(K_N, reg, eps), load=_graded, bilateral=True
    )
    ref.solve([0.5, 1.0])
    # unilateral = bilateral in the limit only if all support reactions are compressive
    reac = owned(assemble_vec(ref.R_int - ref.R_ext), ref.V).reshape(-1, 2)
    coords = ref.V.tabulate_dof_coordinates()[: reac.shape[0]]
    bottom = np.isclose(coords[:, 1], 0.0)
    assert np.all(reac[bottom, 1] > 0.0)
    uy_ref = ref.top_corner_uy()

    ks = [1e8, 1e9, 1e10, 1e11]
    pen, err, cond = [], [], []
    for k in ks:
        pb = BlockProblem((24, 8), NormalPenaltyParameters(k, reg, eps), load=_graded)
        pb.solve([0.5, 1.0])
        d = pb.diagnostics()
        assert d.normal_force == pytest.approx(pb.applied_force(), rel=1e-9)
        pen.append(d.max_penetration)
        err.append(abs(pb.top_corner_uy() - uy_ref))
        small = BlockProblem(
            (12, 4), NormalPenaltyParameters(k, reg, eps), load=_graded
        )
        small.solve([0.5, 1.0])
        cond.append(small.jacobian_condition_number())
    pen, err, cond = map(np.array, (pen, err, cond))
    assert np.all(np.diff(pen) < 0.0)
    assert np.all(np.diff(err) < 0.0)
    assert np.all(np.diff(cond) > 0.0)
    if reg == "ramp":
        # d = p/k_n pointwise: asymptotically penetration and limit error are
        # O(1/k_n) (at k_n = 1e8 Pa/m the 1.6 mm penetration still alters the
        # pressure distribution, so only the last decades are compared)
        np.testing.assert_allclose(pen[2:] / pen[1:-1], 0.1, rtol=0.05)
        np.testing.assert_allclose(err[2:] / err[1:-1], 0.1, rtol=0.1)
    assert err[-1] < 1e-3 * abs(uy_ref)
    # conditioning grows roughly linearly once the penalty dominates
    assert cond[-1] / cond[-2] > 5.0


def _smooth(x):
    """Top load vanishing smoothly at both top corners (no corner singularity)."""
    return 0.6e5 * np.sin(np.pi * x[0] / L) ** 2 * (0.5 + x[0] / L)


def test_mesh_convergence_fixed_penalty():
    """Refinement at fixed k_n and eps (partial contact: the heel end lifts off).

    Global quantities converge at the observed O(h^2) rate of P1 elements;
    nodal maxima and the contact length converge irregularly because the
    contact edge moves between nodes (reported by the study script).
    """
    params = NormalPenaltyParameters(K_N, "quadratic", EPS)
    rows = []
    for n in ((12, 4), (24, 8), (48, 16), (96, 32)):
        pb = BlockProblem(n, params, load=_smooth)
        pb.solve([0.5, 1.0])
        d = pb.diagnostics()
        assert d.normal_force == pytest.approx(pb.applied_force(), rel=1e-9)
        uy_mean = assemble_total(pb.u[1] * pb.ds_top) / L
        rows.append([uy_mean, d.penalty_energy, d.center_of_pressure[0]])
    assert d.closed_contact_length < 0.99 * L  # partial contact on the fine mesh
    rows = np.array(rows)
    diffs = np.abs(np.diff(rows, axis=0))
    ratios = diffs[1:] / diffs[:-1]
    assert np.all(ratios < 0.45), ratios  # observed ~0.25-0.34 (second order)
    assert np.all(diffs[-1] <= 2e-3 * np.abs(rows[-1])), diffs[-1] / np.abs(rows[-1])


def test_penalty_is_independent_of_foam_stiffness():
    """Penalty parameters carry no foam data: the same k_n gives the same
    penetration for a uniform load regardless of the foam modulus."""
    params = NormalPenaltyParameters(K_N, "ramp")
    domain = make_domain((6, 2))
    bnd = cu.ContactBoundary(
        domain,
        facet_tags(domain),
        CONTACT_TAG,
        ConstantWidth(0.08, X_range=(0.0, L)),
        4,
    )
    u = rigid(space(domain), shift=(0.0, -1e-5))
    d = cu.contact_diagnostics(u, PLANE, params, bnd)
    assert d.normal_force == pytest.approx(K_N * 1e-5 * 0.08 * L, rel=1e-12)
    assert npc.penalty_stiffness_from_scale(13.0, E_REF, 1e-3) == pytest.approx(
        13.0 * E_REF / 1e-3
    )
