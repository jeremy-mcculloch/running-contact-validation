"""FE-07 unit tests: candidate perfectly bonded beam-solid couplings (no FEniCSx).

The foam stand-in is the test-only NumPy plane-strain CST solid
(``cst_solid.py``); FEniCSx-assembled foam is exercised by
``tests/benchmarks/test_plate_coupling.py``. Independent references: finite
differences of the constraint, exact affine (uniform-strain) and rigid
solutions, null-space power checks, direct cell-by-cell mass integrals and
global equilibrium of applied loads and reactions. All values SYNTHETIC.
Units: m, rad, N, N m, kg.
"""

import math

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
from cst_solid import (
    foam_area_width_integral,
    grid_node,
    mass,
    plane_strain_D,
    stiffness,
    structured_mesh,
)

from running_contact_validation.fe.beam import PlateBeam
from running_contact_validation.fe.beam_solid_coupling import (
    MortarTie,
    RigidSectionTie,
    interface_wrench,
    solve_linear_coupled,
)
from running_contact_validation.fe.plate_section import PlateSection

LB, HB = 0.12, 0.03  # m, foam block
Y0, HP = 0.012, 0.002  # m, slot bottom and plate thickness
YC = Y0 + 0.5 * HP
E_F, NU_F, RHO_F = 2.0e6, 0.2, 220.0  # synthetic foam
SEC = PlateSection.from_homogeneous_layer(60e9, 1500.0, 0.08, HP, G13=4e9)


def width(x):
    return 0.07 + 0.03 * np.asarray(x) / LB  # synthetic linear b(X) [m]


def grid(nx, ny_below=4, ny_above=6, centreline=False):
    xs = np.linspace(0.0, LB, nx + 1)
    ys = list(np.linspace(0.0, Y0, ny_below + 1))
    ys += [YC, Y0 + HP] if centreline else [Y0 + HP]
    ys += list(np.linspace(Y0 + HP, HB, ny_above + 1)[1:])
    return xs, np.array(ys)


class Problem:
    """Bonded foam block + plate. kind: 'slot' (C2), 'centreline' (C1), 'mortar' (C3)."""

    def __init__(
        self, kind, form, nx=24, span=(0, None), beam_every=1, linearized=True, w=width
    ):
        self.kind = kind
        xs, ys = grid(nx, centreline=(kind == "centreline"))
        i0, i1 = span[0], nx if span[1] is None else span[1]
        jb = list(ys).index(Y0)
        jt = list(ys).index(Y0 + HP)
        slot = None if kind == "centreline" else (i0, i1, jb, jt)
        self.mesh = m = structured_mesh(xs, ys, slot)
        self.ns = 2 * len(m.points)
        D = plane_strain_D(E_F, NU_F)
        self.K_s = stiffness(m, lambda c, x: D, w)
        self.M_s = mass(m, RHO_F, w)
        self.width = w
        stations = xs[i0 : i1 + 1]
        bidx = np.arange(0, len(stations), beam_every)
        if bidx[-1] != len(stations) - 1:
            bidx = np.append(bidx, len(stations) - 1)
        self.beam = PlateBeam(np.c_[stations[bidx], np.full(len(bidx), YC)], SEC, form)
        if kind == "mortar":
            faces = []
            for j, off in ((jb, -0.5 * HP), (jt, 0.5 * HP)):
                nodes = [grid_node(m, i, j) for i in range(i0, i1 + 1)]
                faces.append((nodes, xs[i0 : i1 + 1], 1, (0.0, off)))
            self.tie = MortarTie(self.beam, faces, self.ns)
        else:
            assert beam_every == 1
            rows = [list(ys).index(YC)] if kind == "centreline" else [jb, jt]
            pts, sl, ma = [], [], []
            for j in rows:
                for k, i in enumerate(range(i0, i1 + 1)):
                    n = grid_node(m, i, j)
                    pts.append(m.points[n])
                    sl.append(n)
                    ma.append(k)
            self.tie = RigidSectionTie(
                self.beam, pts, sl, ma, self.ns, linearized=linearized
            )
        self.slave_dofs = self._slave_dofs()

    def _slave_dofs(self):
        Gs, _ = self.tie.jacobians(np.zeros(self.beam.ndof))
        # Solid DOFs carried by the bond are never Dirichlet DOFs: the plate is
        # supported through its beam DOFs instead. A Dirichlet condition on both
        # sides of a constraint makes the constraint rows redundant (for the
        # mortar tie, the end multiplier row), and the saddle point singular.
        return np.unique(Gs.indices)

    def nodes_where(self, pred):
        return np.flatnonzero(pred(self.mesh.points))

    def cantilever(self, P=-30.0):
        """Clamp X = 0 (foam + beam end), dead load P [N] spread over the X = L face."""
        left = self.nodes_where(lambda p: np.isclose(p[:, 0], 0.0))
        right = self.nodes_where(lambda p: np.isclose(p[:, 0], LB))
        fixed = np.setdiff1d(
            (2 * left[:, None] + np.arange(2)).reshape(-1), self.slave_dofs
        )
        f = np.zeros(self.ns)
        f[2 * right + 1] = P / len(right)
        fixed_b = [0, 1, 2] if np.isclose(self.beam.X[0, 0], 0.0) else []
        return f, fixed, fixed_b

    def solve(self, f, fixed, fixed_b, vs=None, vb=None):
        return solve_linear_coupled(
            self.K_s,
            f,
            self.beam.tangent(),
            np.zeros(self.beam.ndof),
            self.tie,
            fixed,
            fixed_b,
            vs,
            vb,
        )


PROBLEMS = [
    ("slot", "linear_euler_bernoulli"),
    ("slot", "linear_timoshenko"),
    ("centreline", "linear_euler_bernoulli"),
    ("centreline", "linear_timoshenko"),
    ("mortar", "linear_euler_bernoulli"),
    ("mortar", "linear_timoshenko"),
]


# ----------------------------------------------------------------------
# constraint consistency
# ----------------------------------------------------------------------


@pytest.mark.parametrize("form", ["corotational_euler_bernoulli", "reissner"])
def test_rigid_section_jacobian_and_hessian_match_finite_differences(form):
    p = Problem("slot", form, nx=6, linearized=False)
    rng = np.random.default_rng(1)
    u = 1e-3 * rng.standard_normal(p.ns)
    q = 1e-3 * rng.standard_normal(p.beam.ndof)
    q[2::3] += 0.8
    lam = rng.standard_normal(p.tie.n_constraints)
    Gs, Gb = p.tie.jacobians(q)
    h = 1e-7
    Gb_fd = np.array(
        [
            (p.tie.residual(u, q + h * e) - p.tie.residual(u, q - h * e)) / (2 * h)
            for e in np.eye(p.beam.ndof)
        ]
    ).T
    Gs_fd = np.array(
        [
            (p.tie.residual(u + h * e, q) - p.tie.residual(u - h * e, q)) / (2 * h)
            for e in np.eye(p.ns)
        ]
    ).T
    assert np.abs(Gb.toarray() - Gb_fd).max() < 1e-8
    assert np.abs(Gs.toarray() - Gs_fd).max() < 1e-8
    H = p.tie.beam_hessian(lam, q)
    H_fd = np.array(
        [
            (
                (p.tie.jacobians(q + h * e)[1].T @ lam)
                - (p.tie.jacobians(q - h * e)[1].T @ lam)
            )
            / (2 * h)
            for e in np.eye(p.beam.ndof)
        ]
    ).T
    assert np.abs(H - H_fd).max() < 1e-7 * max(1.0, np.abs(H).max())
    # linearized tie == Jacobian of the exact tie at q = 0
    lin = Problem("slot", "linear_timoshenko", nx=6, linearized=True)
    np.testing.assert_allclose(
        lin.tie.jacobians()[1].toarray(),
        p.tie.jacobians(np.zeros(p.beam.ndof))[1].toarray(),
    )


@pytest.mark.parametrize("angle", [0.2, 1.0, math.pi / 2, 3.0])
def test_exact_tie_satisfied_by_finite_rigid_motion(angle):
    """Patch test: superposed rigid motion leaves the exact tie satisfied (no spurious force)."""
    p = Problem("slot", "reissner", nx=8, linearized=False)
    c, t = np.array([0.03, 0.01]), np.array([0.2, -0.1])
    R = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    X = p.mesh.points
    u = ((X - c) @ R.T + c + t - X).reshape(-1)
    q = p.beam.rigid_motion(angle, t, c)
    assert np.abs(p.tie.residual(u, q)).max() < 1e-15
    lin = Problem("slot", "linear_timoshenko", nx=8, linearized=True)
    gap = np.abs(lin.tie.residual(u, q)).max()
    # small-rotation tie is violated by |d| (1 - cos) and |d| (theta - sin)
    assert gap == pytest.approx(
        0.5 * HP * max(1 - math.cos(angle), abs(angle - math.sin(angle))), rel=1e-6
    )


@pytest.mark.parametrize("kind, form", PROBLEMS)
def test_infinitesimal_rigid_modes_satisfy_constraint(kind, form):
    p = Problem(kind, form, nx=12)
    Gs, Gb = p.tie.jacobians()
    X = p.mesh.points
    for mode in range(3):
        us = np.zeros((len(X), 2))
        if mode < 2:
            us[:, mode] = 1.0
        else:
            us[:, 0], us[:, 1] = -(X[:, 1] - 0.02), X[:, 0] - 0.05
        qb = p.beam.infinitesimal_rigid_modes(center=(0.05, 0.02))[:, mode]
        assert np.abs(Gs @ us.reshape(-1) + Gb @ qb).max() < 1e-15


@pytest.mark.parametrize("kind, form", PROBLEMS)
def test_bonded_assembly_has_exactly_three_rigid_modes(kind, form):
    p = Problem(kind, form, nx=8)
    Gs, Gb = p.tie.jacobians()
    G = sp.hstack([Gs, Gb]).toarray()
    Z = sla.null_space(G)
    K = sla.block_diag(p.K_s.toarray(), p.beam.tangent())
    ev = np.linalg.eigvalsh(Z.T @ K @ Z)
    assert np.sum(np.abs(ev) < 1e-9 * np.abs(ev).max()) == 3


# ----------------------------------------------------------------------
# patch test: uniform strain with a full-length plate
# ----------------------------------------------------------------------


def _uniform_strain(kind, form, nx, eps):
    # constant width: with variable b(X) a uniform stress is not in equilibrium
    # (div(b sigma) = b' sigma_xx e_x), so the affine field is not a patch solution
    p = Problem(kind, form, nx=nx, w=lambda x: np.full_like(np.asarray(x, float), 0.08))
    X = p.mesh.points
    u_aff = np.c_[eps * X[:, 0], np.zeros(len(X))].reshape(-1)
    bnd = p.nodes_where(
        lambda x: (
            np.isclose(x[:, 0], 0)
            | np.isclose(x[:, 0], LB)
            | np.isclose(x[:, 1], 0)
            | np.isclose(x[:, 1], HB)
        )
    )
    fixed = np.setdiff1d((2 * bnd[:, None] + np.arange(2)).reshape(-1), p.slave_dofs)
    nb = p.beam.n_nodes
    fixed_b = [0, 1, 2, 3 * nb - 3, 3 * nb - 2, 3 * nb - 1]
    q_aff = np.zeros(p.beam.ndof)
    q_aff[0::3] = eps * p.beam.X[:, 0]
    sol = p.solve(np.zeros(p.ns), fixed, fixed_b, u_aff[fixed], q_aff[fixed_b])
    return p, sol, u_aff, q_aff


PATCH_EXACT = [kf for kf in PROBLEMS if kf != ("mortar", "linear_euler_bernoulli")]


@pytest.mark.parametrize("kind, form", PATCH_EXACT)
def test_uniform_strain_patch(kind, form):
    eps = 1e-3
    p, sol, u_aff, q_aff = _uniform_strain(kind, form, 10, eps)
    nb = p.beam.n_nodes
    # round-off of the stiff saddle-point system (cond ~ 1e8): 1e-7 relative
    scale = eps * LB
    np.testing.assert_allclose(sol.u_s, u_aff, rtol=0, atol=1e-7 * scale)
    np.testing.assert_allclose(sol.q, q_aff, rtol=0, atol=1e-7 * scale)
    res = p.beam.section_resultants(sol.q)
    np.testing.assert_allclose(res["N"], SEC.EA(0.0) * eps, rtol=1e-9)
    assert np.abs(res["M"]).max() < 1e-9
    if kind != "mortar":
        lam = sol.lam.reshape(-1, 2)
        interior = (p.tie.masters > 0) & (p.tie.masters < nb - 1)
        # no spurious interface shear away from the plate ends
        assert np.abs(lam[interior, 0]).max() < 1e-9 * SEC.EA(0.0) * eps


def test_mortar_euler_bernoulli_patch_error_is_second_order():
    """Documented defect: the mortar tie with a Hermite (EB) beam does not pass the
    uniform-strain patch test exactly. The error sits next to the plate ends,
    where the free face end nodes receive force only through the smooth
    multipliers, and converges as O(h^2)."""
    eps = 1e-3
    errs = []
    for nx in (10, 20, 40):
        _, sol, u_aff, _ = _uniform_strain("mortar", "linear_euler_bernoulli", nx, eps)
        errs.append(np.abs(sol.u_s - u_aff).max() / (eps * LB))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert errs[0] < 2e-6 and np.all(rates > 1.8)


# ----------------------------------------------------------------------
# action-reaction, moment and power transfer
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind, form", PROBLEMS)
@pytest.mark.parametrize("span", [(0, None), (2, 20)])
def test_interface_force_moment_and_power_balance(kind, form, span):
    p = Problem(kind, form, nx=24, span=span)
    f, fixed, fixed_b = p.cantilever()
    sol = p.solve(f, fixed, fixed_b)
    assert sol.constraint_residual < 1e-13 * np.abs(sol.u_s).max()
    fi = p.tie.interface_forces(sol.lam, sol.u_s, sol.q)
    X = p.mesh.points
    if kind == "mortar":
        ps, fs = X[fi["solid_nodes"]], fi["solid_forces"]
    else:
        ps, fs = p.tie.Xs, fi["solid_forces"]
    scale = abs(f.sum())
    for about in ((0.0, 0.0), (0.07, 0.05)):
        Fs, Ms = interface_wrench(ps, fs, about)
        Fb, Mb = interface_wrench(
            p.beam.X, fi["beam_forces"], about, fi["beam_moments"]
        )
        assert np.abs(Fs + Fb).max() < 1e-10 * scale
        assert abs(Ms + Mb) < 1e-10 * scale * LB
    # the plate's own equilibrium: interface load + beam reactions balance
    fb_int = -(p.tie.jacobians()[1].T @ sol.lam)
    rb = (
        p.beam.tangent() @ sol.q - fb_int
    )  # = beam support reaction (only at fixed dofs)
    free_b = np.setdiff1d(np.arange(p.beam.ndof), fixed_b)
    assert np.abs(rb[free_b]).max() < 1e-9 * scale
    # solid residual at slave dofs equals the interface force from the multipliers
    fs_full = -(p.tie.jacobians()[0].T @ sol.lam)
    free_s = np.setdiff1d(np.arange(p.ns), fixed)
    np.testing.assert_allclose(
        sol.solid_residual[free_s], fs_full[free_s], atol=1e-9 * scale
    )
    # global equilibrium of the whole bonded assembly (reactions vs applied)
    R = np.zeros(p.ns)
    R[fixed] = sol.solid_residual[fixed] - fs_full[fixed]
    reac_pts = np.r_[X, p.beam.X]
    reac = np.r_[R.reshape(-1, 2), (rb.reshape(-1, 3))[:, :2]]
    Fr, Mr = interface_wrench(reac_pts, reac, (0, 0), rb.reshape(-1, 3)[:, 2])
    Fa, Ma = interface_wrench(X, f.reshape(-1, 2), (0, 0))
    assert (
        np.abs(Fr + Fa).max() < 1e-9 * scale
    )  # reactions on the structure balance the load
    assert abs(Mr + Ma) < 1e-9 * scale * LB
    # interface power vanishes for every admissible velocity
    Gs, Gb = p.tie.jacobians()
    G = sp.hstack([Gs, Gb]).toarray()
    Z = sla.null_space(G)
    v = Z @ np.random.default_rng(5).standard_normal(Z.shape[1])
    power = fs_full @ v[: p.ns] + fb_int @ v[p.ns :]
    assert abs(power) < 1e-12 * np.abs(fs_full).sum() * np.abs(v).max()


# ----------------------------------------------------------------------
# mass and width accounting
# ----------------------------------------------------------------------


def test_no_plate_mass_or_volume_double_counting():
    slot = Problem("slot", "linear_euler_bernoulli", nx=24, span=(2, 20))
    cl = Problem("centreline", "linear_euler_bernoulli", nx=24, span=(2, 20))
    xs = slot.mesh.xs
    xa, xb = xs[2], xs[20]

    # foam: rho int b dA over the foam mesh only (slot excluded)
    def b_int(x0, x1):
        return 0.07 * (x1 - x0) + 0.03 / LB * 0.5 * (x1**2 - x0**2)

    foam_exact = RHO_F * (HB * b_int(0, LB) - HP * b_int(xa, xb))
    r = np.zeros(slot.ns)
    r[0::2] = 1.0
    assert r @ slot.M_s @ r == pytest.approx(foam_exact, rel=1e-12)
    assert RHO_F * foam_area_width_integral(slot.mesh, width) == pytest.approx(
        foam_exact, rel=1e-12
    )
    plate = slot.beam.total_mass()
    assert plate == pytest.approx(SEC.mu(0.0) * (xb - xa), rel=1e-12)
    # bonded system: a rigid translation is admissible and carries foam + plate mass once
    rb = np.zeros(slot.beam.ndof)
    rb[0::3] = 1.0
    assert np.abs(slot.tie.residual(r, rb)).max() == 0.0
    total = r @ slot.M_s @ r + rb @ slot.beam.mass_matrix() @ rb
    assert total == pytest.approx(foam_exact + plate, rel=1e-12)
    # centreline tie: foam fills the plate volume -> double counts rho b h over the plate
    rc = np.zeros(cl.ns)
    rc[0::2] = 1.0
    overlap = rc @ cl.M_s @ rc - foam_exact
    assert overlap == pytest.approx(RHO_F * HP * b_int(xa, xb), rel=1e-10)


@pytest.mark.parametrize("kind, form", PROBLEMS[:2] + PROBLEMS[4:5])
def test_whole_plate_properties_not_scaled_by_foam_width(kind, form):
    """Scaling foam width, plate rigidities and loads by c leaves displacements unchanged;
    scaling the foam width alone does not (the plate is not multiplied by b(X))."""
    c = 2.5
    base = Problem(kind, form, nx=16, span=(2, 14))
    f, fixed, fixed_b = base.cantilever()
    u0 = base.solve(f, fixed, fixed_b).u_s
    wide = Problem(kind, form, nx=16, span=(2, 14), w=lambda x: c * width(x))
    sec_c = PlateSection.from_homogeneous_layer(60e9 * c, 1500.0, 0.08, HP, G13=4e9 * c)
    wide.beam = PlateBeam(base.beam.X, sec_c, form)
    wide.tie.beam = wide.beam
    u1 = wide.solve(c * f, fixed, fixed_b).u_s
    np.testing.assert_allclose(u1, u0, rtol=1e-9, atol=1e-12 * np.abs(u0).max())
    only = Problem(kind, form, nx=16, span=(2, 14), w=lambda x: c * width(x))
    u2 = only.solve(c * f, fixed, fixed_b).u_s
    assert np.abs(u2 - u0).max() > 1e-3 * np.abs(u0).max()


# ----------------------------------------------------------------------
# mortar (non-matching) candidate
# ----------------------------------------------------------------------


@pytest.mark.parametrize("form", ["linear_euler_bernoulli", "linear_timoshenko"])
def test_mortar_matching_mesh_close_to_pointwise_tie(form):
    a = Problem("slot", form, nx=48, span=(4, 40))
    b = Problem("mortar", form, nx=48, span=(4, 40))
    f, fixed, fb = a.cantilever()
    ua = a.solve(f, fixed, fb).u_s
    ub = b.solve(f, fixed, fb).u_s
    assert np.abs(ub - ua).max() < 0.02 * np.abs(ua).max()


def test_mortar_non_matching_beam_mesh_converges():
    """Coarser beam mesh than foam faces (every 2nd/4th face node): converges to the matched solution."""
    ref = Problem("mortar", "linear_euler_bernoulli", nx=48, span=(4, 40))
    f, fixed, fb = ref.cantilever()
    u_ref = ref.solve(f, fixed, fb).u_s
    errs = []
    for every in (4, 2):
        p = Problem(
            "mortar", "linear_euler_bernoulli", nx=48, span=(4, 40), beam_every=every
        )
        errs.append(
            np.abs(p.solve(f, fixed, fb).u_s - u_ref).max() / np.abs(u_ref).max()
        )
    assert errs[1] < errs[0] < 0.05
