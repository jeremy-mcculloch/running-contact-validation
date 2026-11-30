"""FE-04 benchmarks: perfectly bonded multi-material foam regions (Section 24.1).

Interface enforcement: all foam regions are cell-tagged sub-domains of one
conforming reference mesh with one continuous displacement/velocity space
(shared interface nodes). No tie, mortar or penalty constraint is used.

Independent references:

* the NumPy hyperfoam/viscosity references for homogeneous region states;
* the closed-form piecewise-homogeneous solution of confined compression of a
  bonded bilayer (scalar root of traction continuity, SciPy ``brentq``);
* the single-region FE model (equal-property split-label equivalence);
* cell-by-cell NumPy integration of ``rho b`` (``b`` linear: exact as
  ``area * b(centroid)`` per triangle / rectangle);
* the energy identity ``int Q d(delta) = Pi(delta)`` for a quasi-static
  elastic load path (no interface energy generation);
* a mesh-refinement sequence for a nonhomogeneous bonded bilayer.

All material values are SYNTHETIC, ILLUSTRATIVE parameters, not identified
foam properties. Units: m, kg, s, Pa, Pa*s, N, J.
"""

import itertools
import math
import time

import numpy as np
import pytest
import ufl
from dolfinx import fem, la, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from scipy.optimize import brentq

from running_contact_validation.fe import foam_regions_ufl as fr
from running_contact_validation.fe import hyperfoam as nph
from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe import plane_strain as ps
from running_contact_validation.fe import viscosity as nvis
from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
from running_contact_validation.fe.hyperfoam import HyperfoamParameters
from running_contact_validation.fe.variable_width import WidthField, assemble_total
from running_contact_validation.fe.viscosity import ViscosityParameters
from running_contact_validation.fe.width import ConstantWidth, LinearWidth

L, H = 0.06, 0.03  # m, forefoot-like bilayer block
H_A = 0.4 * H  # m, lower-layer thickness (interface at Y = H_A)
B0 = 0.09  # m, constant synthetic width
B_LIN = (0.07, 0.11)  # m, linear synthetic width heel -> toe
QDEG = 4
SOFT = FoamRegion(
    density=150.0,
    elastic=HyperfoamParameters(mu=0.3e6, alpha=6.0, beta=0.10),
    viscous=ViscosityParameters(eta=1.0e3),
    name="synthetic soft foam",
    source="synthetic",
)
STIFF = FoamRegion(
    density=260.0,
    elastic=HyperfoamParameters(mu=1.2e6, alpha=10.0, beta=0.25),
    viscous=ViscosityParameters(eta=4.0e3),
    name="synthetic stiff foam",
    source="synthetic",
)
LOWER, UPPER = 2, 5  # non-contiguous region ids on purpose
CELL_TYPES = [mesh.CellType.triangle, mesh.CellType.quadrilateral]
SERIAL = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="dense/array comparisons written for serial runs"
)
_prefix = itertools.count()


def make_domain(cell_type, n):
    return mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([L, H])],
        list(n),
        cell_type=cell_type,
    )


def layered(x):
    return np.where(x[1] < H_A, LOWER, UPPER)


def curved(x):
    """Jagged, non-axis-aligned partition (cells above a sine curve)."""
    return np.where(x[1] > H_A + 0.25 * H * np.sin(2 * np.pi * x[0] / L), 8, 3)


def bilayer_regions(lower=SOFT, upper=STIFF):
    return FoamRegionMap({LOWER: lower, UPPER: upper})


def linear_width(domain):
    return WidthField(domain, LinearWidth(0.0, B_LIN[0], L, B_LIN[1]), QDEG)


def b_lin(X):
    return B_LIN[0] + (B_LIN[1] - B_LIN[0]) * X / L


def nonhomogeneous(V, scale=1.0):
    f = fem.Function(V)
    f.interpolate(
        lambda x: (
            scale
            * np.vstack(
                [
                    -0.08 * x[0] + 3.0 * x[1] ** 2 + 0.2 * x[1] * np.sin(40 * x[0]),
                    -6.0 * x[1] ** 2 * (1 + 20 * x[0]) + 0.05 * x[0],
                ]
            )
        )
    )
    return f


def affine(V, G):
    f = fem.Function(V)
    G = np.asarray(G, float)
    f.interpolate(lambda x: G @ x[:2])
    return f


def embed(H2):
    F = np.eye(3)
    F[:2, :2] += np.asarray(H2, float)
    return F


def embed_rate(G2):
    F = np.zeros((3, 3))
    F[:2, :2] = np.asarray(G2, float)
    return F


def jump_tol(w):
    """Round-off bound for ``sqrt(int b |[[w]]|^2 dS)`` of a conforming field."""
    scale = MPI.COMM_WORLD.allreduce(float(np.abs(w.x.array).max()), op=MPI.MAX)
    return 1e-13 * scale * math.sqrt(max(B0, *B_LIN) * L)


def owned(vec, V):
    n = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    return vec.array[:n].copy()


def assemble_vec(form):
    vec = fem.assemble_vector(fem.form(form))
    vec.scatter_reverse(la.InsertMode.add)
    return vec


def boundary_dofs(V, marker, comp):
    fdim = V.mesh.topology.dim - 1
    facets = mesh.locate_entities_boundary(V.mesh, fdim, marker)
    return fem.locate_dofs_topological(V.sub(comp), fdim, facets)


def newton(R, Jac, u, bcs, name):
    return NonlinearProblem(
        R,
        u,
        bcs=bcs,
        J=Jac,
        petsc_options_prefix=f"fe04_{name}_{next(_prefix)}_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "basic",
            "snes_rtol": 1e-12,
            "snes_atol": 1e-10,
            "snes_max_it": 30,
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
    )


def solve_steps(problem, u, set_load, loads, regions, width, tags, on_step=None):
    its = []
    for k, load in enumerate(loads):
        set_load(load)
        problem.solve()
        reason = problem.solver.getConvergedReason()
        assert reason > 0, f"SNES diverged (reason {reason}) at load step {k}"
        its.append(problem.solver.getIterationNumber())
        hf.check_admissible_deformation(u, QDEG)
        hf.check_finite_response(u, regions.materials, width, tags, tangent=False)
        if on_step is not None:
            on_step(load)
    return its


# ----------------------------------------------------- region tagging / space


def test_tag_cells_maps_every_cell_and_rejects_bad_classifiers():
    domain = make_domain(mesh.CellType.triangle, (10, 5))
    tags = fr.tag_cells(domain, layered)
    tdim = domain.topology.dim
    imap = domain.topology.index_map(tdim)
    assert tags.indices.size == imap.size_local + imap.num_ghosts
    mid = mesh.compute_midpoints(domain, tdim, tags.indices)
    np.testing.assert_array_equal(tags.values, np.where(mid[:, 1] < H_A, LOWER, UPPER))
    with pytest.raises(ValueError, match="one region id per cell"):
        fr.tag_cells(domain, lambda x: np.array([1, 2]))
    with pytest.raises(ValueError, match="non-negative integer"):
        fr.tag_cells(domain, lambda x: -np.ones(x.shape[1], dtype=int))
    with pytest.raises(ValueError, match="non-negative integer"):
        fr.tag_cells(domain, lambda x: 0.5 * np.ones(x.shape[1]))


def test_conforming_space_required():
    domain = make_domain(mesh.CellType.triangle, (4, 2))
    fr.check_conforming_space(fem.functionspace(domain, ("Lagrange", 2, (2,))))
    with pytest.raises(ValueError, match="continuous Lagrange"):
        fr.check_conforming_space(fem.functionspace(domain, ("DG", 1, (2,))))
    with pytest.raises(ValueError, match="2D vector"):
        fr.check_conforming_space(fem.functionspace(domain, ("Lagrange", 1)))


def test_unknown_or_missing_region_tags_rejected():
    domain = make_domain(mesh.CellType.triangle, (10, 5))
    width = linear_width(domain)
    tags = fr.tag_cells(domain, layered)
    with pytest.raises(ValueError, match=r"tagged foam region\(s\) \[5\]"):
        fr.total_mass(FoamRegionMap({LOWER: SOFT}), width, tags)
    tdim = domain.topology.dim
    partial = mesh.meshtags(
        domain, tdim, tags.indices[:5], tags.values[:5].astype(np.int32)
    )
    with pytest.raises(ValueError, match="carry no foam-region tag"):
        fr.total_mass(bilayer_regions(), width, partial)
    with pytest.raises(ValueError, match="cell_tags are required"):
        fr.total_mass(bilayer_regions(), width)


# ------------------------------------------ single material split into labels


@SERIAL
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_split_label_forms_reproduce_one_region(cell_type):
    """Equal properties on two labels: residual, tangent, mass, energy, power."""
    domain = make_domain(cell_type, (12, 6))
    width = linear_width(domain)
    tags = fr.tag_cells(domain, curved)
    assert set(np.unique(tags.values)) == {3, 8}
    one = FoamRegionMap({0: STIFF})
    two = FoamRegionMap({3: STIFF, 8: STIFF})
    V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
    u, ud = nonhomogeneous(V, 0.5), nonhomogeneous(V, 20.0)
    hf.check_admissible_deformation(u, QDEG)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)

    r1 = owned(assemble_vec(fr.internal_virtual_work(u, ud, v, one, width)), V)
    r2 = owned(assemble_vec(fr.internal_virtual_work(u, ud, v, two, width, tags)), V)
    np.testing.assert_allclose(r2, r1, rtol=0, atol=1e-12 * np.abs(r1).max())

    def dense(form):
        A = fem.assemble_matrix(fem.form(form))
        A.scatter_reverse()
        return A.to_dense()

    K1 = dense(fr.tangent_form(u, ud, du, v, one, width, rate_factor=80.0))
    K2 = dense(fr.tangent_form(u, ud, du, v, two, width, tags, rate_factor=80.0))
    np.testing.assert_allclose(K2, K1, rtol=0, atol=1e-12 * np.abs(K1).max())
    M1 = dense(fr.mass_form(du, v, one, width))
    M2 = dense(fr.mass_form(du, v, two, width, tags))
    np.testing.assert_allclose(M2, M1, rtol=0, atol=1e-13 * np.abs(M1).max())

    for f1, f2 in [
        (fr.stored_energy(u, one, width), fr.stored_energy(u, two, width, tags)),
        (
            fr.dissipation_rate(u, ud, one, width),
            fr.dissipation_rate(u, ud, two, width, tags),
        ),
    ]:
        assert assemble_total(f2) == pytest.approx(assemble_total(f1), rel=1e-12)
    assert fr.total_mass(two, width, tags) == pytest.approx(
        fr.total_mass(one, width), rel=1e-13
    )
    # displacement and velocity are continuous across the (jagged) label boundary
    dS = fr.interface_measure(domain, fr.interface_facets(domain, tags, 3, 8), QDEG)
    assert assemble_total(1.0 * dS) > L  # jagged interface is longer than L
    assert fr.interface_jump_norm(u, dS, width) <= jump_tol(u)
    assert fr.interface_jump_norm(ud, dS, width) <= jump_tol(ud)
    parts = fr.region_dissipation_rates(u, ud, two, width, tags)
    assert sum(parts.values()) == pytest.approx(
        assemble_total(fr.dissipation_rate(u, ud, one, width)), rel=1e-12
    )


def top_load_shape(x):
    """Nonuniform top displacement per unit delta: shear + indentation profile."""
    s = np.sin(np.pi * x[0] / L) ** 2
    return np.vstack([0.3 * s, -s])


def setup_bilayer_solve(domain, regions, width, tags, degree=2):
    """Bottom clamped, sides traction-free, top u = delta * top_load_shape."""
    V = fem.functionspace(domain, ("Lagrange", degree, (2,)))
    fr.check_conforming_space(V)
    u = fem.Function(V, name="u")
    u_dot = fem.Function(V, name="u_dot")  # quasi-static: zero velocity
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    fdim = domain.topology.dim - 1
    bottom = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1], 0))
    top = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1], H))
    g = fem.Function(V)
    shape = fem.Function(V)
    shape.interpolate(top_load_shape)
    top_dofs = fem.locate_dofs_topological(V, fdim, top)
    bcs = [
        fem.dirichletbc(fem.Function(V), fem.locate_dofs_topological(V, fdim, bottom)),
        fem.dirichletbc(g, top_dofs),
    ]
    # psi = d u_top / d delta on the top dofs only (generalized-force direction)
    psi = fem.Function(V)
    bs = V.dofmap.index_map_bs
    blocked = (bs * top_dofs[:, None] + np.arange(bs)).reshape(-1)
    psi.x.array[blocked] = shape.x.array[blocked]
    R = fr.internal_virtual_work(u, u_dot, v, regions, width, tags)
    Jac = fr.tangent_form(u, u_dot, du, v, regions, width, tags)
    problem = newton(R, Jac, u, bcs, "bilayer")

    def set_load(delta):
        g.x.array[:] = delta * shape.x.array

    Q_form = fem.form(fr.internal_virtual_work(u, u_dot, psi, regions, width, tags))
    return V, u, u_dot, problem, set_load, Q_form


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_split_label_solution_reproduces_one_region(cell_type):
    """Nonlinear bonded solve with a jagged internal label boundary."""
    domain = make_domain(cell_type, (12, 6))
    width = linear_width(domain)
    tags = fr.tag_cells(domain, curved)
    delta = 0.12 * H
    loads = delta * np.arange(1, 4) / 3
    out = []
    for regions, ct in [
        (FoamRegionMap({0: STIFF}), None),
        (FoamRegionMap({3: STIFF, 8: STIFF}), tags),
    ]:
        _V, u, _, problem, set_load, Q_form = setup_bilayer_solve(
            domain, regions, width, ct
        )
        solve_steps(problem, u, set_load, loads, regions, width, ct)
        out.append((u.x.array.copy(), assemble_total(Q_form)))
    (u1, Q1), (u2, Q2) = out
    np.testing.assert_allclose(u2, u1, rtol=0, atol=1e-10 * np.abs(u1).max())
    assert Q2 == pytest.approx(Q1, rel=1e-9)


# --------------------------------------- distinct properties on correct cells


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_region_parameters_applied_on_correct_subdomains(cell_type):
    """Homogeneous state: energy, dissipation and mass equal sum_r value_r * int_r b."""
    domain = make_domain(cell_type, (10, 5))
    width = linear_width(domain)
    tags = fr.tag_cells(domain, layered)
    regions = bilayer_regions()
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    H2 = np.array([[-0.1, 0.3], [0.05, -0.25]])
    G2 = np.array([[0.6, -2.0], [1.0, -3.5]])
    u, ud = affine(V, H2), affine(V, G2)
    F, Fd = embed(H2), embed_rate(G2)
    int_b = {
        LOWER: H_A * L * 0.5 * (B_LIN[0] + B_LIN[1]),
        UPPER: (H - H_A) * L * 0.5 * (B_LIN[0] + B_LIN[1]),
    }
    W = {r: float(nph.strain_energy_density(F, regions[r].elastic)) for r in regions}
    D = {r: float(nvis.dissipation_density(F, Fd, regions[r].viscous)) for r in regions}
    assert W[LOWER] != pytest.approx(W[UPPER], rel=0.1)  # regions distinguishable
    energy = assemble_total(fr.stored_energy(u, regions, width, tags))
    assert energy == pytest.approx(sum(W[r] * int_b[r] for r in regions), rel=1e-11)
    diss = fr.region_dissipation_rates(u, ud, regions, width, tags)
    for r in regions:
        assert diss[r] == pytest.approx(D[r] * int_b[r], rel=1e-11)
    masses = fr.region_masses(regions, width, tags)
    for r in regions:
        assert masses[r] == pytest.approx(regions[r].density * int_b[r], rel=1e-12)
    # swapping the material assignment swaps the region responses
    swapped = FoamRegionMap({LOWER: STIFF, UPPER: SOFT})
    energy_sw = assemble_total(fr.stored_energy(u, swapped, width, tags))
    expect_sw = W[UPPER] * int_b[LOWER] + W[LOWER] * int_b[UPPER]
    assert energy_sw == pytest.approx(expect_sw, rel=1e-11)
    assert energy_sw != pytest.approx(energy, rel=1e-3)


# ---------------------------------------- variable-width density and mass


def _cellwise_mass_reference(domain, tags, densities):
    """sum_cells rho_tag area b(centroid): exact for linear b on straight cells."""
    tdim = domain.topology.dim
    n_owned = domain.topology.index_map(tdim).size_local
    c2v = domain.geometry.dofmaps[0]
    x = domain.geometry.x
    tag_of = dict(zip(tags.indices.tolist(), tags.values.tolist(), strict=True))
    total = 0.0
    for c in range(n_owned):
        pts = x[c2v[c], :2]
        if pts.shape[0] == 3:
            (x0, y0), (x1, y1), (x2, y2) = pts
            area = 0.5 * abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        else:  # axis-aligned rectangle
            area = np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])
        total += densities[tag_of[c]] * area * b_lin(pts[:, 0].mean())
    return domain.comm.allreduce(total, op=MPI.SUM)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("partition", ["layered", "heel_forefoot", "curved"])
def test_variable_width_foam_mass(cell_type, partition):
    domain = make_domain(cell_type, (12, 10))
    width = linear_width(domain)
    classify = {
        "layered": layered,
        "heel_forefoot": lambda x: np.where(x[0] < 0.025, LOWER, UPPER),
        "curved": lambda x: np.where(curved(x) == 8, UPPER, LOWER),
    }[partition]
    tags = fr.tag_cells(domain, classify)
    regions = bilayer_regions()
    rho = regions.densities
    masses = fr.region_masses(regions, width, tags)
    total = fr.total_mass(regions, width, tags)
    assert total == pytest.approx(sum(masses.values()), rel=1e-13)
    expected = _cellwise_mass_reference(domain, tags, rho)
    assert total == pytest.approx(expected, rel=1e-12)
    # closed forms for the straight partitions
    if partition == "layered":
        ib = L * 0.5 * (B_LIN[0] + B_LIN[1])
        assert masses[LOWER] == pytest.approx(rho[LOWER] * H_A * ib, rel=1e-12)
        assert masses[UPPER] == pytest.approx(rho[UPPER] * (H - H_A) * ib, rel=1e-12)
    if partition == "heel_forefoot":
        Xi = 0.025
        assert masses[LOWER] == pytest.approx(
            rho[LOWER] * H * Xi * 0.5 * (b_lin(0.0) + b_lin(Xi)), rel=1e-12
        )
        assert masses[UPPER] == pytest.approx(
            rho[UPPER] * H * (L - Xi) * 0.5 * (b_lin(Xi) + b_lin(L)), rel=1e-12
        )
    # consistent mass matrix: unit translation e_i carries the total mass
    V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
    for i in range(2):
        e = fem.Function(V)
        e.interpolate(
            lambda x, i=i: np.vstack(
                [np.full(x.shape[1], 1.0 - i), np.full(x.shape[1], float(i))]
            )
        )
        m_ii = assemble_total(fr.mass_form(e, e, regions, width, tags))
        assert m_ii == pytest.approx(total, rel=1e-12)


def test_plate_volume_excluded_from_foam_mass():
    """A plate slot removed from the foam mesh is not counted as foam mass."""
    y0, t_plate = H_A, 0.1 * H  # plate strip [y0, y0 + t] (synthetic)
    ny = 20
    domain = make_domain(mesh.CellType.quadrilateral, (12, ny))
    tdim = domain.topology.dim
    n_owned = domain.topology.index_map(tdim).size_local
    mid = mesh.compute_midpoints(domain, tdim, np.arange(n_owned, dtype=np.int32))
    foam_cells = np.flatnonzero((mid[:, 1] < y0) | (mid[:, 1] > y0 + t_plate)).astype(
        np.int32
    )
    foam = mesh.create_submesh(domain, tdim, foam_cells)[0]
    width = linear_width(foam)
    tags = fr.tag_cells(foam, lambda x: np.where(x[1] < y0, LOWER, UPPER))
    regions = bilayer_regions()
    rho = regions.densities
    ib = L * 0.5 * (B_LIN[0] + B_LIN[1])
    expected = rho[LOWER] * y0 * ib + rho[UPPER] * (H - y0 - t_plate) * ib
    assert fr.total_mass(regions, width, tags) == pytest.approx(expected, rel=1e-12)
    # plate-occupied cells kept in the mesh but tagged as plate are rejected
    full_width = linear_width(domain)
    PLATE = 9
    plate_tags = fr.tag_cells(
        domain,
        lambda x: np.where(
            x[1] < y0, LOWER, np.where(x[1] < y0 + t_plate, PLATE, UPPER)
        ),
    )
    with pytest.raises(ValueError, match=r"tagged foam region\(s\) \[9\]"):
        fr.total_mass(regions, full_width, plate_tags)


# ---------------- exact bonded bilayer: continuity and traction transfer


def confined_bilayer_reference(delta, lower, upper):
    """Confined compression (u_x = 0) of a bonded bilayer, top displaced by -delta.

    Each layer r is homogeneous, F = diag(1, lam_r, 1); compatibility
    H_A (lam_a - 1) + (H - H_A)(lam_b - 1) = -delta and traction continuity
    P22_a(lam_a) = P22_b(lam_b) determine (lam_a, lam_b).
    """

    def P22(lam, params):
        return float(
            nph.first_piola_kirchhoff_stress(np.diag([1.0, lam, 1.0]), params)[1, 1]
        )

    def lam_b(lam_a):
        return 1.0 + (-delta - H_A * (lam_a - 1.0)) / (H - H_A)

    lo = 1.0 - delta / H_A
    lam_a = brentq(
        lambda la_: P22(la_, lower) - P22(lam_b(la_), upper),
        lo + 1e-14,
        1.0,
        xtol=1e-15,
        rtol=4 * np.finfo(float).eps,
    )
    return lam_a, lam_b(lam_a), P22(lam_a, lower), P22(lam_b(lam_a), upper)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("degree", [1, 2])
def test_bonded_bilayer_confined_compression_exact(cell_type, degree):
    domain = make_domain(cell_type, (6, 10))
    width = WidthField(domain, ConstantWidth(B0, X_range=(0.0, L)), QDEG)
    tags = fr.tag_cells(domain, layered)
    regions = bilayer_regions()
    V = fem.functionspace(domain, ("Lagrange", degree, (2,)))
    u, u_dot = fem.Function(V), fem.Function(V)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    sides = boundary_dofs(V, lambda x: np.isclose(x[0], 0) | np.isclose(x[0], L), 0)
    bottom = boundary_dofs(V, lambda x: np.isclose(x[1], 0), 1)
    top = boundary_dofs(V, lambda x: np.isclose(x[1], H), 1)
    uy_top = fem.Constant(domain, 0.0)
    bcs = [
        fem.dirichletbc(0.0, sides, V.sub(0)),
        fem.dirichletbc(0.0, bottom, V.sub(1)),
        fem.dirichletbc(uy_top, top, V.sub(1)),
    ]
    R = fr.internal_virtual_work(u, u_dot, v, regions, width, tags)
    problem = newton(
        R, fr.tangent_form(u, u_dot, du, v, regions, width, tags), u, bcs, "confined"
    )
    delta = 0.15 * H
    t0 = time.perf_counter()
    its = solve_steps(
        problem,
        u,
        lambda d: setattr(uy_top, "value", -d),
        delta * np.arange(1, 6) / 5,
        regions,
        width,
        tags,
    )
    runtime = time.perf_counter() - t0
    lam_a, lam_b, P_a, P_b = confined_bilayer_reference(
        delta, SOFT.elastic, STIFF.elastic
    )
    assert lam_a < lam_b < 1.0  # soft layer compresses more (distinct materials)
    assert P_a == pytest.approx(P_b, rel=1e-12)

    # piecewise-affine nodal field u_y(Y) with a kink at the interface
    x = V.tabulate_dof_coordinates()
    n = V.dofmap.index_map.size_local
    Y = x[:n, 1]
    uy_exact = np.where(
        Y <= H_A, (lam_a - 1) * Y, (lam_a - 1) * H_A + (lam_b - 1) * (Y - H_A)
    )
    uu = u.x.array.reshape(-1, 2)[:n]
    np.testing.assert_allclose(uu[:, 1], uy_exact, rtol=0, atol=1e-11 * H)
    np.testing.assert_allclose(uu[:, 0], 0.0, rtol=0, atol=1e-11 * H)

    # per-region stretch evaluated on each subdomain
    F22 = ps.deformation_gradient(u)[1, 1]
    for r, lam in [(LOWER, lam_a), (UPPER, lam_b)]:
        dx = width.dx(subdomain_data=tags)(r)
        mean = assemble_total(F22 * dx) / assemble_total(1.0 * dx)
        assert mean == pytest.approx(lam, rel=1e-11)

    # bonded interface: no opening or slip, equal and opposite tractions
    facets = fr.interface_facets(domain, tags, LOWER, UPPER)
    facets_g = fr.interface_facets(domain, tags, LOWER, UPPER, include_ghosts=True)
    dS = fr.interface_measure(domain, facets, QDEG)
    assert fr.interface_jump_norm(u, dS, width) <= jump_tol(u)
    length = assemble_total(1.0 * dS)
    assert length == pytest.approx(L, rel=1e-13)
    f_expect = B0 * L * P_a  # force on the lower region, along +Y
    f_a, f_b, imbalance = fr.interface_traction_forces(
        u, u_dot, regions, width, tags, LOWER, UPPER, dS
    )
    scale = abs(f_expect)
    np.testing.assert_allclose(f_a, [0.0, f_expect], rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(f_b, [0.0, -f_expect], rtol=0, atol=1e-10 * scale)
    assert imbalance <= 1e-10 * abs(P_a) * math.sqrt(B0 * L)
    g_a = fr.region_interface_force(u, u_dot, regions, width, tags, LOWER, facets_g)
    g_b = fr.region_interface_force(u, u_dot, regions, width, tags, UPPER, facets_g)
    assert g_a[1] == pytest.approx(f_expect, rel=1e-10)
    assert g_b[1] == pytest.approx(-f_expect, rel=1e-10)
    np.testing.assert_allclose(g_a + g_b, 0.0, rtol=0, atol=1e-9 * scale)
    print(
        f"\nFE-04 confined bilayer {cell_type.name} P{degree}: lam=({lam_a:.12f}, "
        f"{lam_b:.12f}), P22={P_a:.6e} Pa, f_interface={f_a[1]:.9e} N "
        f"(exact {f_expect:.9e}), Newton its {its}, {runtime:.2f} s"
    )


# ------------------- nonhomogeneous bonded bilayer: energy and convergence


def bilayer_mesh(k, cell_type=mesh.CellType.triangle):
    """Mesh with the interface Y = 0.4 H on element boundaries (ny = 5k)."""
    return make_domain(cell_type, (10 * k, 5 * k))


def bilayer_run(k, loads, cell_type=mesh.CellType.triangle, on_step=None):
    domain = bilayer_mesh(k, cell_type)
    width = linear_width(domain)
    tags = fr.tag_cells(domain, layered)
    regions = bilayer_regions()
    V, u, u_dot, problem, set_load, Q_form = setup_bilayer_solve(
        domain, regions, width, tags
    )
    ctx = {
        "domain": domain,
        "width": width,
        "tags": tags,
        "regions": regions,
        "V": V,
        "u": u,
        "u_dot": u_dot,
        "Q_form": Q_form,
    }
    its = solve_steps(
        problem,
        u,
        set_load,
        loads,
        regions,
        width,
        tags,
        on_step=(lambda d: on_step(ctx, d)) if on_step else None,
    )
    ctx["its"] = its
    return ctx


DELTA = 0.15 * H


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_bonded_bilayer_quasistatic_energy_balance(cell_type):
    """int Q d(delta) -> Pi(delta) (2nd order): the bond creates/stores no energy.

    Also: no displacement jump (opening/slip) at any load step, while the
    interface carries both normal and shear traction.
    """
    results = {}
    for n_steps in (4, 8, 16):
        loads = DELTA * np.arange(1, n_steps + 1) / n_steps
        Qs = [0.0]

        def record(ctx, d, Qs=Qs):
            Qs.append(assemble_total(ctx["Q_form"]))
            if "dS" not in ctx:
                facets = fr.interface_facets(ctx["domain"], ctx["tags"], LOWER, UPPER)
                ctx["dS"] = fr.interface_measure(ctx["domain"], facets, QDEG)
            jump = fr.interface_jump_norm(ctx["u"], ctx["dS"], ctx["width"])
            assert jump <= jump_tol(ctx["u"])

        ctx = bilayer_run(2, loads, cell_type, on_step=record)
        work = float(np.trapezoid(Qs, np.concatenate([[0.0], loads])))
        Pi = assemble_total(
            fr.stored_energy(ctx["u"], ctx["regions"], ctx["width"], ctx["tags"])
        )
        results[n_steps] = (work, Pi)
        f_a, _, _ = fr.interface_traction_forces(
            ctx["u"],
            ctx["u_dot"],
            ctx["regions"],
            ctx["width"],
            ctx["tags"],
            LOWER,
            UPPER,
            ctx["dS"],
        )
    assert abs(f_a[0]) > 1e-2 * abs(f_a[1]) > 0  # shear and normal transfer
    Pi = results[16][1]
    assert Pi > 0
    errs = [abs(results[n][0] - results[n][1]) / Pi for n in (4, 8, 16)]
    print(f"\nFE-04 energy balance {cell_type.name}: Pi={Pi:.9e} J, rel. errors {errs}")
    assert errs[2] < 2e-4
    for coarse, fine in itertools.pairwise(errs):
        assert fine < coarse / 3.0  # ~ second order in the load increment
    for n in (4, 8):  # Pi itself does not depend on the load path discretization
        assert results[n][1] == pytest.approx(Pi, rel=1e-9)


def test_bonded_bilayer_mesh_convergence():
    """Refinement study (P2 triangles, k = 1, 2, 4, 8) for the nonhomogeneous bilayer."""
    loads = DELTA * np.arange(1, 5) / 4
    rows = []
    for k in (1, 2, 4, 8):
        t0 = time.perf_counter()
        ctx = bilayer_run(k, loads)
        d, t, tags, r = ctx["domain"], ctx["width"], ctx["tags"], ctx["regions"]
        u, ud = ctx["u"], ctx["u_dot"]
        facets = fr.interface_facets(d, tags, LOWER, UPPER)
        facets_g = fr.interface_facets(d, tags, LOWER, UPPER, include_ghosts=True)
        dS = fr.interface_measure(d, facets, QDEG)
        f_a, f_b, imb = fr.interface_traction_forces(
            u, ud, r, t, tags, LOWER, UPPER, dS
        )
        g_a = fr.region_interface_force(u, ud, r, t, tags, LOWER, facets_g)
        g_b = fr.region_interface_force(u, ud, r, t, tags, UPPER, facets_g)
        rows.append(
            {
                "k": k,
                "dofs": ctx["V"].dofmap.index_map.size_global * 2,
                "Pi": assemble_total(fr.stored_energy(u, r, t, tags)),
                "Q": assemble_total(ctx["Q_form"]),
                "g_a": g_a,
                "g_sum": g_a + g_b,
                "f_a": f_a,
                "f_sum": f_a + f_b,
                "imbalance": imb,
                "jump": fr.interface_jump_norm(u, dS, t),
                "jump_tol": jump_tol(u),
                "its": ctx["its"],
                "runtime": time.perf_counter() - t0,
            }
        )
    ref = rows[-1]
    print("\nFE-04 bilayer refinement (P2 triangles, DOLFINx, LU, Newton rtol 1e-12)")
    for row in rows:
        print(
            f"k={row['k']} dofs={row['dofs']} Pi={row['Pi']:.10e} J Q={row['Q']:.10e} N "
            f"g_a={row['g_a']} N |g_a+g_b|={np.abs(row['g_sum']).max():.2e} N "
            f"f_a={row['f_a']} N |f_a+f_b|={np.abs(row['f_sum']).max():.2e} N "
            f"imbalance={row['imbalance']:.4e} N/m jump={row['jump']:.1e} "
            f"its={row['its']} {row['runtime']:.1f} s"
        )
    for row in rows:
        assert row["jump"] <= row["jump_tol"]
        # discrete action-reaction across the bond (free interface dofs)
        scale = np.abs(row["g_a"]).max()
        np.testing.assert_allclose(row["g_sum"], 0.0, rtol=0, atol=1e-8 * scale)
    e_Pi = [abs(row["Pi"] - ref["Pi"]) / abs(ref["Pi"]) for row in rows[:-1]]
    e_Q = [abs(row["Q"] - ref["Q"]) / abs(ref["Q"]) for row in rows[:-1]]
    e_g = [
        np.linalg.norm(row["g_a"] - ref["g_a"]) / np.linalg.norm(ref["g_a"])
        for row in rows[:-1]
    ]
    e_fg = [
        np.linalg.norm(row["f_a"] - row["g_a"]) / np.linalg.norm(row["g_a"])
        for row in rows
    ]
    rel_imb = [row["imbalance"] / rows[0]["imbalance"] for row in rows]
    print(f"rel. errors vs k=8: Pi {e_Pi}, Q {e_Q}, interface force {e_g}")
    print(
        f"|facet - nodal interface force| / |nodal|: {e_fg}; imbalance ratio {rel_imb}"
    )
    for errs in (e_Pi, e_Q, e_g):
        assert all(fine < coarse for coarse, fine in itertools.pairwise(errs))
        assert errs[-1] < 1e-2
    # pointwise traction continuity is attained in the mesh limit
    assert all(fine < coarse for coarse, fine in itertools.pairwise(e_fg))
    assert all(fine < coarse for coarse, fine in itertools.pairwise(rel_imb))
