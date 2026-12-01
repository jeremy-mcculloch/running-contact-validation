"""Shared FE-07 plate benchmark problems (requires FEniCSx; serial).

A foam block ``[0, LB] x [0, HB]`` (reference coordinates, metres) contains a
carbon plate of thickness ``HP`` whose mid-line is ``y = YC``, spanning
``x in [xa, xb]``. Three discretizations of the *same* bonded geometry:

* ``"reference"`` -- the plate is meshed as a stiff orthotropic continuum
  layer (cell tag ``PLATE``) perfectly bonded to the foam through shared
  nodes. With ``nu = 0`` in the plate and the plate width equal to the foam
  width ``b(X)``, the whole-plate beam properties of this layer are exactly
  ``EA = E1 b h``, ``EI = E1 b h^3/12``, ``GA_s = kappa G13 b h``. This is
  the independent "truth" against which the beam couplings are compared
  (fine P2 mesh, several elements through the plate thickness).
* ``"slot"`` -- the plate cells are removed (no foam in the plate volume) and
  a whole-plate beam on the mid-line is tied to the slot faces (C2 pointwise
  rigid-section tie, or C3 mortar tie).
* ``"centreline"`` -- foam fills the plate volume and the beam is tied to
  the foam nodes on the mid-line by translation only (C1).

Foam: isotropic small-strain plane-strain elasticity with the small-strain
moduli of the one-term hyperfoam (``lambda0 = 2 mu beta``, ``mu``; checked
against the FE-02 tangent at ``F = I`` in the tests). Plate (reference only):
orthotropic plane strain with ``nu = 0``: ``sigma_xx = E1 eps_xx``,
``sigma_yy = E2 eps_yy``, ``sigma_xy = 2 G13 eps_xy``.

Load cases (dead loads):

* ``"cantilever"`` -- full-length plate; ``x = 0`` clamped (foam and plate);
  uniform shear traction on the foam part of the ``x = LB`` face (total
  ``P``).
* ``"foundation"`` -- plate terminating inside the foam at
  ``[0.01, 0.11]``; bottom fixed on a heel pad ``x <= 0.03`` and a forefoot
  pad ``x >= 0.09``; uniform downward pressure on the top over
  ``0.04 <= x <= 0.08``.

All values are SYNTHETIC. Units: m, Pa, N, N m, J.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem, geometry, mesh
from mpi4py import MPI

from running_contact_validation.fe.beam import PlateBeam
from running_contact_validation.fe.beam_solid_coupling import (
    MortarTie,
    RigidSectionTie,
    solve_linear_coupled,
)
from running_contact_validation.fe.hyperfoam import HyperfoamParameters
from running_contact_validation.fe.plate_section import (
    PiecewiseLinearProfile,
    PlateSection,
)
from running_contact_validation.fe.variable_width import WidthField
from running_contact_validation.fe.width import LinearWidth

QDEG = 4
KAPPA = 5.0 / 6.0
FOAM_TAG, PLATE_TAG = 0, 1


@dataclass(frozen=True)
class Scenario:
    """Geometry, materials, loads and base mesh density of a plate benchmark.

    Positions are in metres along the reference ``x`` (heel -> toe) and ``y``
    (up). The foundation case scales with the block length: plate
    termination, support pads, pressure window and probe are fractions of
    ``L``. ``nx`` / ``ny_below`` / ``ny_above`` are the cell counts for mesh
    factor ``n = 1``.
    """

    name: str
    L: float  # block (shoe) length
    H: float  # midsole thickness
    y0: float  # plate bottom face height
    h: float  # plate thickness
    foam: HyperfoamParameters
    e1: float  # plate axial modulus (reference layer)
    e2: float  # plate through-thickness modulus (reference layer)
    g13: float  # plate transverse shear modulus (reference layer)
    rho_p: float
    width: object  # b(X) profile
    nx: int
    ny_below: int
    ny_above: int
    P_tip: float = -40.0  # N, cantilever total shear load
    P_top: float = -2.0e4  # Pa, foundation pressure
    source: str = "synthetic"

    @property
    def yc(self) -> float:
        return self.y0 + 0.5 * self.h

    def span(self, case: str) -> tuple[float, float]:
        if case == "cantilever":
            return (0.0, self.L)
        return (self.L / 12.0, 11.0 * self.L / 12.0)

    def stations(self, case: str) -> np.ndarray:
        """Comparison stations (avoid the clamp, load edges and terminations)."""
        f = {
            "cantilever": [0.125, 0.25, 0.375, 0.5, 0.625, 0.75],
            "foundation": [5 / 24, 1 / 3, 5 / 12, 0.5, 7 / 12, 17 / 24],
        }[case]
        return self.L * np.array(f)

    @property
    def pads(self) -> tuple[float, float]:  # heel pad x <= a, forefoot pad x >= b
        return (0.25 * self.L, 0.75 * self.L)

    @property
    def pressure_window(self) -> tuple[float, float]:
        return (self.L / 3.0, 2.0 * self.L / 3.0)

    def with_(self, **kw) -> Scenario:
        return replace(self, **kw)


SYNTHETIC = Scenario(
    name="synthetic",
    L=0.12,
    H=0.03,
    y0=0.012,
    h=0.002,
    foam=HyperfoamParameters(mu=0.6e6, alpha=8.0, beta=0.1),
    e1=60e9,
    e2=8e9,
    g13=4e9,
    rho_p=1500.0,
    width=LinearWidth(0.0, 0.08, 0.12, 0.10),
    nx=24,
    ny_below=4,
    ny_above=6,
)


def realistic_scenario(g13: float = 4e9, h: float = 1e-3, EI: float = 0.1) -> Scenario:
    """Researcher-supplied approximate values (PR #25 review, 2026-12-01).

    Given: foam Young's modulus 250 kPa, foam Poisson ratio 0.1, whole-plate
    bending stiffness ``EI = 0.1 N m^2``, plate thickness 1 mm, shoe length
    0.30 m. Converted to the one-term hyperfoam small-strain parameters
    ``mu = E / (2 (1 + nu))``, ``beta = nu / (1 - 2 nu)``.

    ASSUMED here (not supplied, flagged in the PR): constant width
    ``b = 0.09 m`` (so the reference layer has ``E1 = 12 EI / (b h^3)``),
    midsole thickness 30 mm, plate bottom face 12 mm above the ground,
    through-thickness modulus ``E2 = 8 GPa`` (capped at ``E1``), density
    1500 kg/m^3, and the transverse shear modulus ``G13`` (swept).
    """
    E_f, nu_f, b = 250e3, 0.1, 0.09
    e1 = 12.0 * EI / (b * h**3)
    return Scenario(
        name="realistic",
        L=0.30,
        H=0.03,
        y0=0.012,
        h=h,
        foam=HyperfoamParameters(
            mu=E_f / (2 * (1 + nu_f)), alpha=8.0, beta=nu_f / (1 - 2 * nu_f)
        ),
        e1=e1,
        e2=min(8e9, e1),
        g13=g13,
        rho_p=1500.0,
        width=LinearWidth(0.0, b, 0.30, b),
        nx=60,
        ny_below=4,
        ny_above=6,
        P_tip=-0.2,  # N: ~6 mm tip deflection (linear runs; magnitude irrelevant)
        P_top=-2.0e3,  # Pa: ~3 mm mid-span deflection
        source="researcher-supplied approximate values + stated assumptions",
    )


# backwards-compatible aliases of the synthetic scenario
LB, HB, Y0, HP = SYNTHETIC.L, SYNTHETIC.H, SYNTHETIC.y0, SYNTHETIC.h
YC = SYNTHETIC.yc
FOAM = SYNTHETIC.foam
E1, E2, G13, RHO_P = SYNTHETIC.e1, SYNTHETIC.e2, SYNTHETIC.g13, SYNTHETIC.rho_p
WIDTH = SYNTHETIC.width
SPANS = {c: SYNTHETIC.span(c) for c in ("cantilever", "foundation")}
STATIONS = {c: SYNTHETIC.stations(c) for c in ("cantilever", "foundation")}
P_TIP, P_TOP = SYNTHETIC.P_tip, SYNTHETIC.P_top


def section_for_span(xa, xb, sc: Scenario = SYNTHETIC) -> PlateSection:
    """Whole-plate properties of the reference layer over ``[xa, xb]``.

    In this verification construct the plate width equals ``b(X)``, so
    ``EA(S) = E1 b(xa + S) h`` etc.; they are passed to the beam as
    *whole-plate* profiles of the arc length ``S`` (linear, like ``b``). The
    beam itself never sees the foam width.
    """
    S = np.array([0.0, xb - xa])
    bw = sc.width(np.array([xa, xb]))
    h = sc.h
    return PlateSection(
        EA=PiecewiseLinearProfile(S, sc.e1 * bw * h),
        EI=PiecewiseLinearProfile(S, sc.e1 * bw * h**3 / 12),
        mu=PiecewiseLinearProfile(S, sc.rho_p * bw * h),
        GA_s=PiecewiseLinearProfile(S, KAPPA * sc.g13 * bw * h),
        source=f"{sc.name} reference layer",
    )


# ----------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------


def grid_lines(n, plate_rows=1, centreline=False, sc: Scenario = SYNTHETIC):
    """x and y grid lines; ``n`` scales the scenario's base resolution."""
    y0, h = sc.y0, sc.h
    xs = np.linspace(0.0, sc.L, sc.nx * n + 1)
    below = np.linspace(0.0, y0, sc.ny_below * n + 1)
    if centreline:
        plate = np.array([y0, y0 + 0.5 * h, y0 + h])
    else:
        plate = np.linspace(y0, y0 + h, plate_rows + 1)
    above = np.linspace(y0 + h, sc.H, sc.ny_above * n + 1)
    ys = np.concatenate([below, plate[1:], above[1:]])
    return xs, ys


def build_mesh(xs, ys, span, mode, sc: Scenario = SYNTHETIC):
    """Structured triangle mesh. ``mode``: 'slot' (remove plate cells),
    'filled' (tag plate cells PLATE), 'foam' (plate volume is foam)."""
    y0, h = sc.y0, sc.h
    nx, ny = len(xs), len(ys)
    pts = np.array([[x, y] for y in ys for x in xs])
    cells, tags = [], []
    xa, xb = span
    tol = 1e-12
    for j in range(ny - 1):
        for i in range(nx - 1):
            xm, ym = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
            in_plate = (xa - tol < xm < xb + tol) and (y0 < ym < y0 + h)
            if in_plate and mode == "slot":
                continue
            a, b = j * nx + i, j * nx + i + 1
            c, d = a + nx, b + nx
            cells += [[a, b, d], [a, d, c]]
            t = PLATE_TAG if (in_plate and mode == "filled") else FOAM_TAG
            tags += [t, t]
    cells = np.array(cells, dtype=np.int64)
    used = np.unique(cells)
    new = -np.ones(len(pts), dtype=np.int64)
    new[used] = np.arange(len(used))
    import basix.ufl

    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    domain = mesh.create_mesh(MPI.COMM_SELF, new[cells], el, pts[used])
    # cell tags by midpoint (create_mesh may reorder cells)
    tdim = 2
    nc = domain.topology.index_map(tdim).size_local
    mids = mesh.compute_midpoints(domain, tdim, np.arange(nc, dtype=np.int32))
    inside = (
        (mids[:, 0] > xa - tol)
        & (mids[:, 0] < xb + tol)
        & (mids[:, 1] > y0)
        & (mids[:, 1] < y0 + h)
    )
    vals = np.where(inside & (mode == "filled"), PLATE_TAG, FOAM_TAG).astype(np.int32)
    ct = mesh.meshtags(domain, tdim, np.arange(nc, dtype=np.int32), vals)
    return domain, ct


# ----------------------------------------------------------------------
# linear forms and assembly
# ----------------------------------------------------------------------


def eps(u):
    return ufl.sym(ufl.grad(u))


def foam_stress(u, params=SYNTHETIC.foam):
    lam, mu = 2.0 * params.mu * params.beta, params.mu
    e = eps(u)
    return lam * ufl.tr(e) * ufl.Identity(2) + 2.0 * mu * e


def plate_stress(u, e1, e2, g13):
    e = eps(u)
    return ufl.as_matrix(
        [[e1 * e[0, 0], 2 * g13 * e[0, 1]], [2 * g13 * e[1, 0], e2 * e[1, 1]]]
    )


def to_csr(A) -> sp.csr_matrix:
    return sp.csr_matrix(A.to_scipy())


@dataclass
class Result:
    u_s: np.ndarray
    coords: np.ndarray
    q: np.ndarray | None
    beam: PlateBeam | None
    energy_total: float
    energy_plate: float
    work: float
    probe: float
    N: np.ndarray = field(default_factory=lambda: np.zeros(0))
    M: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_dofs: int = 0
    extras: dict = field(default_factory=dict)


class PlateProblem:
    """One discretization of a plate benchmark (see module docstring)."""

    def __init__(
        self,
        case: str,
        method: str,
        n: int = 1,
        degree: int = 2,
        beam_form: str = "linear_euler_bernoulli",
        plate_rows: int = 1,
        beam_every: int = 1,
        scenario: Scenario = SYNTHETIC,
    ) -> None:
        if method not in ("reference", "C1", "C2", "C3"):
            raise ValueError(method)
        sc = scenario
        self.sc = sc
        self.case, self.method, self.degree = case, method, degree
        self.h, self.g13, self.e1 = sc.h, sc.g13, sc.e1
        self.span = sc.span(case)
        self.stations = sc.stations(case)
        mode = {"reference": "filled", "C1": "foam", "C2": "slot", "C3": "slot"}[method]
        xs, ys = grid_lines(
            n, plate_rows if method == "reference" else 1, method == "C1", sc
        )
        self.domain, self.cell_tags = build_mesh(xs, ys, self.span, mode, sc)
        self.V = fem.functionspace(self.domain, ("Lagrange", degree, (2,)))
        self.coords = self.V.tabulate_dof_coordinates()[:, :2]
        self.width = WidthField(self.domain, sc.width, QDEG)
        self.width_profile = sc.width
        self.beam_form = beam_form
        self.beam_every = beam_every
        self._assemble()

    # -- assembly -----------------------------------------------------------
    def _assemble(self):
        sc = self.sc
        LB, HB, Y0 = sc.L, sc.H, sc.y0
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        b = self.width.function
        dx = self.width.dx(subdomain_data=self.cell_tags)
        a = b * ufl.inner(foam_stress(u, sc.foam), eps(v)) * dx(FOAM_TAG)
        if self.method == "reference":
            a_p = (
                b
                * ufl.inner(plate_stress(u, sc.e1, sc.e2, sc.g13), eps(v))
                * dx(PLATE_TAG)
            )
            a = a + a_p
            self._a_plate = a_p
        self.K = to_csr(fem.assemble_matrix(fem.form(a)))
        # external load
        self.f = np.zeros(2 * len(self.coords))
        X = self.coords
        if self.case == "cantilever":
            fdim = 1
            facets = mesh.locate_entities_boundary(
                self.domain,
                fdim,
                lambda x: (
                    np.isclose(x[0], LB)
                    & ((x[1] < Y0 + 1e-12) | (x[1] > Y0 + self.h - 1e-12))
                ),
            )
            ft = mesh.meshtags(
                self.domain, fdim, facets, np.full(len(facets), 1, np.int32)
            )
            ds = ufl.Measure(
                "ds",
                domain=self.domain,
                subdomain_data=ft,
                metadata={"quadrature_degree": QDEG},
            )
            # uniform traction of total P_TIP on the foam part of the face
            bL = float(self.width_profile(np.array([LB]))[0])
            t = sc.P_tip / ((HB - self.h) * bL)
            L = (
                b_boundary(self.domain, self.width_profile)
                * ufl.inner(ufl.as_vector([0.0, t]), v)
                * ds(1)
            )
            self.f = fem.assemble_vector(fem.form(L)).array.copy()
            left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
            self.fixed_nodes = left
            self.probe_node = int(
                np.flatnonzero(np.isclose(X[:, 0], LB) & np.isclose(X[:, 1], HB))[0]
            )
        else:
            pw, pads = sc.pressure_window, sc.pads
            fdim = 1
            facets = mesh.locate_entities_boundary(
                self.domain,
                fdim,
                lambda x: (
                    np.isclose(x[1], HB)
                    & (x[0] > pw[0] - 1e-12)
                    & (x[0] < pw[1] + 1e-12)
                ),
            )
            ft = mesh.meshtags(
                self.domain, fdim, facets, np.full(len(facets), 1, np.int32)
            )
            ds = ufl.Measure(
                "ds",
                domain=self.domain,
                subdomain_data=ft,
                metadata={"quadrature_degree": QDEG},
            )
            L = (
                b_boundary(self.domain, self.width_profile)
                * ufl.inner(ufl.as_vector([0.0, sc.P_top]), v)
                * ds(1)
            )
            self.f = fem.assemble_vector(fem.form(L)).array.copy()
            bottom = np.flatnonzero(
                np.isclose(X[:, 1], 0.0)
                & ((X[:, 0] <= pads[0] + 1e-12) | (X[:, 0] >= pads[1] - 1e-12))
            )
            self.fixed_nodes = bottom
            self.probe_node = int(
                np.flatnonzero(np.isclose(X[:, 0], 0.5 * LB) & np.isclose(X[:, 1], HB))[
                    0
                ]
            )

    # -- coupling ----------------------------------------------------------
    def _face_nodes(self, y, xa, xb):
        X = self.coords
        sel = np.flatnonzero(
            np.isclose(X[:, 1], y, atol=1e-12)
            & (X[:, 0] > xa - 1e-12)
            & (X[:, 0] < xb + 1e-12)
        )
        return sel[np.argsort(X[sel, 0])]

    def _build_coupling(self):
        xa, xb = self.span
        X = self.coords
        ns = 2 * len(X)
        Y0, YC = self.sc.y0, self.sc.yc
        if self.method == "C1":
            nodes = self._face_nodes(YC, xa, xb)
            stations = X[nodes, 0]
            beam = PlateBeam(
                np.c_[stations, np.full(len(stations), YC)],
                self._section(),
                self.beam_form,
            )
            tie = RigidSectionTie(
                beam, X[nodes], nodes, np.arange(len(nodes)), ns, linearized=True
            )
            return beam, tie
        bot = self._face_nodes(Y0, xa, xb)
        top = self._face_nodes(Y0 + self.h, xa, xb)
        if self.method == "C2":
            stations = np.unique(np.round(np.concatenate([X[bot, 0], X[top, 0]]), 14))
            beam = PlateBeam(
                np.c_[stations, np.full(len(stations), YC)],
                self._section(),
                self.beam_form,
            )
            slaves = list(bot) + list(top)
            # slot end faces inside the foam (P2 midside nodes at x = xa, xb)
            ends = np.flatnonzero(
                (np.isclose(X[:, 0], xa) | np.isclose(X[:, 0], xb))
                & (X[:, 1] > Y0 + 1e-12)
                & (X[:, 1] < Y0 + self.h - 1e-12)
            )
            slaves += list(ends)
            slaves = np.array(slaves)
            masters = np.array(
                [int(np.argmin(np.abs(stations - X[s, 0]))) for s in slaves]
            )
            tie = RigidSectionTie(beam, X[slaves], slaves, masters, ns, linearized=True)
            return beam, tie
        # C3 mortar (P1 faces only)
        if self.degree != 1:
            raise ValueError("the mortar prototype supports P1 foam faces only")
        stations = X[bot, 0]
        idx = np.arange(0, len(stations), self.beam_every)
        if idx[-1] != len(stations) - 1:
            idx = np.append(idx, len(stations) - 1)
        beam = PlateBeam(
            np.c_[stations[idx], np.full(len(idx), YC)], self._section(), self.beam_form
        )
        faces = [
            (bot, X[bot, 0], 1, (0.0, -0.5 * self.h)),
            (top, X[top, 0], 1, (0.0, 0.5 * self.h)),
        ]
        return beam, MortarTie(beam, faces, ns)

    def _section(self):
        return section_for_span(*self.span, self.sc)

    # -- solve -------------------------------------------------------------
    def solve(self) -> Result:
        X = self.coords
        ns = 2 * len(X)
        fixed_dofs = (2 * self.fixed_nodes[:, None] + np.arange(2)).reshape(-1)
        if self.method == "reference":
            free = np.setdiff1d(np.arange(ns), fixed_dofs)
            u = np.zeros(ns)
            import scipy.sparse.linalg as spla

            u[free] = spla.spsolve(self.K[free][:, free].tocsc(), self.f[free])
            Up = 0.5 * float(
                u @ (to_csr(fem.assemble_matrix(fem.form(self._a_plate))) @ u)
            )
            res = Result(
                u,
                X,
                None,
                None,
                0.5 * float(u @ self.K @ u),
                Up,
                float(self.f @ u),
                float(u[2 * self.probe_node + 1]),
                n_dofs=len(free),
            )
            res.N, res.M = self.reference_resultants(u, self.stations)
            return res
        beam, tie = self._build_coupling()
        Gs, _ = tie.jacobians()
        slave_dofs = np.unique(Gs.indices)
        fixed_s = np.setdiff1d(fixed_dofs, slave_dofs)
        fixed_b = []
        if self.case == "cantilever":
            fixed_b = [0, 1, 2]  # beam clamped at x = 0 (its slaves follow)
        sol = solve_linear_coupled(
            self.K, self.f, beam.tangent(), np.zeros(beam.ndof), tie, fixed_s, fixed_b
        )
        Ub = beam.energy(sol.q)
        res = Result(
            sol.u_s,
            X,
            sol.q,
            beam,
            0.5 * float(sol.u_s @ self.K @ sol.u_s) + Ub,
            Ub,
            float(self.f @ sol.u_s),
            float(sol.u_s[2 * self.probe_node + 1]),
            n_dofs=ns - len(fixed_s) + beam.ndof - len(fixed_b) + tie.n_constraints,
        )
        res.extras = {
            "lam": sol.lam,
            "tie": tie,
            "constraint_residual": sol.constraint_residual,
        }
        r = beam.section_resultants(sol.q)
        xm = 0.5 * (beam.X[1:, 0] + beam.X[:-1, 0])
        res.N = np.interp(self.stations, xm, r["N"])
        res.M = np.interp(self.stations, xm, r["M"])
        return res

    def reference_resultants(self, u_vec, stations):
        """Plate-layer ``N = int b sigma_xx dy`` and ``M = -int b sigma_xx (y - YC) dy``."""
        Y0, YC = self.sc.y0, self.sc.yc
        u = fem.Function(self.V)
        u.x.array[:] = u_vec
        W = fem.functionspace(self.domain, ("DG", self.degree - 1))
        sxx = fem.Function(W)
        sxx.interpolate(
            fem.Expression(self.e1 * eps(u)[0, 0], W.element.interpolation_points)
        )
        gy, gw = np.polynomial.legendre.leggauss(6)
        tree = geometry.bb_tree(self.domain, 2)
        N, M = [], []
        for xk in stations:
            ys = Y0 + 0.5 * self.h * (gy + 1)
            pts = np.c_[np.full(len(ys), xk), ys, np.zeros(len(ys))]
            cand = geometry.compute_collisions_points(tree, pts)
            cells = geometry.compute_colliding_cells(self.domain, cand, pts)
            cl = [cells.links(i)[0] for i in range(len(pts))]
            vals = sxx.eval(pts, np.array(cl, dtype=np.int32)).reshape(-1)
            bk = float(self.width_profile(np.array([xk]))[0])
            w = 0.5 * self.h * gw
            N.append(bk * np.sum(w * vals))
            M.append(-bk * np.sum(w * vals * (ys - YC)))
        return np.array(N), np.array(M)


def b_boundary(domain, profile):
    """Width profile as a UFL expression of the reference x (for boundary loads)."""
    x = ufl.SpatialCoordinate(domain)
    return profile(x[0])


# ----------------------------------------------------------------------
# nonlinear (hyperfoam + finite-rotation beam + exact tie) bonded cantilever
# ----------------------------------------------------------------------


@dataclass
class NonlinearResult:
    u_s: np.ndarray
    q: np.ndarray
    lam: np.ndarray
    coords: np.ndarray
    beam: PlateBeam
    tie: RigidSectionTie
    foam_energy: float
    beam_energy: float
    work: float
    newton_iterations: list
    load: np.ndarray  # external solid load vector at the end of the path


def nonlinear_cantilever(
    beam_form="reissner",
    exact_tie=True,
    angle=0.0,
    P=-200.0,
    n=1,
    degree=1,
    steps=8,
    center=None,
    rtol=1e-10,
    sc: Scenario = SYNTHETIC,
):
    """Hyperfoam block with a bonded full-length plate (slot, C2 tie), clamped at
    ``x = 0`` by a *prescribed rigid rotation* ``angle`` about ``center`` and
    loaded by a dead shear traction (total ``P``, rotated by ``angle``) on the
    foam part of the ``x = LB`` face. Rotation and load are ramped together in
    ``steps`` increments; full Newton on ``[u_s, q, lambda]``.

    Returns the converged state and the path-integrated external work
    (Simpson rule over the load increments; ``steps`` must be even).
    """
    import scipy.sparse.linalg as spla

    LB, HB, Y0, HP, YC = sc.L, sc.H, sc.y0, sc.h, sc.yc
    WIDTH, FOAM = sc.width, sc.foam
    if center is None:
        center = (0.0, 0.5 * HB)
    from running_contact_validation.fe import foam_regions_ufl as fr
    from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
    from running_contact_validation.fe.viscosity import ViscosityParameters

    xs, ys = grid_lines(n, sc=sc)
    domain, _ = build_mesh(xs, ys, (0.0, LB), "slot", sc)
    V = fem.functionspace(domain, ("Lagrange", degree, (2,)))
    X = V.tabulate_dof_coordinates()[:, :2]
    ns = 2 * len(X)
    width = WidthField(domain, WIDTH, QDEG)
    regions = FoamRegionMap(
        {0: FoamRegion(200.0, FOAM, ViscosityParameters(0.0), source="synthetic")}
    )
    u = fem.Function(V)
    u_dot = fem.Function(V)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    R_form = fem.form(fr.internal_virtual_work(u, u_dot, v, regions, width))
    J_form = fem.form(fr.tangent_form(u, u_dot, du, v, regions, width))
    # dead traction basis on the foam part of x = LB
    facets = mesh.locate_entities_boundary(
        domain,
        1,
        lambda x: (
            np.isclose(x[0], LB) & ((x[1] < Y0 + 1e-12) | (x[1] > Y0 + HP - 1e-12))
        ),
    )
    ft = mesh.meshtags(domain, 1, facets, np.full(len(facets), 1, np.int32))
    ds = ufl.Measure(
        "ds", domain=domain, subdomain_data=ft, metadata={"quadrature_degree": QDEG}
    )
    bL = float(WIDTH(np.array([LB]))[0])
    t0 = 1.0 / ((HB - HP) * bL)
    bb = b_boundary(domain, WIDTH)
    fx = fem.assemble_vector(fem.form(bb * t0 * v[0] * ds(1))).array.copy()
    fy = fem.assemble_vector(fem.form(bb * t0 * v[1] * ds(1))).array.copy()
    # coupling
    bot = np.flatnonzero(np.isclose(X[:, 1], Y0))
    top = np.flatnonzero(np.isclose(X[:, 1], Y0 + HP))
    stations = np.unique(np.round(X[np.r_[bot, top], 0], 14))
    beam = PlateBeam(
        np.c_[stations, np.full(len(stations), YC)],
        section_for_span(0.0, LB, sc),
        beam_form,
    )
    slaves = np.r_[bot, top]
    masters = np.array([int(np.argmin(np.abs(stations - X[s, 0]))) for s in slaves])
    tie = RigidSectionTie(
        beam, X[slaves], slaves, masters, ns, linearized=not exact_tie
    )
    m = tie.n_constraints
    slave_dofs = (2 * slaves[:, None] + np.arange(2)).reshape(-1)
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    fixed_s = np.setdiff1d((2 * left[:, None] + np.arange(2)).reshape(-1), slave_dofs)
    fixed_b = np.array([0, 1, 2])
    free_s = np.setdiff1d(np.arange(ns), fixed_s)
    free_b = np.setdiff1d(np.arange(beam.ndof), fixed_b)
    c = np.asarray(center)

    us = np.zeros(ns)
    q = np.zeros(beam.ndof)
    lam = np.zeros(m)
    loads = [np.zeros(ns)]
    disp = [us.copy()]
    iters = []
    for k in range(1, steps + 1):
        a = angle * k / steps
        Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        tvec = Rm @ np.array([0.0, P * k / steps])
        f = tvec[0] * fx + tvec[1] * fy
        # objective predictor: superpose the rotation increment on the current
        # state (rigid motions are exact solutions of the exact formulation)
        da = angle / steps
        if da != 0.0:
            dR = np.array([[np.cos(da), -np.sin(da)], [np.sin(da), np.cos(da)]])
            xcur = X + us.reshape(-1, 2)
            us = ((xcur - c) @ dR.T + c - X).reshape(-1)
            xb = beam.current_positions(q)
            qq = q.reshape(-1, 3)
            qq[:, :2] = (xb - c) @ dR.T + c - beam.X
            qq[:, 2] += da
            q = qq.reshape(-1)
            lam = (lam.reshape(-1, 2) @ dR.T).reshape(-1)
        # prescribed rigid clamp
        Xl = X[left]
        ul = (Xl - c) @ Rm.T + c - Xl
        target = np.zeros(ns)
        target[(2 * left[:, None] + np.arange(2)).reshape(-1)] = ul.reshape(-1)
        us[fixed_s] = target[fixed_s]
        qb0 = beam.X[0]
        q[0:2] = (qb0 - c) @ Rm.T + c - qb0
        q[2] = a
        for it in range(40):
            u.x.array[:] = us
            Rs = fem.assemble_vector(R_form).array.copy() - f
            Ks = to_csr(fem.assemble_matrix(J_form))
            Gs, Gb = tie.jacobians(q)
            g = tie.residual(us, q)
            rs = Rs + Gs.T @ lam
            rb = beam.internal_force(q) + Gb.T @ lam
            scale_f = max(1.0, abs(P))
            # beam residual round-off floor ~ 1e-15 EA * sqrt(ndof)
            floor_b = 1e-13 * float(
                np.max(
                    beam.EA_mid if hasattr(beam, "EA_mid") else beam.k_axial * beam.L
                )
            )
            if it > 0 and (
                np.linalg.norm(rs[free_s]) < rtol * scale_f
                and np.linalg.norm(rb[free_b]) < rtol * scale_f + floor_b
                and np.linalg.norm(g) < rtol * LB
            ):
                break
            Kb = beam.tangent(q) + tie.beam_hessian(lam, q)
            alpha = float(np.mean(np.abs(Ks.diagonal()[free_s])))
            A = sp.bmat(
                [
                    [Ks[free_s][:, free_s], None, (alpha * Gs[:, free_s]).T],
                    [
                        None,
                        sp.csr_matrix(Kb[np.ix_(free_b, free_b)]),
                        (alpha * Gb[:, free_b]).T,
                    ],
                    [alpha * Gs[:, free_s], alpha * Gb[:, free_b], None],
                ],
                format="csc",
            )
            rhs = -np.concatenate([rs[free_s], rb[free_b], alpha * g])
            dz = spla.spsolve(A, rhs)
            us[free_s] += dz[: len(free_s)]
            q[free_b] += dz[len(free_s) : len(free_s) + len(free_b)]
            lam += alpha * dz[len(free_s) + len(free_b) :]
        else:
            raise RuntimeError(f"Newton did not converge at step {k}")
        iters.append(it)
        loads.append(f)
        disp.append(us.copy())
    # external work of the dead load along the path (Simpson on f . du); the
    # prescribed clamp does no work when angle = 0
    work = 0.0
    for k in range(0, steps, 2):
        # Simpson for int f(s) . du(s): use piecewise-quadratic interpolation
        u0, u1, u2 = disp[k], disp[k + 1], disp[k + 2]
        f0, f1, f2 = loads[k], loads[k + 1], loads[k + 2]
        # du/ds at nodes of the quadratic through u0,u1,u2 on s in [0, 2]
        d0 = (-3 * u0 + 4 * u1 - u2) / 2
        d1 = (u2 - u0) / 2
        d2 = (u0 - 4 * u1 + 3 * u2) / 2
        work += (f0 @ d0 + 4 * f1 @ d1 + f2 @ d2) / 3
    u.x.array[:] = us
    from running_contact_validation.fe.variable_width import assemble_total

    return NonlinearResult(
        us,
        q,
        lam,
        X,
        beam,
        tie,
        assemble_total(fr.stored_energy(u, regions, width)),
        beam.energy(q),
        work,
        iters,
        loads[-1],
    )
