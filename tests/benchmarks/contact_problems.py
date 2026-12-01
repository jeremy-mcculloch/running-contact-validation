"""Shared FE-05 contact benchmark problems (requires FEniCSx).

A hyperfoam block ``[0, L] x [0, H]`` (reference coordinates, metres) rests on
the stationary rigid plane ``y = 0`` (normal ``(0, 1)``) with penalty normal
contact on its bottom edge. It is loaded by a prescribed nominal (dead-load)
top traction ``(0, -q(X))``, so the applied load is known exactly. Horizontal
rigid motion (the frictionless contact cannot resist it) is removed either by
a roller ``u_x = 0`` on the left edge ("roller") or by fixing ``u_x`` at the
single corner node ``(0, 0)`` ("pin"). With a vertical load and frictionless
contact, both supports carry zero horizontal reaction at equilibrium.

All material and penalty values are SYNTHETIC and illustrative. Units: m, Pa,
Pa/m, N, N*m, J.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, la, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from scipy.optimize import fsolve

from running_contact_validation.contact import normal_penalty as npc
from running_contact_validation.contact import normal_penalty_ufl as cu
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.fe import hyperfoam as nph
from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe.hyperfoam import HyperfoamParameters
from running_contact_validation.fe.variable_width import WidthField, assemble_total
from running_contact_validation.fe.width import LinearWidth, WidthProfile

L, H = 0.06, 0.02  # m, heel-like block
QDEG = 4  # foam quadrature degree
FOAM = HyperfoamParameters(mu=0.3e6, alpha=6.0, beta=0.10)  # synthetic
E_REF = 2.0 * FOAM.mu * (1.0 + FOAM.poisson_ratio)  # small-strain Young modulus [Pa]
MIDSOLE = LinearWidth(0.0, 0.07, L, 0.09)  # synthetic midsole width b(X) [m]
CONTACT = LinearWidth(
    0.0, 0.05, L, 0.08
)  # synthetic, different contact width b_c(X) [m]
PLANE = RigidPlane((0.0, 0.0), (0.0, 1.0))
TOP_TAG, CONTACT_TAG = 2, 1
_prefix = itertools.count()


def make_domain(
    n: tuple[int, int], cell_type=mesh.CellType.triangle, x_offset: float = 0.0
) -> mesh.Mesh:
    return mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([x_offset, 0.0]), np.array([x_offset + L, H])],
        list(n),
        cell_type=cell_type,
    )


def facet_tags(domain: mesh.Mesh) -> mesh.MeshTags:
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    bottom = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[1], 0.0)
    )
    top = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1], H))
    idx = np.concatenate([bottom, top]).astype(np.int32)
    val = np.concatenate(
        [np.full(bottom.size, CONTACT_TAG), np.full(top.size, TOP_TAG)]
    ).astype(np.int32)
    order = np.argsort(idx)
    return mesh.meshtags(domain, fdim, idx[order], val[order])


def owned(vec: la.Vector, V: fem.FunctionSpace) -> np.ndarray:
    n = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    return vec.array[:n].copy()


def assemble_vec(form) -> la.Vector:
    vec = fem.assemble_vector(fem.form(form))
    vec.scatter_reverse(la.InsertMode.add)
    return vec


@dataclass
class BlockProblem:
    """Hyperfoam block on a rigid plane under a known top load."""

    n: tuple[int, int]
    params: NormalPenaltyParameters
    contact_width: WidthProfile = CONTACT
    midsole_width: WidthProfile = MIDSOLE
    load: Callable[[np.ndarray], np.ndarray] | None = (
        None  # q(x) [Pa] on the reference top edge (NumPy, x shape (3, n))
    )
    support: str = "roller"
    degree: int = 1
    contact_degree: int = 4
    cell_type: mesh.CellType = mesh.CellType.triangle
    bilateral: bool = (
        False  # True: replace contact by u_y = 0 on the bottom (k -> inf limit)
    )
    plane: RigidPlane = PLANE  # ground snapshot used by the penalty forms
    # FE-06: rigid horizontal shift of the reference block [m]; `load` is then
    # evaluated at block-relative coordinates, the width profiles are used as given.
    x_offset: float = 0.0
    log: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.domain = make_domain(self.n, self.cell_type, self.x_offset)
        self.tags = facet_tags(self.domain)
        self.width = WidthField(self.domain, self.midsole_width, QDEG)
        self.boundary = cu.ContactBoundary(
            self.domain, self.tags, CONTACT_TAG, self.contact_width, self.contact_degree
        )
        self.V = fem.functionspace(self.domain, ("Lagrange", self.degree, (2,)))
        self.u = fem.Function(self.V, name="u")
        v, du = ufl.TestFunction(self.V), ufl.TrialFunction(self.V)
        self.v, self.du = v, du
        materials = {0: FOAM}
        self.q = fem.Function(fem.functionspace(self.domain, ("Lagrange", 1)))
        self.load_scale = fem.Constant(self.domain, default_scalar_type(0.0))
        if self.load is not None:
            self.q.interpolate(
                lambda x: (
                    np.asarray(self.load(self._local(x)), dtype=float) + 0.0 * x[0]
                )
            )
        self.ds_top = ufl.Measure(
            "ds",
            domain=self.domain,
            subdomain_data=self.tags,
            metadata={"quadrature_degree": 4},
        )(TOP_TAG)
        X = ufl.SpatialCoordinate(self.domain)
        self.b_top = self.midsole_width(X[0])
        self.traction = ufl.as_vector([0.0, -self.load_scale * self.q])
        self.R_ext = ufl.dot(self.traction, v) * self.b_top * self.ds_top
        self.R_int = hf.internal_virtual_work(self.u, v, materials, self.width)
        self.K_int = hf.tangent_form(self.u, du, v, materials, self.width)
        self.R_c = cu.contact_virtual_work(
            self.u, v, self.plane, self.params, self.boundary
        )
        self.K_c = cu.tangent_form(
            self.u, du, v, self.plane, self.params, self.boundary
        )
        R = self.R_int - self.R_ext
        K = self.K_int
        if not self.bilateral:
            R = R + self.R_c
            K = K + self.K_c
        self.R, self.K = R, K
        self.bcs = self._supports()
        self.problem = NonlinearProblem(
            R,
            self.u,
            bcs=self.bcs,
            J=K,
            petsc_options_prefix=f"fe05_{next(_prefix)}_",
            petsc_options={
                "snes_type": "newtonls",
                "snes_linesearch_type": "basic",
                "snes_rtol": 1e-11,
                "snes_atol": 1e-10,
                "snes_stol": 0.0,
                "snes_max_it": 50,
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        )

    def _local(self, x: np.ndarray) -> np.ndarray:
        """Block-relative coordinates (undo ``x_offset``)."""
        y = np.array(x, dtype=float, copy=True)
        y[0] -= self.x_offset
        return y

    def _supports(self):
        V, fdim = self.V, self.domain.topology.dim - 1
        bcs = []
        x0 = self.x_offset
        if self.support == "roller":
            facets = mesh.locate_entities_boundary(
                self.domain, fdim, lambda x: np.isclose(x[0], x0)
            )
            dofs = fem.locate_dofs_topological(V.sub(0), fdim, facets)
        elif self.support == "pin":
            V0, _ = V.sub(0).collapse()
            dofs = fem.locate_dofs_geometrical(
                (V.sub(0), V0), lambda x: np.isclose(x[0], x0) & np.isclose(x[1], 0.0)
            )[0]
        else:
            raise ValueError(self.support)
        bcs.append(fem.dirichletbc(default_scalar_type(0.0), dofs, V.sub(0)))
        if self.bilateral:
            facets = mesh.locate_entities_boundary(
                self.domain, fdim, lambda x: np.isclose(x[1], 0.0)
            )
            dofs_y = fem.locate_dofs_topological(V.sub(1), fdim, facets)
            bcs.append(fem.dirichletbc(default_scalar_type(0.0), dofs_y, V.sub(1)))
        return bcs

    # ---------------------------------------------------------------- solve

    def mean_load(self) -> float:
        """Nominal pressure q_mean = W / int b dX_top for scaling initial guesses [Pa]."""
        W = self.applied_force(1.0)
        return W / assemble_total(self.b_top * self.ds_top)

    def initial_guess(self, scale: float) -> None:
        """Uniform downward translation by the penalty overlap of the mean load."""
        if self.bilateral:
            self.u.x.array[:] = 0.0
            return
        area_c = self.boundary.area()
        p_mean = self.applied_force(scale) / area_c
        d0 = float(
            npc.smooth_positive_inverse(
                p_mean / self.params.k_n, self.params.regularization, self.params.eps
            )
        )
        if self.params.regularization in ("ramp", "quadratic"):
            d0 = max(d0, (self.params.eps or 0.0)) + 1e-9
        arr = self.u.x.array.reshape(-1, 2)
        arr[:, 0] = 0.0
        arr[:, 1] = -d0
        self.u.x.scatter_forward()

    def solve(self, scales, guess: bool = True) -> list[int]:
        its = []
        for k, s in enumerate(scales):
            self.load_scale.value = s
            if guess and k == 0:
                self.initial_guess(s)
            self.problem.solve()
            reason = self.problem.solver.getConvergedReason()
            if reason <= 0:
                raise RuntimeError(f"SNES diverged (reason {reason}) at load scale {s}")
            its.append(self.problem.solver.getIterationNumber())
            hf.check_admissible_deformation(self.u, QDEG)
        self.log.append(its)
        return its

    # ----------------------------------------------------------- resultants

    def applied_force(self, scale: float | None = None) -> float:
        """Total applied downward load magnitude W = int b q dX_top [N]."""
        s = float(self.load_scale.value) if scale is None else scale
        return s * assemble_total(self.b_top * self.q * self.ds_top)

    def applied_moment(self, reference_point=(0.0, 0.0)) -> float:
        """Moment of the applied top load about ``reference_point`` (current positions) [N m]."""
        X = ufl.SpatialCoordinate(self.domain)
        x = X + self.u
        r = ufl.as_vector(reference_point)
        t = self.traction
        lever = x - r
        return assemble_total(
            (lever[0] * t[1] - lever[1] * t[0]) * self.b_top * self.ds_top
        )

    def diagnostics(self, reference_point=(0.0, 0.0)) -> cu.ContactDiagnostics:
        return cu.contact_diagnostics(
            self.u, self.plane, self.params, self.boundary, reference_point
        )

    def support_reaction_x(self) -> float:
        """Sum of horizontal nodal reactions at the supports [N] (= residual without BCs)."""
        vec = assemble_vec(self.R)
        dofs = np.concatenate([bc.dof_indices()[0] for bc in self.bcs[:1]])
        n_owned = self.V.dofmap.index_map.size_local * 2
        dofs = dofs[dofs < n_owned]
        local = float(np.sum(vec.array[dofs]))
        return self.domain.comm.allreduce(local, op=MPI.SUM)

    def top_corner_uy(self) -> float:
        """u_y at the top-right corner node (X, Y) = (L, H) [m] (serial helper)."""
        coords = self.V.tabulate_dof_coordinates()
        idx = np.flatnonzero(
            np.isclose(coords[:, 0], self.x_offset + L) & np.isclose(coords[:, 1], H)
        )
        local = self.u.x.array.reshape(-1, 2)[idx, 1]
        vals = self.domain.comm.allgather(local.tolist())
        return float(next(v for vs in vals for v in vs))

    def jacobian_condition_number(self) -> float:
        """2-norm condition number of the assembled Jacobian (dense; small meshes only)."""
        from dolfinx.fem.petsc import assemble_matrix

        A = assemble_matrix(fem.form(self.K), bcs=self.bcs)
        A.assemble()
        dense = A.convert("dense").getDenseArray()
        A.destroy()
        return float(np.linalg.cond(dense))


def homogeneous_compression(q: float) -> tuple[float, float]:
    """Plane-strain uniaxial nominal stress ``P_22 = -q``, ``P_11 = 0`` (NumPy hyperfoam).

    Returns the principal stretches ``(lambda_1, lambda_2)`` of
    ``F = diag(lambda_1, lambda_2, 1)``.
    """

    def res(z):
        F = np.diag([np.exp(z[0]), np.exp(z[1]), 1.0])
        P = nph.first_piola_kirchhoff_stress(F, FOAM)
        return [P[0, 0] / FOAM.mu, (P[1, 1] + q) / FOAM.mu]

    with warnings.catch_warnings():  # fsolve warns once round-off limits progress
        warnings.simplefilter("ignore", RuntimeWarning)
        z = fsolve(res, [0.0, -q / E_REF], xtol=1e-14)
    if max(abs(r) for r in res(z)) > 1e-12:
        raise RuntimeError("homogeneous compression reference did not converge")
    return float(np.exp(z[0])), float(np.exp(z[1]))
