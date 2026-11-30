"""Exact unilateral normal contact with a level rigid plane (requires FEniCSx).

Production normal-contact enforcement for FE-05. The researcher approved it in
the review of PR #23 (2026-11-30), replacing the regularized penalty of
``docs/scientific_specification.md`` Section 25.3 as the production method;
see Section 26. The penalty implementation
(:mod:`running_contact_validation.contact.normal_penalty_ufl`) is kept as the
verification baseline and fallback. The primal-dual active-set solver
(:mod:`running_contact_validation.contact.active_set_ufl`) is kept as the
independent verification reference.

Formulation (total Lagrangian, nodal complementarity)
----------------------------------------------------
For every displacement node ``k`` on the candidate contact boundary, with
reference position ``X_k = (X_k, Y_k)``, the level plane ``y = y_p`` and
ground normal ``n = (0, 1)``::

    g_k      = Y_k + u_y,k - y_p                       gap [m]
    lambda_k = (R_int - R_ext)_{k,y}                   nodal ground reaction [N]
    g_k >= 0,   lambda_k >= 0,   lambda_k g_k = 0      (Signorini, frictionless)

Here ``R_int - R_ext`` is the assembled foam residual without any contact
term, so ``lambda_k`` is the variationally consistent ground-on-shoe force at
the node. The contact boundary is frictionless (``u_x`` free). For a degree-1
displacement the gap is linear along each facet, so nodal nonpenetration
implies zero penetration on the whole contact boundary.

The problem is the variational inequality "find ``u`` with ``u_y,k >= y_p - Y_k``
and ``R(u) = 0`` on free dofs, ``R_k >= 0`` on bound dofs". It is solved by
PETSc's reduced-space semismooth Newton method for bound-constrained problems
(``SNESVINEWTONRSLS``), which runs in parallel. No penalty stiffness, smoothing
length or contact quadrature enters the solution. The contact width
``b_c(X)`` does not affect the displacement solution; it only converts nodal
reactions into pressures (:meth:`ExactNormalContact.nodal_pressure`).

Resultants are ground-on-shoe forces in the world frame. The sagittal moment
``M_z = sum_k lambda_k (x_k - r_x)`` is taken about a stated world point ``r``
using current nodal positions ``x_k = X_k + u_x,k``, counterclockwise positive
(Section 3).

Restrictions: level plane only (an inclined plane needs rotated-dof or
multiplier constraints); a degree-1 displacement is needed for the
exact-everywhere statement (higher degrees enforce nonpenetration at nodes
only).

Units: m, N, N*m, Pa.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import ufl
from dolfinx import fem, la, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from petsc4py import PETSc

from running_contact_validation.contact.normal_penalty import RigidPlane
from running_contact_validation.fe.width import WidthProfile

__all__ = ["DEFAULT_SNES_OPTIONS", "ExactContactDiagnostics", "ExactNormalContact"]

DEFAULT_SNES_OPTIONS = {
    "snes_type": "vinewtonrsls",
    "snes_linesearch_type": "basic",
    "snes_rtol": 1e-11,
    "snes_atol": 1e-10,
    "snes_stol": 0.0,
    "snes_max_it": 80,
    "ksp_type": "preonly",
    "pc_type": "lu",
}
_prefix = itertools.count()


@dataclass(frozen=True)
class ExactContactDiagnostics:
    """Contact state and resultants (SI units, ground-on-shoe, world frame)."""

    force: tuple[float, float]  # [N]; force[0] = 0 (frictionless)
    moment_z: float  # about reference_point, current positions [N m]
    reference_point: tuple[float, float]  # [m]
    center_of_pressure: tuple[float, float] | None  # on the plane [m]
    active_nodes: int  # nodes with g_k <= gap_tol
    candidate_nodes: int
    closed_contact_span: (
        tuple[float, float] | None
    )  # (min, max) reference X of active nodes [m]
    min_gap: float  # [m]; >= -roundoff (no penetration)
    max_penetration: float  # max(0, -min_gap) [m]
    min_reaction: float  # most tensile nodal reaction on active nodes [N]; >= -tol
    max_inactive_reaction: float  # max |lambda_k| on separated nodes [N]; ~0
    complementarity: float  # max_k |min(lambda_k / F_scale, g_k / L_scale)| [-]


class ExactNormalContact:
    """Exact frictionless unilateral contact of ``u`` with a level rigid plane.

    Parameters
    ----------
    R, J:
        Residual ``R_int - R_ext`` **without** any contact term and its
        consistent Jacobian (UFL forms in ``u``).
    u:
        Displacement in a vector Lagrange space on the undeformed reference
        mesh (degree 1 for exact nonpenetration along facets).
    contact_facets:
        Local exterior facet indices of the candidate contact boundary.
    bcs:
        Other Dirichlet conditions (e.g. a horizontal support).
    plane:
        Level rigid plane (normal ``(0, 1)``).
    petsc_options:
        Overrides for :data:`DEFAULT_SNES_OPTIONS` (the SNES type must stay a
        bound-constrained ``vinewton*`` method).
    gap_tol:
        Gap [m] below which a node counts as closed in the diagnostics.
    """

    def __init__(
        self,
        R: ufl.Form,
        J: ufl.Form,
        u: fem.Function,
        contact_facets: npt.ArrayLike,
        bcs: list[fem.DirichletBC] | None = None,
        plane: RigidPlane | None = None,
        petsc_options: dict | None = None,
        gap_tol: float = 1e-12,
    ) -> None:
        plane = plane or RigidPlane()
        if plane.normal != (0.0, 1.0):
            raise NotImplementedError(
                "exact contact is implemented for a level plane (normal (0, 1)) only"
            )
        V = u.function_space
        if V.mesh.geometry.dim != 2 or V.value_shape != (2,):
            raise ValueError("u must be a 2D vector displacement")
        opts = {**DEFAULT_SNES_OPTIONS, **(petsc_options or {})}
        if not str(opts["snes_type"]).startswith("vinewton"):
            raise ValueError(
                "exact contact needs a bound-constrained SNES (vinewtonrsls/ssls)"
            )
        self.u, self.V, self.plane, self.gap_tol = u, V, plane, float(gap_tol)
        self.domain = V.mesh
        self.comm = self.domain.comm
        self.R_form = fem.form(R)
        self.bcs = list(bcs or [])
        fdim = self.domain.topology.dim - 1
        facets = np.unique(np.asarray(contact_facets, dtype=np.int32))
        self.facets = facets
        # unrolled parent-array indices of the y components of the contact nodes
        dofs = np.sort(fem.locate_dofs_topological(V.sub(1), fdim, facets))
        n_owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
        self.dofs_all = dofs  # owned + ghost (for bounds)
        self.dofs = dofs[dofs < n_owned]  # owned (for reductions)
        bs = V.dofmap.index_map_bs
        coords = V.tabulate_dof_coordinates()
        self.X_owned = coords[self.dofs // bs, :2]
        n_global = self.comm.allreduce(int(self.dofs.size), op=MPI.SUM)
        if n_global == 0:
            raise ValueError("no displacement nodes on the contact facets")
        self.n_candidates = n_global

        self.problem = NonlinearProblem(
            R,
            u,
            bcs=self.bcs,
            J=J,
            petsc_options_prefix=f"exact_contact_{next(_prefix)}_",
            petsc_options=opts,
        )
        lower, upper = fem.Function(V), fem.Function(V)
        lower.x.array[:] = PETSc.NINFINITY
        upper.x.array[:] = PETSc.INFINITY
        lower.x.array[self.dofs_all] = plane.point[1] - coords[self.dofs_all // bs, 1]
        self._bounds = (lower, upper)  # keep alive
        self.problem.solver.setVariableBounds(lower.x.petsc_vec, upper.x.petsc_vec)

    # ---------------------------------------------------------------- solve

    def solve(self) -> int:
        """Solve the contact problem from the current ``u``; return Newton iterations.

        Raises ``RuntimeError`` if SNES does not converge (no result is hidden).
        """
        self.problem.solve()
        snes = self.problem.solver
        reason = snes.getConvergedReason()
        if reason <= 0:
            raise RuntimeError(f"exact contact SNES did not converge (reason {reason})")
        return snes.getIterationNumber()

    # ---------------------------------------------------------- quantities

    def _residual(self) -> npt.NDArray[np.float64]:
        vec = fem.assemble_vector(self.R_form)
        vec.scatter_reverse(la.InsertMode.add)
        return vec.array

    def reactions(self) -> npt.NDArray[np.float64]:
        """Nodal ground reactions ``lambda_k`` [N] at the owned contact nodes."""
        return self._residual()[self.dofs].copy()

    def gaps(self) -> npt.NDArray[np.float64]:
        """Nodal gaps ``g_k`` [m] at the owned contact nodes."""
        return self.X_owned[:, 1] + self.u.x.array[self.dofs] - self.plane.point[1]

    def current_x(self) -> npt.NDArray[np.float64]:
        """Current horizontal positions ``X_k + u_x,k`` [m] of the owned contact nodes."""
        return self.X_owned[:, 0] + self.u.x.array[self.dofs - 1]

    def nodal_pressure(
        self, contact_width: WidthProfile, degree: int = 4
    ) -> npt.NDArray[np.float64]:
        """Nominal nodal pressure ``p_k = lambda_k / int b_c N_k dS_0`` [Pa].

        Uses the explicitly specified contact width ``b_c(X)`` (never the
        midsole width implicitly) and the row-summed (lumped) boundary mass of
        the candidate contact facets. Post-processing only.
        """
        if not isinstance(contact_width, WidthProfile):
            raise TypeError("contact_width must be a WidthProfile b_contact(X) [m]")
        fdim = self.domain.topology.dim - 1
        tags = mesh.meshtags(
            self.domain, fdim, self.facets, np.ones(self.facets.size, dtype=np.int32)
        )
        ds = ufl.Measure(
            "ds",
            domain=self.domain,
            subdomain_data=tags,
            metadata={"quadrature_degree": degree},
        )(1)
        X = ufl.SpatialCoordinate(self.domain)
        v = ufl.TestFunction(self.V)
        w = fem.assemble_vector(fem.form(contact_width(X[0]) * v[1] * ds))
        w.scatter_reverse(la.InsertMode.add)
        return self.reactions() / w.array[self.dofs]

    def diagnostics(self, reference_point=(0.0, 0.0)) -> ExactContactDiagnostics:
        """Collective contact resultants and complementarity checks."""
        comm = self.comm
        lam, g, x = self.reactions(), self.gaps(), self.current_x()
        closed = g <= self.gap_tol
        Fy = comm.allreduce(float(lam.sum()), op=MPI.SUM)
        M = comm.allreduce(float(np.sum(lam * (x - reference_point[0]))), op=MPI.SUM)
        cop = None
        if Fy > 0.0:
            cop = (reference_point[0] + M / Fy, self.plane.point[1])
        inf = math.inf
        n_active = comm.allreduce(int(closed.sum()), op=MPI.SUM)
        Xa = self.X_owned[closed, 0]
        lo = comm.allreduce(float(Xa.min(initial=inf)), op=MPI.MIN)
        hi = comm.allreduce(float(Xa.max(initial=-inf)), op=MPI.MAX)
        min_gap = comm.allreduce(float(g.min(initial=inf)), op=MPI.MIN)
        min_reac = comm.allreduce(float(lam[closed].min(initial=inf)), op=MPI.MIN)
        max_inact = comm.allreduce(
            float(np.abs(lam[~closed]).max(initial=0.0)), op=MPI.MAX
        )
        F_scale = max(abs(Fy) / max(self.n_candidates, 1), 1e-300)
        coords = self.domain.geometry.x
        L_scale = float(np.ptp(coords[:, 0])) or 1.0
        L_scale = comm.allreduce(L_scale, op=MPI.MAX)
        comp = np.abs(np.minimum(lam / F_scale, g / L_scale))
        comp_max = comm.allreduce(float(comp.max(initial=0.0)), op=MPI.MAX)
        return ExactContactDiagnostics(
            force=(0.0, Fy),
            moment_z=M,
            reference_point=(float(reference_point[0]), float(reference_point[1])),
            center_of_pressure=cop,
            active_nodes=n_active,
            candidate_nodes=self.n_candidates,
            closed_contact_span=None if n_active == 0 else (lo, hi),
            min_gap=min_gap,
            max_penetration=max(0.0, -min_gap),
            min_reaction=min_reac if n_active else 0.0,
            max_inactive_reaction=max_inact,
            complementarity=comp_max,
        )
