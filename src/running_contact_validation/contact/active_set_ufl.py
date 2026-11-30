"""EXPLORATORY: exact nodal unilateral contact by a primal-dual active set (requires FEniCSx).

Penalty-free alternative to :mod:`running_contact_validation.contact.normal_penalty_ufl`,
written for the FE-05 review comparison. **Not an approved production method**
(Section 25.3 approves the regularized penalty; complementarity enforcement is
listed only as an alternative in Section 14.4).

The approach follows the primal-dual active-set (PDAS) complementarity solver
of the ``running-shoe-kinematics`` repository (``contact/active_set.py``):
there, a *linear-elastic* sole is condensed to a bottom-node compliance ``H``
and one mixed LCP ``0 <= lambda perp g = q + t 1 + H lambda >= 0`` is solved
per pose. Here the foam is a finite-strain hyperfoam, so the LCP is not
linear; the same active-set logic is applied inside Newton's method
(semismooth Newton / PDAS):

* Constraint (level rigid plane ``y = y_p``, normal ``(0, 1)``), at every
  displacement node ``k`` on the candidate contact boundary::

      g_k = Y_k + u_y,k - y_p >= 0,   lambda_k >= 0,   lambda_k g_k = 0,

  where ``lambda_k`` [N] is the consistent nodal ground reaction (the
  assembled residual ``R_int - R_ext`` at the node's ``y`` dof). For a
  degree-1 displacement the gap is linear along each facet, so nodal
  nonpenetration means zero penetration everywhere on the boundary.
* Active set ``A``: nodes with ``g_k = 0`` imposed as Dirichlet constraints
  on ``u_y``; inactive nodes are traction-free. Each iteration does one
  Newton step with the current ``A``, then updates ``A`` by the PDAS rule:
  drop ``k`` in ``A`` with ``lambda_k < -tol_lambda``, add ``k`` not in ``A``
  with ``g_k < -tol_g``. If an active set repeats, switch to a single-flip
  (least-index) rule, as in the reference solver.
* Frictionless: ``u_x`` is free on the contact boundary.

No penalty stiffness, smoothing length, contact width or contact quadrature
enters the solution: the contact width only matters if the nodal reactions
are post-processed into pressures. Restrictions: serial runs, level plane only
(an inclined plane needs rotated-dof or multiplier constraints), degree-1
displacement for the exact-everywhere statement.

Units: m, N.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, mesh
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    create_matrix,
    create_vector,
)
from petsc4py import PETSc

__all__ = ["ActiveSetContactSolver", "ActiveSetResult"]


@dataclass
class ActiveSetResult:
    converged: bool
    iterations: int  # Newton iterations (= linear solves / factorizations)
    active_set_changes: int
    pivot_rule: str
    residual_norm: float  # ||R|| on free dofs [N]
    min_gap: float  # [m]
    min_reaction: float  # on the active set [N]
    active_count: int
    solve_time: float  # [s]
    history: list = field(default_factory=list)


class ActiveSetContactSolver:
    """Semismooth-Newton PDAS solver for ``R(u) = 0`` with nodal ``u_y >= y_p - Y``.

    Parameters
    ----------
    R, K:
        Residual ``R_int - R_ext`` (no contact term) and its consistent Jacobian
        ``dR/du`` (UFL forms in ``u``).
    u:
        Displacement (vector degree-1 Lagrange recommended).
    contact_facets:
        Facet indices of the candidate contact boundary.
    bcs:
        Other (fixed) homogeneous Dirichlet conditions, e.g. a horizontal support.
    plane_y:
        Height ``y_p`` [m] of the level rigid plane.
    """

    def __init__(
        self,
        R: ufl.Form,
        K: ufl.Form,
        u: fem.Function,
        contact_facets: np.ndarray,
        bcs: list[fem.DirichletBC],
        plane_y: float = 0.0,
        gap_tol: float = 1e-12,
        reaction_tol: float = 1e-9,
        atol: float = 1e-10,
        rtol: float = 1e-11,
        max_it: int = 60,
    ) -> None:
        V = u.function_space
        if V.mesh.comm.size != 1:
            raise NotImplementedError(
                "the exploratory active-set solver is serial only"
            )
        self.u, self.V = u, V
        self.R, self.K = fem.form(R), fem.form(K)
        self.fixed_bcs = list(bcs)
        self.plane_y = float(plane_y)
        self.gap_tol, self.reaction_tol = gap_tol, reaction_tol
        self.atol, self.rtol, self.max_it = atol, rtol, max_it
        fdim = V.mesh.topology.dim - 1
        V1 = V.sub(1)
        self.contact_dofs = np.sort(
            fem.locate_dofs_topological(
                V1, fdim, np.asarray(contact_facets, dtype=np.int32)
            )
        )  # blocked dof index * 2 + 1 layout in the parent array
        coords = V.tabulate_dof_coordinates()
        # parent array index of the y component of node k is 2 k + 1 for a blocked space
        self.nodes = self.contact_dofs // 2 if V.dofmap.bs == 2 else self.contact_dofs
        self.Y = coords[self.nodes, 1]
        self.A = create_matrix(self.K)
        self.b = create_vector(V)
        self.du = fem.Function(V)
        self.ksp = PETSc.KSP().create(V.mesh.comm)
        self.ksp.setType("preonly")
        self.ksp.getPC().setType("lu")
        self.active = np.ones(
            self.contact_dofs.size, dtype=bool
        )  # warm start: full contact
        self.factorizations = 0

    # -------------------------------------------------------------- helpers

    def gaps(self) -> np.ndarray:
        return self.Y + self.u.x.array[self.contact_dofs] - self.plane_y

    def residual_array(self) -> np.ndarray:
        with self.b.localForm() as loc:
            loc.set(0.0)
        assemble_vector(self.b, self.R)
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        return self.b.array.copy()

    def reactions(self, Rarr: np.ndarray | None = None) -> np.ndarray:
        """Nodal ground reactions ``lambda_k = (R_int - R_ext)_k`` [N] (y dofs)."""
        if Rarr is None:
            Rarr = self.residual_array()
        return Rarr[self.contact_dofs]

    def _bcs(self) -> list[fem.DirichletBC]:
        dofs = self.contact_dofs[self.active]
        if dofs.size == 0:
            return self.fixed_bcs
        bc = fem.dirichletbc(
            default_scalar_type(0.0), dofs.astype(np.int32), self.V.sub(1)
        )
        return [*self.fixed_bcs, bc]

    # ---------------------------------------------------------------- solve

    def solve(self) -> ActiveSetResult:
        t0 = time.perf_counter()
        u = self.u.x.array
        seen: set[bytes] = set()
        rule = "pdas"
        changes = 0
        history = []
        r0 = None
        for it in range(1, self.max_it + 1):
            # project active nodes onto the plane (g_k = 0 exactly)
            u[self.contact_dofs[self.active]] = self.plane_y - self.Y[self.active]
            bcs = self._bcs()
            Rarr = self.residual_array()
            free = np.ones(Rarr.size, dtype=bool)
            for bc in bcs:
                free[bc.dof_indices()[0]] = False
            rnorm = float(np.linalg.norm(Rarr[free]))
            r0 = rnorm if r0 is None else r0
            # Newton step with homogeneous constraints on fixed + active dofs
            self.A.zeroEntries()
            assemble_matrix(self.A, self.K, bcs=bcs)
            self.A.assemble()
            self.b.array[:] = -Rarr
            for bc in bcs:
                self.b.array[bc.dof_indices()[0]] = 0.0
            self.ksp.setOperators(self.A)
            self.ksp.solve(self.b, self.du.x.petsc_vec)
            self.factorizations += 1
            self.du.x.scatter_forward()
            step = float(np.linalg.norm(self.du.x.array))
            u += self.du.x.array
            # active-set update from the new iterate
            Rnew = self.residual_array()
            lam = self.reactions(Rnew)
            g = self.gaps()
            drop = self.active & (lam < -self.reaction_tol)
            add = ~self.active & (g < -self.gap_tol)
            history.append((it, int(self.active.sum()), rnorm, step))
            newton_done = rnorm <= max(self.atol, self.rtol * r0) or step <= 1e-14
            if not (drop.any() or add.any()):
                if newton_done:
                    return self._result(True, it, changes, rule, Rnew, history, t0)
                continue
            seen.add(self.active.tobytes())
            changes += 1
            if rule == "pdas":
                new = (self.active & ~drop) | add
                if new.tobytes() in seen:
                    rule = "least_index"
                else:
                    self.active = new
                    continue
            k = int(np.flatnonzero(drop | add)[0])
            self.active = self.active.copy()
            self.active[k] = not self.active[k]
        return self._result(
            False, self.max_it, changes, rule, self.residual_array(), history, t0
        )

    def _result(self, ok, it, changes, rule, Rarr, history, t0) -> ActiveSetResult:
        free = np.ones(Rarr.size, dtype=bool)
        for bc in self._bcs():
            free[bc.dof_indices()[0]] = False
        lam = self.reactions(Rarr)
        return ActiveSetResult(
            converged=ok,
            iterations=it,
            active_set_changes=changes,
            pivot_rule=rule,
            residual_norm=float(np.linalg.norm(Rarr[free])),
            min_gap=float(self.gaps().min()),
            min_reaction=float(lam[self.active].min()) if self.active.any() else 0.0,
            active_count=int(self.active.sum()),
            solve_time=time.perf_counter() - t0,
            history=history,
        )

    def total_reaction(self) -> float:
        """Sum of nodal ground reactions on the active set [N]."""
        lam = self.reactions()
        return float(lam[self.active].sum())

    def moment_about(self, reference_point=(0.0, 0.0)) -> float:
        """Sagittal moment of the nodal reactions about a world point (current positions) [N m]."""
        lam = self.reactions()
        coords = self.V.tabulate_dof_coordinates()[self.nodes, 0]
        ux = self.u.x.array[self.contact_dofs - 1]
        x = coords + ux
        return float(np.sum(lam[self.active] * (x[self.active] - reference_point[0])))


def facets_on(domain: mesh.Mesh, marker) -> np.ndarray:
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    return mesh.locate_entities_boundary(domain, fdim, marker)
