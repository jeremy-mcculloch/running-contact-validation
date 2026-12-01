"""FEniCSx foam continuum as a semi-discrete system for the FE-08 integrators (requires FEniCSx).

Adapts the approved FE-02/FE-03/FE-04 UFL forms (hyperfoam + state-free
viscosity on bonded foam regions with variable width) and, optionally, the
FE-05 penalty normal contact to the
:class:`~running_contact_validation.solvers.implicit_dynamics.SemiDiscreteSystem`
protocol::

    M a + f(u, v) = f_ext,
    f(u, v) . w  = sum_r int b P_r(F, F_dot) : Grad w dA  +  R_c(u; w),
    M            = sum_r int rho_r b  N_a N_b dA   (consistent mass),

with the consistent tangent ``c_u df/du + c_v df/dv`` assembled from
:func:`~running_contact_validation.fe.foam_regions_ufl.tangent_form`
(``rate_factor = c_v / c_u``) plus the penalty tangent. The stored energy is
``int b W dA + Pi_c`` and the dissipation rate ``int b D_visc dA``.

**Benchmark adapter, not a production solver.** It assembles into SciPy
sparse matrices and is therefore **serial only**; a production
implementation would assemble the same forms into PETSc objects and use a
PETSc nonlinear solver (open decision, spec Section 25.6 item 4).

Dof layout: one blocked vector Lagrange space (``bs = 2``), so the dof vector
is interleaved ``[x0, y0, x1, y1, ...]`` as the integrator's momentum
diagnostics assume.

Units: m, s, kg, Pa, N, J, W.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import ufl
from dolfinx import default_scalar_type, fem, mesh

from running_contact_validation.contact import normal_penalty_ufl as npu
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.fe import foam_regions_ufl as fr
from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe.foam_regions import FoamRegionMap
from running_contact_validation.fe.variable_width import WidthField

__all__ = ["FoamSystem", "PenaltyContact", "boundary_dofs"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PenaltyContact:
    """FE-05 penalty contact data: plane, penalty parameters and boundary."""

    plane: RigidPlane
    params: NormalPenaltyParameters
    boundary: npu.ContactBoundary


def _to_csr(A) -> sp.csr_matrix:
    return sp.csr_matrix(A.to_scipy())


def boundary_dofs(
    V: fem.FunctionSpace, marker, component: int
) -> npt.NDArray[np.int64]:
    """Blocked dof indices (interleaved numbering) of ``component`` at boundary nodes."""
    domain = V.mesh
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facets = mesh.locate_entities_boundary(domain, fdim, marker)
    blocks = fem.locate_dofs_topological(V, fdim, facets)
    return np.sort(2 * np.asarray(blocks, dtype=np.int64) + component)


class FoamSystem:
    """Bonded multi-region foam (+ optional penalty contact) for :func:`integrate`.

    Parameters
    ----------
    V:
        Blocked vector Lagrange space (``bs = 2``) on the reference mesh.
    regions, width, cell_tags, method:
        As in :mod:`running_contact_validation.fe.foam_regions_ufl`.
    contact:
        Optional :class:`PenaltyContact` (FE-05 baseline/fallback law).
    external_force:
        Optional callable ``t -> f_ext`` (dof vector [N]); zero by default.
    """

    def __init__(
        self,
        V: fem.FunctionSpace,
        regions: FoamRegionMap,
        width: WidthField,
        cell_tags: mesh.MeshTags | None = None,
        contact: PenaltyContact | None = None,
        external_force: Callable[[float], FloatArray] | None = None,
        method: str = hf.DEFAULT_METHOD,
    ) -> None:
        domain = V.mesh
        if domain.comm.size != 1:
            raise RuntimeError("FoamSystem assembles SciPy matrices and is serial only")
        if V.dofmap.index_map_bs != 2:
            raise ValueError("V must be a blocked 2D vector space (bs = 2)")
        self.V = V
        self.u = fem.Function(V, name="u")
        self.v = fem.Function(V, name="v")
        du, w = ufl.TrialFunction(V), ufl.TestFunction(V)
        self._rate = fem.Constant(domain, default_scalar_type(0.0))
        R = fr.internal_virtual_work(
            self.u, self.v, w, regions, width, cell_tags, method
        )
        J = fr.tangent_form(
            self.u, self.v, du, w, regions, width, cell_tags, method, self._rate
        )
        W = fr.stored_energy(self.u, regions, width, cell_tags, method)
        if contact is not None:
            c = contact
            R = R + npu.contact_virtual_work(self.u, w, c.plane, c.params, c.boundary)
            J = J + npu.tangent_form(self.u, du, w, c.plane, c.params, c.boundary)
            W = W + npu.penalty_energy(self.u, c.plane, c.params, c.boundary)
            self._Fc = fem.form(
                -npu.contact_virtual_work(self.u, w, c.plane, c.params, c.boundary)
            )
        self.contact = contact
        self._R = fem.form(R)
        self._J = fem.form(J)
        self._W = fem.form(W)
        self._D = fem.form(
            fr.dissipation_rate(self.u, self.v, regions, width, cell_tags)
        )
        self.mass = _to_csr(
            fem.assemble_matrix(
                fem.form(fr.mass_form(du, w, regions, width, cell_tags))
            )
        )
        n = V.dofmap.index_map.size_local * 2
        self.n = n
        self.reference_positions = (
            V.tabulate_dof_coordinates()[: n // 2, :2].reshape(-1).copy()
        )
        self._fext = external_force

    # --- state --------------------------------------------------------------
    def _set(self, u: FloatArray, v: FloatArray | None = None) -> None:
        self.u.x.array[: self.n] = u
        self.u.x.scatter_forward()
        if v is not None:
            self.v.x.array[: self.n] = v
            self.v.x.scatter_forward()

    # --- protocol -----------------------------------------------------------
    def internal_force(self, u: FloatArray, v: FloatArray, t: float) -> FloatArray:
        self._set(u, v)
        return fem.assemble_vector(self._R).array[: self.n].copy()

    def tangent(
        self, u: FloatArray, v: FloatArray, t: float, c_u: float, c_v: float
    ) -> sp.csr_matrix:
        if c_u <= 0.0:
            raise ValueError("c_u must be > 0")
        self._set(u, v)
        self._rate.value = c_v / c_u
        return c_u * _to_csr(fem.assemble_matrix(self._J))

    def external_force(self, t: float) -> FloatArray:
        if self._fext is None:
            return np.zeros(self.n)
        return np.asarray(self._fext(t), dtype=np.float64)

    def stored_energy(self, u: FloatArray) -> float:
        self._set(u)
        return float(fem.assemble_scalar(self._W))

    def dissipation_rate(self, u: FloatArray, v: FloatArray) -> float:
        self._set(u, v)
        return float(fem.assemble_scalar(self._D))

    def contact_force(self, u: FloatArray) -> FloatArray:
        """Ground-on-shoe penalty nodal force (dof vector [N]); zero without contact."""
        if self.contact is None:
            return np.zeros(self.n)
        self._set(u)
        return fem.assemble_vector(self._Fc).array[: self.n].copy()
