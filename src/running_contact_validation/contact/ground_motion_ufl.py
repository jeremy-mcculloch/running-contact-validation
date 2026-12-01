"""Moving-belt ground kinematics on the FE contact boundary (requires FEniCSx, FE-06).

FEniCSx counterpart of :mod:`running_contact_validation.contact.ground_motion`;
see that module for the laboratory/belt frame definitions, the treadmill sign
convention (``v_g = -V_belt t``) and the power split
``P_lab = P_rel + P_ground``. No friction law is implemented.

Total-Lagrangian setting: the reference mesh ``X`` is fixed in the
**laboratory** frame, ``u`` [m] is the lab displacement and ``u_dot`` [m/s] its
material time derivative, so a boundary point has lab position ``x = X + u``
and lab velocity ``v = u_dot``. (When the shoe reference configuration is
carried by a moving foot frame, FE-09 must supply the lab-frame ``x`` and
``v``; the formulas below are unchanged.) On the candidate contact boundary::

    g_n     = (X + u - p(t)) . n            [m]
    v_rel   = u_dot - v_g                   [m/s]
    g_n_dot = v_rel . n,   v_slip = v_rel . t

Separation of normal and tangential kinematics: the normal-contact solvers of
FE-05 (:class:`~running_contact_validation.contact.exact_normal_ufl.ExactNormalContact`
and the penalty forms of
:mod:`~running_contact_validation.contact.normal_penalty_ufl`) receive only
the geometric snapshot :meth:`GroundMotion.plane_at` and never see ``v_g``.
The relative velocity is exposed here (UFL expressions and nodal arrays) for
a future tangential friction module and for contact power/work accounting.

Units: m, s, m/s, N, W.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import ufl
from dolfinx import default_scalar_type, fem
from mpi4py import MPI

from running_contact_validation.contact.ground_motion import (
    ContactKinematics,
    ContactPower,
    GroundMotion,
    contact_kinematics,
    contact_power,
)
from running_contact_validation.contact.normal_penalty import RigidPlane

__all__ = [
    "BoundaryNodes",
    "GroundMotionField",
    "contact_power_forms",
    "nodal_contact_power",
]

Expr = ufl.core.expr.Expr


class GroundMotionField:
    """UFL description of a :class:`GroundMotion` with a runtime time constant.

    ``time``, ``p_0``, ``n``, ``t`` and ``v_g`` are :class:`dolfinx.fem.Constant`
    objects, so :meth:`set_time` changes the ground position without
    recompiling forms.
    """

    def __init__(self, domain, ground: GroundMotion, time: float = 0.0) -> None:
        if domain.geometry.dim != 2:
            raise ValueError("GroundMotionField requires a 2D sagittal mesh")
        self.domain, self.ground = domain, ground

        def vec(a):
            return fem.Constant(domain, np.asarray(a, dtype=default_scalar_type))

        self.time = fem.Constant(domain, default_scalar_type(0.0))
        self.point0 = vec(ground.point)
        self.n = vec(ground.normal)
        self.t = vec(ground.tangent)
        self.v_g = vec(ground.velocity)
        self.set_time(time)

    def set_time(self, time: float) -> None:
        self.ground.surface_point(time)  # validates finiteness
        self.time.value = float(time)

    @property
    def current_time(self) -> float:
        return float(self.time.value)

    def plane(self) -> RigidPlane:
        """Stationary snapshot at the current time (input to FE-05 normal contact)."""
        return self.ground.plane_at(self.current_time)

    # ------------------------------------------------------ UFL expressions

    def surface_point(self) -> Expr:
        """``p(t) = p_0 + v_g t`` [m]."""
        return self.point0 + self.v_g * self.time

    def gap(self, u: Expr, X: Expr | None = None) -> Expr:
        """``g_n = (X + u - p(t)) . n`` [m]."""
        if X is None:
            X = ufl.SpatialCoordinate(self.domain)
        return ufl.dot(X + u - self.surface_point(), self.n)

    def belt_coordinate(self, u: Expr, X: Expr | None = None) -> Expr:
        """Belt-material tangential coordinate ``s = (X + u - p(t)) . t`` [m]."""
        if X is None:
            X = ufl.SpatialCoordinate(self.domain)
        return ufl.dot(X + u - self.surface_point(), self.t)

    def relative_velocity(self, u_dot: Expr) -> Expr:
        """``v_rel = u_dot - v_g`` [m/s]."""
        return u_dot - self.v_g

    def gap_rate(self, u_dot: Expr) -> Expr:
        """``g_n_dot = v_rel . n`` [m/s] (> 0 opening)."""
        return ufl.dot(self.relative_velocity(u_dot), self.n)

    def slip_rate(self, u_dot: Expr) -> Expr:
        """``v_slip = v_rel . t`` [m/s]."""
        return ufl.dot(self.relative_velocity(u_dot), self.t)


def contact_power_forms(
    field: GroundMotionField,
    traction: Expr,
    u_dot: Expr,
    width: Expr,
    ds: ufl.Measure,
) -> dict[str, ufl.Form]:
    """Scalar forms of the contact power [W] for a ground-on-shoe nominal traction.

    ``traction`` [Pa] is per unit reference area ``width dS_0`` (as the FE-05
    penalty pressure ``p_n n``), ``width`` the contact width ``b_c(X)`` [m]
    and ``ds`` the contact-boundary measure. Returns forms ``"lab"``
    (``int b_c t . v``), ``"relative"`` (``int b_c t . v_rel``) and
    ``"ground"`` (``int b_c t . v_g``); ``lab = relative + ground``.
    """
    v_rel = field.relative_velocity(u_dot)
    return {
        "lab": width * ufl.dot(traction, u_dot) * ds,
        "relative": width * ufl.dot(traction, v_rel) * ds,
        "ground": width * ufl.dot(traction, field.v_g) * ds,
    }


class BoundaryNodes:
    """Displacement nodes on contact facets, for nodal (e.g. exact-contact) kinematics.

    Parameters
    ----------
    V:
        Vector (2-component) Lagrange space of ``u`` and ``u_dot``.
    facets:
        Local exterior facet indices of the candidate contact boundary.
    """

    def __init__(self, V: fem.FunctionSpace, facets: npt.ArrayLike) -> None:
        domain = V.mesh
        if V.value_shape != (2,):
            raise ValueError("V must be a 2D vector space")
        fdim = domain.topology.dim - 1
        facets = np.unique(np.asarray(facets, dtype=np.int32))
        blocks = fem.locate_dofs_topological(V, fdim, facets)
        self.blocks = np.sort(blocks[blocks < V.dofmap.index_map.size_local])
        self.X = V.tabulate_dof_coordinates()[self.blocks, :2]
        self.V, self.comm = V, domain.comm

    def values(self, f: fem.Function) -> npt.NDArray[np.float64]:
        """Nodal values (n_owned, 2) of a vector function in ``V``."""
        if f.function_space != self.V:
            raise ValueError("function must live in the BoundaryNodes space")
        return f.x.array.reshape(-1, 2)[self.blocks].copy()

    def kinematics(
        self,
        ground: GroundMotion,
        u: fem.Function,
        u_dot: fem.Function,
        time: float,
    ) -> ContactKinematics:
        """Nodal :class:`ContactKinematics` of the owned contact nodes (lab ``x = X + u``)."""
        return contact_kinematics(
            ground, self.X + self.values(u), self.values(u_dot), time
        )


def nodal_contact_power(
    ground: GroundMotion,
    nodes: BoundaryNodes,
    nodal_force: npt.ArrayLike,
    u_dot: fem.Function,
) -> ContactPower:
    """Collective power of nodal ground-on-shoe forces (n_owned, 2) [N] at ``u_dot``.

    For :class:`~running_contact_validation.contact.exact_normal_ufl.ExactNormalContact`
    the nodal forces are ``(0, lambda_k)`` in the node order of ``nodes``.
    """
    f = np.asarray(nodal_force, dtype=np.float64)
    local = contact_power(ground, f, nodes.values(u_dot))
    tot = nodes.comm.allreduce(
        np.array(
            [local.lab, local.relative, local.ground, local.normal, local.tangential]
        ),
        op=MPI.SUM,
    )
    return ContactPower(*(float(x) for x in tot))
