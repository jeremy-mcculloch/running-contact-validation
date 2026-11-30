"""State-free Green-Lagrange strain-rate viscosity in UFL (requires FEniCSx).

UFL implementation of the approved Section 25.2 viscous contribution (see
:mod:`running_contact_validation.fe.viscosity` for the equations, units,
objectivity argument and limitations)::

    F_dot  = Grad_X(u_dot)                    (total Lagrangian, reference mesh)
    E_dot  = (F_dot^T F + F^T F_dot)/2
    S_visc = 2 eta_r E_dot,   P_visc = F S_visc,   D_visc = S_visc : E_dot >= 0

for each foam region ``r`` with its own ``eta_r >= 0`` [Pa*s].

Inputs and outputs
------------------
* ``u`` [m] and ``u_dot`` [m/s]: displacement and displacement-velocity
  fields on the **same undeformed reference mesh** (vector Lagrange
  functions, or UFL expressions of them). ``u_dot`` is the material time derivative of
  ``u``; how it is obtained from the time discretization is the time
  integrator's responsibility (FE-08; not selected here).
* :func:`viscous_virtual_work`:
  ``R_visc(u, u_dot; v) = sum_r int b(X) P_visc,r : Grad(v) dA`` [J per unit
  virtual displacement], i.e. the viscous internal-force vector.
* Linearization of ``R_visc`` (consistent Jacobian contributions)::

      K_u = dR_visc/du [du]          = sum_r int b (dP/dF [Grad du]) : Grad v dA
      K_v = dR_visc/du_dot [du_dot]  = sum_r int b (dP/dF_dot [Grad du_dot]) : Grad v dA

  For a time integrator in which ``u_dot_{n+1}`` depends on ``u_{n+1}`` with
  ``d u_dot_{n+1} / d u_{n+1} = c`` (scheme dependent, e.g. ``1/dt`` for
  backward Euler or ``gamma/(beta dt)`` for Newmark), the Jacobian with
  respect to ``u_{n+1}`` is ``K_u + c K_v``; :func:`tangent_form` builds it
  from ``rate_factor = c``.
* :func:`dissipation_rate`: ``sum_r int b(X) D_visc,r dA`` [W].

Width weighting: every integrand contains ``b(X)`` exactly once, through the
quadrature-point :class:`~running_contact_validation.fe.variable_width.WidthField`
and its measure; assembled totals must not be multiplied by a width again.

Coefficients: in the assembled forms each ``eta_r`` (and ``rate_factor``)
enters as a runtime :class:`dolfinx.fem.Constant`, not a compiled literal, so
``eta_r = 0`` contributes exact zeros without symbolic elimination of terms
(the form structure is independent of the coefficient values). The pointwise
functions accept :class:`ViscosityParameters` or a scalar UFL coefficient.

The viscous tangents are given explicitly (not by ``ufl.derivative``) so that
benchmarks can compare them with UFL automatic differentiation and finite
differences as independent checks.
"""

from __future__ import annotations

from collections.abc import Mapping

import ufl
from dolfinx import default_scalar_type, fem, mesh

from running_contact_validation.fe import plane_strain as ps
from running_contact_validation.fe.regions import region_measures
from running_contact_validation.fe.variable_width import WidthField
from running_contact_validation.fe.viscosity import (
    FoamViscosityMap,
    ViscosityParameters,
)

__all__ = [
    "deformation_tangent_form",
    "dissipation_density",
    "dissipation_rate",
    "first_piola_kirchhoff_stress",
    "rate_tangent_form",
    "second_piola_kirchhoff_stress",
    "stress_increment_deformation",
    "stress_increment_rate",
    "tangent_form",
    "viscous_virtual_work",
]


def _check_shapes(*tensors: ufl.core.expr.Expr) -> None:
    for T in tensors:
        if ufl.shape(T) != (3, 3):
            raise ValueError(
                "viscosity requires embedded 3x3 plane-strain tensors; "
                f"got shape {ufl.shape(T)}"
            )


def _sym(A: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    return 0.5 * (A + A.T)


Eta = ViscosityParameters | ufl.core.expr.Expr


def _eta(params: Eta) -> float | ufl.core.expr.Expr:
    if isinstance(params, ViscosityParameters):
        return params.eta
    if ufl.shape(params) != ():
        raise ValueError("eta coefficient must be scalar")
    return params


def _constant(
    domain: mesh.Mesh, value: float | ufl.core.expr.Expr
) -> ufl.core.expr.Expr:
    """Wrap a Python number in a runtime ``fem.Constant``; pass UFL scalars through."""
    if isinstance(value, ufl.core.expr.Expr):
        if ufl.shape(value) != ():
            raise ValueError("rate_factor must be a scalar")
        return value
    return fem.Constant(domain, default_scalar_type(float(value)))


def second_piola_kirchhoff_stress(
    F: ufl.core.expr.Expr, F_dot: ufl.core.expr.Expr, params: Eta
) -> ufl.core.expr.Expr:
    """``S_visc = 2 eta E_dot`` [Pa]."""
    _check_shapes(F, F_dot)
    return 2.0 * _eta(params) * ps.green_lagrange_strain_rate(F, F_dot)


def first_piola_kirchhoff_stress(
    F: ufl.core.expr.Expr, F_dot: ufl.core.expr.Expr, params: Eta
) -> ufl.core.expr.Expr:
    """``P_visc = F S_visc`` [Pa]."""
    return F * second_piola_kirchhoff_stress(F, F_dot, params)


def dissipation_density(
    F: ufl.core.expr.Expr, F_dot: ufl.core.expr.Expr, params: Eta
) -> ufl.core.expr.Expr:
    """``D_visc = S_visc : E_dot`` per reference volume [W/m^3]."""
    _check_shapes(F, F_dot)
    E_dot = ps.green_lagrange_strain_rate(F, F_dot)
    return 2.0 * _eta(params) * ufl.inner(E_dot, E_dot)


def stress_increment_deformation(
    F: ufl.core.expr.Expr,
    F_dot: ufl.core.expr.Expr,
    dF: ufl.core.expr.Expr,
    params: Eta,
) -> ufl.core.expr.Expr:
    """``dP_visc/dF [dF] = 2 eta (dF E_dot + F sym(F_dot^T dF))`` at fixed ``F_dot``."""
    _check_shapes(F, F_dot, dF)
    E_dot = ps.green_lagrange_strain_rate(F, F_dot)
    return 2.0 * _eta(params) * (dF * E_dot + F * _sym(F_dot.T * dF))


def stress_increment_rate(
    F: ufl.core.expr.Expr,
    dF_dot: ufl.core.expr.Expr,
    params: Eta,
) -> ufl.core.expr.Expr:
    """``dP_visc/dF_dot [dF_dot] = 2 eta F sym(F^T dF_dot)`` (independent of ``F_dot``)."""
    _check_shapes(F, dF_dot)
    return 2.0 * _eta(params) * F * _sym(F.T * dF_dot)


def _embed_grad(w: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    G = ufl.grad(w)
    return ufl.as_matrix([[G[0, 0], G[0, 1], 0], [G[1, 0], G[1, 1], 0], [0, 0, 0]])


def _measures(
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None,
) -> list[tuple[ufl.core.expr.Expr, ufl.Measure]]:
    """``(eta_r as fem.Constant [Pa*s], dx(r))`` for each foam region."""
    if not isinstance(viscosities, FoamViscosityMap):
        viscosities = FoamViscosityMap(viscosities)
    return [
        (_constant(width.domain, params.eta), dx)
        for params, dx in region_measures(viscosities, width, cell_tags, "viscosity")
    ]


def _sum(terms: list[ufl.Form]) -> ufl.Form:
    return sum(terms[1:], terms[0])


def viscous_virtual_work(
    u: fem.Function,
    u_dot: fem.Function,
    v: ufl.Argument | fem.Function,
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> ufl.Form:
    """``R_visc = sum_r int b(X) P_visc,r(F(u), F_dot(u_dot)) : Grad(v) dA``.

    Region handling follows :func:`running_contact_validation.fe.hyperfoam_ufl.stored_energy`:
    with ``cell_tags`` each tagged region needs a viscosity and every cell must
    be tagged; without, exactly one region must be given.
    """
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    dF = _embed_grad(v)
    b = width.function
    return _sum(
        [
            ufl.inner(first_piola_kirchhoff_stress(F, F_dot, params), dF) * b * dx
            for params, dx in _measures(viscosities, width, cell_tags)
        ]
    )


def deformation_tangent_form(
    u: fem.Function,
    u_dot: fem.Function,
    du: ufl.Argument,
    v: ufl.Argument,
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> ufl.Form:
    """``K_u = dR_visc/du [du]`` at fixed ``u_dot``."""
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    dF_u, dF_v = _embed_grad(du), _embed_grad(v)
    b = width.function
    return _sum(
        [
            ufl.inner(stress_increment_deformation(F, F_dot, dF_u, params), dF_v)
            * b
            * dx
            for params, dx in _measures(viscosities, width, cell_tags)
        ]
    )


def rate_tangent_form(
    u: fem.Function,
    du_dot: ufl.Argument,
    v: ufl.Argument,
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> ufl.Form:
    """``K_v = dR_visc/du_dot [du_dot]`` (symmetric positive-semidefinite)."""
    F = ps.deformation_gradient(u)
    dF_dot, dF_v = _embed_grad(du_dot), _embed_grad(v)
    b = width.function
    return _sum(
        [
            ufl.inner(stress_increment_rate(F, dF_dot, params), dF_v) * b * dx
            for params, dx in _measures(viscosities, width, cell_tags)
        ]
    )


def tangent_form(
    u: fem.Function,
    u_dot: fem.Function,
    du: ufl.Argument,
    v: ufl.Argument,
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
    rate_factor: float | ufl.core.expr.Expr = 0.0,
) -> ufl.Form:
    """``K_u + rate_factor * K_v`` with ``rate_factor = d u_dot / d u`` [1/s].

    ``du`` is used as the increment of both ``u`` and (scaled by
    ``rate_factor``) ``u_dot``, so ``u`` and ``u_dot`` must share a function
    space (``u_dot`` may also be a UFL expression of ``u``, e.g. a time
    integrator's ``(u - u_n)/dt``). ``rate_factor`` is supplied by the (separately approved) time
    integrator; ``0`` gives the tangent at fixed velocity.
    """
    space_u = getattr(u, "function_space", None)
    space_v = getattr(u_dot, "function_space", None)
    if space_u is not None and space_v is not None and space_u != space_v:
        raise ValueError(
            "tangent_form requires u and u_dot in the same function space; "
            "assemble deformation_tangent_form and rate_tangent_form separately otherwise"
        )
    c = _constant(width.domain, rate_factor)
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    dF_u, dF_v = _embed_grad(du), _embed_grad(v)
    b = width.function
    return _sum(
        [
            ufl.inner(
                stress_increment_deformation(F, F_dot, dF_u, eta)
                + c * stress_increment_rate(F, dF_u, eta),
                dF_v,
            )
            * b
            * dx
            for eta, dx in _measures(viscosities, width, cell_tags)
        ]
    )


def dissipation_rate(
    u: fem.Function,
    u_dot: fem.Function,
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> ufl.Form:
    """Total viscous dissipation rate ``sum_r int b(X) D_visc,r dA`` [W] (scalar form)."""
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    b = width.function
    return _sum(
        [
            dissipation_density(F, F_dot, params) * b * dx
            for params, dx in _measures(viscosities, width, cell_tags)
        ]
    )
