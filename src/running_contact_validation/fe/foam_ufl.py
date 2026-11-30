"""Total foam constitutive response: hyperfoam + state-free viscosity (requires FEniCSx).

Combines the elastic component (:mod:`running_contact_validation.fe.hyperfoam_ufl`,
FE-02) and the viscous component (:mod:`running_contact_validation.fe.viscosity_ufl`,
FE-03) in one consistent stress measure, the first Piola-Kirchhoff stress
(spec Section 25.2)::

    P = dW_r/dF (F) + F S_visc,r(F, F_dot),     S_visc,r = 2 eta_r E_dot.

Internal virtual work and its linearization::

    R(u, u_dot; v) = sum_r int b(X) P_r : Grad(v) dA
    dR [du]        = K_elastic + K_u,visc + rate_factor * K_v,visc

where ``rate_factor = d u_dot / d u`` is supplied by the time integrator
(not selected here; FE-08). With every ``eta_r = 0`` the viscous terms vanish
identically and the FE-02 elastic residual and tangent are recovered.

Both components remain individually swappable: an integrator may assemble
:func:`running_contact_validation.fe.hyperfoam_ufl.internal_virtual_work` and
:func:`running_contact_validation.fe.viscosity_ufl.viscous_virtual_work`
separately. The width ``b(X)`` enters each integrand exactly once.

The hyperfoam ``materials`` and the ``viscosities`` must define the same set
of foam-region identifiers (one ``eta`` per foam material).
"""

from __future__ import annotations

from collections.abc import Mapping

import ufl
from dolfinx import fem, mesh

from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe import viscosity_ufl as vu
from running_contact_validation.fe.hyperfoam import FoamMaterialMap, HyperfoamParameters
from running_contact_validation.fe.variable_width import WidthField
from running_contact_validation.fe.viscosity import (
    FoamViscosityMap,
    ViscosityParameters,
)

__all__ = [
    "check_region_keys",
    "first_piola_kirchhoff_stress",
    "internal_virtual_work",
    "tangent_form",
]


def check_region_keys(
    materials: Mapping[int, HyperfoamParameters],
    viscosities: Mapping[int, ViscosityParameters],
) -> tuple[FoamMaterialMap, FoamViscosityMap]:
    """Validate both maps and require identical foam-region identifiers."""
    if not isinstance(materials, FoamMaterialMap):
        materials = FoamMaterialMap(materials)
    if not isinstance(viscosities, FoamViscosityMap):
        viscosities = FoamViscosityMap(viscosities)
    if set(materials) != set(viscosities):
        raise ValueError(
            "hyperfoam and viscosity region ids differ: "
            f"elastic {sorted(materials)}, viscous {sorted(viscosities)}; "
            "each foam material region needs exactly one eta"
        )
    return materials, viscosities


def first_piola_kirchhoff_stress(
    F: ufl.core.expr.Expr,
    F_dot: ufl.core.expr.Expr,
    elastic: HyperfoamParameters,
    viscous: ViscosityParameters,
    method: str = hf.DEFAULT_METHOD,
) -> ufl.core.expr.Expr:
    """``P = P_elastic(F) + F S_visc(F, F_dot)`` [Pa] (3x3 embedded plane strain)."""
    return hf.first_piola_kirchhoff_stress(
        F, elastic, method
    ) + vu.first_piola_kirchhoff_stress(F, F_dot, viscous)


def internal_virtual_work(
    u: fem.Function,
    u_dot: fem.Function,
    v: ufl.Argument | fem.Function,
    materials: Mapping[int, HyperfoamParameters],
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
    method: str = hf.DEFAULT_METHOD,
) -> ufl.Form:
    """``R = R_elastic(u; v) + R_visc(u, u_dot; v)`` [J per unit virtual displacement]."""
    materials, viscosities = check_region_keys(materials, viscosities)
    return hf.internal_virtual_work(
        u, v, materials, width, cell_tags, method
    ) + vu.viscous_virtual_work(u, u_dot, v, viscosities, width, cell_tags)


def tangent_form(
    u: fem.Function,
    u_dot: fem.Function,
    du: ufl.Argument,
    v: ufl.Argument,
    materials: Mapping[int, HyperfoamParameters],
    viscosities: Mapping[int, ViscosityParameters],
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
    method: str = hf.DEFAULT_METHOD,
    rate_factor: float | ufl.core.expr.Expr = 0.0,
) -> ufl.Form:
    """Consistent Jacobian ``K_elastic + K_u,visc + rate_factor K_v,visc``.

    ``rate_factor = d u_dot / d u`` [1/s] from the time integrator.
    """
    materials, viscosities = check_region_keys(materials, viscosities)
    return hf.tangent_form(
        u, du, v, materials, width, cell_tags, method
    ) + vu.tangent_form(u, u_dot, du, v, viscosities, width, cell_tags, rate_factor)
