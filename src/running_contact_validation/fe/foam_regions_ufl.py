"""Perfectly bonded multi-material foam regions on a conforming mesh (requires FEniCSx).

Implements FE-04 under the approved Section 24.1 interface decision: adjacent
foam regions are **perfectly bonded** (compatible displacement and velocity,
traction transfer, no separation or tangential slip), with distinct material
properties on either side.

Interface enforcement (conforming, shared field)
------------------------------------------------
All foam regions are sub-domains of **one** reference mesh whose cells carry
foam-region tags (:func:`tag_cells`). Displacement ``u`` and velocity
``u_dot`` live in one continuous (``H^1``-conforming) Lagrange space on that
mesh, so the two sides of every inter-region facet share their nodes and
degrees of freedom. Hence, for every discrete field,

    [[u]] = u|_a - u|_b = 0,   [[u_dot]] = 0     on Gamma_ab,

identically (no opening, no slip, no constraint or penalty parameter, no
interface energy). The weak form is the sum of the region integrals::

    R(u, u_dot; v) = sum_r int_{Omega_r} b(X) P_r(F, F_dot) : Grad(v) dA,

and contains no interface term; traction continuity ``P_a N_a + P_b N_b = 0``
on ``Gamma_ab`` holds weakly (exactly in the variationally consistent nodal
sense, see :func:`region_interface_force`, and pointwise in the mesh limit).
:func:`check_conforming_space` rejects discontinuous spaces, which would
silently break the bond. Nonconforming meshes with tie/mortar constraints
are **not** implemented (their algorithm is not approved, Section 24.1).

Region properties
-----------------
Each region tag ``r`` maps to a :class:`~running_contact_validation.fe.foam_regions.FoamRegion`
(``rho_0``, hyperfoam, ``eta``). Every cell must carry a tag with
parameters (checked collectively), so plate-occupied or unknown cells cannot
be counted as foam. The width ``b(X)`` multiplies each integrand exactly once.

Diagnostics on ``Gamma_ab`` (interior facets between regions ``a`` and ``b``):
:func:`interface_jump_norm` (displacement/velocity jumps),
:func:`interface_traction_forces` (facet-integrated ``b P N`` from each side)
and :func:`region_interface_force` (nodal force transmitted to one region).

Units: m, s, kg, Pa, Pa*s, N, J, W.
"""

from __future__ import annotations

from collections.abc import Callable

import basix
import numpy as np
import numpy.typing as npt
import ufl
from dolfinx import default_scalar_type, fem, mesh

from running_contact_validation.fe import foam_ufl as fu
from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe import plane_strain as ps
from running_contact_validation.fe import viscosity_ufl as vu
from running_contact_validation.fe.foam_regions import FoamRegionMap
from running_contact_validation.fe.regions import region_measures
from running_contact_validation.fe.variable_width import WidthField, assemble_total

__all__ = [
    "check_conforming_space",
    "dissipation_rate",
    "interface_facets",
    "interface_jump_norm",
    "interface_measure",
    "interface_traction_forces",
    "internal_virtual_work",
    "mass_form",
    "region_dissipation_rates",
    "region_interface_force",
    "region_masses",
    "stored_energy",
    "tag_cells",
    "tangent_form",
    "total_mass",
]

INTERFACE_TAG = 1


def _as_region_map(regions: FoamRegionMap) -> FoamRegionMap:
    if not isinstance(regions, FoamRegionMap):
        regions = FoamRegionMap(regions)
    return regions


def _embed_grad(w: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    G = ufl.grad(w)
    return ufl.as_matrix([[G[0, 0], G[0, 1], 0], [G[1, 0], G[1, 1], 0], [0, 0, 0]])


def _sum(terms: list) -> ufl.Form:
    return sum(terms[1:], terms[0])


# --------------------------------------------------------------------------
# Cell -> region mapping
# --------------------------------------------------------------------------


def tag_cells(
    domain: mesh.Mesh, classify: Callable[[npt.NDArray[np.float64]], npt.ArrayLike]
) -> mesh.MeshTags:
    """Tag every local cell (owned and ghost) with a foam-region identifier.

    ``classify(x)`` receives reference cell midpoints ``x`` of shape
    ``(3, n)`` [m] and returns ``n`` non-negative integer region ids. Because
    the midpoint of a cell is the same on every rank, owned and ghost copies
    receive the same tag. Interfaces must lie on cell boundaries (the mesh
    must be generated conforming to the region geometry).
    """
    tdim = domain.topology.dim
    imap = domain.topology.index_map(tdim)
    cells = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
    x = mesh.compute_midpoints(domain, tdim, cells).T
    values = np.asarray(classify(x))
    if values.shape != (cells.size,):
        raise ValueError(
            f"classify must return one region id per cell; got shape {values.shape}"
        )
    if values.size and (
        not np.issubdtype(values.dtype, np.integer) or values.min() < 0
    ):
        raise ValueError("classify must return non-negative integer region ids")
    return mesh.meshtags(domain, tdim, cells, values.astype(np.int32))


def check_conforming_space(V: fem.FunctionSpace) -> None:
    """Raise unless ``V`` is a continuous (shared-node) displacement space.

    Perfect bonding on a single mesh relies on inter-region facets sharing
    degrees of freedom. A discontinuous (DG) space would decouple the regions
    with no interface condition at all.
    """
    element = V.element.basix_element
    if element.discontinuous or element.family != basix.ElementFamily.P:
        raise ValueError(
            "perfectly bonded foam regions need a continuous Lagrange space; "
            f"got family {element.family.name}, discontinuous={element.discontinuous}"
        )
    if V.mesh.geometry.dim != 2 or V.value_shape != (2,):
        raise ValueError("displacement space must be a 2D vector Lagrange space")


# --------------------------------------------------------------------------
# Mechanics forms (delegating to FE-02/FE-03 with per-region parameters)
# --------------------------------------------------------------------------


def internal_virtual_work(
    u: fem.Function,
    u_dot: fem.Function | ufl.core.expr.Expr,
    v: ufl.Argument | fem.Function,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
    method: str = hf.DEFAULT_METHOD,
) -> ufl.Form:
    """``R = sum_r int_r b P_r(F, F_dot) : Grad v dA`` (no interface term)."""
    regions = _as_region_map(regions)
    return fu.internal_virtual_work(
        u, u_dot, v, regions.materials, regions.viscosities, width, cell_tags, method
    )


def tangent_form(
    u: fem.Function,
    u_dot: fem.Function | ufl.core.expr.Expr,
    du: ufl.Argument,
    v: ufl.Argument,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
    method: str = hf.DEFAULT_METHOD,
    rate_factor: float | ufl.core.expr.Expr = 0.0,
) -> ufl.Form:
    """Consistent Jacobian of :func:`internal_virtual_work` (see ``foam_ufl``)."""
    regions = _as_region_map(regions)
    return fu.tangent_form(
        u,
        u_dot,
        du,
        v,
        regions.materials,
        regions.viscosities,
        width,
        cell_tags,
        method,
        rate_factor,
    )


def stored_energy(
    u: fem.Function,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
    method: str = hf.DEFAULT_METHOD,
) -> ufl.Form:
    """Elastic stored energy ``sum_r int_r b W_r(F) dA`` [J] (scalar form)."""
    regions = _as_region_map(regions)
    return hf.stored_energy(u, regions.materials, width, cell_tags, method)


def dissipation_rate(
    u: fem.Function,
    u_dot: fem.Function | ufl.core.expr.Expr,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> ufl.Form:
    """Total viscous dissipation rate ``sum_r int_r b D_r dA`` [W] (scalar form)."""
    regions = _as_region_map(regions)
    return vu.dissipation_rate(u, u_dot, regions.viscosities, width, cell_tags)


def region_dissipation_rates(
    u: fem.Function,
    u_dot: fem.Function | ufl.core.expr.Expr,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> dict[int, float]:
    """Viscous dissipation rate [W] of each foam region separately (collective)."""
    regions = _as_region_map(regions)
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    return {
        tag: assemble_total(
            vu.dissipation_density(F, F_dot, params.viscous) * width.function * dx
        )
        for tag, params, dx in _region_terms(regions, width, cell_tags)
    }


def _region_terms(
    regions: FoamRegionMap, width: WidthField, cell_tags: mesh.MeshTags | None
) -> list:
    """``[(tag, FoamRegion, dx_r), ...]`` for every foam region (validated, collective)."""
    measures = region_measures(regions, width, cell_tags, "foam-region")
    if cell_tags is None:
        (tag,) = list(regions)
        return [(tag, measures[0][0], measures[0][1])]
    return [(int(dx.subdomain_id()), params, dx) for params, dx in measures]


# --------------------------------------------------------------------------
# Mass (density x variable width), integrated exactly once
# --------------------------------------------------------------------------


def mass_form(
    du: ufl.Argument | fem.Function,
    v: ufl.Argument | fem.Function,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> ufl.Form:
    """Consistent mass form ``sum_r int_r rho_r b(X) du . v dA`` (``rho_r`` in kg/m^3).

    With ``du = v = e_i`` (unit translation) this assembles the total foam mass.
    """
    regions = _as_region_map(regions)
    b = width.function
    return _sum(
        [
            fem.Constant(width.domain, default_scalar_type(params.density))
            * ufl.inner(du, v)
            * b
            * dx
            for params, dx in region_measures(regions, width, cell_tags, "foam-region")
        ]
    )


def region_masses(
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> dict[int, float]:
    """``M_r = int_{Omega_r} rho_r b(X) dA`` [kg] for each foam region (collective)."""
    regions = _as_region_map(regions)
    return {
        tag: assemble_total(params.density * width.function * dx)
        for tag, params, dx in _region_terms(regions, width, cell_tags)
    }


def total_mass(
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags | None = None,
) -> float:
    """Total foam mass ``sum_r M_r`` [kg] (assembled as one form; collective)."""
    regions = _as_region_map(regions)
    b = width.function
    return assemble_total(
        _sum(
            [
                params.density * b * dx
                for params, dx in region_measures(
                    regions, width, cell_tags, "foam-region"
                )
            ]
        )
    )


# --------------------------------------------------------------------------
# Interface diagnostics
# --------------------------------------------------------------------------


def interface_facets(
    domain: mesh.Mesh,
    cell_tags: mesh.MeshTags,
    region_a: int,
    region_b: int,
    include_ghosts: bool = False,
) -> npt.NDArray[np.int32]:
    """Local facets shared by one cell of ``region_a`` and one of ``region_b``.

    By default only owned facets are returned, so a facet integral over them
    counts each interface facet once across MPI ranks. ``include_ghosts``
    also returns ghost facets (used to locate interface degrees of freedom).
    """
    if region_a == region_b:
        raise ValueError("interface requires two distinct region ids")
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    f2c = domain.topology.connectivity(fdim, tdim)
    n_cells = (
        domain.topology.index_map(tdim).size_local
        + domain.topology.index_map(tdim).num_ghosts
    )
    tag_of = np.full(n_cells, -1, dtype=np.int64)
    tag_of[cell_tags.indices] = cell_tags.values
    fmap = domain.topology.index_map(fdim)
    n_facets = fmap.size_local + (fmap.num_ghosts if include_ghosts else 0)
    facets = []
    for f in range(n_facets):
        cells = f2c.links(f)
        if cells.size != 2:
            continue
        pair = {int(tag_of[cells[0]]), int(tag_of[cells[1]])}
        if pair == {region_a, region_b}:
            facets.append(f)
    return np.asarray(facets, dtype=np.int32)


def interface_measure(
    domain: mesh.Mesh, facets: npt.NDArray[np.int32], degree: int
) -> ufl.Measure:
    """Interior-facet measure ``dS`` restricted to the given interface facets."""
    fdim = domain.topology.dim - 1
    order = np.argsort(facets)
    ftags = mesh.meshtags(
        domain,
        fdim,
        np.asarray(facets, dtype=np.int32)[order],
        np.full(len(facets), INTERFACE_TAG, dtype=np.int32),
    )
    return ufl.Measure(
        "dS",
        domain=domain,
        subdomain_data=ftags,
        subdomain_id=INTERFACE_TAG,
        metadata={"quadrature_degree": degree},
    )


def _facet_width(width: WidthField) -> ufl.core.expr.Expr:
    """``b(X)`` as a UFL expression of the reference coordinate (for facet integrals)."""
    return width.profile(ufl.SpatialCoordinate(width.domain)[0])


def interface_jump_norm(
    w: fem.Function | ufl.core.expr.Expr,
    dS: ufl.Measure,
    width: WidthField,
) -> float:
    """``sqrt(int_Gamma b |w+ - w-|^2 dS)`` for a displacement or velocity field.

    Identically zero (to round-off) for a conforming continuous field; a
    nonzero value would indicate opening or slip across the interface.
    """
    jump = w("+") - w("-")
    b = _facet_width(width)
    value = assemble_total(ufl.inner(jump, jump) * b("+") * dS)
    return float(np.sqrt(max(value, 0.0)))


def _indicators(
    domain: mesh.Mesh, cell_tags: mesh.MeshTags, tags: tuple[int, ...]
) -> dict[int, fem.Function]:
    Q = fem.functionspace(domain, ("DG", 0))
    out = {}
    for tag in tags:
        chi = fem.Function(Q)
        cells = cell_tags.find(tag)
        chi.x.array[Q.dofmap.list[cells].reshape(-1)] = 1.0
        out[tag] = chi
    return out


def interface_traction_forces(
    u: fem.Function,
    u_dot: fem.Function | ufl.core.expr.Expr,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags,
    region_a: int,
    region_b: int,
    dS: ufl.Measure,
    method: str = hf.DEFAULT_METHOD,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Facet-integrated interface tractions from each side of ``Gamma_ab``.

    Returns ``(f_a, f_b, imbalance)`` where

        f_r       = int_Gamma b(X) P_r N_r dS      [N]  (force ON region r),
        imbalance = sqrt(int_Gamma b |P_a N_a + P_b N_b|^2 dS)  [Pa m = N/m],

    with ``N_r`` the outward reference normal of region ``r`` and ``P_r`` the
    total (elastic + viscous) first Piola-Kirchhoff stress evaluated with
    region ``r`` parameters on its own side. The result does not depend on
    UFL's arbitrary ``+``/``-`` facet orientation. Perfect bonding with
    traction transfer requires ``f_a + f_b -> 0`` and ``imbalance -> 0``
    (exactly for piecewise-homogeneous fields, under refinement otherwise).
    """
    regions = _as_region_map(regions)
    domain = width.domain
    chi = _indicators(domain, cell_tags, (region_a, region_b))
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    N3 = ufl.as_vector([*ufl.FacetNormal(domain), 0])
    b = _facet_width(width)("+")

    def side_traction(tag: int, side: str) -> ufl.core.expr.Expr:
        P = fu.first_piola_kirchhoff_stress(
            F(side), F_dot(side), regions[tag].elastic, regions[tag].viscous, method
        )
        return chi[tag](side) * ufl.dot(P, N3(side))

    t_a = side_traction(region_a, "+") + side_traction(region_a, "-")
    t_b = side_traction(region_b, "+") + side_traction(region_b, "-")
    f_a = np.array([assemble_total(t_a[i] * b * dS) for i in range(2)])
    f_b = np.array([assemble_total(t_b[i] * b * dS) for i in range(2)])
    jump = t_a + t_b
    imbalance = assemble_total(ufl.inner(jump, jump) * b * dS)
    return f_a, f_b, float(np.sqrt(max(imbalance, 0.0)))


def region_interface_force(
    u: fem.Function,
    u_dot: fem.Function | ufl.core.expr.Expr,
    regions: FoamRegionMap,
    width: WidthField,
    cell_tags: mesh.MeshTags,
    region: int,
    facets: npt.NDArray[np.int32],
    method: str = hf.DEFAULT_METHOD,
) -> npt.NDArray[np.float64]:
    """Variationally consistent force [N] transmitted to ``region`` across ``facets``.

    ``f_r,i = int_{Omega_r} b P_r : Grad(psi_i) dA`` where ``psi_i`` is the
    discrete function equal to ``e_i`` at every degree of freedom on the
    interface facets and zero elsewhere. By the divergence theorem this is
    the interface traction resultant on region ``r`` (plus the residual body
    term ``-int Div(b P) . psi_i``, which vanishes for an equilibrated
    exact field). At a discrete equilibrium with free interface dofs, the
    sum over the two regions is the assembled residual there and is zero to
    solver tolerance: the bonded interface transmits equal and opposite
    forces and creates none.

    ``facets`` must include the ghost interface facets
    (``interface_facets(..., include_ghosts=True)``) when run in parallel.
    """
    regions = _as_region_map(regions)
    V = u.function_space
    check_conforming_space(V)
    domain = V.mesh
    fdim = domain.topology.dim - 1
    params = regions[region]
    F = ps.deformation_gradient(u)
    F_dot = ps.deformation_gradient_rate(u_dot)
    P = fu.first_piola_kirchhoff_stress(
        F, F_dot, params.elastic, params.viscous, method
    )
    dx = width.dx(subdomain_data=cell_tags)(region)
    out = np.zeros(2)
    for i in range(2):
        psi = fem.Function(V)
        Vi, _ = V.sub(i).collapse()
        dofs = fem.locate_dofs_topological((V.sub(i), Vi), fdim, facets)[0]
        psi.x.array[dofs] = 1.0
        out[i] = assemble_total(ufl.inner(P, _embed_grad(psi)) * width.function * dx)
    return out
