"""Regularized unilateral penalty normal contact with a rigid plane in UFL (requires FEniCSx).

FEniCSx counterpart of :mod:`running_contact_validation.contact.normal_penalty`
(FE-05; ``docs/scientific_specification.md`` Sections 18.2 and 25.3). See
that module for the sign conventions and the candidate regularizations.

Status: since spec Section 26 (approved 2026-11-30), production normal
contact uses exact enforcement
(:mod:`running_contact_validation.contact.exact_normal_ufl`). This penalty
formulation is retained as the verification baseline and fallback.

Weak form (total Lagrangian, reference boundary ``Gamma_c^0``)
-------------------------------------------------------------
For the reference coordinate ``X`` (undeformed mesh), displacement ``u`` and
current position ``x = X + u``::

    g_n(X)  = (x - x_p) . n                        signed gap [m]
    d       = -g_n                                 overlap [m]
    p_n     = k_n s(d) >= 0                        nominal pressure [Pa]
    f_c     = int_{Gamma_c^0} b_c(X) p_n n dS_0    ground-on-shoe force [N]

The contact residual added to the internal virtual work ``R_int`` is::

    R_c(u; v)   = - int b_c(X) p_n(u) (n . v) dS_0
    dR_c[du]    = + int b_c(X) k_n s'(d) (n . du)(n . v) dS_0

``R_c`` is the first variation of the penalty potential
``Pi_c = int b_c k_n phi(d) dS_0`` (``phi' = s``), so the contact tangent is
symmetric and positive semi-definite. The total residual is
``R_int + R_c - R_ext = 0``.

Width and quadrature conventions
--------------------------------
* ``b_c(X)`` [m] is the **contact width**, an explicit
  :class:`~running_contact_validation.fe.width.WidthProfile` of the reference
  heel-to-toe coordinate. It is never taken from the midsole width field
  ``b(X)`` implicitly: :class:`ContactBoundary` rejects a
  :class:`~running_contact_validation.fe.variable_width.WidthField`. Using
  the same profile for both is allowed but must be passed explicitly
  (Sections 17.1, 18.2: equality is an unapproved provisional simplification).
* ``b_c`` multiplies each boundary integrand exactly once; plane strain keeps
  ``F33 = 1`` so the out-of-plane width does not deform.
* ``p_n`` is a nominal traction (per unit reference area ``b_c dS_0``). The
  Cauchy pressure on the current surface is ``p_n / lambda_s`` with boundary
  stretch ``lambda_s = |F T_0|``; :class:`ContactDiagnostics` reports the
  facet-wise range of ``lambda_s`` so the two can be distinguished. The
  resultant force is the same in both measures by construction.
* Integration uses a fixed boundary quadrature degree (an explicit input of
  :class:`ContactBoundary`; the production rule is open, Section 25.6).

Resultants: forces are ground-on-shoe; the sagittal moment
``M_z = int b_c p_n ((x - r) x n)_z dS_0`` is taken about a stated reference
point ``r`` in the world frame using **current** contact-point positions,
counterclockwise positive (Section 3). The centre of pressure is the
pressure-weighted mean of the contact points projected onto the plane, so
``M_z = ((cop - r) x n)_z F_n`` exactly.

Units: m, Pa, Pa/m, N, N*m, J.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import ufl
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.fe.variable_width import WidthField, assemble_total
from running_contact_validation.fe.width import WidthProfile

__all__ = [
    "ContactBoundary",
    "ContactDiagnostics",
    "contact_diagnostics",
    "contact_virtual_work",
    "gap",
    "penalty_energy",
    "pressure",
    "smooth_positive",
    "smooth_positive_derivative",
    "smooth_positive_potential",
    "tag_boundary_facets",
    "tangent_form",
]

Expr = ufl.core.expr.Expr


# --------------------------------------------------------------------------
# Smooth-positive functions in UFL (identical formulas to the NumPy reference)
# --------------------------------------------------------------------------


def smooth_positive(d: Expr, regularization: str, eps: Expr | float | None) -> Expr:
    """``s(d) >= 0`` [m] for overlap ``d = -g_n`` (see ``normal_penalty``)."""
    if regularization == "ramp":
        return ufl.max_value(d, 0.0)
    if regularization == "quadratic":
        return ufl.conditional(
            ufl.le(d, 0.0),
            0.0,
            ufl.conditional(ufl.lt(d, eps), d * d / (2.0 * eps), d - 0.5 * eps),
        )
    if regularization == "softplus":
        return ufl.max_value(d, 0.0) + eps * ufl.ln(1.0 + ufl.exp(-abs(d) / eps))
    if regularization == "hyperbolic":
        r = ufl.sqrt(d * d + eps * eps)
        return ufl.conditional(ufl.ge(d, 0.0), 0.5 * (d + r), 0.5 * eps * eps / (r - d))
    raise ValueError(f"unknown regularization {regularization!r}")


def smooth_positive_derivative(
    d: Expr, regularization: str, eps: Expr | float | None
) -> Expr:
    """``ds/dd`` in ``[0, 1]``."""
    if regularization == "ramp":
        return ufl.conditional(ufl.gt(d, 0.0), 1.0, 0.0)
    if regularization == "quadratic":
        return ufl.conditional(
            ufl.le(d, 0.0), 0.0, ufl.conditional(ufl.lt(d, eps), d / eps, 1.0)
        )
    if regularization == "softplus":
        z = ufl.exp(-abs(d) / eps)
        return ufl.conditional(ufl.ge(d, 0.0), 1.0 / (1.0 + z), z / (1.0 + z))
    if regularization == "hyperbolic":
        return 0.5 * (1.0 + d / ufl.sqrt(d * d + eps * eps))
    raise ValueError(f"unknown regularization {regularization!r}")


def smooth_positive_potential(
    d: Expr, regularization: str, eps: Expr | float | None
) -> Expr:
    """``phi(d)`` [m^2] with ``phi' = s`` (normalization as in ``normal_penalty``).

    Not available for ``"softplus"`` (its potential is a dilogarithm, which
    UFL lacks); use the NumPy reference for that candidate.
    """
    if regularization == "ramp":
        return 0.5 * ufl.max_value(d, 0.0) ** 2
    if regularization == "quadratic":
        return ufl.conditional(
            ufl.le(d, 0.0),
            0.0,
            ufl.conditional(
                ufl.lt(d, eps),
                d**3 / (6.0 * eps),
                0.5 * (d - 0.5 * eps) ** 2 + eps * eps / 24.0,
            ),
        )
    if regularization == "softplus":
        raise NotImplementedError(
            "softplus penalty potential needs the dilogarithm; not available in UFL"
        )
    if regularization == "hyperbolic":
        r = ufl.sqrt(d * d + eps * eps)
        s = smooth_positive(d, "hyperbolic", eps)
        asinh = ufl.ln(
            2.0 * s / eps
        )  # asinh(d/eps) = ln((d + r)/eps), cancellation free
        return 0.25 * d * d + 0.25 * (d * r + eps * eps * asinh)
    raise ValueError(f"unknown regularization {regularization!r}")


# --------------------------------------------------------------------------
# Contact boundary
# --------------------------------------------------------------------------


def tag_boundary_facets(
    domain: mesh.Mesh,
    marker,
    tag: int = 1,
) -> mesh.MeshTags:
    """Tag exterior facets whose reference midpoints satisfy ``marker(x)`` (x shape (3, n))."""
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facets = mesh.locate_entities_boundary(domain, fdim, marker)
    facets = np.sort(facets).astype(np.int32)
    return mesh.meshtags(
        domain, fdim, facets, np.full(facets.size, tag, dtype=np.int32)
    )


class ContactBoundary:
    """Candidate contact boundary ``Gamma_c^0`` with explicit contact width ``b_c(X)``.

    Parameters
    ----------
    domain:
        Undeformed reference 2D mesh (metres; first axis = heel-to-toe ``X``).
    facet_tags, tag:
        Exterior facets forming the potential contact boundary.
    contact_width:
        Contact width ``b_c(X)`` [m] as a
        :class:`~running_contact_validation.fe.width.WidthProfile`. Required;
        never defaulted to the midsole width.
    quadrature_degree:
        Boundary quadrature degree (explicit, open production choice).
    """

    def __init__(
        self,
        domain: mesh.Mesh,
        facet_tags: mesh.MeshTags,
        tag: int,
        contact_width: WidthProfile,
        quadrature_degree: int,
    ) -> None:
        if isinstance(contact_width, WidthField):
            raise TypeError(
                "contact_width must be a separately specified WidthProfile b_contact(X); "
                "the midsole WidthField b(X) is not silently reused as contact width "
                "(spec Sections 17.1, 18.2)"
            )
        if not isinstance(contact_width, WidthProfile):
            raise TypeError("contact_width must be a WidthProfile b_contact(X) [m]")
        if domain.topology.dim != 2 or domain.geometry.dim != 2:
            raise ValueError("ContactBoundary requires a 2D sagittal mesh")
        fdim = domain.topology.dim - 1
        if facet_tags.dim != fdim:
            raise ValueError("facet_tags must tag facets")
        self.quadrature_degree = int(quadrature_degree)
        if self.quadrature_degree < 1:
            raise ValueError("quadrature_degree must be >= 1")
        self.domain = domain
        self.facet_tags = facet_tags
        self.tag = int(tag)
        self.contact_width = contact_width
        self.facets = facet_tags.find(self.tag)

        # Collective validation: tagged facets must be exterior and the width
        # profile defined and positive at every facet vertex.
        domain.topology.create_connectivity(fdim, domain.topology.dim)
        exterior = set(mesh.exterior_facet_indices(domain.topology).tolist())
        error = ""
        if not set(self.facets.tolist()) <= exterior:
            error = "contact facets must lie on the exterior boundary"
        else:
            try:
                verts = mesh.entities_to_geometry(domain, fdim, self.facets)
                if verts.size:
                    contact_width(domain.geometry.x[verts.reshape(-1), 0])
            except ValueError as exc:
                error = f"contact width invalid on the contact boundary: {exc}"
        errors = [e for e in domain.comm.allgather(error) if e]
        if errors:
            raise ValueError(errors[0])
        n_global = domain.comm.allreduce(
            int(
                np.count_nonzero(
                    self.facets < domain.topology.index_map(fdim).size_local
                )
            ),
            op=MPI.SUM,
        )
        if n_global == 0:
            raise ValueError(f"no facets carry contact tag {self.tag}")

        self.ds = ufl.Measure(
            "ds",
            domain=domain,
            subdomain_data=facet_tags,
            metadata={"quadrature_degree": self.quadrature_degree},
        )(self.tag)
        self.X = ufl.SpatialCoordinate(domain)
        self.width = contact_width(self.X[0])

    def area(self) -> float:
        """Reference contact-boundary area ``int b_c dS_0`` [m^2]."""
        return assemble_total(self.width * self.ds)

    def length(self) -> float:
        """Reference contact-boundary length ``int dS_0`` [m]."""
        return assemble_total(1.0 * self.ds)


class _Constants:
    """Runtime constants so changing ``k_n``/``eps`` does not recompile forms."""

    def __init__(
        self, domain: mesh.Mesh, plane: RigidPlane, params: NormalPenaltyParameters
    ):
        c = lambda v: fem.Constant(domain, default_scalar_type(v))
        self.k_n = c(params.k_n)
        self.eps = None if params.eps is None else c(params.eps)
        self.point = fem.Constant(
            domain, np.asarray(plane.point, dtype=default_scalar_type)
        )
        self.normal = fem.Constant(
            domain, np.asarray(plane.normal, dtype=default_scalar_type)
        )
        self.regularization = params.regularization


def gap(u: Expr, plane: RigidPlane, X: Expr | None = None) -> Expr:
    """Signed gap ``g_n = (X + u - x_p) . n`` [m] (UFL)."""
    if X is None:
        X = ufl.SpatialCoordinate(u.ufl_function_space().mesh)
    n = ufl.as_vector(plane.normal)
    xp = ufl.as_vector(plane.point)
    return ufl.dot(X + u - xp, n)


def _gap_c(u: Expr, X: Expr, c: _Constants) -> Expr:
    return ufl.dot(X + u - c.point, c.normal)


def pressure(u: Expr, plane: RigidPlane, params: NormalPenaltyParameters) -> Expr:
    """Nominal pressure ``p_n = k_n s(-g_n)`` [Pa] (UFL, Python-float parameters)."""
    return params.k_n * smooth_positive(
        -gap(u, plane), params.regularization, params.eps
    )


def contact_virtual_work(
    u: fem.Function,
    v: ufl.Argument | fem.Function,
    plane: RigidPlane,
    params: NormalPenaltyParameters,
    boundary: ContactBoundary,
) -> ufl.Form:
    """``R_c(u; v) = - int b_c p_n (n . v) dS_0`` [J per unit virtual displacement]."""
    c = _Constants(boundary.domain, plane, params)
    d = -_gap_c(u, boundary.X, c)
    p = c.k_n * smooth_positive(d, c.regularization, c.eps)
    return -boundary.width * p * ufl.dot(c.normal, v) * boundary.ds


def tangent_form(
    u: fem.Function,
    du: ufl.Argument,
    v: ufl.Argument,
    plane: RigidPlane,
    params: NormalPenaltyParameters,
    boundary: ContactBoundary,
) -> ufl.Form:
    """Consistent Jacobian ``int b_c k_n s'(d) (n . du)(n . v) dS_0`` of :func:`contact_virtual_work`."""
    c = _Constants(boundary.domain, plane, params)
    d = -_gap_c(u, boundary.X, c)
    ds_dd = smooth_positive_derivative(d, c.regularization, c.eps)
    return (
        boundary.width
        * c.k_n
        * ds_dd
        * ufl.dot(c.normal, du)
        * ufl.dot(c.normal, v)
        * boundary.ds
    )


def penalty_energy(
    u: fem.Function,
    plane: RigidPlane,
    params: NormalPenaltyParameters,
    boundary: ContactBoundary,
) -> ufl.Form:
    """Penalty potential ``Pi_c = int b_c k_n phi(d) dS_0`` [J] (not for softplus)."""
    c = _Constants(boundary.domain, plane, params)
    d = -_gap_c(u, boundary.X, c)
    return (
        boundary.width
        * c.k_n
        * smooth_positive_potential(d, c.regularization, c.eps)
        * boundary.ds
    )


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ContactDiagnostics:
    """Contact resultants and state for one displacement field (SI units).

    Forces are ground-on-shoe in the world frame; ``moment_z`` is about
    ``reference_point`` (counterclockwise positive, current positions).
    """

    force: tuple[float, float]  # [N]
    normal_force: float  # F . n [N]
    tangential_force: float  # F . t [N]; zero for frictionless contact
    moment_z: float  # [N m]
    reference_point: tuple[float, float]  # [m]
    center_of_pressure: tuple[float, float] | None  # point on the plane [m]
    closed_contact_area: float  # int b_c [g_n < 0] dS_0 [m^2]
    closed_contact_length: float  # int [g_n < 0] dS_0 [m]
    separated_force: float  # normal force from points with g_n > 0 [N]
    tensile_integral: float  # int b_c min(p_n, 0) dS_0 [N]; must be 0
    max_penetration: float  # max nodal delta over the contact boundary [m]
    min_gap: float  # min nodal g_n [m]
    max_pressure: float  # max nodal p_n [Pa]
    min_pressure: float  # min nodal p_n [Pa]
    mean_penetration: float  # int b_c delta dS_0 / closed area [m] (0 if no contact)
    boundary_stretch_range: tuple[float, float]  # (min, max) nodal-facet lambda_s [-]
    penalty_energy: float | None  # [J]; None for softplus


def _boundary_dofs(
    V: fem.FunctionSpace, boundary: ContactBoundary
) -> npt.NDArray[np.int32]:
    fdim = boundary.domain.topology.dim - 1
    dofs = fem.locate_dofs_topological(V, fdim, boundary.facets)
    n_owned = V.dofmap.index_map.size_local
    return dofs[dofs < n_owned]


def contact_diagnostics(
    u: fem.Function,
    plane: RigidPlane,
    params: NormalPenaltyParameters,
    boundary: ContactBoundary,
    reference_point: tuple[float, float] = (0.0, 0.0),
) -> ContactDiagnostics:
    """Assemble contact resultants and nodal penetration/pressure diagnostics.

    Integrated quantities use the contact quadrature rule; nodal quantities
    use the displacement degrees of freedom on the contact facets (for a
    degree-1 space the maxima over each straight facet occur at nodes).
    Collective over the mesh communicator.
    """
    domain = boundary.domain
    comm = domain.comm
    X, b, ds = boundary.X, boundary.width, boundary.ds
    n = ufl.as_vector(plane.normal)
    t = ufl.as_vector(plane.tangent)
    r = ufl.as_vector(reference_point)
    g = gap(u, plane, X)
    d = -g
    p = params.k_n * smooth_positive(d, params.regularization, params.eps)
    x = X + u

    Fx = assemble_total(b * p * n[0] * ds)
    Fy = assemble_total(b * p * n[1] * ds)
    Fn = Fx * plane.normal[0] + Fy * plane.normal[1]
    Ft = Fx * plane.tangent[0] + Fy * plane.tangent[1]

    # Current boundary stretch lambda_s = |F T_0| with T_0 the reference unit tangent.
    N0 = ufl.FacetNormal(domain)
    T0 = ufl.as_vector([-N0[1], N0[0]])
    F2 = ufl.Identity(2) + ufl.grad(u)
    lam = ufl.sqrt(ufl.dot(F2 * T0, F2 * T0))

    lever = x - r
    M = assemble_total(b * p * (lever[0] * n[1] - lever[1] * n[0]) * ds)
    # COP: pressure-weighted mean of the plane-tangential coordinate of x.
    s_coord = assemble_total(b * p * ufl.dot(x - ufl.as_vector(plane.point), t) * ds)
    cop = None
    if Fn > 0.0:
        sc = s_coord / Fn
        cop = (
            plane.point[0] + sc * plane.tangent[0],
            plane.point[1] + sc * plane.tangent[1],
        )

    closed = ufl.conditional(ufl.lt(g, 0.0), 1.0, 0.0)
    separated = ufl.conditional(ufl.gt(g, 0.0), 1.0, 0.0)
    area_c = assemble_total(b * closed * ds)
    length_c = assemble_total(closed * ds)
    sep_force = assemble_total(b * p * separated * ds)
    tensile = assemble_total(b * ufl.min_value(p, 0.0) * ds)
    pen_int = assemble_total(b * ufl.max_value(d, 0.0) * ds)
    mean_pen = pen_int / area_c if area_c > 0.0 else 0.0

    energy = None
    if params.regularization != "softplus":
        energy = assemble_total(penalty_energy(u, plane, params, boundary))

    # Nodal diagnostics at the displacement dofs on the contact facets.
    V = u.function_space
    dofs = _boundary_dofs(V, boundary)
    coords = V.tabulate_dof_coordinates()[dofs, :2]
    uv = u.x.array.reshape(-1, 2)[dofs]
    from running_contact_validation.contact import normal_penalty as npc

    gn = plane.gap(coords + uv)
    pn = npc.contact_pressure(gn, params)
    inf = math.inf
    max_pen = comm.allreduce(
        float(np.max(np.maximum(-gn, 0.0), initial=0.0)), op=MPI.MAX
    )
    min_gap = comm.allreduce(float(np.min(gn, initial=inf)), op=MPI.MIN)
    max_p = comm.allreduce(float(np.max(pn, initial=-inf)), op=MPI.MAX)
    min_p = comm.allreduce(float(np.min(pn, initial=inf)), op=MPI.MIN)

    # Boundary stretch at the contact quadrature points via a facet integral
    # of extremes is not available; report min/max of a facet-wise mean.
    lam_mean = _facetwise_mean(lam, boundary)
    lam_lo = comm.allreduce(float(np.min(lam_mean, initial=inf)), op=MPI.MIN)
    lam_hi = comm.allreduce(float(np.max(lam_mean, initial=-inf)), op=MPI.MAX)

    return ContactDiagnostics(
        force=(Fx, Fy),
        normal_force=Fn,
        tangential_force=Ft,
        moment_z=M,
        reference_point=(float(reference_point[0]), float(reference_point[1])),
        center_of_pressure=cop,
        closed_contact_area=area_c,
        closed_contact_length=length_c,
        separated_force=sep_force,
        tensile_integral=tensile,
        max_penetration=max_pen,
        min_gap=min_gap,
        max_pressure=max_p,
        min_pressure=min_p,
        mean_penetration=mean_pen,
        boundary_stretch_range=(lam_lo, lam_hi),
        penalty_energy=energy,
    )


def _facetwise_mean(expr: Expr, boundary: ContactBoundary) -> npt.NDArray[np.float64]:
    """Mean of ``expr`` over each owned contact facet (DG0 facet projection by assembly)."""
    domain = boundary.domain
    fdim = domain.topology.dim - 1
    n_owned = domain.topology.index_map(fdim).size_local
    facets = boundary.facets[boundary.facets < n_owned]
    if facets.size == 0:
        return np.zeros(0)
    # Assemble int expr * w dS_0 and int w dS_0 against a DG0 cell test
    # function restricted to the contact boundary; each boundary cell gets the
    # contributions of its contact facets.
    W = fem.functionspace(domain, ("DG", 0))
    w = ufl.TestFunction(W)
    num = fem.assemble_vector(fem.form(expr * w * boundary.ds)).array
    den = fem.assemble_vector(fem.form(1.0 * w * boundary.ds)).array
    mask = den > 0.0
    return num[mask] / den[mask]
