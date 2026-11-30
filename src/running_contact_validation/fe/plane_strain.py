"""Plane-strain finite-strain kinematics in UFL (requires FEniCSx).

UFL counterpart of :mod:`running_contact_validation.fe.kinematics`. The
returned 3x3 tensors are the embedded plane-strain kinematic quantities on
which a full three-dimensional constitutive potential can later be evaluated
(``docs/scientific_specification.md`` Sections 22.1 D28, 22.2, 24.2)::

    F = [[1 + u_x,X,     u_x,Y,  0],
         [    u_y,X, 1 + u_y,Y,  0],
         [        0,         0,  1]],   C = F^T F,   E = (C - I)/2.

Gradients are taken with respect to the coordinates of the mesh on which
``u`` is defined, which must therefore be the **undeformed reference** mesh
(total-Lagrangian formulation; the mesh geometry is never moved).

In the total-Lagrangian rate form (FE-03) the material time derivative of
``F`` is the reference gradient of the displacement velocity ``u_dot``::

    F_dot = [[u_dot_x,X, u_dot_x,Y, 0],
             [u_dot_y,X, u_dot_y,Y, 0],
             [        0,         0, 0]],   E_dot = (F_dot^T F + F^T F_dot)/2.

No constitutive law is defined here.
"""

from __future__ import annotations

import ufl

__all__ = [
    "deformation_gradient",
    "deformation_gradient_rate",
    "green_lagrange_strain",
    "green_lagrange_strain_rate",
    "jacobian",
    "right_cauchy_green",
]


def deformation_gradient(u: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """Embedded 3x3 plane-strain deformation gradient of a 2D displacement ``u``."""
    shape = ufl.shape(u)
    if shape != (2,):
        raise ValueError(f"plane-strain displacement must have shape (2,); got {shape}")
    H = ufl.grad(u)
    return ufl.as_matrix(
        [
            [1 + H[0, 0], H[0, 1], 0],
            [H[1, 0], 1 + H[1, 1], 0],
            [0, 0, 1],
        ]
    )


def deformation_gradient_rate(u_dot: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """Embedded 3x3 ``F_dot = Grad_X(u_dot)`` of a 2D displacement velocity [1/s].

    ``u_dot`` must live on the same undeformed reference mesh as ``u``.
    """
    shape = ufl.shape(u_dot)
    if shape != (2,):
        raise ValueError(f"plane-strain velocity must have shape (2,); got {shape}")
    G = ufl.grad(u_dot)
    return ufl.as_matrix([[G[0, 0], G[0, 1], 0], [G[1, 0], G[1, 1], 0], [0, 0, 0]])


def green_lagrange_strain_rate(
    F: ufl.core.expr.Expr, F_dot: ufl.core.expr.Expr
) -> ufl.core.expr.Expr:
    """``E_dot = (F_dot^T F + F^T F_dot)/2``."""
    return 0.5 * (F_dot.T * F + F.T * F_dot)


def right_cauchy_green(F: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """``C = F^T F``."""
    return F.T * F


def green_lagrange_strain(F: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """``E = (F^T F - I)/2``."""
    return 0.5 * (right_cauchy_green(F) - ufl.Identity(ufl.shape(F)[0]))


def jacobian(F: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """``J = det F``."""
    return ufl.det(F)
