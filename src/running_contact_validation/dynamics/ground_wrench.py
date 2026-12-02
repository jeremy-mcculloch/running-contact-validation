"""Planar wrench resultants of nodal forces and boundary tractions (FE-09).

Pure NumPy. Conventions (lab frame ``L``, SI units):

* A planar wrench is a force ``F = (F_x, F_y)`` [N] and a moment ``M_z`` [N m]
  about a stated point ``P``, counterclockwise positive (``+z`` out of the
  sagittal plane, ``z = x cross y``).
* The moment of point forces ``f_k`` at lab positions ``x_k`` about ``P`` is
  ``M_P = sum_k (x_k - P) x f_k`` with ``a x b = a_x b_y - a_y b_x``.
* Transfer between reference points: ``M_Q = M_P + (P - Q) x F``.
* Ground forces are **ground-on-shoe**; attachment forces are
  **foot-on-shoe**. The reaction on the foot is the negative wrench about the
  same point (action–reaction).

Boundary tractions: on a polyline boundary with reference nodes ``X_a`` and
current nodes ``x_a``, a nominal traction ``t`` [Pa] (force per unit
*reference* area ``b_c(X) dS_0``) gives

    F   = int t b_c dS_0,       M_P = int (x - P) x t b_c dS_0,

integrated segment by segment with Gauss–Legendre quadrature, with ``x`` and
``t`` interpolated linearly between nodes (P1 boundary) and ``b_c``
evaluated at the reference quadrature points. For linear ``t`` and ``b_c``
the integrand is cubic, so the default 3-point rule is exact.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "Wrench2D",
    "center_of_pressure",
    "cross2",
    "nodal_wrench",
    "traction_wrench",
]

FloatArray = npt.NDArray[np.float64]


def cross2(a: npt.ArrayLike, b: npt.ArrayLike) -> FloatArray:
    """Planar cross product ``a_x b_y - a_y b_x`` over the trailing axis."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass(frozen=True)
class Wrench2D:
    """Force [N] and counterclockwise moment [N m] about ``point`` [m] (lab frame)."""

    force: tuple[float, float]
    moment: float
    point: tuple[float, float]

    def about(self, point: npt.ArrayLike) -> Wrench2D:
        """The same wrench with its moment taken about ``point``."""
        q = np.asarray(point, dtype=np.float64)
        p = np.asarray(self.point)
        m = self.moment + float(cross2(p - q, np.asarray(self.force)))
        return Wrench2D(self.force, m, (float(q[0]), float(q[1])))

    def __neg__(self) -> Wrench2D:
        return Wrench2D((-self.force[0], -self.force[1]), -self.moment, self.point)

    def __add__(self, other: Wrench2D) -> Wrench2D:
        o = other.about(self.point)
        return Wrench2D(
            (self.force[0] + o.force[0], self.force[1] + o.force[1]),
            self.moment + o.moment,
            self.point,
        )


def nodal_wrench(
    positions: npt.ArrayLike, forces: npt.ArrayLike, point: npt.ArrayLike = (0.0, 0.0)
) -> Wrench2D:
    """Resultant of point forces ``forces`` (k, 2) at ``positions`` (k, 2) about ``point``."""
    x = np.asarray(positions, dtype=np.float64)
    f = np.asarray(forces, dtype=np.float64)
    if x.shape != f.shape or x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(
            f"positions {x.shape} and forces {f.shape} must both be (k, 2)"
        )
    p = np.asarray(point, dtype=np.float64)
    F = f.sum(axis=0)
    M = float(np.sum(cross2(x - p, f)))
    return Wrench2D((float(F[0]), float(F[1])), M, (float(p[0]), float(p[1])))


def traction_wrench(
    reference_points: npt.ArrayLike,
    current_points: npt.ArrayLike,
    traction: npt.ArrayLike,
    width: Callable[[FloatArray], FloatArray] | float,
    point: npt.ArrayLike = (0.0, 0.0),
    quadrature_points: int = 3,
) -> Wrench2D:
    """Resultant of a nominal boundary traction on a polyline (see module docstring).

    ``reference_points`` / ``current_points`` (k, 2) [m] are the boundary
    nodes in the reference and current configuration, ``traction`` (k, 2)
    [Pa] the nodal nominal traction, ``width`` the contact width ``b_c(X)``
    [m] (callable of the reference ``X_1`` coordinate, or a constant).
    """
    X = np.asarray(reference_points, dtype=np.float64)
    x = np.asarray(current_points, dtype=np.float64)
    t = np.asarray(traction, dtype=np.float64)
    if not (X.shape == x.shape == t.shape) or X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(
            "reference points, current points and traction must all be (k, 2)"
        )
    if X.shape[0] < 2:
        raise ValueError("a boundary polyline needs at least two nodes")
    p = np.asarray(point, dtype=np.float64)
    xi, wq = np.polynomial.legendre.leggauss(int(quadrature_points))
    s = 0.5 * (xi + 1.0)  # (q,) on [0, 1]
    F = np.zeros(2)
    M = 0.0
    for a in range(X.shape[0] - 1):
        dS = float(np.linalg.norm(X[a + 1] - X[a]))
        Xq = X[a] + s[:, None] * (X[a + 1] - X[a])
        xq = x[a] + s[:, None] * (x[a + 1] - x[a])
        tq = t[a] + s[:, None] * (t[a + 1] - t[a])
        bq = (
            np.full(s.shape, float(width))
            if not callable(width)
            else np.asarray(width(Xq[:, 0]), dtype=np.float64)
        )
        w = 0.5 * dS * wq * bq
        F += np.einsum("q,qd->d", w, tq)
        M += float(np.sum(w * cross2(xq - p, tq)))
    return Wrench2D((float(F[0]), float(F[1])), M, (float(p[0]), float(p[1])))


def center_of_pressure(
    wrench: Wrench2D,
    surface_point: npt.ArrayLike,
    normal: npt.ArrayLike,
    min_normal_force: float = 0.0,
) -> tuple[float, float]:
    """Point on the ground line about which the wrench has zero moment.

    The ground line passes through ``surface_point`` with unit ``normal``
    (tangent ``t = (n_y, -n_x)``). The COP ``c = p + s t`` satisfies
    ``M_c = M_p - s (t x F) = 0``, i.e. ``s = M_p / (t x F)`` with ``M_p``
    the moment about ``p``.
    Returns ``(nan, nan)`` when the normal force ``F . n`` is not greater
    than ``min_normal_force`` (no load, COP undefined).
    """
    n = np.asarray(normal, dtype=np.float64)
    tg = np.array([n[1], -n[0]])
    F = np.asarray(wrench.force)
    if not float(F @ n) > float(min_normal_force):
        return (float("nan"), float("nan"))
    p = np.asarray(surface_point, dtype=np.float64)
    m_p = wrench.about(p).moment
    s = m_p / float(cross2(tg, F))
    c = p + s * tg
    return (float(c[0]), float(c[1]))
