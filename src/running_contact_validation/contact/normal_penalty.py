"""Regularized unilateral penalty normal contact against a rigid plane (pure NumPy).

Reference implementation of the approved normal-contact architecture of
``docs/scientific_specification.md`` Section 25.3 (FE-05). It has no FEniCSx
dependency and serves as the independent reference for
:mod:`running_contact_validation.contact.normal_penalty_ufl`.

Conventions (SI units)
----------------------
* World frame: ``x`` forward, ``y`` upward, positive moment counterclockwise
  (Section 3).
* The stationary rigid plane passes through ``point`` [m] and has unit normal
  ``normal`` pointing from the ground **into the admissible half-space**
  occupied by the shoe (for flat level ground, ``normal = (0, 1)``). The
  outward unit normal of the shoe boundary at a closed contact is
  ``-normal``.
* Signed normal gap of a material point at current position ``x = X + u``::

      g_n = (x - point) . normal        [m]  (> 0 separated, < 0 penetrating)

* Penetration ``delta = max(0, -g_n)`` [m] (Section 25.3). The regularized
  laws are written in the signed overlap ``d = -g_n``.
* Contact pressure (nonnegative, compressive)::

      p_n = k_n s(d)                    [Pa]

  with penalty stiffness ``k_n`` [Pa/m] and a smooth-positive function
  ``s(d) >= 0`` [m]. The traction exerted **by the ground on the shoe** is
  ``t = p_n * normal``; it pushes the shoe out of the ground and is never
  tensile (never pulls the shoe towards the ground).
* ``p_n`` is a **nominal** traction: force per unit *reference* boundary
  area ``b_contact(X) dS_0``, where ``dS_0`` is reference boundary arc length
  and ``b_contact(X)`` [m] is the separately specified contact width
  (Sections 17.1 and 18.2). With this convention the contact contribution is
  the exact first variation of the penalty potential
  ``Pi_c = int b_contact(X) k_n phi(d) dS_0`` with ``phi' = s``.

``k_n`` is a **numerical constraint-enforcement parameter**, not a material
property; it is never derived from, or used to correct, foam stiffness
(Section 25.3). :func:`penalty_stiffness_from_scale` only *documents* the
candidate scaling rule ``k_n = kappa E_ref / h``; the production selection
rule, smoothing function and penetration tolerance are open decisions
(Section 25.6 item 2).

Candidate regularizations ``s(d)`` (smoothing length ``eps`` [m])
----------------------------------------------------------------
``"ramp"``       ``max(d, 0)``; exact positive part, C0 (kink at ``d = 0``),
                 zero in separation; ``eps`` must be ``None``.
``"quadratic"``  one-sided C1 ramp: ``0`` for ``d <= 0``,
                 ``d^2/(2 eps)`` for ``0 < d < eps``, ``d - eps/2`` for
                 ``d >= eps``; **exactly zero in separation**,
                 ``ramp - eps/2 <= s <= ramp``.
``"softplus"``   ``eps ln(1 + exp(d/eps))``; C-infinity, strictly positive in
                 separation with exponential tail ``~ eps exp(-g/eps)``,
                 ``ramp <= s <= ramp + eps ln 2``.
``"hyperbolic"`` ``(d + sqrt(d^2 + eps^2))/2``; C-infinity, strictly positive
                 in separation with algebraic tail ``~ eps^2/(4 g)``,
                 ``ramp <= s <= ramp + eps/2``; its potential diverges
                 logarithmically as ``g -> infinity``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "REGULARIZATIONS",
    "NormalPenaltyParameters",
    "RigidPlane",
    "contact_pressure",
    "contact_pressure_derivative",
    "penalty_potential",
    "penalty_stiffness_from_scale",
    "regularization_bounds",
    "smooth_positive",
    "smooth_positive_derivative",
    "smooth_positive_inverse",
    "smooth_positive_potential",
]

FloatArray = npt.NDArray[np.float64]

REGULARIZATIONS = ("ramp", "quadratic", "softplus", "hyperbolic")


@dataclass(frozen=True)
class NormalPenaltyParameters:
    """Penalty normal-contact parameters (numerical, not material, quantities).

    Attributes
    ----------
    k_n:
        Penalty stiffness [Pa/m] (pressure per unit penetration). Finite and
        ``> 0``.
    regularization:
        One of :data:`REGULARIZATIONS`.
    eps:
        Smoothing length [m]; ``None`` for ``"ramp"``, finite and ``> 0``
        otherwise.
    """

    k_n: float
    regularization: str = "quadratic"
    eps: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.k_n) and self.k_n > 0.0):
            raise ValueError(
                f"penalty stiffness k_n must be finite and > 0 Pa/m; got {self.k_n}"
            )
        if self.regularization not in REGULARIZATIONS:
            raise ValueError(
                f"unknown regularization {self.regularization!r}; expected one of {REGULARIZATIONS}"
            )
        if self.regularization == "ramp":
            if self.eps is not None:
                raise ValueError(
                    "the 'ramp' regularization has no smoothing length; use eps=None"
                )
        elif self.eps is None or not (math.isfinite(self.eps) and self.eps > 0.0):
            raise ValueError(
                f"regularization {self.regularization!r} needs a finite smoothing length "
                f"eps > 0 m; got {self.eps}"
            )


@dataclass(frozen=True)
class RigidPlane:
    """Stationary rigid plane through ``point`` with unit normal ``normal``.

    ``normal`` points from the ground into the admissible half-space and is
    normalized on construction (a zero vector is rejected).
    """

    point: tuple[float, float] = (0.0, 0.0)
    normal: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        p = np.asarray(self.point, dtype=np.float64)
        n = np.asarray(self.normal, dtype=np.float64)
        if p.shape != (2,) or n.shape != (2,):
            raise ValueError("RigidPlane point and normal must be 2-vectors")
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
            raise ValueError("RigidPlane point and normal must be finite")
        norm = float(np.hypot(*n))
        if norm == 0.0:
            raise ValueError("RigidPlane normal must be nonzero")
        object.__setattr__(self, "point", (float(p[0]), float(p[1])))
        object.__setattr__(self, "normal", (float(n[0] / norm), float(n[1] / norm)))

    @property
    def tangent(self) -> tuple[float, float]:
        """Unit tangent ``(n_y, -n_x)`` (forward ``+x`` for level ground)."""
        return (self.normal[1], -self.normal[0])

    def gap(self, x: npt.ArrayLike) -> FloatArray:
        """Signed gap ``(x - point) . normal`` [m] for current positions ``x`` (..., 2)."""
        xa = np.asarray(x, dtype=np.float64)
        if xa.shape[-1] != 2:
            raise ValueError("positions must have trailing dimension 2")
        return (xa[..., 0] - self.point[0]) * self.normal[0] + (
            xa[..., 1] - self.point[1]
        ) * self.normal[1]

    def penetration(self, x: npt.ArrayLike) -> FloatArray:
        """``delta = max(0, -g_n)`` [m]."""
        return np.maximum(0.0, -self.gap(x))


# --------------------------------------------------------------------------
# Smooth-positive functions s(d), d = -g_n (overlap)
# --------------------------------------------------------------------------


def _check(regularization: str, eps: float | None) -> None:
    NormalPenaltyParameters(1.0, regularization, eps)


def smooth_positive(
    d: npt.ArrayLike, regularization: str, eps: float | None = None
) -> FloatArray:
    """Regularized positive part ``s(d) >= 0`` [m] of the overlap ``d = -g_n`` [m]."""
    _check(regularization, eps)
    d = np.asarray(d, dtype=np.float64)
    if regularization == "ramp":
        return np.maximum(d, 0.0)
    if regularization == "quadratic":
        return np.where(
            d <= 0.0, 0.0, np.where(d < eps, d * d / (2.0 * eps), d - 0.5 * eps)
        )
    if regularization == "softplus":
        return np.maximum(d, 0.0) + eps * np.log1p(np.exp(-np.abs(d) / eps))
    # hyperbolic; for d < 0 use the cancellation-free form eps^2 / (2 (|d| + r))
    r = np.hypot(d, eps)
    return np.where(d >= 0.0, 0.5 * (d + r), 0.5 * eps * eps / (r - d))


def smooth_positive_derivative(
    d: npt.ArrayLike, regularization: str, eps: float | None = None
) -> FloatArray:
    """``ds/dd`` [-]; in ``[0, 1]`` for every candidate (monotone, Lipschitz 1)."""
    _check(regularization, eps)
    d = np.asarray(d, dtype=np.float64)
    if regularization == "ramp":
        return np.where(d > 0.0, 1.0, 0.0)
    if regularization == "quadratic":
        return np.where(d <= 0.0, 0.0, np.where(d < eps, d / eps, 1.0))
    if regularization == "softplus":
        z = np.exp(-np.abs(d) / eps)
        return np.where(d >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
    return 0.5 * (1.0 + d / np.hypot(d, eps))


def smooth_positive_potential(
    d: npt.ArrayLike, regularization: str, eps: float | None = None
) -> FloatArray:
    """Potential ``phi(d)`` [m^2] with ``phi' = s``.

    Normalized by ``phi -> 0`` as ``d -> -infinity`` for ramp, quadratic and
    softplus (``phi = 0`` in separation for ramp/quadratic). For
    ``"hyperbolic"`` that limit diverges, so ``phi(0) = 0`` is used instead.
    """
    _check(regularization, eps)
    d = np.asarray(d, dtype=np.float64)
    if regularization == "ramp":
        return 0.5 * np.maximum(d, 0.0) ** 2
    if regularization == "quadratic":
        return np.where(
            d <= 0.0,
            0.0,
            np.where(
                d < eps,
                d**3 / (6.0 * eps),
                0.5 * (d - 0.5 * eps) ** 2 + eps * eps / 24.0,
            ),
        )
    if regularization == "softplus":
        from scipy.special import spence

        # int_{-inf}^d eps ln(1 + e^{t/eps}) dt = -eps^2 Li2(-e^{d/eps}),
        # Li2(z) = spence(1 - z). For d > 0 use the inversion formula
        # -Li2(-e^x) = x^2/2 + pi^2/6 + Li2(-e^{-x}) to avoid overflow.
        x = d / eps
        ax = np.abs(x)
        tail = spence(1.0 + np.exp(-ax))  # Li2(-e^{-|x|})
        return (
            eps * eps * np.where(x <= 0.0, -tail, 0.5 * x * x + math.pi**2 / 6.0 + tail)
        )
    r = np.hypot(d, eps)
    return 0.25 * d * d + 0.25 * (d * r + eps * eps * np.arcsinh(d / eps))


def smooth_positive_inverse(
    s: npt.ArrayLike, regularization: str, eps: float | None = None
) -> FloatArray:
    """Overlap ``d`` such that ``s(d) = s`` for ``s > 0`` [m] (``s = 0``: ``d = 0`` for ramp/quadratic).

    Used for analytic references: a uniform nominal pressure ``p`` is
    balanced at the overlap ``d = s^{-1}(p / k_n)``.
    """
    _check(regularization, eps)
    s = np.asarray(s, dtype=np.float64)
    if np.any(s < 0.0):
        raise ValueError("s(d) is nonnegative; no overlap gives s < 0")
    if regularization in ("softplus", "hyperbolic") and np.any(s == 0.0):
        raise ValueError(
            f"{regularization!r} is strictly positive; s = 0 needs d = -infinity"
        )
    if regularization == "ramp":
        return s.copy()
    if regularization == "quadratic":
        return np.where(s < 0.5 * eps, np.sqrt(2.0 * eps * s), s + 0.5 * eps)
    if regularization == "softplus":
        # d = eps ln(e^{s/eps} - 1) = s + eps ln(1 - e^{-s/eps})
        return s + eps * np.log(-np.expm1(-s / eps))
    # hyperbolic: s^2 - d s - eps^2/4 = 0 -> d = s - eps^2/(4 s)
    return s - eps * eps / (4.0 * s)


def regularization_bounds(
    regularization: str, eps: float | None = None
) -> tuple[float, float]:
    """``(lo, hi)`` with ``lo <= s(d) - max(d, 0) <= hi`` for all ``d`` [m]."""
    _check(regularization, eps)
    return {
        "ramp": (0.0, 0.0),
        "quadratic": (-0.5 * (eps or 0.0), 0.0),
        "softplus": (0.0, math.log(2.0) * (eps or 0.0)),
        "hyperbolic": (0.0, 0.5 * (eps or 0.0)),
    }[regularization]


# --------------------------------------------------------------------------
# Pressure law
# --------------------------------------------------------------------------


def contact_pressure(gap: npt.ArrayLike, params: NormalPenaltyParameters) -> FloatArray:
    """Nominal contact pressure ``p_n = k_n s(-g_n) >= 0`` [Pa]."""
    return params.k_n * smooth_positive(
        -np.asarray(gap, dtype=np.float64), params.regularization, params.eps
    )


def contact_pressure_derivative(
    gap: npt.ArrayLike, params: NormalPenaltyParameters
) -> FloatArray:
    """``-dp_n/dg_n = k_n s'(-g_n) >= 0`` [Pa/m] (contact stiffness per unit area)."""
    return params.k_n * smooth_positive_derivative(
        -np.asarray(gap, dtype=np.float64), params.regularization, params.eps
    )


def penalty_potential(
    gap: npt.ArrayLike, params: NormalPenaltyParameters
) -> FloatArray:
    """Penalty energy per unit reference area ``k_n phi(-g_n)`` [J/m^2]."""
    return params.k_n * smooth_positive_potential(
        -np.asarray(gap, dtype=np.float64), params.regularization, params.eps
    )


def penalty_stiffness_from_scale(kappa: float, modulus: float, h: float) -> float:
    """Candidate scaling ``k_n = kappa * modulus / h`` [Pa/m] (PROVISIONAL, not approved).

    ``modulus`` [Pa] is a reference foam tangent modulus and ``h`` [m] a
    boundary element size; ``kappa`` [-] is dimensionless. This only scales
    the numerical parameter for conditioning studies; it does not make
    ``k_n`` a material property, and the production rule is an open decision.
    """
    for name, val in (("kappa", kappa), ("modulus", modulus), ("h", h)):
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"{name} must be finite and > 0; got {val}")
    return kappa * modulus / h
