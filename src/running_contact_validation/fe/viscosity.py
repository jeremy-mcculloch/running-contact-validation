"""State-free Green-Lagrange strain-rate viscosity (pure NumPy reference).

Implements the approved viscous contribution of
``docs/scientific_specification.md`` Section 25.2 (decision D24 and the
Section 25.1 approval: one nonnegative coefficient per foam material, no
memory states)::

    E_dot  = (F_dot^T F + F^T F_dot) / 2           (= material rate of E)
    S_visc = 2 eta E_dot                           second Piola-Kirchhoff [Pa]
    P_visc = F S_visc                              first Piola-Kirchhoff  [Pa]
    D_visc = S_visc : E_dot = 2 eta E_dot : E_dot >= 0     [W/m^3 = Pa/s]

with ``eta >= 0`` in Pa*s. ``F_dot`` is the material time derivative of the
deformation gradient; in the total-Lagrangian FE formulation
``F_dot = Grad_X(u_dot)`` (reference gradient of the displacement velocity).

The total foam stress adds the two contributions in the same (first
Piola-Kirchhoff) measure, ``P = dW/dF + F S_visc``. Power conjugacy:
``P_visc : F_dot = S_visc : E_dot = D_visc``.

Linearization (used for the consistent FE Jacobian)::

    dP_visc/dF     [dF]     = 2 eta ( dF E_dot + F sym(F_dot^T dF) )      (F_dot fixed)
    dP_visc/dF_dot [dF_dot] = 2 eta F sym(F^T dF_dot)                    (F fixed)

where ``sym(A) = (A + A^T)/2``. The velocity tangent is symmetric
positive-semidefinite (``dF_dot : dP/dF_dot[dF_dot] = 2 eta |sym(F^T dF_dot)|^2``).

Properties (verified in ``tests/unit/test_viscosity.py``):

* ``eta = 0`` gives exactly zero viscous stress (recovers the elastic law).
* ``F_dot = 0`` gives zero viscous stress.
* Objectivity: for a superposed rigid motion ``F' = Q(t) F``,
  ``F_dot' = Q_dot F + Q F_dot`` and ``E_dot' = E_dot`` (``Q^T Q_dot`` is
  skew), so ``S' = S``, ``P' = Q P`` and ``D' = D``. A pure rigid rotation
  gives zero viscous stress and dissipation.

Limitations (Kelvin-Voigt type, state-free; see the specification caveats)
--------------------------------------------------------------------------
* No stress relaxation: under a held strain (``F_dot = 0``) the viscous stress
  vanishes instantaneously; the stress returns at once to the elastic value.
  There is no relaxation time spectrum or fading memory.
* A step change in strain produces an unbounded (impulsive) viscous stress.
* Viscous stress is linear in rate, so cyclic hysteresis energy per cycle at
  fixed amplitude grows linearly with frequency (no broad-frequency fit).
* A single scalar ``eta`` couples volumetric and shear dissipation in a fixed
  way; separate volumetric/deviatoric coefficients are not authorized.

These are documented model limitations, not defects of the implementation.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "FoamViscosityMap",
    "ViscosityParameters",
    "dissipation_density",
    "first_piola_kirchhoff_stress",
    "green_lagrange_strain_rate",
    "rate_tangent",
    "second_piola_kirchhoff_stress",
    "stress_increment_deformation",
    "stress_increment_rate",
]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ViscosityParameters:
    """Viscosity of one foam material region.

    Attributes
    ----------
    eta:
        Green-Lagrange strain-rate viscosity [Pa*s]; finite and ``>= 0``.
        ``eta = 0`` recovers the purely elastic (FE-02) response.
    """

    eta: float

    def __post_init__(self) -> None:
        value = self.eta
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.floating, np.integer)
        ):
            raise TypeError(f"viscosity eta must be a real number; got {value!r}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"viscosity eta must be finite; got {value}")
        if value < 0.0:
            raise ValueError(f"viscosity eta [Pa*s] must be >= 0; got {value}")
        object.__setattr__(self, "eta", value + 0.0)  # normalize -0.0


class FoamViscosityMap(Mapping[int, ViscosityParameters]):
    """Viscosity parameters keyed by foam-region identifier (mesh cell tag).

    One independent ``eta`` per foam material region (spec Section 25.1).
    Keys must match the region identifiers of the corresponding
    :class:`~running_contact_validation.fe.hyperfoam.FoamMaterialMap`.
    """

    def __init__(self, viscosities: Mapping[int, ViscosityParameters]) -> None:
        if len(viscosities) == 0:
            raise ValueError("FoamViscosityMap requires at least one foam region")
        checked: dict[int, ViscosityParameters] = {}
        for key, params in viscosities.items():
            if (
                isinstance(key, bool)
                or not isinstance(key, (int, np.integer))
                or key < 0
            ):
                raise ValueError(
                    f"foam region id must be a non-negative integer; got {key!r}"
                )
            if not isinstance(params, ViscosityParameters):
                raise TypeError(
                    f"region {key}: expected ViscosityParameters; got {type(params).__name__}"
                )
            checked[int(key)] = params
        self._viscosities = checked

    def __getitem__(self, key: int) -> ViscosityParameters:
        try:
            return self._viscosities[key]
        except KeyError:
            raise KeyError(f"no viscosity parameters for foam region {key}") from None

    def __iter__(self) -> Iterator[int]:
        return iter(sorted(self._viscosities))

    def __len__(self) -> int:
        return len(self._viscosities)

    def __repr__(self) -> str:
        return f"FoamViscosityMap({dict(sorted(self._viscosities.items()))!r})"


def _as_pair(F: npt.ArrayLike, F_dot: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    F = np.asarray(F, dtype=np.float64)
    F_dot = np.asarray(F_dot, dtype=np.float64)
    if F.shape[-2:] != (3, 3) or F_dot.shape[-2:] != (3, 3):
        raise ValueError(
            f"F and F_dot must have trailing shape (3, 3); got {F.shape}, {F_dot.shape}"
        )
    return F, F_dot


def _T(A: FloatArray) -> FloatArray:
    return np.swapaxes(A, -1, -2)


def _sym(A: FloatArray) -> FloatArray:
    return 0.5 * (A + _T(A))


def green_lagrange_strain_rate(F: npt.ArrayLike, F_dot: npt.ArrayLike) -> FloatArray:
    """``E_dot = (F_dot^T F + F^T F_dot)/2`` [1/s]."""
    F, F_dot = _as_pair(F, F_dot)
    return _sym(_T(F) @ F_dot)


def second_piola_kirchhoff_stress(
    F: npt.ArrayLike, F_dot: npt.ArrayLike, params: ViscosityParameters
) -> FloatArray:
    """``S_visc = 2 eta E_dot`` [Pa]."""
    return 2.0 * params.eta * green_lagrange_strain_rate(F, F_dot)


def first_piola_kirchhoff_stress(
    F: npt.ArrayLike, F_dot: npt.ArrayLike, params: ViscosityParameters
) -> FloatArray:
    """``P_visc = F S_visc`` [Pa] (nominal, reference-area based)."""
    F, F_dot = _as_pair(F, F_dot)
    return F @ second_piola_kirchhoff_stress(F, F_dot, params)


def dissipation_density(
    F: npt.ArrayLike, F_dot: npt.ArrayLike, params: ViscosityParameters
) -> FloatArray:
    """``D_visc = S_visc : E_dot = 2 eta E_dot : E_dot`` per reference volume [W/m^3]."""
    E_dot = green_lagrange_strain_rate(F, F_dot)
    return 2.0 * params.eta * np.einsum("...IJ,...IJ->...", E_dot, E_dot)


def stress_increment_deformation(
    F: npt.ArrayLike,
    F_dot: npt.ArrayLike,
    dF: npt.ArrayLike,
    params: ViscosityParameters,
) -> FloatArray:
    """``dP_visc/dF [dF] = 2 eta (dF E_dot + F sym(F_dot^T dF))`` at fixed ``F_dot``."""
    F, F_dot = _as_pair(F, F_dot)
    dF = np.asarray(dF, dtype=np.float64)
    E_dot = green_lagrange_strain_rate(F, F_dot)
    return 2.0 * params.eta * (dF @ E_dot + F @ _sym(_T(F_dot) @ dF))


def stress_increment_rate(
    F: npt.ArrayLike,
    F_dot: npt.ArrayLike,
    dF_dot: npt.ArrayLike,
    params: ViscosityParameters,
) -> FloatArray:
    """``dP_visc/dF_dot [dF_dot] = 2 eta F sym(F^T dF_dot)`` at fixed ``F``."""
    F, F_dot = _as_pair(F, F_dot)
    dF_dot = np.asarray(dF_dot, dtype=np.float64)
    return 2.0 * params.eta * F @ _sym(_T(F) @ dF_dot)


def rate_tangent(F: npt.ArrayLike, params: ViscosityParameters) -> FloatArray:
    """Fourth-order velocity tangent ``V_iJkL = dP_visc,iJ / dF_dot,kL`` [Pa*s].

    ``V_iJkL = eta (F_kJ F_iL + (F F^T)_ik delta_JL)``, independent of ``F_dot``.
    It has major symmetry ``V_iJkL = V_kLiJ`` and is positive semidefinite.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.shape[-2:] != (3, 3):
        raise ValueError(f"F must have trailing shape (3, 3); got {F.shape}")
    B = F @ _T(F)
    I = np.eye(3)
    return params.eta * (
        np.einsum("...kJ,...iL->...iJkL", F, F) + np.einsum("...ik,JL->...iJkL", B, I)
    )
