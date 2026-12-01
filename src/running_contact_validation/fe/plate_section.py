"""Whole-plate carbon-beam sectional properties (pure NumPy, FE-07).

Implements the approved whole-plate convention of
``docs/scientific_specification.md`` Sections 16.3 and 17.3: the 2D beam
represents the **entire** carbon plate, so its sectional properties are
whole-plate quantities

* axial rigidity ``EA(S)`` [N],
* flexural rigidity ``EI(S)`` [N m^2],
* mass per unit length ``mu(S)`` [kg/m],

functions of the reference arc-length coordinate ``S`` [m] along the plate
mid-line. They are **never** multiplied by the foam effective width ``b(X)``:
nothing in this module, in :mod:`running_contact_validation.fe.beam` or in
:mod:`running_contact_validation.fe.beam_solid_coupling` takes a width
argument.

Two further sectional properties are needed only by some candidate
formulations and are **not** part of the approved parameter set (their
characterization is an open decision, see the FE-07 recommendation):

* shear rigidity ``GA_s(S) = kappa G A`` [N] (Timoshenko / Reissner beams;
  ``kappa`` is the shear correction factor),
* rotary inertia per unit length ``j(S) = rho I`` [kg m] (dynamics only;
  default zero).

Profiles are positive callables of ``S``. :class:`ConstantProfile` and
:class:`PiecewiseLinearProfile` (stations ``S_i`` with values, no
extrapolation) are provided. :meth:`PlateSection.from_homogeneous_layer`
builds the properties of a homogeneous rectangular laminate of width ``b_p``
and thickness ``h`` from synthetic moduli; it exists for verification
benchmarks only (``EA = E1 b_p h``, ``EI = E1 b_p h^3/12``,
``GA_s = kappa G13 b_p h``, ``mu = rho b_p h``, ``j = rho b_p h^3/12``).

All values in tests and examples are SYNTHETIC; no plate has been
characterized yet (Section 25.6 item 8).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "ConstantProfile",
    "PiecewiseLinearProfile",
    "PlateSection",
    "SectionProfile",
]

FloatArray = npt.NDArray[np.float64]
SectionProfile = Callable[[npt.ArrayLike], FloatArray]


def _check_positive(values: npt.ArrayLike, what: str, allow_zero: bool = False) -> None:
    v = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{what} must be finite")
    if v.size and (np.any(v < 0.0) if allow_zero else np.any(v <= 0.0)):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{what} must be {bound}; min = {v.min():.6g}")


class ConstantProfile:
    """Constant sectional property ``p(S) = value``."""

    def __init__(self, value: float) -> None:
        self.value = float(value)
        if not math.isfinite(self.value):
            raise ValueError("profile value must be finite")

    def __call__(self, S: npt.ArrayLike) -> FloatArray:
        return np.full_like(np.asarray(S, dtype=np.float64), self.value)

    def __repr__(self) -> str:
        return f"ConstantProfile({self.value!r})"


class PiecewiseLinearProfile:
    """Linear interpolation of a sectional property between stations ``S_i``.

    ``S`` must be strictly increasing; evaluation outside ``[S_0, S_n]`` raises
    (no extrapolation rule is defined).
    """

    def __init__(self, stations: Sequence[float], values: Sequence[float]) -> None:
        self.stations = np.asarray(stations, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        if self.stations.ndim != 1 or self.stations.shape != self.values.shape:
            raise ValueError("stations and values must be 1D arrays of equal length")
        if self.stations.size < 2 or np.any(np.diff(self.stations) <= 0.0):
            raise ValueError("stations must be strictly increasing (at least two)")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("profile values must be finite")

    def __call__(self, S: npt.ArrayLike) -> FloatArray:
        s = np.asarray(S, dtype=np.float64)
        lo, hi = self.stations[0], self.stations[-1]
        tol = 1e-9 * max(1.0, abs(lo), abs(hi))
        if s.size and (s.min() < lo - tol or s.max() > hi + tol):
            raise ValueError(
                f"S outside profile stations [{lo}, {hi}] m; no extrapolation"
            )
        return np.interp(s, self.stations, self.values)


def _as_profile(p: float | SectionProfile | None) -> SectionProfile | None:
    if p is None:
        return None
    if callable(p):
        return p
    return ConstantProfile(float(p))


@dataclass(frozen=True)
class PlateSection:
    """Whole-plate sectional properties along the reference arc length ``S``.

    Attributes
    ----------
    EA:
        Axial rigidity [N] (whole plate).
    EI:
        Flexural rigidity [N m^2] (whole plate, about the mid-line).
    mu:
        Mass per unit reference length [kg/m] (whole plate).
    GA_s:
        Shear rigidity ``kappa G A`` [N]; required only by shear-deformable
        (Reissner/Timoshenko) formulations. ``None`` means "not characterized".
    j:
        Rotary inertia per unit length [kg m]; default zero.
    source:
        Provenance string (informational only).

    Numbers may be given instead of callables and are converted to
    :class:`ConstantProfile`.
    """

    EA: SectionProfile
    EI: SectionProfile
    mu: SectionProfile
    GA_s: SectionProfile | None = None
    j: SectionProfile | None = None
    source: str = ""

    def __post_init__(self) -> None:
        for name in ("EA", "EI", "mu", "GA_s", "j"):
            object.__setattr__(self, name, _as_profile(getattr(self, name)))
        if self.EA is None or self.EI is None or self.mu is None:
            raise ValueError("EA, EI and mu are required")

    # -- evaluation with checks ------------------------------------------
    def evaluate(self, S: npt.ArrayLike) -> dict[str, FloatArray]:
        """Evaluate and validate every defined property at ``S`` [m]."""
        out = {
            "EA": np.asarray(self.EA(S), dtype=np.float64),
            "EI": np.asarray(self.EI(S), dtype=np.float64),
            "mu": np.asarray(self.mu(S), dtype=np.float64),
        }
        _check_positive(out["EA"], "EA [N]")
        _check_positive(out["EI"], "EI [N m^2]")
        _check_positive(out["mu"], "mu [kg/m]")
        if self.GA_s is not None:
            out["GA_s"] = np.asarray(self.GA_s(S), dtype=np.float64)
            _check_positive(out["GA_s"], "GA_s [N]")
        if self.j is not None:
            out["j"] = np.asarray(self.j(S), dtype=np.float64)
            _check_positive(out["j"], "j [kg m]", allow_zero=True)
        return out

    def shear_rigidity(self, S: npt.ArrayLike) -> FloatArray:
        if self.GA_s is None:
            raise ValueError(
                "this beam formulation needs the shear rigidity GA_s [N], which is "
                "not part of the approved whole-plate parameter set; supply it "
                "explicitly (synthetic in benchmarks)"
            )
        v = np.asarray(self.GA_s(S), dtype=np.float64)
        _check_positive(v, "GA_s [N]")
        return v

    def rotary_inertia(self, S: npt.ArrayLike) -> FloatArray:
        if self.j is None:
            return np.zeros_like(np.asarray(S, dtype=np.float64))
        v = np.asarray(self.j(S), dtype=np.float64)
        _check_positive(v, "j [kg m]", allow_zero=True)
        return v

    # -- verification helper -----------------------------------------------
    @classmethod
    def from_homogeneous_layer(
        cls,
        E1: float,
        rho: float,
        width: float,
        thickness: float,
        G13: float | None = None,
        kappa: float = 5.0 / 6.0,
        source: str = "synthetic homogeneous layer",
    ) -> PlateSection:
        """Whole-plate properties of a homogeneous rectangular layer (benchmarks only).

        ``E1`` [Pa] is the axial modulus, ``G13`` [Pa] the transverse shear
        modulus, ``rho`` [kg/m^3] the density, ``width`` ``b_p`` [m] the
        **plate** width and ``thickness`` ``h`` [m]. The plate width is a plate
        property; it is unrelated to the foam effective width ``b(X)``.
        """
        A = width * thickness
        I = width * thickness**3 / 12.0
        return cls(
            EA=E1 * A,
            EI=E1 * I,
            mu=rho * A,
            GA_s=None if G13 is None else kappa * G13 * A,
            j=rho * I,
            source=source,
        )
