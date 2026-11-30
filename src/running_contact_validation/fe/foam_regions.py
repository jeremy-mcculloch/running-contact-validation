"""Foam material regions: per-region density, hyperfoam and viscosity (pure Python).

The shoe has several distinct foam materials (spec D22, Section 18.3). Each
2D solid cell carries a non-negative integer **foam-region identifier** (a
DOLFINx cell tag), and each identifier maps to one independently sourced
parameter set:

* reference mass density ``rho_0`` [kg/m^3] (mass per unit *reference* volume);
* one-term hyperfoam coefficients ``(mu, alpha, beta)`` (Section 24.2, FE-02);
* one viscosity coefficient ``eta >= 0`` [Pa*s] (Section 25.2, FE-03).

Distinct regions are never assumed to share parameter values; equal values
must be supplied explicitly for each identifier. Optional ``name`` and
``source`` strings record the reproducible mapping from tested specimens or
batches to FE regions (Section 18.3); they do not enter any computation.

Only foam is described here. Carbon-plate material and volume are not foam:
the foam mesh must not contain plate-occupied cells (the whole-plate beam,
FE-07, carries the plate mass), so plate mass is never counted twice. Any
cell tag without a foam entry is rejected by the FE assembly
(:mod:`running_contact_validation.fe.foam_regions_ufl`) instead of being
silently treated as foam.

All values in tests and examples are SYNTHETIC; no identified foam
properties exist yet (Section 18.4).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from running_contact_validation.fe.hyperfoam import FoamMaterialMap, HyperfoamParameters
from running_contact_validation.fe.viscosity import (
    FoamViscosityMap,
    ViscosityParameters,
)

__all__ = ["FoamRegion", "FoamRegionMap"]


@dataclass(frozen=True)
class FoamRegion:
    """Independent material parameter set of one foam region.

    Attributes
    ----------
    density:
        Reference mass density ``rho_0`` [kg/m^3]; finite and ``> 0``.
    elastic:
        One-term hyperfoam coefficients (FE-02).
    viscous:
        State-free strain-rate viscosity (FE-03).
    name:
        Human-readable label (e.g. ``"carrier foam"``); informational only.
    source:
        Provenance of the parameters (specimen/batch identifiers, test report,
        or ``"synthetic"``); informational only.
    """

    density: float
    elastic: HyperfoamParameters
    viscous: ViscosityParameters
    name: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        rho = self.density
        if isinstance(rho, bool) or not isinstance(
            rho, (int, float, np.floating, np.integer)
        ):
            raise TypeError(f"foam density must be a real number; got {rho!r}")
        rho = float(rho)
        if not math.isfinite(rho) or not rho > 0.0:
            raise ValueError(f"foam density [kg/m^3] must be finite and > 0; got {rho}")
        object.__setattr__(self, "density", rho)
        if not isinstance(self.elastic, HyperfoamParameters):
            raise TypeError(
                f"elastic must be HyperfoamParameters; got {type(self.elastic).__name__}"
            )
        if not isinstance(self.viscous, ViscosityParameters):
            raise TypeError(
                f"viscous must be ViscosityParameters; got {type(self.viscous).__name__}"
            )
        for field in ("name", "source"):
            if not isinstance(getattr(self, field), str):
                raise TypeError(f"{field} must be a string")


class FoamRegionMap(Mapping[int, FoamRegion]):
    """Foam regions keyed by non-negative integer region identifier (cell tag).

    Immutable after construction. :attr:`materials`, :attr:`viscosities` and
    :attr:`densities` expose the per-component maps, all with identical keys,
    for the FE-02/FE-03 assembly functions.
    """

    def __init__(self, regions: Mapping[int, FoamRegion]) -> None:
        if len(regions) == 0:
            raise ValueError("FoamRegionMap requires at least one foam region")
        checked: dict[int, FoamRegion] = {}
        for key, region in regions.items():
            if (
                isinstance(key, bool)
                or not isinstance(key, (int, np.integer))
                or key < 0
            ):
                raise ValueError(
                    f"foam region id must be a non-negative integer; got {key!r}"
                )
            if not isinstance(region, FoamRegion):
                raise TypeError(
                    f"region {key}: expected FoamRegion; got {type(region).__name__}"
                )
            checked[int(key)] = region
        self._regions = checked
        self._materials = FoamMaterialMap({k: r.elastic for k, r in checked.items()})
        self._viscosities = FoamViscosityMap({k: r.viscous for k, r in checked.items()})

    def __getitem__(self, key: int) -> FoamRegion:
        try:
            return self._regions[key]
        except KeyError:
            raise KeyError(f"no parameters for foam region {key}") from None

    def __iter__(self) -> Iterator[int]:
        return iter(sorted(self._regions))

    def __len__(self) -> int:
        return len(self._regions)

    def __repr__(self) -> str:
        return f"FoamRegionMap({dict(sorted(self._regions.items()))!r})"

    @property
    def materials(self) -> FoamMaterialMap:
        """Hyperfoam parameters per region."""
        return self._materials

    @property
    def viscosities(self) -> FoamViscosityMap:
        """Viscosity per region."""
        return self._viscosities

    @property
    def densities(self) -> dict[int, float]:
        """Reference density [kg/m^3] per region (a fresh copy)."""
        return {k: self._regions[k].density for k in self}
