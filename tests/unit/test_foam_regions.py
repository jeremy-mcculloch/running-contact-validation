"""FE-04 unit tests: foam-region parameter sets (pure Python, no FEniCSx)."""

import math

import pytest

from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
from running_contact_validation.fe.hyperfoam import FoamMaterialMap, HyperfoamParameters
from running_contact_validation.fe.viscosity import (
    FoamViscosityMap,
    ViscosityParameters,
)

ELASTIC_A = HyperfoamParameters(mu=0.3e6, alpha=6.0, beta=0.1)  # synthetic
ELASTIC_B = HyperfoamParameters(mu=1.2e6, alpha=10.0, beta=0.25)  # synthetic


def region(rho=200.0, elastic=ELASTIC_A, eta=1.0e3, **kw):
    return FoamRegion(rho, elastic, ViscosityParameters(eta), **kw)


def test_region_fields_and_normalization():
    r = region(rho=150, name="carrier", source="synthetic")
    assert isinstance(r.density, float) and r.density == 150.0
    assert r.elastic is ELASTIC_A and r.viscous.eta == 1.0e3
    assert (r.name, r.source) == ("carrier", "synthetic")


@pytest.mark.parametrize("rho", [0.0, -1.0, math.inf, math.nan])
def test_region_rejects_nonpositive_or_nonfinite_density(rho):
    with pytest.raises(ValueError, match="density"):
        region(rho=rho)


@pytest.mark.parametrize("rho", [True, "200", None])
def test_region_rejects_non_numeric_density(rho):
    with pytest.raises(TypeError, match="density"):
        region(rho=rho)


def test_region_rejects_wrong_component_types():
    with pytest.raises(TypeError, match="HyperfoamParameters"):
        FoamRegion(200.0, (1.0, 2.0, 0.1), ViscosityParameters(0.0))
    with pytest.raises(TypeError, match="ViscosityParameters"):
        FoamRegion(200.0, ELASTIC_A, 1.0e3)
    with pytest.raises(TypeError, match="name"):
        region(name=3)


def test_region_map_components_share_keys():
    regions = FoamRegionMap({7: region(260.0, ELASTIC_B, 4e3), 2: region()})
    assert list(regions) == [2, 7] and len(regions) == 2
    assert isinstance(regions.materials, FoamMaterialMap)
    assert isinstance(regions.viscosities, FoamViscosityMap)
    assert list(regions.materials) == list(regions.viscosities) == [2, 7]
    assert regions.materials[7] is ELASTIC_B
    assert regions.viscosities[7].eta == 4e3
    assert regions.densities == {2: 200.0, 7: 260.0}
    regions.densities[2] = -1.0  # a copy: the map stays immutable
    assert regions[2].density == 200.0


def test_region_map_rejects_bad_input():
    with pytest.raises(ValueError, match="at least one"):
        FoamRegionMap({})
    for key in (-1, 1.0, True, "a"):
        with pytest.raises(ValueError, match="non-negative integer"):
            FoamRegionMap({key: region()})
    with pytest.raises(TypeError, match="expected FoamRegion"):
        FoamRegionMap({0: ELASTIC_A})
    with pytest.raises(KeyError, match="foam region 3"):
        FoamRegionMap({0: region()})[3]


def test_identical_values_must_be_given_per_region():
    """No implicit sharing: each id needs its own entry (spec Section 18.3)."""
    regions = FoamRegionMap({0: region(), 1: region()})
    assert regions[0] == regions[1] and regions[0] is not regions[1]
