"""Subject scaling of the approved full-body template (BIO-02, spec Section 33.1).

This module reimplements, without OpenSim, the scaling operations that
OpenSim 4.6 ``Model::scale(state, scaleSet, preserveMassDist=true,
finalMass=m_subject)`` applies to the parts of the approved template that the
Phase 1B model uses (spec Section 33.1, S4(ii)):

* ``PhysicalOffsetFrame`` (joint frame) translations, scaled component-wise by
  the factors of the body the frame is attached to (ground is never scaled);
* marker locations, scaled by the factors of their parent body;
* ``CustomJoint`` translation functions, wrapped in (or multiplied into) a
  ``MultiplierFunction`` with scale ``a . s_parent`` (``a`` the unit transform
  axis, ``s_parent`` the factors of the joint's parent body; joints whose
  parent is ground are not scaled);
* body COMs, scaled component-wise by the body's own factors;
* masses by the approved S3(i) rule ``m_i = m_subject m_i,template /
  m_template`` (OpenSim's ``preserve_mass_distribution``);
* inertias by the approved **affine-stretch rule** (spec Section 36, PR #50
  review 6179447034): with ``J = tr(I)/2 1 - I`` the template's second-moment
  tensor about the COM and ``S = diag(s)``, ``I_i = (m_i / m_i,template)
  (tr(J') 1 - J')`` with ``J' = S J S`` (:func:`affine_stretch_inertia`).
  For equal factors this is exactly ``(m_i / m_i,template) s^2
  I_i,template``, identical to OpenSim. OpenSim's own rule for unequal factors
  (a discontinuous cylinder approximation, :func:`opensim_scale_inertia`) is
  kept, selectable with ``inertia_rule="opensim"``, only as the cross-check
  against OpenSim-generated models.

The geometric scale factors themselves are an **input** to this module. The
approved way to obtain them from a subject is S2(i), marker pairs from a
static trial (spec Section 36), implemented in :mod:`.marker_scaling`. Every
factor carries its own provenance and nothing defaults silently to 1.

Frames and units. All lengths are m, masses kg, inertias kg m^2. Body ``b``'s
COM is expressed in its body frame ``B_b`` (the OpenSim body frame of the
template); its inertia tensor is about its own COM with components in
``B_b``. These are the template's conventions, unchanged. The model ground
frame is OpenSim's (x forward, y up, z to the runner's right), which is the
project lab frame ``L`` of spec Sections 3 and 27. Every quantity is
human-body only (spec Section 33): no shoe mass is included.

Force data never enter: the only measured inputs are a
:class:`~running_contact_validation.biomechanics.mocap.SubjectAnthropometry`
and an explicit :class:`ScaleFactorSet`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import pathlib
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from running_contact_validation.biomechanics.mocap import SubjectAnthropometry

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

TEMPLATE_PATH = _REPO_ROOT / "data" / "models" / "rajagopal2016" / "Rajagopal2016.osim"
TEMPLATE_SHA256 = "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"
TEMPLATE_SOURCE = "opensim-models@d9b05d4 Models/Rajagopal/Rajagopal2016.osim (spec Section 33.1, S1(b))"
NAME_MAPPING_PATH = _REPO_ROOT / "data" / "models" / "stingel2026" / "name_mapping.json"

REPORT_SCHEMA = "rcv-bio02-scaling-report/1"

MASS_SUM_RTOL = 1e-12
"""Declared tolerance on ``|sum_i m_i - m_subject| / m_subject``.

S3(i) makes the sum equal to ``m_subject`` exactly in real arithmetic; the
tolerance only admits floating-point round-off (22 terms, ~1e-15)."""

INERTIA_SYMMETRY_RTOL = 1e-12
"""Declared tolerance on ``max|I - I^T| / max|I|`` for every inertia tensor."""

INERTIA_PD_RTOL = 1e-9
"""A principal moment must exceed ``INERTIA_PD_RTOL * max principal moment``."""

TRIANGLE_RTOL = 1e-12
"""Principal moments must satisfy ``I_a <= (I_b + I_c)(1 + TRIANGLE_RTOL)``."""

MIRROR_ATOL_M = 1e-12
"""Absolute tolerance (m, kg, kg m^2) of the left/right mirror checks."""

FACTOR_SOURCES = ("synthetic", "explicit", "marker_pairs", "mixed")
"""Allowed provenance kinds of a geometric scale factor.

``synthetic``: chosen for verification. ``explicit``: supplied by the user
with a written description. ``marker_pairs``: every axis from the approved
S2(i) marker-pair method (spec Section 36, :mod:`.marker_scaling`).
``mixed``: some axes from marker pairs, the others explicit."""

S2_STATUS = (
    "APPROVED S2(i) (spec Section 36): marker-pair factors from a static trial "
    "(running_contact_validation.biomechanics.marker_scaling); the pair table depends on the "
    "D11 marker set. Each factor records its own source."
)


class ScalingError(ValueError):
    """Invalid scaling input, or a scaled model that fails an acceptance check."""


class AsymmetryError(ScalingError):
    """Left/right factors differ for a pair that was not declared asymmetric."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SegmentScaleFactors:
    """Geometric scale factors ``(s_x, s_y, s_z)`` of one body, in its frame ``B_b``.

    Dimensionless, strictly positive and finite (reflections are rejected).
    ``source`` is one of :data:`FACTOR_SOURCES`; ``description`` records how
    the values were obtained.
    """

    body: str
    factors: tuple[float, float, float]
    source: str
    description: str

    def __post_init__(self) -> None:
        f = tuple(float(x) for x in self.factors)
        if len(f) != 3:
            raise ScalingError(f"{self.body}: three scale factors are required")
        if not all(math.isfinite(x) and x > 0.0 for x in f):
            raise ScalingError(f"{self.body}: scale factors must be finite and positive, got {f}")
        object.__setattr__(self, "factors", f)
        if self.source not in FACTOR_SOURCES:
            raise ScalingError(f"{self.body}: factor source {self.source!r} not in {FACTOR_SOURCES}")
        if not self.description.strip():
            raise ScalingError(f"{self.body}: a factor description is required")

    @property
    def is_uniform(self) -> bool:
        return opensim_numerically_equal(self.factors[0], self.factors[1]) and opensim_numerically_equal(
            self.factors[1], self.factors[2]
        )


@dataclasses.dataclass(frozen=True)
class ScaleFactorSet:
    """Factors for **every** template body, plus declared left/right asymmetries.

    ``declared_asymmetries`` maps a pair stem (e.g. ``"femur"`` for
    ``femur_r``/``femur_l``) to the reason the two sides are allowed to differ.
    Any other pair must have identical factors.
    """

    segments: tuple[SegmentScaleFactors, ...]
    declared_asymmetries: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        segs = tuple(self.segments)
        object.__setattr__(self, "segments", segs)
        names = [s.body for s in segs]
        if len(set(names)) != len(names):
            raise ScalingError(f"duplicate bodies in scale set: {sorted(n for n in names if names.count(n) > 1)}")
        asym = tuple((str(a), str(b)) for a, b in self.declared_asymmetries)
        for stem, reason in asym:
            if not reason.strip():
                raise ScalingError(f"declared asymmetry {stem!r} needs a reason")
        object.__setattr__(self, "declared_asymmetries", asym)

    def as_dict(self) -> dict[str, SegmentScaleFactors]:
        return {s.body: s for s in self.segments}

    @classmethod
    def uniform(cls, bodies: Iterable[str], factor: float, source: str, description: str) -> ScaleFactorSet:
        return cls(tuple(SegmentScaleFactors(b, (factor, factor, factor), source, description) for b in bodies))

    @classmethod
    def from_mapping(
        cls,
        factors: Mapping[str, Iterable[float]],
        source: str,
        description: str,
        declared_asymmetries: Iterable[tuple[str, str]] = (),
    ) -> ScaleFactorSet:
        return cls(
            tuple(SegmentScaleFactors(b, tuple(v), source, description) for b, v in factors.items()),  # type: ignore[arg-type]
            tuple(declared_asymmetries),
        )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _ro(a: Any) -> np.ndarray:
    arr = np.array(a, dtype=float)
    arr.setflags(write=False)
    return arr


@dataclasses.dataclass(frozen=True)
class ScaledSegment:
    """Inertial properties of one scaled body (human-body only).

    * ``mass_kg``: kg.
    * ``com_m``: (3,) m, COM in the body frame ``B_<body>``.
    * ``inertia_kg_m2``: (3, 3) kg m^2, about the COM, components in ``B_<body>``.
    """

    body: str
    segment_id: str | None
    side: str | None  # "r", "l" or None
    mass_kg: float
    com_m: np.ndarray
    inertia_kg_m2: np.ndarray
    template_mass_kg: float
    template_com_m: np.ndarray
    template_inertia_kg_m2: np.ndarray
    geometry_factors: tuple[float, float, float]
    factor_source: str
    factor_description: str
    inertia_rule: str  # "uniform", "affine" or (cross-check only) "opensim_cylinder"
    frame: str

    @property
    def principal_moments_kg_m2(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.inertia_kg_m2)


@dataclasses.dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    value: float
    tolerance: float
    detail: str


@dataclasses.dataclass(frozen=True)
class ScaledModel:
    """A subject-scaled template: typed inertial data, the scaled ``.osim``, a report."""

    anthropometry: SubjectAnthropometry
    scale_set: ScaleFactorSet
    template_path: str
    template_sha256: str
    template_total_mass_kg: float
    segments: dict[str, ScaledSegment]
    joint_frame_translations_m: dict[str, dict[str, tuple[str, np.ndarray]]]
    """joint -> frame -> (parent body, translation in the parent body frame, m)."""
    marker_locations_m: dict[str, tuple[str, np.ndarray]]
    translation_multipliers: dict[str, dict[str, float]]
    checks: tuple[CheckResult, ...]
    osim_xml: bytes
    inertia_rule: str = "affine"

    @property
    def inertia_rule_description(self) -> str:
        if self.inertia_rule == "opensim":
            return ("CROSS-CHECK ONLY: OpenSim 4.6 Body::scaleInertialProperties(scaleMass=false) then "
                    "scaleMass(m_subject/m_template); unequal factors use OpenSim's cylinder approximation")
        return ("affine stretch (spec Section 36): I = (m_i/m_i,template)(tr(J') 1 - J'), J' = S J S, "
                "J = tr(I_template)/2 1 - I_template; equal factors: I = (m_i/m_i,template) s^2 I_template")

    @property
    def total_mass_kg(self) -> float:
        return float(math.fsum(s.mass_kg for s in self.segments.values()))

    @property
    def mass_residual_kg(self) -> float:
        """``sum_i m_i - m_subject`` (reported; never renormalized away)."""
        return self.total_mass_kg - self.anthropometry.body_mass_kg

    @property
    def all_checks_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def write_osim(self, path: str | pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(path)
        p.write_bytes(self.osim_xml)
        return p

    def report(self) -> dict[str, Any]:
        """Measured inputs, literature assumptions, derived quantities and residuals (JSON-ready)."""
        a = self.anthropometry
        segs = []
        for s in self.segments.values():
            segs.append({
                "body": s.body,
                "segment_id": s.segment_id,
                "side": s.side,
                "frame": s.frame,
                "geometry_factors": list(s.geometry_factors),
                "factor_source": s.factor_source,
                "factor_description": s.factor_description,
                "template_mass_kg": s.template_mass_kg,
                "template_mass_fraction": s.template_mass_kg / self.template_total_mass_kg,
                "mass_kg": s.mass_kg,
                "template_com_m": s.template_com_m.tolist(),
                "com_m": s.com_m.tolist(),
                "inertia_rule": s.inertia_rule,
                "template_inertia_kg_m2": _inertia6(s.template_inertia_kg_m2),
                "inertia_kg_m2": _inertia6(s.inertia_kg_m2),
                "principal_moments_kg_m2": s.principal_moments_kg_m2.tolist(),
            })
        return {
            "schema": REPORT_SCHEMA,
            "units": {"length": "m", "mass": "kg", "inertia": "kg m^2", "scale_factor": "1"},
            "frames": {
                "segment": "COM and inertia (about the COM) in each body's own frame B_<body> (template OpenSim body frame).",
                "model_ground": "OpenSim ground = project lab frame L: x forward, y up, z to the runner's right.",
                "inertia_components": "[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]",
            },
            "measured_inputs": {
                "subject_id": a.subject_id,
                "body_mass_kg": a.body_mass_kg,
                "body_mass_source": a.mass_source,
                "height_m": a.height_m,
                "height_source": a.height_source,
                "measurements": [dataclasses.asdict(m) for m in a.measurements],
                "force_data_used": False,
            },
            "geometric_scale_factors": {
                "status": S2_STATUS,
                "declared_asymmetries": [list(x) for x in self.scale_set.declared_asymmetries],
            },
            "literature_assumptions": {
                "template": TEMPLATE_SOURCE,
                "template_path": self.template_path,
                "template_sha256": self.template_sha256,
                "template_total_mass_kg": self.template_total_mass_kg,
                "mass_rule": "S3(i): m_i = m_subject * m_i,template / m_template (OpenSim preserve_mass_distribution)",
                "inertia_rule": self.inertia_rule_description,
                "com_rule": "COM scaled component-wise by the body's own factors",
                "geometry_rule": "joint frames and markers scaled by their parent body's factors; CustomJoint "
                "translation functions multiplied by a.s_parent (ground parent not scaled)",
                "unscaled_components": "wrap objects, muscle paths and parameters, display-mesh scale factors "
                "(not part of the Phase 1B model, spec Section 33)",
            },
            "derived": {
                "segments": segs,
                "total_mass_kg": self.total_mass_kg,
                "joint_frame_translations_m": {
                    j: {f: {"parent": b, "translation": v.tolist()} for f, (b, v) in fr.items()}
                    for j, fr in self.joint_frame_translations_m.items()
                },
                "translation_multipliers": self.translation_multipliers,
            },
            "residuals": {
                "mass_residual_kg": self.mass_residual_kg,
                "mass_residual_relative": self.mass_residual_kg / a.body_mass_kg,
                "static_marker_residuals": "not computed: requires marker placement and IK (BIO-03)",
            },
            "checks": [dataclasses.asdict(c) for c in self.checks],
            "all_checks_passed": self.all_checks_passed,
        }

    def report_json(self) -> str:
        return json.dumps(self.report(), indent=1, sort_keys=False)


def _inertia6(i: np.ndarray) -> list[float]:
    return [float(i[0, 0]), float(i[1, 1]), float(i[2, 2]), float(i[0, 1]), float(i[0, 2]), float(i[1, 2])]


# ---------------------------------------------------------------------------
# OpenSim inertia scaling (exact replication)
# ---------------------------------------------------------------------------

_SIGNIFICANT_REAL = float(np.finfo(float).eps) ** 0.875
"""SimTK ``SignificantReal`` (= Eps^(7/8)), the default ``isNumericallyEqual`` tolerance."""


def opensim_numerically_equal(a: float, b: float) -> bool:
    """SimTK ``isNumericallyEqual(a, b)`` for doubles with its default tolerance."""
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) <= scale * _SIGNIFICANT_REAL


def opensim_scale_inertia(inertia: np.ndarray, mass: float, factors: Iterable[float]) -> tuple[np.ndarray, str]:
    """OpenSim 4.6 ``Body::scaleInertialProperties(factors, scaleMass=false)``.

    Returns the scaled inertia (kg m^2, about the COM, body frame) at the
    **unchanged** mass, and the rule used. The subsequent ``scaleMass`` factor
    is applied by the caller.

    * Equal factors ``s``: ``I s^2`` exactly.
    * Unequal factors: the body is treated as a solid cylinder whose axis is
      the body axis ``k`` with the smallest diagonal moment. Its radius and
      length are recovered from ``I_kk = m r^2 / 2`` and the next diagonal
      moment ``I_oo = m (L^2/12 + r^2/4)`` (``o`` = 1 if ``k`` = 0 else 0),
      ``L`` is scaled by ``s_k`` and ``r^2`` by the product of the two other
      factors, and the three diagonal moments are recomputed from the
      cylinder formulas. Products ``I_ab`` are multiplied by ``((s_a +
      s_b)/2)^2``. The third diagonal moment of the template is discarded.
    """
    s = [float(x) for x in factors]
    i = np.array(inertia, dtype=float).copy()
    if mass <= np.finfo(float).eps:
        return i * 0.0, "zero_mass"
    if opensim_numerically_equal(s[0], s[1]) and opensim_numerically_equal(s[1], s[2]):
        return i * (s[0] * s[0]), "uniform"
    if i[0, 0] <= i[1, 1]:
        axis = 0 if i[0, 0] <= i[2, 2] else 2
    elif i[1, 1] <= i[2, 2]:
        axis = 1
    else:
        axis = 2
    term = 2.0 * i[axis, axis] / mass
    radius = math.sqrt(term) if term >= 0.0 else 0.0
    oa = 1 if axis == 0 else 0
    term = 12.0 * (i[oa, oa] - 0.25 * mass * radius * radius) / mass
    length = math.sqrt(term) if term >= 0.0 else 0.0
    length *= s[axis]
    others = [k for k in range(3) if k != axis]
    rad_sqr = radius * s[others[0]] * radius * s[others[1]]
    transverse = mass * ((length * length / 12.0) + 0.25 * rad_sqr)
    for k in range(3):
        i[k, k] = 0.5 * mass * rad_sqr if k == axis else transverse
    for a, b in ((0, 1), (0, 2), (1, 2)):
        f = ((s[a] + s[b]) / 2.0) ** 2
        i[a, b] *= f
        i[b, a] *= f
    return i, "opensim_cylinder"


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(t) for t in (text or "").split()], dtype=float)


def _fmt(values: Iterable[float]) -> str:
    return " ".join(repr(float(v)) for v in values)


def _socket_body(path_text: str | None) -> str:
    p = (path_text or "").strip()
    if p in ("/ground", "ground", "../ground"):
        return "ground"
    parts = [x for x in p.split("/") if x and x != ".."]
    if len(parts) == 2 and parts[0] == "bodyset":
        return parts[1]
    if len(parts) == 1:
        return parts[0]
    raise ScalingError(f"unsupported frame path {p!r} (only bodies and ground are supported)")


_TRANSLATION_FUNCTIONS = ("LinearFunction", "Constant", "SimmSpline", "MultiplierFunction",
                          "PiecewiseLinearFunction", "NaturalCubicSpline", "GCVSpline", "PolynomialFunction")


def _side(body: str) -> str | None:
    if body.endswith("_r"):
        return "r"
    if body.endswith("_l"):
        return "l"
    return None


def _segment_ids(path: pathlib.Path = NAME_MAPPING_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    return {s["model_body"]: s["id"] for s in d.get("segments", [])}


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------


def template_body_names(template_path: str | pathlib.Path = TEMPLATE_PATH) -> list[str]:
    root = ET.fromstring(pathlib.Path(template_path).read_bytes())
    return [b.get("name") or "" for b in root.find("Model/BodySet/objects") or []]


def _check_factor_coverage(bodies: list[str], scale_set: ScaleFactorSet) -> dict[str, SegmentScaleFactors]:
    fac = scale_set.as_dict()
    missing = sorted(set(bodies) - set(fac))
    unknown = sorted(set(fac) - set(bodies))
    if missing:
        raise ScalingError(f"scale factors missing for bodies {missing} (no implicit default)")
    if unknown:
        raise ScalingError(f"scale factors given for unknown bodies {unknown}")
    declared = {stem for stem, _ in scale_set.declared_asymmetries}
    stems = {b[:-2] for b in bodies if _side(b)}
    bad = sorted(declared - stems)
    if bad:
        raise ScalingError(f"declared asymmetries for unknown pairs {bad}")
    for stem in sorted(stems):
        r, l = f"{stem}_r", f"{stem}_l"
        if r in fac and l in fac and fac[r].factors != fac[l].factors and stem not in declared:
            raise AsymmetryError(
                f"{r} {fac[r].factors} and {l} {fac[l].factors} differ; declare the asymmetry with a reason"
            )
    return fac


def scale_model(
    anthropometry: SubjectAnthropometry,
    scale_set: ScaleFactorSet,
    template_path: str | pathlib.Path = TEMPLATE_PATH,
    expected_sha256: str | None = TEMPLATE_SHA256,
    inertia_rule: str = "affine",
) -> ScaledModel:
    """Scale the approved template to a subject (spec Sections 33.1 and 36).

    ``inertia_rule`` is ``"affine"`` (approved, spec Section 36) or
    ``"opensim"`` (OpenSim 4.6's cylinder rule; for cross-checks against
    OpenSim-scaled models only). The two agree when a body's factors are equal.

    ``anthropometry.body_mass_kg`` is ``m_subject``; ``anthropometry.height_m``
    (stature) is required and recorded in the report. ``scale_set`` must give
    factors for every template body. The template file is verified against
    ``expected_sha256`` (pass ``None`` only for synthetic test templates).

    Raises :class:`ScalingError` if the inputs are incomplete or if any
    acceptance check fails; the failing checks are in the message.
    """
    if inertia_rule not in ("affine", "opensim"):
        raise ScalingError(f"inertia_rule must be 'affine' or 'opensim', got {inertia_rule!r}")
    if anthropometry.height_m is None:
        raise ScalingError("stature (height_m) is a required scaling input")
    tpath = pathlib.Path(template_path)
    raw = tpath.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ScalingError(f"template SHA-256 {sha} does not match the approved {expected_sha256}")
    root = ET.fromstring(raw)
    model = root.find("Model")
    if model is None:
        raise ScalingError("no <Model> element")
    out_root = copy.deepcopy(root)
    out_model = out_root.find("Model")
    assert out_model is not None
    body_elems = list(out_model.find("BodySet/objects") or [])
    bodies = [b.get("name") or "" for b in body_elems]
    if any(b.tag != "Body" for b in body_elems):
        raise ScalingError("only <Body> elements are supported in the BodySet")
    fac = _check_factor_coverage(bodies, scale_set)

    m_subject = anthropometry.body_mass_kg
    template_masses = {b.get("name"): float(b.findtext("mass") or "nan") for b in body_elems}
    m_template = math.fsum(template_masses.values())
    if not all(m > 0.0 for m in template_masses.values()):
        raise ScalingError("every template body must have a positive mass")
    mass_factor = m_subject / m_template
    ids = _segment_ids()

    segments: dict[str, ScaledSegment] = {}
    for b in body_elems:
        name = b.get("name") or ""
        s = np.array(fac[name].factors)
        m_t = template_masses[name]
        com_t = _floats(b.findtext("mass_center"))
        ixx, iyy, izz, ixy, ixz, iyz = _floats(b.findtext("inertia"))
        i_t = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        if inertia_rule == "opensim":
            i_geom, rule = opensim_scale_inertia(i_t, m_t, s)
        elif fac[name].is_uniform:
            i_geom, rule = i_t * (s[0] * s[0]), "uniform"
        else:
            i_geom, rule = affine_stretch_inertia(i_t, s), "affine"
        mass = m_t * mass_factor
        inertia = i_geom * mass_factor
        com = com_t * s
        _set_text(b, "mass", repr(mass))
        _set_text(b, "mass_center", _fmt(com))
        _set_text(b, "inertia", _fmt(_inertia6(inertia)))
        segments[name] = ScaledSegment(
            body=name,
            segment_id=ids.get(name),
            side=_side(name),
            mass_kg=float(mass),
            com_m=_ro(com),
            inertia_kg_m2=_ro(inertia),
            template_mass_kg=m_t,
            template_com_m=_ro(com_t),
            template_inertia_kg_m2=_ro(i_t),
            geometry_factors=fac[name].factors,
            factor_source=fac[name].source,
            factor_description=fac[name].description,
            inertia_rule=rule,
            frame=f"B_{name}: about the COM, components in the {name} body frame",
        )

    frames: dict[str, dict[str, tuple[str, np.ndarray]]] = {}
    multipliers: dict[str, dict[str, float]] = {}
    for joint in out_model.find("JointSet/objects") or []:
        jname = joint.get("name") or ""
        frames[jname] = {}
        for pof in joint.find("frames") or []:
            if pof.tag != "PhysicalOffsetFrame":
                raise ScalingError(f"{jname}: unsupported joint frame {pof.tag}")
            parent = _socket_body(pof.findtext("socket_parent"))
            t = _floats(pof.findtext("translation"))
            if parent != "ground":
                t = t * np.array(fac[parent].factors)
                _set_text(pof, "translation", _fmt(t))
            frames[jname][pof.get("name") or ""] = (parent, _ro(t))
        st = joint.find("SpatialTransform")
        if st is None:
            continue
        if joint.tag != "CustomJoint":
            raise ScalingError(f"{jname}: SpatialTransform outside a CustomJoint")
        pframe_name = (joint.findtext("socket_parent_frame") or "").strip()
        pframe = next((f for f in joint.find("frames") or [] if f.get("name") == pframe_name), None)
        if pframe is None:
            raise ScalingError(f"{jname}: parent frame {pframe_name!r} not found among the joint frames")
        parent_body = _socket_body(pframe.findtext("socket_parent"))
        if parent_body == "ground":
            continue
        sp = np.array(fac[parent_body].factors)
        multipliers[jname] = {}
        for ta in list(st)[3:6]:
            fn = next((c for c in ta if c.tag in _TRANSLATION_FUNCTIONS), None)
            if fn is None:
                continue
            axis = _floats(ta.findtext("axis"))
            k = float(axis @ sp / np.linalg.norm(axis))
            if fn.tag == "MultiplierFunction":
                k *= float(fn.findtext("scale") or "nan")
                _set_text(fn, "scale", repr(k))
            else:
                idx = list(ta).index(fn)
                ta.remove(fn)
                mf = ET.Element("MultiplierFunction", {"name": fn.get("name") or "function"})
                inner = ET.SubElement(mf, "function")
                inner.append(fn)
                ET.SubElement(mf, "scale").text = repr(k)
                ta.insert(idx, mf)
            multipliers[jname][ta.get("name") or ""] = k

    markers: dict[str, tuple[str, np.ndarray]] = {}
    for mk in out_model.find("MarkerSet/objects") or []:
        parent = _socket_body(mk.findtext("socket_parent_frame"))
        loc = _floats(mk.findtext("location"))
        if parent != "ground":
            loc = loc * np.array(fac[parent].factors)
            _set_text(mk, "location", _fmt(loc))
        markers[mk.get("name") or ""] = (parent, _ro(loc))

    out_model.set("name", f"{model.get('name')}_scaled_{anthropometry.subject_id}")
    xml = ET.tostring(out_root, encoding="UTF-8", xml_declaration=True)
    provisional = ScaledModel(
        anthropometry=anthropometry,
        scale_set=scale_set,
        template_path=str(tpath),
        template_sha256=sha,
        template_total_mass_kg=m_template,
        segments=segments,
        joint_frame_translations_m=frames,
        marker_locations_m=markers,
        translation_multipliers=multipliers,
        checks=(),
        osim_xml=xml,
        inertia_rule=inertia_rule,
    )
    checks = acceptance_checks(provisional)
    result = dataclasses.replace(provisional, checks=checks)
    failed = [c for c in checks if not c.passed]
    if failed:
        raise ScalingError("scaled model failed acceptance checks: " + "; ".join(f"{c.name}: {c.detail}" for c in failed))
    return result


def _set_text(elem: ET.Element, tag: str, text: str) -> None:
    child = elem.find(tag)
    if child is None:
        raise ScalingError(f"<{elem.tag} name={elem.get('name')!r}> has no <{tag}>")
    child.text = text


# ---------------------------------------------------------------------------
# Acceptance checks (spec Section 33.1, S5)
# ---------------------------------------------------------------------------


def inertia_checks(name: str, inertia: np.ndarray) -> list[CheckResult]:
    """Symmetry, positive definiteness and the triangle inequality of one tensor."""
    i = np.asarray(inertia, dtype=float)
    scale = float(np.max(np.abs(i))) or 1.0
    asym = float(np.max(np.abs(i - i.T))) / scale
    ev = np.linalg.eigvalsh(0.5 * (i + i.T))
    pd_margin = float(ev[0] / ev[-1]) if ev[-1] > 0 else -math.inf
    tri = max(float(ev[k] - (ev[(k + 1) % 3] + ev[(k + 2) % 3])) for k in range(3)) / float(ev[-1])
    return [
        CheckResult(f"inertia_symmetric[{name}]", asym <= INERTIA_SYMMETRY_RTOL, asym, INERTIA_SYMMETRY_RTOL,
                    "max|I - I^T| / max|I|"),
        CheckResult(f"inertia_positive_definite[{name}]", pd_margin > INERTIA_PD_RTOL, pd_margin, INERTIA_PD_RTOL,
                    "min/max principal moment"),
        CheckResult(f"inertia_triangle[{name}]", tri <= TRIANGLE_RTOL, tri, TRIANGLE_RTOL,
                    "max_a (I_a - I_b - I_c) / I_max over principal moments"),
    ]


def _mirror(v: np.ndarray) -> np.ndarray:
    return np.asarray(v) * np.array([1.0, 1.0, -1.0])


def _mirror_inertia(i: np.ndarray) -> np.ndarray:
    m = np.diag([1.0, 1.0, -1.0])
    return m @ np.asarray(i) @ m


def acceptance_checks(model: ScaledModel) -> tuple[CheckResult, ...]:
    """The S5 checks: mass sum, inertia validity, left/right mirror symmetry."""
    out: list[CheckResult] = []
    m_s = model.anthropometry.body_mass_kg
    rel = abs(model.mass_residual_kg) / m_s
    out.append(CheckResult("mass_sum", rel <= MASS_SUM_RTOL, rel, MASS_SUM_RTOL,
                           f"|sum m_i - m_subject| / m_subject; sum = {model.total_mass_kg!r} kg"))
    for name, s in model.segments.items():
        out.extend(inertia_checks(name, s.inertia_kg_m2))
    declared = {stem for stem, _ in model.scale_set.declared_asymmetries}
    for name, s in model.segments.items():
        if s.side != "r":
            continue
        stem = name[:-2]
        other = model.segments.get(f"{stem}_l")
        if other is None or stem in declared:
            continue
        err = max(
            abs(s.mass_kg - other.mass_kg),
            float(np.max(np.abs(_mirror(s.com_m) - other.com_m))),
            float(np.max(np.abs(_mirror_inertia(s.inertia_kg_m2) - other.inertia_kg_m2))),
        )
        out.append(CheckResult(f"mirror_segment[{stem}]", err <= MIRROR_ATOL_M, err, MIRROR_ATOL_M,
                               "max |mass, COM, inertia (z-mirrored) right - left|"))
    for jname, fr in model.joint_frame_translations_m.items():
        stem = jname[:-2]
        other = model.joint_frame_translations_m.get(f"{stem}_l")
        if not jname.endswith("_r") or other is None or len(other) != len(fr):
            continue
        frames = list(fr.values()) + list(other.values())
        if any(_side(body) and body[:-2] in declared for body, _ in frames):
            continue
        err = max(float(np.max(np.abs(_mirror(a[1]) - b[1]))) for a, b in zip(fr.values(), other.values(), strict=True))
        out.append(CheckResult(f"mirror_joint_frames[{stem}]", err <= MIRROR_ATOL_M, err, MIRROR_ATOL_M,
                               "max |z-mirrored right - left| over the joint's offset-frame translations"))
    return tuple(out)


# ---------------------------------------------------------------------------
# Approved inertia rule for unequal factors (spec Section 36)
# ---------------------------------------------------------------------------


def affine_stretch_inertia(inertia: np.ndarray, factors: Iterable[float]) -> np.ndarray:
    """Inertia of the template body after an affine stretch ``x -> diag(s) x`` at unchanged mass.

    Approved in PR #50 review 6179447034 (spec Section 36) and used by
    :func:`scale_model`. With the second-moment tensor ``J = tr(I)/2 * 1 - I``
    about the COM, a stretch gives ``J' = S J S`` and ``I' = tr(J') 1 - J'``.
    It is exact for the template's mass distribution stretched by ``S``,
    continuous in ``s``, equal to OpenSim's rule for equal factors, and it
    preserves positive (semi-)definiteness and the triangle inequality.
    """
    i = np.asarray(inertia, dtype=float)
    s = np.diag([float(x) for x in factors])
    j = 0.5 * np.trace(i) * np.eye(3) - i
    jp = s @ j @ s
    return np.trace(jp) * np.eye(3) - jp
