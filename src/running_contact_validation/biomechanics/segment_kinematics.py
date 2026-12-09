"""Full-body segment kinematics, human-only COM and shape angular momentum (BIO-05).

This module evaluates the approved 22-body full-body model (spec Section 33:
the Stingel sagittal configuration; Section 33.1: the Rajagopal 2016 generic
template scaled by BIO-02) at a configuration ``q`` and coordinate rates
``qdot``, and returns

* every body's full 3D pose ``(R_LB, p_LB)``, its COM position ``r_i``, COM
  velocity ``v_i`` and angular velocity ``omega_i`` in the lab frame ``L``;
* the analytic translational (COM) and angular Jacobians ``J_v,i`` and
  ``J_omega,i`` with respect to the independent coordinates, so that
  ``v_i = J_v,i qdot`` and ``omega_i = J_omega,i qdot``;
* the human-only total mass, COM, COM velocity, composite inertia tensor
  ``I_C`` about the COM, central angular momentum ``H_C`` (full 3D vector),
  ``I_eff = e_z^T I_C e_z`` and the shape angular momentum ``h`` (full 3D
  vector and its ``z`` component), with segment-level contributions.

Frames, units and signs
-----------------------
``L`` is the project lab frame, identical to the OpenSim model ground ``O``:
``x`` forward, ``y`` up, ``z`` to the runner's right (spec Section 3,
``data/models/stingel2026/name_mapping.json``). CCW-positive sagittal
rotation (seen from the runner's right) is rotation about ``+z``. Lengths m,
angles rad, masses kg, inertias kg m^2, momenta kg m/s and kg m^2/s.
``R_LB`` maps body-frame components to ``L``. Body ``i``'s COM ``c_i^B`` is
in its body frame ``B_i`` and its inertia ``I_i^B`` is about that COM with
components in ``B_i`` (BIO-02 conventions, unchanged); ``I_i^L = R_LB I_i^B
R_LB^T``.

Kinematics
----------
The model tree is evaluated with its **actual 3D joint transforms**: the
oblique walker-knee, ankle, MTP and elbow axes, the knee/patella
``SimmSpline`` functions and the ``CoordinateCouplerConstraint`` dependent
coordinates (``knee_angle_*_beta``) are evaluated from the model file, never
prescribed and never planarized (Section 33 "Joint definitions"). Coordinates
held fixed by the approved configuration (Section 33.1, ``SECTION_33_
CONFIGURATION``: the out-of-plane pelvis/lumbar coordinates, hip
adduction/rotation, subtalar, arm adduction/rotation, ``pro_sup`` = 1.48353
rad, wrist) are not inputs; their bodies (e.g. radius and hand, held at their
configuration pose) are still evaluated and counted exactly once.

Velocities come from analytic Jacobians propagated down the tree: each
joint's mobilizer contributes ``R_F omega_FM`` (angular) and ``R_F dp_FM``
(translational) per coordinate, with the transform-axis function derivatives
(``LinearFunction``, ``Constant``, ``SimmSpline``, ``MultiplierFunction``) and
the coupler slopes evaluated analytically; offsets are carried by the rigid
transport ``dp = omega x r``. No finite differences are used in production.

Inertial quantities (human body only; no shoe mass anywhere)
------------------------------------------------------------
With ``rho_i = r_i - r_C`` and ``rho_dot_i = v_i - v_C``::

    H_C = sum_i [rho_i x m_i rho_dot_i + I_i^L omega_i]
    I_C = sum_i [I_i^L + m_i ((rho_i . rho_i) 1 - rho_i rho_i^T)]
    I_eff = e_z^T I_C e_z

**Shape-only velocities.** ``qdot_shape`` equals ``qdot`` with the global
pelvis rotation rate ``phi_dot`` (``pelvis_tilt``, project id ``root.phi``)
set to zero; all internal coordinate rates are retained and the fixed
out-of-plane coordinates keep their approved values (their rates are zero by
construction). The root translation rates (``pelvis_tx``, ``pelvis_ty``) are
retained too; they move every body uniformly, so they cancel identically in
``rho_dot_shape`` and do not affect ``h`` (tested). Then
``v_i^shape = J_v,i qdot_shape``, ``omega_i^shape = J_omega,i qdot_shape``,
``rho_dot_i^shape = v_i^shape - v_C^shape`` and::

    h = sum_i [rho_i x m_i rho_dot_i^shape + I_i^L omega_i^shape]

In the approved model ``pelvis_tilt`` is the first rotation of the
``ground_pelvis`` joint, about ground ``z`` (checked when the model is
loaded), so a unit ``phi_dot`` rotates the whole body rigidly about an axis
parallel to ``e_z`` and contributes exactly ``I_C e_z phi_dot`` to ``H_C``.
Hence ``H_C = I_C e_z phi_dot + h`` as full vectors and the sagittal
decomposition ``H_C,z = I_eff phi_dot + h_z`` of spec Section 4 holds
exactly. ``H_C,x`` and ``H_C,y`` are generally non-zero (oblique axes,
off-diagonal inertia) and are exposed as diagnostics only (D01). ``I_eff`` and
``h`` are computed **directly** from the segment sums above; the residual
``H_C,z - I_eff phi_dot`` is kept only as an independent verification oracle
(:func:`residual_angular_momentum_oracle`), never as the definition of ``h``.

Coupling outputs. :class:`HumanBodyState` also gives the COM Jacobian
``J_C``, the centroidal momentum matrix ``A`` (``H_C = A qdot``) and
COM-relative station kinematics; :meth:`SegmentKinematicModel.state_from_com`
evaluates from the global state ``(x_C, y_C, v_x, v_y, phi, phi_dot)`` and
``theta``, recovering ``pelvis_tx``/``pelvis_ty`` exactly (spec Sections 4, 33).

Ownership. Subject-specific masses, COMs and inertias come from BIO-02
(:class:`~.scaling.ScaledModel`) and are consumed unchanged; this module never
rescales them. Force, moment, COP or force-derived data are not inputs.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from running_contact_validation.biomechanics.inverse_kinematics import (
    SECTION_33_CONFIGURATION,
)
from running_contact_validation.biomechanics.osim_kinematics import (
    OsimKinematics,
    UnsupportedModelFeature,
    _Joint,
    _rot,
)
from running_contact_validation.biomechanics.scaling import (
    NAME_MAPPING_PATH,
    CheckResult,
    inertia_checks,
)

__all__ = [
    "APPROVED_FIXED_COORDINATES",
    "LAB_FRAME",
    "ROOT_ROTATION",
    "HumanBodyState",
    "HumanBodyTrajectory",
    "HumanInertialSet",
    "InertialQuantities",
    "SegmentInertia",
    "SegmentKinematicModel",
    "SegmentKinematicState",
    "SegmentKinematicsError",
    "human_inertial_quantities",
    "residual_angular_momentum_oracle",
]

LAB_FRAME = "L (= OpenSim ground O): x forward, y up, z to the runner's right; SI units"
ROOT_ROTATION = "pelvis_tilt"
ROOT_TRANSLATIONS = ("pelvis_tx", "pelvis_ty")
#: Approved fixed (non-input) coordinate values, spec Section 33.1.
APPROVED_FIXED_COORDINATES: Mapping[str, float] = dict(SECTION_33_CONFIGURATION)
#: Tolerance on the root-rotation axis check (unit-vector components).
ROOT_AXIS_ATOL = 1e-12

E_Z = np.array([0.0, 0.0, 1.0])


class SegmentKinematicsError(ValueError):
    """Invalid model, inertial data or coordinate input for BIO-05."""


def _ro(a: Any) -> np.ndarray:
    arr = np.array(a, dtype=float)
    arr.setflags(write=False)
    return arr


def _project_ids() -> tuple[dict[str, str], dict[str, str]]:
    if not NAME_MAPPING_PATH.exists():
        return {}, {}
    d = json.loads(NAME_MAPPING_PATH.read_text())
    return ({s["model_body"]: s["id"] for s in d.get("segments", [])},
            {c["model_coordinate"]: c["id"] for c in d.get("coordinates", [])})


# ---------------------------------------------------------------------------
# Inertial data (BIO-02 is the sole authority)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SegmentInertia:
    """Inertial properties of one body, exactly as supplied (never rescaled here).

    * ``mass_kg``: kg.
    * ``com_B_m``: (3,) COM in the body frame ``B_<body>``, m.
    * ``inertia_B_kg_m2``: (3, 3) about the COM, components in ``B_<body>``, kg m^2.
    """

    body: str
    segment_id: str | None
    mass_kg: float
    com_B_m: np.ndarray
    inertia_B_kg_m2: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "com_B_m", _ro(self.com_B_m))
        object.__setattr__(self, "inertia_B_kg_m2", _ro(self.inertia_B_kg_m2))
        if self.com_B_m.shape != (3,) or self.inertia_B_kg_m2.shape != (3, 3):
            raise SegmentKinematicsError(f"{self.body}: COM must be (3,) and inertia (3, 3)")
        if not (math.isfinite(self.mass_kg) and self.mass_kg > 0.0):
            raise SegmentKinematicsError(f"{self.body}: mass must be finite and > 0")


@dataclasses.dataclass(frozen=True)
class HumanInertialSet:
    """Human-body-only inertial data of every model body (no shoe, no extra masses).

    ``source`` records the provenance: ``"bio02_scaled_model"`` for a BIO-02
    :class:`~.scaling.ScaledModel` (the production source of subject-specific
    values) or ``"osim_file"`` for the bodies of an ``.osim`` file read
    verbatim (template/reference models and synthetic verification models).
    """

    segments: tuple[SegmentInertia, ...]
    source: str
    description: str = ""

    def __post_init__(self) -> None:
        names = [s.body for s in self.segments]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise SegmentKinematicsError(f"bodies listed more than once: {dup}")

    @property
    def bodies(self) -> tuple[str, ...]:
        return tuple(s.body for s in self.segments)

    @property
    def total_mass_kg(self) -> float:
        return float(math.fsum(s.mass_kg for s in self.segments))

    def segment(self, body: str) -> SegmentInertia:
        for s in self.segments:
            if s.body == body:
                return s
        raise KeyError(body)

    def checks(self) -> tuple[CheckResult, ...]:
        """Symmetry, positive definiteness and triangle inequality of every ``I_i^B``."""
        return tuple(c for s in self.segments for c in inertia_checks(s.body, s.inertia_B_kg_m2))

    @classmethod
    def from_scaled_model(cls, scaled: Any) -> HumanInertialSet:
        """Consume a BIO-02 :class:`~.scaling.ScaledModel` unchanged."""
        segs = getattr(scaled, "segments", None)
        if not isinstance(segs, Mapping):
            raise SegmentKinematicsError("expected a BIO-02 ScaledModel")
        out = tuple(SegmentInertia(s.body, s.segment_id, float(s.mass_kg), s.com_m, s.inertia_kg_m2)
                    for s in segs.values())
        a = scaled.anthropometry
        return cls(out, "bio02_scaled_model",
                   f"BIO-02 scaled template ({scaled.inertia_rule} inertia rule), subject mass "
                   f"{a.body_mass_kg} kg ({a.mass_source})")

    @classmethod
    def from_osim(cls, xml: bytes, description: str = "") -> HumanInertialSet:
        """Bodies of an ``.osim`` file, verbatim (mass, ``mass_center``, ``inertia``)."""
        root = ET.fromstring(xml)
        ids, _ = _project_ids()
        out = []
        for b in root.find("Model/BodySet/objects") or []:
            if b.tag != "Body":
                raise UnsupportedModelFeature(b.tag)
            name = b.get("name") or ""
            ixx, iyy, izz, ixy, ixz, iyz = (float(t) for t in (b.findtext("inertia") or "").split())
            inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            com = np.array([float(t) for t in (b.findtext("mass_center") or "").split()])
            out.append(SegmentInertia(name, ids.get(name), float(b.findtext("mass") or "nan"), com, inertia))
        return cls(tuple(out), "osim_file", description)


# ---------------------------------------------------------------------------
# Model-independent inertial mechanics
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class InertialQuantities:
    """Human-only composite quantities in ``L`` (see the module docstring).

    Segment arrays have leading dimension ``n_bodies`` in the order of the
    inputs. ``*_orbital`` is ``rho_i x m_i rho_dot_i`` and ``*_spin`` is
    ``I_i^L omega_i``; ``h_*`` use the shape-only velocities.
    """

    total_mass_kg: float
    com_m: np.ndarray
    com_velocity_m_s: np.ndarray
    linear_momentum_kg_m_s: np.ndarray
    angular_momentum_kg_m2_s: np.ndarray  # H_C, full 3D vector
    composite_inertia_kg_m2: np.ndarray  # I_C about the COM, components in L
    effective_inertia_kg_m2: float  # I_eff = e_z^T I_C e_z
    shape_momentum_kg_m2_s: np.ndarray  # h, full 3D vector
    rho_m: np.ndarray
    rho_dot_m_s: np.ndarray
    rho_dot_shape_m_s: np.ndarray
    inertia_L_kg_m2: np.ndarray  # (n, 3, 3)
    segment_orbital_momentum: np.ndarray
    segment_spin_momentum: np.ndarray
    segment_shape_orbital_momentum: np.ndarray
    segment_shape_spin_momentum: np.ndarray
    segment_composite_inertia: np.ndarray  # (n, 3, 3) contribution to I_C

    @property
    def shape_momentum_z(self) -> float:
        return float(self.shape_momentum_kg_m2_s[2])

    @property
    def angular_momentum_z(self) -> float:
        return float(self.angular_momentum_kg_m2_s[2])


def human_inertial_quantities(
    masses: Sequence[float] | np.ndarray,
    inertia_B: np.ndarray,
    R_LB: np.ndarray,
    r_com: np.ndarray,
    v_com: np.ndarray,
    omega: np.ndarray,
    v_com_shape: np.ndarray | None = None,
    omega_shape: np.ndarray | None = None,
) -> InertialQuantities:
    """Direct segmental COM, ``H_C``, ``I_C``, ``I_eff`` and ``h`` (model independent).

    ``masses`` (n,) kg; ``inertia_B`` (n, 3, 3) about each COM in its body
    frame; ``R_LB`` (n, 3, 3); ``r_com``, ``v_com``, ``omega`` (n, 3) in ``L``.
    ``v_com_shape``/``omega_shape`` are the shape-only velocities (default:
    the full velocities, i.e. ``h = H_C``).
    """
    m = np.asarray(masses, dtype=float)
    ib = np.asarray(inertia_B, dtype=float)
    R = np.asarray(R_LB, dtype=float)
    r = np.asarray(r_com, dtype=float)
    v = np.asarray(v_com, dtype=float)
    w = np.asarray(omega, dtype=float)
    vs = v if v_com_shape is None else np.asarray(v_com_shape, dtype=float)
    ws = w if omega_shape is None else np.asarray(omega_shape, dtype=float)
    n = m.shape[0]
    for name, a, shp in (("inertia_B", ib, (n, 3, 3)), ("R_LB", R, (n, 3, 3)), ("r_com", r, (n, 3)),
                         ("v_com", v, (n, 3)), ("omega", w, (n, 3)), ("v_com_shape", vs, (n, 3)),
                         ("omega_shape", ws, (n, 3))):
        if a.shape != shp:
            raise SegmentKinematicsError(f"{name} must have shape {shp}; got {a.shape}")
    if np.any(~(m > 0)):
        raise SegmentKinematicsError("every mass must be > 0")
    m_tot = float(math.fsum(m))
    r_c = m @ r / m_tot
    v_c = m @ v / m_tot
    v_cs = m @ vs / m_tot
    rho = r - r_c
    rho_dot = v - v_c
    rho_dot_s = vs - v_cs
    i_l = np.einsum("nij,njk,nlk->nil", R, ib, R)
    orb = m[:, None] * np.cross(rho, rho_dot)
    spin = np.einsum("nij,nj->ni", i_l, w)
    orb_s = m[:, None] * np.cross(rho, rho_dot_s)
    spin_s = np.einsum("nij,nj->ni", i_l, ws)
    eye = np.eye(3)
    par = m[:, None, None] * (np.einsum("ni,ni->n", rho, rho)[:, None, None] * eye
                              - np.einsum("ni,nj->nij", rho, rho))
    seg_ic = i_l + par
    i_c = seg_ic.sum(axis=0)
    i_c = 0.5 * (i_c + i_c.T)
    return InertialQuantities(
        total_mass_kg=m_tot,
        com_m=_ro(r_c),
        com_velocity_m_s=_ro(v_c),
        linear_momentum_kg_m_s=_ro(m_tot * v_c),
        angular_momentum_kg_m2_s=_ro((orb + spin).sum(axis=0)),
        composite_inertia_kg_m2=_ro(i_c),
        effective_inertia_kg_m2=float(E_Z @ i_c @ E_Z),
        shape_momentum_kg_m2_s=_ro((orb_s + spin_s).sum(axis=0)),
        rho_m=_ro(rho),
        rho_dot_m_s=_ro(rho_dot),
        rho_dot_shape_m_s=_ro(rho_dot_s),
        inertia_L_kg_m2=_ro(i_l),
        segment_orbital_momentum=_ro(orb),
        segment_spin_momentum=_ro(spin),
        segment_shape_orbital_momentum=_ro(orb_s),
        segment_shape_spin_momentum=_ro(spin_s),
        segment_composite_inertia=_ro(seg_ic),
    )


# ---------------------------------------------------------------------------
# Kinematic state
# ---------------------------------------------------------------------------


def _cross_cols(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Column-wise ``w[:, k] x x`` for a (3, n) array ``w``."""
    return np.cross(w.T, x).T


@dataclasses.dataclass(frozen=True)
class SegmentKinematicState:
    """All body kinematics at one configuration, in ``L`` (model-independent record).

    Arrays are indexed ``[body, ...]`` in the order of ``bodies``; Jacobians
    are ``(n_bodies, 3, n_coordinates)`` in the order of ``coordinates``
    (m/rad or m/m for ``J_v``; rad/rad or rad/m for ``J_omega``).
    """

    coordinates: tuple[str, ...]
    coordinate_ids: tuple[str | None, ...]
    q: np.ndarray
    qdot: np.ndarray
    complete_coordinates: Mapping[str, float]
    bodies: tuple[str, ...]
    segment_ids: tuple[str | None, ...]
    R_LB: np.ndarray
    p_LB_m: np.ndarray  # body-frame origins
    com_m: np.ndarray
    com_velocity_m_s: np.ndarray
    omega_rad_s: np.ndarray
    J_v: np.ndarray
    J_omega: np.ndarray
    J_origin: np.ndarray  # translational Jacobian of the body-frame origins
    frame: str = LAB_FRAME

    def index(self, body: str) -> int:
        return self.bodies.index(body)

    def station(self, body: str, location_B_m: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position (3,), velocity (3,) and Jacobian (3, n_q) of a body-fixed point."""
        i = self.index(body)
        s = self.R_LB[i] @ np.asarray(location_B_m, dtype=float)
        jac = self.J_origin[i] + _cross_cols(self.J_omega[i], s)
        return self.p_LB_m[i] + s, jac @ self.qdot, jac


@dataclasses.dataclass(frozen=True)
class HumanBodyState:
    """Kinematics plus human-only inertial quantities at one configuration.

    ``phi_dot_rad_s`` is the global pelvis rotation rate. ``root_momentum_per_
    rate`` is the Jacobian-based ``H_C`` per unit ``phi_dot`` (all other rates
    zero); it equals ``I_C e_z`` for the approved root joint and is kept as a
    consistency diagnostic. ``com_jacobian`` ``(3, n_q)`` is ``J_C = sum_i m_i
    J_v,i / M`` (``v_C = J_C qdot``). ``centroidal_momentum_matrix`` ``(3,
    n_q)`` is ``A = sum_i [I_i^L J_omega,i + m_i [rho_i]_x (J_v,i - J_C)]``, so
    ``H_C = A qdot``, ``h = A qdot_shape`` and ``A[:, phi] = I_C e_z``; it is
    provided for later solver coupling (BIO-07). All quantities are human-body
    only.
    """

    kinematics: SegmentKinematicState
    inertia: HumanInertialSet
    quantities: InertialQuantities
    phi_dot_rad_s: float
    root_momentum_per_rate: np.ndarray
    com_jacobian: np.ndarray
    centroidal_momentum_matrix: np.ndarray
    human_only: bool = True

    @property
    def effective_inertia_kg_m2(self) -> float:
        return self.quantities.effective_inertia_kg_m2

    @property
    def shape_momentum_z(self) -> float:
        return self.quantities.shape_momentum_z

    @property
    def angular_momentum_kg_m2_s(self) -> np.ndarray:
        return self.quantities.angular_momentum_kg_m2_s

    def station_relative_to_com(self, body: str, location_B_m: Sequence[float]
                                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """COM-relative position, velocity and Jacobian ``(3, n_q)`` of a body-fixed point.

        ``x - r_C``, ``v - v_C`` and ``J - J_C`` (human-only COM); this is the
        COM-relative transform recomputed from ``theta`` and ``phi`` (spec Section 4).
        """
        x, v, jac = self.kinematics.station(body, location_B_m)
        q = self.quantities
        return x - q.com_m, v - q.com_velocity_m_s, jac - self.com_jacobian

    @property
    def decomposition_residual_z(self) -> float:
        """``H_C,z - (I_eff phi_dot + h_z)``; zero to round-off for the approved root joint."""
        q = self.quantities
        return q.angular_momentum_z - (q.effective_inertia_kg_m2 * self.phi_dot_rad_s + q.shape_momentum_z)

    def segment_table(self) -> list[dict[str, Any]]:
        """Segment-level bookkeeping (frames and units in the keys), JSON-ready."""
        k, q = self.kinematics, self.quantities
        rows = []
        for i, b in enumerate(k.bodies):
            s = self.inertia.segment(b)
            rows.append({
                "body": b, "segment_id": k.segment_ids[i], "mass_kg": s.mass_kg,
                "com_B_m": s.com_B_m.tolist(), "inertia_B_kg_m2": s.inertia_B_kg_m2.tolist(),
                "com_L_m": k.com_m[i].tolist(), "com_velocity_L_m_s": k.com_velocity_m_s[i].tolist(),
                "omega_L_rad_s": k.omega_rad_s[i].tolist(), "inertia_L_kg_m2": q.inertia_L_kg_m2[i].tolist(),
                "orbital_momentum_L_kg_m2_s": q.segment_orbital_momentum[i].tolist(),
                "spin_momentum_L_kg_m2_s": q.segment_spin_momentum[i].tolist(),
                "shape_momentum_L_kg_m2_s": (q.segment_shape_orbital_momentum[i]
                                             + q.segment_shape_spin_momentum[i]).tolist(),
                "I_eff_contribution_kg_m2": float(E_Z @ q.segment_composite_inertia[i] @ E_Z),
            })
        return rows


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def _check_same_inertia(typed: HumanInertialSet, from_xml: HumanInertialSet) -> None:
    """A BIO-02 ScaledModel's typed segments must equal the bodies of its own ``.osim``."""
    if sorted(typed.bodies) != sorted(from_xml.bodies):
        raise SegmentKinematicsError("ScaledModel segments differ from the bodies of its .osim")
    for s in typed.segments:
        x = from_xml.segment(s.body)
        if not (math.isclose(s.mass_kg, x.mass_kg, rel_tol=1e-15, abs_tol=0.0)
                and np.allclose(s.com_B_m, x.com_B_m, rtol=1e-15, atol=1e-18)
                and np.allclose(s.inertia_B_kg_m2, x.inertia_B_kg_m2, rtol=1e-15, atol=1e-20)):
            raise SegmentKinematicsError(f"body {s.body!r}: ScaledModel inertial data differ from its .osim")


def _model_xml(model: Any) -> bytes:
    if isinstance(model, bytes):
        return model
    if isinstance(model, (str, pathlib.Path)):
        return pathlib.Path(model).read_bytes()
    xml = getattr(model, "osim_xml", None)
    if isinstance(xml, bytes):
        return xml
    raise SegmentKinematicsError("model must be .osim bytes, a path, or a BIO-02 ScaledModel")


class SegmentKinematicModel:
    """Analytic full-body kinematics and human-only inertial quantities.

    ``model`` is a BIO-02 :class:`~.scaling.ScaledModel` (production: its
    scaled ``.osim`` and its typed segment inertias), or ``.osim`` bytes/path.
    ``inertia`` defaults to the ScaledModel's segments, or to the file's
    bodies for a plain ``.osim``. ``fixed_coordinates`` are held at the given
    values and are not inputs (default: the approved Section 33.1
    configuration); every other independent coordinate is an input.
    """

    def __init__(
        self,
        model: Any,
        inertia: HumanInertialSet | None = None,
        fixed_coordinates: Mapping[str, float] | None = None,
        root_rotation: str = ROOT_ROTATION,
    ) -> None:
        xml = _model_xml(model)
        self.kinematics = OsimKinematics(xml)
        kin = self.kinematics
        if inertia is None:
            if hasattr(model, "segments"):
                inertia = HumanInertialSet.from_scaled_model(model)
                _check_same_inertia(inertia, HumanInertialSet.from_osim(xml))
            else:
                inertia = HumanInertialSet.from_osim(xml)
        self.inertia = inertia
        self.bodies: tuple[str, ...] = tuple(jt.child.body for jt in kin.joints)
        if len(set(self.bodies)) != len(self.bodies):
            raise SegmentKinematicsError("a body is the child of more than one joint")
        missing = sorted(set(self.bodies) - set(inertia.bodies))
        extra = sorted(set(inertia.bodies) - set(self.bodies))
        if missing or extra:
            raise SegmentKinematicsError(
                f"inertial set must contain every model body exactly once and nothing else "
                f"(human-only; no shoe or extra masses): missing {missing}, extra {extra}")
        fixed = dict(APPROVED_FIXED_COORDINATES if fixed_coordinates is None else fixed_coordinates)
        indep = kin.independent_coordinates
        bad = sorted(set(fixed) - set(indep))
        if bad:
            raise SegmentKinematicsError(f"fixed coordinates {bad} are not independent model coordinates")
        self.fixed_coordinates: Mapping[str, float] = {k: float(v) for k, v in fixed.items()}
        self.coordinates: tuple[str, ...] = tuple(c for c in indep if c not in fixed)
        if root_rotation not in self.coordinates:
            raise SegmentKinematicsError(f"root rotation {root_rotation!r} is not an input coordinate")
        self.root_rotation = root_rotation
        self._check_root_rotation()
        seg_ids, coord_ids = _project_ids()
        self.segment_ids = tuple(seg_ids.get(b) for b in self.bodies)
        self.coordinate_ids = tuple(coord_ids.get(c) for c in self.coordinates)
        order = {b: i for i, b in enumerate(inertia.bodies)}
        segs = [inertia.segments[order[b]] for b in self.bodies]
        self.masses = np.array([s.mass_kg for s in segs])
        self.com_B = np.array([s.com_B_m for s in segs])
        self.inertia_B = np.array([s.inertia_B_kg_m2 for s in segs])
        self._index = {c: i for i, c in enumerate(self.coordinates)}

    # -- configuration --------------------------------------------------------

    @property
    def total_mass_kg(self) -> float:
        return self.inertia.total_mass_kg

    @property
    def ranges(self) -> dict[str, tuple[float, float]]:
        """Template coordinate ranges of the input coordinates (rad or m)."""
        return {c: self.kinematics.ranges[c] for c in self.coordinates}

    def _check_root_rotation(self) -> None:
        """``root_rotation`` must rigidly rotate the whole body about an axis parallel to ``e_z``."""
        kin = self.kinematics
        jt = next(j for j in kin.joints if self.root_rotation in j.coordinates)
        msg = f"root rotation {self.root_rotation!r} must be the first rotation of a ground joint about ground z"
        if jt.parent.body != "ground" or jt.kind != "CustomJoint":
            raise SegmentKinematicsError(msg)
        ax0 = jt.axes[0]
        if ax0.coordinate != self.root_rotation or ax0.function is None or ax0.derivative is None:
            raise SegmentKinematicsError(msg)
        a = jt.parent.rotation @ (ax0.axis / np.linalg.norm(ax0.axis))
        if not np.allclose(a, E_Z, rtol=0.0, atol=ROOT_AXIS_ATOL):
            raise SegmentKinematicsError(msg)
        if any(abs(ax0.derivative(v) - 1.0) > 1e-15 or abs(ax0.function(v) - v) > 1e-15 for v in (-1.0, 0.0, 2.0)):
            raise SegmentKinematicsError(f"{msg} with unit slope")
        users = [j.name for j in kin.joints for ax in j.axes if ax.coordinate == self.root_rotation]
        if users != [jt.name] or any(ind == self.root_rotation for ind, _ in kin.couplers.values()):
            raise SegmentKinematicsError(f"{self.root_rotation!r} must drive only the root rotation axis")

    def _vector(self, values: Mapping[str, float] | Sequence[float] | np.ndarray | None, what: str) -> np.ndarray:
        n = len(self.coordinates)
        if values is None:
            return np.zeros(n)
        if isinstance(values, Mapping):
            unknown = sorted(set(values) - set(self.coordinates))
            if unknown:
                dep = sorted(set(unknown) & set(self.kinematics.couplers))
                fixed = sorted(set(unknown) & set(self.fixed_coordinates))
                raise SegmentKinematicsError(
                    f"{what}: {unknown} are not input coordinates (dependent: {dep}; fixed: {fixed})")
            missing = sorted(set(self.coordinates) - set(values))
            if missing:
                raise SegmentKinematicsError(f"{what}: missing input coordinates {missing} (no implicit defaults)")
            return np.array([float(values[c]) for c in self.coordinates])
        arr = np.asarray(values, dtype=float)
        if arr.shape != (n,):
            raise SegmentKinematicsError(f"{what} must have shape ({n},) in the order of .coordinates")
        return arr

    def complete(self, q: Mapping[str, float] | Sequence[float] | np.ndarray) -> dict[str, float]:
        """Input coordinates + fixed values + dependent coordinates evaluated from the couplers."""
        qv = self._vector(q, "q")
        if not np.all(np.isfinite(qv)):
            raise SegmentKinematicsError("q must be finite")
        values = dict(self.fixed_coordinates)
        values.update(zip(self.coordinates, (float(x) for x in qv), strict=True))
        return self.kinematics.complete(values)

    # -- kinematics -----------------------------------------------------------

    def _coordinate_gradients(self, qc: Mapping[str, float]) -> dict[str, np.ndarray]:
        """``d q_c / d q_input`` (n_q,) for every model coordinate (fixed: zero)."""
        n = len(self.coordinates)
        grads = {c: np.zeros(n) for c in qc}
        for c, i in self._index.items():
            grads[c][i] = 1.0
        for dep, (ind, _) in self.kinematics.couplers.items():
            grads[dep] = self.kinematics.coupler_derivatives[dep](qc[ind]) * grads[ind]
        return grads

    def _mobilizer(self, jt: _Joint, qc: Mapping[str, float], grads: Mapping[str, np.ndarray]
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``R_FM``, ``p_FM`` and their Jacobians (angular ``W`` and translational ``P``, in ``F``)."""
        n = len(self.coordinates)
        r_fm, p_fm = np.eye(3), np.zeros(3)
        w, p = np.zeros((3, n)), np.zeros((3, n))
        if jt.kind == "PinJoint":
            c = jt.coordinates[0]
            r_fm = _rot(E_Z, qc[c])
            w = np.outer(E_Z, grads[c])
        elif jt.kind == "UniversalJoint":
            c1, c2 = jt.coordinates
            rx = _rot(np.array([1.0, 0, 0]), qc[c1])
            r_fm = rx @ _rot(np.array([0, 1.0, 0]), qc[c2])
            w = np.outer([1.0, 0, 0], grads[c1]) + np.outer(rx[:, 1], grads[c2])
        elif jt.kind == "CustomJoint":
            for k, ax in enumerate(jt.axes):
                if ax.function is None:
                    continue
                arg = qc[ax.coordinate] if ax.coordinate else 0.0
                val = ax.function(arg)
                dval = (ax.derivative(arg) * grads[ax.coordinate] if (ax.coordinate and ax.derivative is not None)
                        else np.zeros(n))
                unit = ax.axis / np.linalg.norm(ax.axis)
                if k < 3:
                    w = w + np.outer(r_fm @ unit, dval)
                    r_fm = r_fm @ _rot(unit, val)
                else:
                    p_fm = p_fm + val * unit
                    p = p + np.outer(unit, dval)
        elif jt.kind != "WeldJoint":
            raise UnsupportedModelFeature(jt.kind)
        return r_fm, p_fm, w, p

    def evaluate(self, q: Mapping[str, float] | Sequence[float] | np.ndarray,
                 qdot: Mapping[str, float] | Sequence[float] | np.ndarray | None = None) -> SegmentKinematicState:
        """Poses, COM positions/velocities, angular velocities and Jacobians of every body."""
        qc = self.complete(q)
        qv = np.array([qc[c] for c in self.coordinates])
        qd = self._vector(qdot, "qdot")
        if not np.all(np.isfinite(qd)):
            raise SegmentKinematicsError("qdot must be finite")
        grads = self._coordinate_gradients(qc)
        n = len(self.coordinates)
        zero = np.zeros((3, n))
        frames: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
            "ground": (np.eye(3), np.zeros(3), zero, zero)}
        for jt in self.kinematics.joints:
            r_p, p_p, jw_p, jp_p = frames[jt.parent.body]
            r_f = r_p @ jt.parent.rotation
            t_f = r_p @ jt.parent.translation
            p_f = p_p + t_f
            jp_f = jp_p + _cross_cols(jw_p, t_f)
            r_fm, p_fm, w_fm, dp_fm = self._mobilizer(jt, qc, grads)
            d_m = r_f @ p_fm
            jw_m = jw_p + r_f @ w_fm
            jp_m = jp_f + _cross_cols(jw_p, d_m) + r_f @ dp_fm
            r_b = r_f @ r_fm @ jt.child.rotation.T
            t_b = r_b @ jt.child.translation
            frames[jt.child.body] = (r_b, p_f + d_m - t_b, jw_m, jp_m - _cross_cols(jw_m, t_b))
        R = np.array([frames[b][0] for b in self.bodies])
        p0 = np.array([frames[b][1] for b in self.bodies])
        jw = np.array([frames[b][2] for b in self.bodies])
        jo = np.array([frames[b][3] for b in self.bodies])
        s = np.einsum("nij,nj->ni", R, self.com_B)
        r = p0 + s
        jv = jo + np.cross(jw.transpose(0, 2, 1), s[:, None, :]).transpose(0, 2, 1)
        return SegmentKinematicState(
            coordinates=self.coordinates, coordinate_ids=self.coordinate_ids, q=_ro(qv), qdot=_ro(qd),
            complete_coordinates=dict(qc), bodies=self.bodies, segment_ids=self.segment_ids,
            R_LB=_ro(R), p_LB_m=_ro(p0), com_m=_ro(r), com_velocity_m_s=_ro(jv @ qd),
            omega_rad_s=_ro(jw @ qd), J_v=_ro(jv), J_omega=_ro(jw), J_origin=_ro(jo))

    # -- inertial quantities --------------------------------------------------

    def state(self, q: Mapping[str, float] | Sequence[float] | np.ndarray,
              qdot: Mapping[str, float] | Sequence[float] | np.ndarray | None = None) -> HumanBodyState:
        """Kinematics and human-only COM, ``H_C``, ``I_C``, ``I_eff`` and ``h`` at one configuration."""
        k = self.evaluate(q, qdot)
        j = self._index[self.root_rotation]
        qd_shape = np.array(k.qdot, dtype=float)
        qd_shape[j] = 0.0
        quant = human_inertial_quantities(self.masses, self.inertia_B, k.R_LB, k.com_m, k.com_velocity_m_s,
                                          k.omega_rad_s, k.J_v @ qd_shape, k.J_omega @ qd_shape)
        unit = np.zeros(len(self.coordinates))
        unit[j] = 1.0
        per_rate = human_inertial_quantities(self.masses, self.inertia_B, k.R_LB, k.com_m, k.J_v @ unit,
                                             k.J_omega @ unit).angular_momentum_kg_m2_s
        j_c = np.einsum("n,nij->ij", self.masses, k.J_v) / quant.total_mass_kg
        rho = quant.rho_m
        a_mat = (np.einsum("nij,njk->ik", quant.inertia_L_kg_m2, k.J_omega)
                 + np.einsum("n,nij->ij", self.masses,
                             np.cross(rho[:, None, :], (k.J_v - j_c).transpose(0, 2, 1)).transpose(0, 2, 1)))
        return HumanBodyState(k, self.inertia, quant, float(k.qdot[j]), per_rate, _ro(j_c), _ro(a_mat))

    def state_from_com(self, theta: Mapping[str, float], theta_dot: Mapping[str, float], phi: float,
                       phi_dot: float, com_xy_m: Sequence[float], com_velocity_xy_m_s: Sequence[float]
                       ) -> HumanBodyState:
        """Evaluate from the global state ``(x_C, y_C, v_x, v_y, phi, phi_dot)`` and prescribed ``theta``.

        Spec Section 4/33: the root translations ``pelvis_tx``/``pelvis_ty`` are
        **recovered** from the COM-relative pelvis transform, not prescribed.
        For the approved root joint (translations along ``x_L``/``y_L`` with unit
        slope, checked here) the human COM is ``c(q) = c_0(theta, phi) + (t_x,
        t_y, 0)`` exactly, so ``t = c - c_0`` and ``t_dot = v - v_C0``. ``theta``
        are all input coordinates except ``phi`` and the two root translations.
        No COM correction is imposed: the returned state's COM equals the given
        one to round-off. Human-body COM only (no shoe mass).
        """
        tr = self._root_translations()
        names = tuple(c for c in self.coordinates if c != self.root_rotation and c not in tr)
        for what, d in (("theta", theta), ("theta_dot", theta_dot)):
            extra, missing = sorted(set(d) - set(names)), sorted(set(names) - set(d))
            if extra or missing:
                raise SegmentKinematicsError(f"{what} must give exactly {names}: extra {extra}, missing {missing}")
        c = np.asarray(com_xy_m, dtype=float)
        v = np.asarray(com_velocity_xy_m_s, dtype=float)
        if c.shape != (2,) or v.shape != (2,) or not (np.all(np.isfinite(c)) and np.all(np.isfinite(v))):
            raise SegmentKinematicsError("COM position and velocity must be finite (x, y) pairs")

        def assemble(base: Mapping[str, float], root: float, t: Sequence[float]) -> dict[str, float]:
            out = {k: float(x) for k, x in base.items()}
            out[self.root_rotation] = float(root)
            out.update(zip(tr, (float(x) for x in t), strict=True))
            return out

        s0 = self.state(assemble(theta, phi, (0.0, 0.0)), assemble(theta_dot, phi_dot, (0.0, 0.0)))
        t = c - s0.quantities.com_m[:2]
        tdot = v - s0.quantities.com_velocity_m_s[:2]
        return self.state(assemble(theta, phi, t), assemble(theta_dot, phi_dot, tdot))

    def _root_translations(self) -> tuple[str, str]:
        """The root ``x_L``/``y_L`` translation inputs; checked to be unit-slope translations along ``L``."""
        jt = next(j for j in self.kinematics.joints if self.root_rotation in j.coordinates)
        found = []
        for axis in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
            ax = next((a for a in jt.axes[3:] if a.coordinate in self.coordinates
                       and np.allclose(jt.parent.rotation @ (a.axis / np.linalg.norm(a.axis)), axis,
                                       rtol=0.0, atol=ROOT_AXIS_ATOL)), None)
            if ax is None or ax.function is None or ax.derivative is None or any(
                    abs(ax.derivative(x) - 1.0) > 1e-15 or abs(ax.function(x) - x) > 1e-15 for x in (-1.0, 0.0, 2.0)):
                raise SegmentKinematicsError("state_from_com needs unit-slope root translation inputs along x_L, y_L")
            found.append(ax.coordinate)
        users = [a.coordinate for j in self.kinematics.joints for a in j.axes]
        if any(users.count(c) != 1 for c in found) or any(ind in found for ind, _ in self.kinematics.couplers.values()):
            raise SegmentKinematicsError("root translations must drive only their own root axes")
        return found[0], found[1]

    def trajectory(self, times_s: Sequence[float] | np.ndarray, q: np.ndarray, qdot: np.ndarray,
                   coordinates: Sequence[str] | None = None) -> HumanBodyTrajectory:
        """Evaluate :meth:`state` at every time; ``q``/``qdot`` are ``(n_t, n_q)``.

        ``coordinates`` names the columns (default: ``.coordinates``); they must
        be exactly the input coordinates. Frames outside the template ranges are
        counted and timed in ``range_report``; nothing is clamped.
        """
        t = np.asarray(times_s, dtype=float)
        cols = self.coordinates if coordinates is None else tuple(coordinates)
        if sorted(cols) != sorted(self.coordinates) or len(set(cols)) != len(cols):
            raise SegmentKinematicsError(
                f"columns must be exactly the input coordinates {self.coordinates}; got {cols}")
        q = np.asarray(q, dtype=float)
        qdot = np.asarray(qdot, dtype=float)
        if t.ndim != 1 or q.shape != (t.size, len(cols)) or qdot.shape != q.shape:
            raise SegmentKinematicsError("q and qdot must be (n_t, n_q) with n_t = len(times_s)")
        if t.size > 1 and np.any(np.diff(t) <= 0):
            raise SegmentKinematicsError("times_s must be strictly increasing")
        perm = [cols.index(c) for c in self.coordinates]
        q, qdot = q[:, perm], qdot[:, perm]
        states = [self.state(q[i], qdot[i]) for i in range(t.size)]
        return HumanBodyTrajectory.from_states(t, states, self.range_report(t, q))

    def trajectory_from_fit(self, fit: Any, times_s: Sequence[float] | np.ndarray) -> HumanBodyTrajectory:
        """Evaluate a BIO-04 ``TrajectoryFit`` with its analytic ``q`` and ``qdot``.

        The fit must contain every input coordinate (extra fitted coordinates
        are an error, so nothing is silently dropped or defaulted).
        """
        names = tuple(fit.coordinate_names)
        if sorted(names) != sorted(self.coordinates):
            raise SegmentKinematicsError(
                f"fit coordinates {names} must be exactly the input coordinates {self.coordinates}")
        t = np.asarray(times_s, dtype=float)
        return self.trajectory(t, fit.evaluate(t, 0), fit.evaluate(t, 1), names)

    def range_report(self, times_s: np.ndarray, q: np.ndarray) -> dict[str, Any]:
        """Frames outside the template coordinate ranges (spec Section 33.1 S6(a)); never clamped."""
        t = np.asarray(times_s, dtype=float)
        rows = []
        any_out = np.zeros(t.size, dtype=bool)
        for j, c in enumerate(self.coordinates):
            lo, hi = self.kinematics.ranges[c]
            below, above = q[:, j] < lo, q[:, j] > hi
            any_out |= below | above
            rows.append({"coordinate": c, "id": self.coordinate_ids[j], "range": [lo, hi],
                         "n_below": int(below.sum()), "n_above": int(above.sum()),
                         "times_below_s": t[below].tolist(), "times_above_s": t[above].tolist(),
                         "min": float(q[:, j].min()) if t.size else math.nan,
                         "max": float(q[:, j].max()) if t.size else math.nan})
        fixed_out = [c for c, v in self.fixed_coordinates.items()
                     if not (self.kinematics.ranges[c][0] <= v <= self.kinematics.ranges[c][1])]
        return {"n_frames": int(t.size), "n_frames_out_of_range": int(any_out.sum()),
                "times_out_of_range_s": t[any_out].tolist(), "coordinates": rows,
                "fixed_coordinates_out_of_range": fixed_out, "clamped": False}


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HumanBodyTrajectory:
    """Stacked :class:`HumanBodyState` quantities over time (same conventions)."""

    times_s: np.ndarray
    coordinates: tuple[str, ...]
    bodies: tuple[str, ...]
    q: np.ndarray
    qdot: np.ndarray
    total_mass_kg: float
    com_m: np.ndarray
    com_velocity_m_s: np.ndarray
    angular_momentum_kg_m2_s: np.ndarray
    composite_inertia_kg_m2: np.ndarray
    effective_inertia_kg_m2: np.ndarray
    shape_momentum_kg_m2_s: np.ndarray
    phi_dot_rad_s: np.ndarray
    segment_com_m: np.ndarray
    segment_com_velocity_m_s: np.ndarray
    segment_omega_rad_s: np.ndarray
    segment_R_LB: np.ndarray
    range_report: Mapping[str, Any]
    states: tuple[HumanBodyState, ...]
    human_only: bool = True
    frame: str = LAB_FRAME

    @property
    def shape_momentum_z(self) -> np.ndarray:
        return self.shape_momentum_kg_m2_s[:, 2]

    @classmethod
    def from_states(cls, t: np.ndarray, states: Sequence[HumanBodyState],
                    range_report: Mapping[str, Any]) -> HumanBodyTrajectory:
        if not states:
            raise SegmentKinematicsError("empty trajectory")
        k0 = states[0].kinematics

        def stack(f: Callable[[HumanBodyState], Any]) -> np.ndarray:
            return _ro(np.array([f(s) for s in states]))

        return cls(
            times_s=_ro(t), coordinates=k0.coordinates, bodies=k0.bodies,
            q=stack(lambda s: s.kinematics.q), qdot=stack(lambda s: s.kinematics.qdot),
            total_mass_kg=states[0].quantities.total_mass_kg,
            com_m=stack(lambda s: s.quantities.com_m),
            com_velocity_m_s=stack(lambda s: s.quantities.com_velocity_m_s),
            angular_momentum_kg_m2_s=stack(lambda s: s.quantities.angular_momentum_kg_m2_s),
            composite_inertia_kg_m2=stack(lambda s: s.quantities.composite_inertia_kg_m2),
            effective_inertia_kg_m2=stack(lambda s: s.quantities.effective_inertia_kg_m2),
            shape_momentum_kg_m2_s=stack(lambda s: s.quantities.shape_momentum_kg_m2_s),
            phi_dot_rad_s=stack(lambda s: s.phi_dot_rad_s),
            segment_com_m=stack(lambda s: s.kinematics.com_m),
            segment_com_velocity_m_s=stack(lambda s: s.kinematics.com_velocity_m_s),
            segment_omega_rad_s=stack(lambda s: s.kinematics.omega_rad_s),
            segment_R_LB=stack(lambda s: s.kinematics.R_LB),
            range_report=range_report, states=tuple(states))


# ---------------------------------------------------------------------------
# Independent verification oracle (NOT the production definition of h)
# ---------------------------------------------------------------------------


def _vee(s: np.ndarray) -> np.ndarray:
    return 0.5 * np.array([s[2, 1] - s[1, 2], s[0, 2] - s[2, 0], s[1, 0] - s[0, 1]])


def residual_angular_momentum_oracle(
    model: SegmentKinematicModel,
    q_of_t: Callable[[float], Mapping[str, float]],
    t: float,
    dt: float = 1e-4,
) -> dict[str, Any]:
    """Verification only: ``H_C`` from finite-differenced poses and ``h`` as a residual.

    Uses only the position-level evaluator (``OsimKinematics.body_poses``, not
    the analytic Jacobians), fourth-order central differences of the body COM
    positions and rotations along a smooth (synthetic) trajectory ``q_of_t``,
    and an independently written segment sum. Returns the full ``H_C``,
    ``I_C``, ``I_eff`` and the residual shape momentum ``H_C - I_C e_z
    phi_dot`` (full vector; its ``z`` component is the classical residual
    ``H_C,z - I_eff phi_dot``). Must never be used to define production ``h``.
    """
    kin = model.kinematics
    offsets = (-2, -1, 1, 2)
    weights = np.array([1.0, -8.0, 8.0, -1.0]) / (12.0 * dt)

    def poses(tt: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        qq = dict(model.fixed_coordinates)
        qq.update(q_of_t(tt))
        return kin.body_poses(qq)

    p0 = poses(t)
    around = [poses(t + o * dt) for o in offsets]
    phi = [dict(q_of_t(t + o * dt))[model.root_rotation] for o in offsets]
    phi_dot = float(np.dot(weights, phi))
    m_tot = 0.0
    r_c = np.zeros(3)
    v_c = np.zeros(3)
    rows = []
    for i, b in enumerate(model.bodies):
        m, c, ib = model.masses[i], model.com_B[i], model.inertia_B[i]
        R, p = p0[b]
        r = p + R @ c
        v = sum(wk * (pk[b][1] + pk[b][0] @ c) for wk, pk in zip(weights, around, strict=True))
        rdot = sum(wk * pk[b][0] for wk, pk in zip(weights, around, strict=True))
        w = _vee(rdot @ R.T)
        rows.append((m, r, v, R @ ib @ R.T, w))
        m_tot += m
        r_c += m * r
        v_c += m * v
    r_c /= m_tot
    v_c /= m_tot
    H = np.zeros(3)
    I_C = np.zeros((3, 3))
    for m, r, v, il, w in rows:
        d = r - r_c
        H += m * np.cross(d, v - v_c) + il @ w
        I_C += il + m * (d @ d * np.eye(3) - np.outer(d, d))
    i_eff = float(I_C[2, 2])
    h_res = H - I_C @ E_Z * phi_dot
    return {"angular_momentum_kg_m2_s": H, "composite_inertia_kg_m2": I_C, "effective_inertia_kg_m2": i_eff,
            "phi_dot_rad_s": phi_dot, "residual_shape_momentum_kg_m2_s": h_res,
            "residual_shape_momentum_z": float(H[2] - i_eff * phi_dot), "com_m": r_c,
            "com_velocity_m_s": v_c, "total_mass_kg": m_tot}
