"""Segment kinematics, human-body COM and shape angular momentum (BIO-05).

Implements the rigid-body quantities that the global COM / angular-momentum
formulation of spec Sections 4-5 needs, for the approved full-body model
(spec Section 33: the configured Rajagopal 2016 template, subject-scaled by
BIO-02, Sections 33.1 and 36) and prescribed coordinates and rates (BIO-04,
Section 38).

Frames and units
----------------
``L`` is the lab frame = OpenSim model ground (x forward, y up, z to the
runner's right; spec Sections 3 and 27, ``name_mapping.json``). Every vector
and tensor returned here has components in ``L`` unless its name says ``B``
(a body frame). SI units throughout: m, rad, kg, s, kg m^2, kg m/s,
kg m^2/s.

Mass accounting
---------------
Every COM, momentum and inertia is **human-body only** (spec Section 33). The
names say so (``human_*``); no shoe mass or shoe momentum is included, and the
total human-plus-shoe quantities of spec Sections 3 and 5 (D07) must add the
shoe exactly once elsewhere. Each body of the ``.osim`` BodySet contributes
its mass, COM and inertia exactly once: the constructor checks that the
BodySet and the joint tree contain the same bodies, each once.

Kinematics
----------
For independent coordinates ``q`` (the model's free coordinates) and rates
``qdot``, every body's pose ``(R_LB, p_LB)`` is evaluated by the joint tree of
:class:`.osim_kinematics.OsimKinematics`. Jacobians are **analytic**: each
joint's mobilizer angular- and linear-velocity maps are formed from the exact
derivatives of its transform-axis functions (``LinearFunction``, ``Constant``,
``SimmSpline``, ``MultiplierFunction``), coupled coordinates are
differentiated through their coupler function, and the maps are propagated
outward through the tree:

* ``J_w,B = J_w,P + R_LF W_FM``
* ``J_o,F = J_o,P - [p_F - p_P]x J_w,P``
* ``J_o,M = J_o,F - [R_LF p_FM]x J_w,P + R_LF V_FM``
* ``J_o,B = J_o,M - [p_B - p_M]x J_w,B``

(``P`` parent body, ``F``/``M`` parent/child joint frames, ``B`` child body,
``W_FM``/``V_FM`` the mobilizer maps in ``F``). Body angular velocities and
station velocities are ``J qdot``; no joint angle is finite-differenced.

Momentum about the human COM ``c``
----------------------------------
``H = sum_b [ I_b,L w_b + m_b (c_b - c) x (v_b - v_c) ] = A(q) qdot`` with the
centroidal momentum matrix ``A = sum_b [ I_b,L J_w,b + m_b [c_b - c]x (J_c,b -
J_c) ]`` and ``I_b,L = R_LB I_b,B R_LB^T``. The locked (composite) inertia about
``c`` is ``I_c = sum_b [ I_b,L + m_b (|d_b|^2 1 - d_b d_b^T) ]``, ``d_b = c_b - c``.

Sagittal decomposition (spec Section 4)
---------------------------------------
``phi`` is the root rotation ``pelvis_tilt`` (spec Section 33). The
constructor verifies that it is the outermost rotation of the root joint,
about ``z_L`` (root parent frame aligned with ``L``, ``LinearFunction`` slope
1, zero offset), and that the root translations are along ``x_L`` and
``y_L``. Then a ``phi`` rate is a rigid rotation of the whole body about
``z_L``, translation rates carry no momentum about ``c``, and exactly

``H_z = I_eff(theta) phi_dot + h(theta, theta_dot)``,
``I_eff = e_z . I_c e_z = A[z, phi]``,
``h = sum_{j in theta} A[z, j] theta_dot_j``,

where ``theta`` are the free coordinates other than ``phi`` and the root
translations. ``I_eff`` and ``h`` do not depend on ``phi`` or the root
translations. If the root does not have this structure, the decomposition is
ambiguous and the constructor raises :class:`AmbiguousDecompositionError`
(the issue's approval gate) instead of approximating it.

Out-of-plane components ``H_x``, ``H_y`` (and the products of inertia
``I_c[x, z]``, ``I_c[y, z]``) are returned for diagnostics only; the 2D model
uses ``H_z`` (spec Section 33, D01).

No force data enter: the inputs are a model file and coordinates / rates.
"""

from __future__ import annotations

import dataclasses
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from running_contact_validation.biomechanics.inverse_kinematics import (
    SAGITTAL_COORDINATES,
    SECTION_33_CONFIGURATION,
)
from running_contact_validation.biomechanics.osim_kinematics import (
    OsimKinematics,
    UnsupportedModelFeature,
    _rot,
)

__all__ = [
    "APPROVAL_SAGITTAL_CONFIGURATION",
    "ROOT_ROTATION",
    "ROOT_TRANSLATIONS",
    "AmbiguousDecompositionError",
    "BodyKinematicsError",
    "BodyKinematicsModel",
    "BodyKinematicsState",
    "SegmentInertia",
    "SegmentState",
    "TrajectoryKinematics",
    "parse_segment_inertia",
]

APPROVAL_SAGITTAL_CONFIGURATION = "PR #44 reviews 6159980065 and 6160118386 (spec Sections 33 and 33.1)"
ROOT_ROTATION = "pelvis_tilt"
ROOT_TRANSLATIONS = ("pelvis_tx", "pelvis_ty")
_EZ = np.array([0.0, 0.0, 1.0])


class BodyKinematicsError(ValueError):
    """Invalid model or input for the body-kinematics evaluator."""


class AmbiguousDecompositionError(BodyKinematicsError):
    """The root joint does not make ``H_z = I_eff phi_dot + h`` an exact identity."""


def _ro(a: Any) -> np.ndarray:
    arr = np.array(a, dtype=float)
    arr.setflags(write=False)
    return arr


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(t) for t in (text or "").split()], dtype=float)


# ---------------------------------------------------------------------------
# Inertial data
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SegmentInertia:
    """One body's inertial properties, as stored in the ``.osim`` file (OpenSim conventions).

    * ``mass_kg``: kg.
    * ``com_B_m``: (3,) m, the COM in the body frame ``B``.
    * ``inertia_B_kg_m2``: (3, 3) kg m^2, about the body's own COM, components in ``B``.
      OpenSim stores ``Ixx Iyy Izz Ixy Ixz Iyz`` with the tensor convention
      ``I = [[Ixx, Ixy, Ixz], ...]`` (products enter with a + sign).
    """

    body: str
    mass_kg: float
    com_B_m: np.ndarray
    inertia_B_kg_m2: np.ndarray


def parse_segment_inertia(xml: bytes) -> dict[str, SegmentInertia]:
    """Mass, COM and inertia of every ``<Body>`` in the BodySet, each exactly once."""
    root = ET.fromstring(xml)
    model = root.find("Model")
    if model is None:
        raise BodyKinematicsError("no <Model> element")
    out: dict[str, SegmentInertia] = {}
    for b in model.find("BodySet/objects") or []:
        if b.tag != "Body":
            raise UnsupportedModelFeature(f"BodySet entry {b.tag}")
        name = b.get("name") or ""
        if name in out:
            raise BodyKinematicsError(f"body {name!r} appears more than once in the BodySet")
        vals = _floats(b.findtext("inertia"))
        if vals.size != 6:
            raise BodyKinematicsError(f"body {name!r}: inertia must have 6 entries")
        ixx, iyy, izz, ixy, ixz, iyz = vals
        inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        mass = float(b.findtext("mass") or "nan")
        com = _floats(b.findtext("mass_center"))
        if not (math.isfinite(mass) and mass >= 0.0) or com.shape != (3,) or not np.all(np.isfinite(inertia)):
            raise BodyKinematicsError(f"body {name!r}: invalid mass, mass_center or inertia")
        out[name] = SegmentInertia(name, mass, _ro(com), _ro(inertia))
    if not out:
        raise BodyKinematicsError("the BodySet is empty")
    return out


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SegmentState:
    """Kinematics and momentum of one rigid segment (human-body only; frame ``L``).

    ``com_rel_human_com_L_m`` is the COM-relative position ``c_b - c``; with
    ``rotation_LB`` it is the COM-relative segment transform, which does not
    depend on the root translations. ``com_velocity_rel_human_com_L_m_s`` is
    ``v_b - v_c``. ``angular_momentum_about_human_com_L_kg_m2_s`` is the
    segment's contribution ``I_b,L w_b + m_b d_b x (v_b - v_c)`` to ``H``.
    """

    body: str
    mass_kg: float
    rotation_LB: np.ndarray
    origin_L_m: np.ndarray
    com_L_m: np.ndarray
    com_rel_human_com_L_m: np.ndarray
    com_velocity_L_m_s: np.ndarray
    com_velocity_rel_human_com_L_m_s: np.ndarray
    angular_velocity_L_rad_s: np.ndarray
    inertia_about_com_L_kg_m2: np.ndarray
    linear_momentum_L_kg_m_s: np.ndarray
    angular_momentum_about_own_com_L_kg_m2_s: np.ndarray
    angular_momentum_about_human_com_L_kg_m2_s: np.ndarray
    origin_jacobian_L: np.ndarray
    """(3, n) d p_LB / d q (m per coordinate unit)."""
    com_jacobian_L: np.ndarray
    """(3, n) d c_b / d q."""
    angular_velocity_jacobian_L: np.ndarray
    """(3, n) w_b = J qdot (rad/s per coordinate rate)."""


@dataclasses.dataclass(frozen=True)
class BodyKinematicsState:
    """Human-body-only kinematics, COM and momentum at one ``(q, qdot)``.

    ``coordinates`` orders ``q``, ``qdot`` and every Jacobian column.
    ``I_eff_kg_m2`` and ``h_shape_kg_m2_s`` are ``None`` when the model has no
    sagittal root decomposition (``root_rotation=None``).
    """

    coordinates: tuple[str, ...]
    q: np.ndarray
    qdot: np.ndarray
    segments: Mapping[str, SegmentState]
    human_mass_kg: float
    human_com_L_m: np.ndarray
    human_com_velocity_L_m_s: np.ndarray
    human_com_jacobian_L: np.ndarray
    human_linear_momentum_L_kg_m_s: np.ndarray
    human_angular_momentum_about_human_com_L_kg_m2_s: np.ndarray
    human_centroidal_momentum_matrix_L: np.ndarray
    """(3, n) ``A`` with ``H = A qdot`` (kg m^2/s per coordinate rate)."""
    human_locked_inertia_about_human_com_L_kg_m2: np.ndarray
    root_rotation: str | None
    theta_coordinates: tuple[str, ...]
    phi_rad: float | None
    phi_dot_rad_s: float | None
    I_eff_kg_m2: float | None
    h_shape_kg_m2_s: float | None

    @property
    def H_z_kg_m2_s(self) -> float:
        """Sagittal component ``H_z`` of the human angular momentum about the human COM."""
        return float(self.human_angular_momentum_about_human_com_L_kg_m2_s[2])

    def station(self, body: str, station_B_m: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position (3,), velocity (3,) and Jacobian (3, n) of a station fixed in ``body``."""
        s = self.segments[body]
        x = s.origin_L_m + s.rotation_LB @ np.asarray(station_B_m, dtype=float)
        jac = s.origin_jacobian_L - _skew(x - s.origin_L_m) @ s.angular_velocity_jacobian_L
        return x, jac @ self.qdot, jac

    def station_rel_human_com(self, body: str, station_B_m: Any) -> tuple[np.ndarray, np.ndarray]:
        """COM-relative position and velocity of a body-fixed station (independent of root translation)."""
        x, v, _ = self.station(body, station_B_m)
        return x - self.human_com_L_m, v - self.human_com_velocity_L_m_s


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class BodyKinematicsModel:
    """Analytic rigid-multibody kinematics and human-only inertial quantities of an ``.osim`` model.

    ``coordinates`` are the free (prescribed or state) independent coordinates
    and define the order of ``q``/``qdot``. Every other independent coordinate
    must be given a value in ``fixed`` (no implicit defaults); fixed
    coordinates have zero rate. Dependent (coupled) coordinates are evaluated
    from the model, never given.

    ``root_rotation`` (default ``pelvis_tilt`` = ``phi``) enables the
    ``H_z = I_eff phi_dot + h`` decomposition after the structural checks in
    the module docstring; ``None`` disables it (general 3D use).
    """

    def __init__(self, xml: bytes, coordinates: Sequence[str], fixed: Mapping[str, float], source: str,
                 root_rotation: str | None = ROOT_ROTATION,
                 root_translations: Sequence[str] = ROOT_TRANSLATIONS) -> None:
        if not isinstance(source, str) or not source.strip():
            raise BodyKinematicsError("a model source/provenance description is required")
        self.source = source
        self.kin = OsimKinematics(xml)
        self.inertia = parse_segment_inertia(xml)
        coords = tuple(str(c) for c in coordinates)
        fixed_d = {str(k): float(v) for k, v in dict(fixed).items()}
        indep = self.kin.independent_coordinates
        if len(set(coords)) != len(coords):
            raise BodyKinematicsError(f"duplicate coordinates in {coords}")
        unknown = sorted((set(coords) | set(fixed_d)) - set(indep))
        if unknown:
            dep = sorted(set(unknown) & set(self.kin.couplers))
            if dep:
                raise BodyKinematicsError(f"dependent coordinates {dep} cannot be free or fixed")
            raise BodyKinematicsError(f"unknown coordinates {unknown}")
        both = sorted(set(coords) & set(fixed_d))
        if both:
            raise BodyKinematicsError(f"coordinates {both} are both free and fixed")
        missing = sorted(set(indep) - set(coords) - set(fixed_d))
        if missing:
            raise BodyKinematicsError(f"independent coordinates {missing} are neither free nor fixed")
        if not all(math.isfinite(v) for v in fixed_d.values()):
            raise BodyKinematicsError("fixed coordinate values must be finite")
        self.coordinates = coords
        self.fixed = fixed_d
        self._index = {c: i for i, c in enumerate(coords)}
        tree_bodies = [jt.child.body for jt in self.kin.joints]
        if len(set(tree_bodies)) != len(tree_bodies):
            raise BodyKinematicsError("a body is the child of more than one joint")
        if set(tree_bodies) != set(self.inertia):
            raise BodyKinematicsError(
                f"BodySet and joint tree differ: only in BodySet {sorted(set(self.inertia) - set(tree_bodies))}, "
                f"only in tree {sorted(set(tree_bodies) - set(self.inertia))}")
        self.human_mass_kg = float(math.fsum(s.mass_kg for s in self.inertia.values()))
        if not self.human_mass_kg > 0.0:
            raise BodyKinematicsError("total human mass must be positive")
        self.root_rotation = root_rotation
        self.root_translations = tuple(root_translations) if root_rotation is not None else ()
        if root_rotation is not None:
            self._check_root(root_rotation, self.root_translations)
        excluded = {root_rotation, *self.root_translations}
        self.theta_coordinates = tuple(c for c in coords if c not in excluded)

    # -- construction helpers -------------------------------------------------

    @classmethod
    def approved_sagittal(cls, xml: bytes, source: str) -> BodyKinematicsModel:
        """The approved Section 33 configuration: the 16 sagittal coordinates free, the rest fixed.

        Whether ``mtp_angle_r/l`` are prescribed is open (Section 33.1 gate
        3); they are free coordinates here, so locking them is done by
        prescribing ``0`` with zero rate.
        """
        return cls(xml, SAGITTAL_COORDINATES, SECTION_33_CONFIGURATION,
                   f"{source}; configuration {APPROVAL_SAGITTAL_CONFIGURATION}")

    @classmethod
    def from_scaled_model(cls, scaled: Any) -> BodyKinematicsModel:
        """Approved sagittal model of a BIO-02 :class:`~.scaling.ScaledModel`.

        Checks that the masses, COMs and inertias read from its ``.osim`` are
        exactly its typed segment data (each body once).
        """
        model = cls.approved_sagittal(
            scaled.osim_xml, f"BIO-02 scaled model of subject {scaled.anthropometry.subject_id} "
                             f"(template SHA-256 {scaled.template_sha256})")
        if set(model.inertia) != set(scaled.segments):
            raise BodyKinematicsError("scaled-model segments differ from its .osim BodySet")
        for name, seg in scaled.segments.items():
            got = model.inertia[name]
            if not (np.isclose(got.mass_kg, seg.mass_kg, rtol=1e-15, atol=0.0)
                    and np.allclose(got.com_B_m, seg.com_m, rtol=1e-15, atol=1e-18)
                    and np.allclose(got.inertia_B_kg_m2, seg.inertia_kg_m2, rtol=1e-15, atol=1e-20)):
                raise BodyKinematicsError(f"body {name!r}: .osim inertial data differ from the scaled segment")
        return model

    def _check_root(self, phi: str, translations: tuple[str, ...]) -> None:
        if phi not in self._index:
            raise AmbiguousDecompositionError(f"root rotation {phi!r} must be a free coordinate")
        jt = next((j for j in self.kin.joints if phi in j.coordinates), None)
        if jt is None or jt.parent.body != "ground" or jt.kind != "CustomJoint":
            raise AmbiguousDecompositionError(f"{phi!r} must belong to a CustomJoint whose parent is ground")
        r_f = jt.parent.rotation
        if not np.allclose(r_f, np.eye(3), atol=1e-14, rtol=0.0):
            raise AmbiguousDecompositionError("root parent frame must be aligned with ground (L)")
        first = jt.axes[0]
        unit = first.axis / np.linalg.norm(first.axis)
        if first.coordinate != phi or not np.allclose(unit, _EZ, atol=1e-14, rtol=0.0):
            raise AmbiguousDecompositionError(f"{phi!r} must be the outermost root rotation, about z_L")
        if first.function is None or first.function.kind != "LinearFunction" or \
                first.function(0.0) != 0.0 or first.function.derivative(0.0) != 1.0:
            raise AmbiguousDecompositionError(f"{phi!r} must enter through LinearFunction(1, 0)")
        expected = {translations[k]: np.eye(3)[k] for k in range(len(translations))} if translations else {}
        for name, axis in expected.items():
            ax = next((a for a in jt.axes[3:] if a.coordinate == name), None)
            if ax is None or not np.allclose(ax.axis / np.linalg.norm(ax.axis), axis, atol=1e-14, rtol=0.0) or \
                    ax.function is None or ax.function.kind != "LinearFunction" or \
                    ax.function(0.0) != 0.0 or ax.function.derivative(0.0) != 1.0:
                raise AmbiguousDecompositionError(f"root translation {name!r} must be along its L axis with slope 1")
        others = [c for c in jt.coordinates if c not in (phi, *translations)]
        for c in others:
            if c in self._index:
                raise AmbiguousDecompositionError(
                    f"root coordinate {c!r} is free; only {phi!r} and {translations} may be free at the root")
        for c in translations:
            if c not in self._index:
                raise AmbiguousDecompositionError(f"root translation {c!r} must be a free coordinate")

    # -- evaluation ----------------------------------------------------------

    def _vector(self, values: Any, name: str) -> np.ndarray:
        if isinstance(values, Mapping):
            extra = sorted(set(values) - set(self.coordinates))
            if extra:
                raise BodyKinematicsError(f"{name}: {extra} are not free coordinates")
            missing = sorted(set(self.coordinates) - set(values))
            if missing:
                raise BodyKinematicsError(f"{name}: missing free coordinates {missing}")
            arr = np.array([float(values[c]) for c in self.coordinates])
        else:
            arr = np.asarray(values, dtype=float).reshape(-1)
            if arr.shape != (len(self.coordinates),):
                raise BodyKinematicsError(f"{name} must have {len(self.coordinates)} entries")
        if not np.all(np.isfinite(arr)):
            raise BodyKinematicsError(f"{name} must be finite")
        return arr

    def _columns(self, qc: Mapping[str, float]) -> dict[str, np.ndarray]:
        """``d q_c / d q_free`` (n,) for every joint coordinate ``c`` (fixed: zero row)."""
        n = len(self.coordinates)
        cols: dict[str, np.ndarray] = {}
        for c in self.kin.independent_coordinates:
            v = np.zeros(n)
            if c in self._index:
                v[self._index[c]] = 1.0
            cols[c] = v
        for dep, (ind, f) in self.kin.couplers.items():
            cols[dep] = f.derivative(qc[ind]) * cols[ind]
        return cols

    def _mobilizer_maps(self, jt: Any, qc: Mapping[str, float], cols: Mapping[str, np.ndarray]
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``R_FM, p_FM`` and the (3, n) maps ``W`` (angular) and ``V`` (linear), in ``F``."""
        n = len(self.coordinates)
        r_fm, p_fm = np.eye(3), np.zeros(3)
        w, v = np.zeros((3, n)), np.zeros((3, n))
        if jt.kind == "PinJoint":
            c = jt.coordinates[0]
            r_fm = _rot(_EZ, qc[c])
            w = np.outer(_EZ, cols[c])
        elif jt.kind == "UniversalJoint":
            c1, c2 = jt.coordinates
            rx = _rot(np.array([1.0, 0, 0]), qc[c1])
            r_fm = rx @ _rot(np.array([0, 1.0, 0]), qc[c2])
            w = np.outer([1.0, 0, 0], cols[c1]) + np.outer(rx @ np.array([0, 1.0, 0]), cols[c2])
        elif jt.kind == "CustomJoint":
            for ax in jt.axes[:3]:
                a = ax.axis / np.linalg.norm(ax.axis)
                if ax.function is not None and ax.coordinate:
                    val = ax.function(qc[ax.coordinate])
                    w = w + np.outer(r_fm @ a, ax.function.derivative(qc[ax.coordinate]) * cols[ax.coordinate])
                else:
                    val = 0.0 if ax.function is None else ax.function(0.0)
                r_fm = r_fm @ _rot(a, val)
            for ax in jt.axes[3:]:
                a = ax.axis / np.linalg.norm(ax.axis)
                if ax.function is not None and ax.coordinate:
                    p_fm = p_fm + ax.function(qc[ax.coordinate]) * a
                    v = v + np.outer(a, ax.function.derivative(qc[ax.coordinate]) * cols[ax.coordinate])
                elif ax.function is not None:
                    p_fm = p_fm + ax.function(0.0) * a
        elif jt.kind != "WeldJoint":
            raise UnsupportedModelFeature(jt.kind)
        return r_fm, p_fm, w, v

    def evaluate(self, q: Any, qdot: Any) -> BodyKinematicsState:
        """All segment and human-body quantities at free coordinates ``q`` and rates ``qdot``.

        ``q``/``qdot`` are mappings over ``coordinates`` or arrays in that
        order (rad, m; rad/s, m/s). Values outside the template ranges are
        evaluated as given (never clamped); see
        :meth:`TrajectoryKinematics.range_diagnostics`.
        """
        qv = self._vector(q, "q")
        qd = self._vector(qdot, "qdot")
        qc = self.kin.complete({**self.fixed, **dict(zip(self.coordinates, qv.tolist(), strict=True))})
        cols = self._columns(qc)
        n = len(self.coordinates)
        z3 = np.zeros((3, n))
        poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
            "ground": (np.eye(3), np.zeros(3), z3, z3)}
        for jt in self.kin.joints:
            r_p, p_p, jw_p, jo_p = poses[jt.parent.body]
            r_f = r_p @ jt.parent.rotation
            p_f = p_p + r_p @ jt.parent.translation
            jo_f = jo_p - _skew(p_f - p_p) @ jw_p
            r_fm, p_fm, w, v = self._mobilizer_maps(jt, qc, cols)
            r_b = r_f @ r_fm @ jt.child.rotation.T
            p_m = p_f + r_f @ p_fm
            p_b = p_m - r_b @ jt.child.translation
            jw_b = jw_p + r_f @ w
            jo_m = jo_f - _skew(r_f @ p_fm) @ jw_p + r_f @ v
            jo_b = jo_m - _skew(p_b - p_m) @ jw_b
            poses[jt.child.body] = (r_b, p_b, jw_b, jo_b)

        m_tot = self.human_mass_kg
        raw: dict[str, tuple] = {}
        com_acc = np.zeros(3)
        jc_acc = np.zeros((3, n))
        for name, si in self.inertia.items():
            r_b, p_b, jw_b, jo_b = poses[name]
            c_b = p_b + r_b @ si.com_B_m
            jc_b = jo_b - _skew(c_b - p_b) @ jw_b
            raw[name] = (r_b, p_b, jw_b, jo_b, c_b, jc_b)
            com_acc += si.mass_kg * c_b
            jc_acc += si.mass_kg * jc_b
        com = com_acc / m_tot
        j_com = jc_acc / m_tot
        v_com = j_com @ qd
        a_mat = np.zeros((3, n))
        i_locked = np.zeros((3, 3))
        p_lin = np.zeros(3)
        segments: dict[str, SegmentState] = {}
        for name, si in self.inertia.items():
            r_b, p_b, jw_b, jo_b, c_b, jc_b = raw[name]
            i_l = r_b @ si.inertia_B_kg_m2 @ r_b.T
            i_l = 0.5 * (i_l + i_l.T)
            d = c_b - com
            a_b = i_l @ jw_b + si.mass_kg * _skew(d) @ (jc_b - j_com)
            a_mat += a_b
            i_locked += i_l + si.mass_kg * (float(d @ d) * np.eye(3) - np.outer(d, d))
            w_b = jw_b @ qd
            v_b = jc_b @ qd
            p_lin += si.mass_kg * v_b
            segments[name] = SegmentState(
                body=name, mass_kg=si.mass_kg, rotation_LB=_ro(r_b), origin_L_m=_ro(p_b), com_L_m=_ro(c_b),
                com_rel_human_com_L_m=_ro(d), com_velocity_L_m_s=_ro(v_b),
                com_velocity_rel_human_com_L_m_s=_ro(v_b - v_com), angular_velocity_L_rad_s=_ro(w_b),
                inertia_about_com_L_kg_m2=_ro(i_l), linear_momentum_L_kg_m_s=_ro(si.mass_kg * v_b),
                angular_momentum_about_own_com_L_kg_m2_s=_ro(i_l @ w_b),
                angular_momentum_about_human_com_L_kg_m2_s=_ro(a_b @ qd),
                origin_jacobian_L=_ro(jo_b), com_jacobian_L=_ro(jc_b), angular_velocity_jacobian_L=_ro(jw_b))
        h_vec = a_mat @ qd
        phi = phi_dot = i_eff = h_shape = None
        if self.root_rotation is not None:
            k = self._index[self.root_rotation]
            phi, phi_dot = float(qv[k]), float(qd[k])
            i_eff = float(i_locked[2, 2])
            idx = [self._index[c] for c in self.theta_coordinates]
            h_shape = float(a_mat[2, idx] @ qd[idx])
        return BodyKinematicsState(
            coordinates=self.coordinates, q=_ro(qv), qdot=_ro(qd), segments=segments, human_mass_kg=m_tot,
            human_com_L_m=_ro(com), human_com_velocity_L_m_s=_ro(v_com), human_com_jacobian_L=_ro(j_com),
            human_linear_momentum_L_kg_m_s=_ro(p_lin), human_angular_momentum_about_human_com_L_kg_m2_s=_ro(h_vec),
            human_centroidal_momentum_matrix_L=_ro(a_mat),
            human_locked_inertia_about_human_com_L_kg_m2=_ro(0.5 * (i_locked + i_locked.T)),
            root_rotation=self.root_rotation, theta_coordinates=self.theta_coordinates, phi_rad=phi,
            phi_dot_rad_s=phi_dot, I_eff_kg_m2=i_eff, h_shape_kg_m2_s=h_shape)

    # -- COM-relative (state-side) evaluation, spec Section 4 ------------------

    def _require_root(self) -> str:
        if self.root_rotation is None:
            raise BodyKinematicsError("this model has no sagittal root decomposition (root_rotation=None)")
        return self.root_rotation

    def _assemble(self, theta: Mapping[str, float], phi: float, translations: Sequence[float]) -> dict[str, float]:
        root = self._require_root()
        extra = sorted(set(theta) - set(self.theta_coordinates))
        missing = sorted(set(self.theta_coordinates) - set(theta))
        if extra or missing:
            raise BodyKinematicsError(f"theta must give exactly {self.theta_coordinates}: extra {extra}, "
                                      f"missing {missing}")
        out = {c: float(theta[c]) for c in self.theta_coordinates}
        out[root] = float(phi)
        for c, t in zip(self.root_translations, translations, strict=True):
            out[c] = float(t)
        return out

    def evaluate_com_state(self, theta: Mapping[str, float], theta_dot: Mapping[str, float], phi: float,
                           phi_dot: float, com_xy_m: Sequence[float], com_velocity_xy_m_s: Sequence[float]
                           ) -> BodyKinematicsState:
        """Evaluate from the global state ``(x_COM, y_COM, v_x, v_y, phi, phi_dot)`` and prescribed ``theta``.

        The root translations are **recovered** from the COM-relative pelvis
        transform (spec Section 33): ``c(q) = c0(theta, phi) + (t_x, t_y, 0)``
        exactly, so ``t = c_state - c0`` and ``t_dot = v_state - J_c0 qdot``.
        No COM position correction is imposed; the returned state's COM equals
        the given one to round-off.
        """
        zero = [0.0] * len(self.root_translations)
        q0 = self._assemble(theta, phi, zero)
        qd0 = self._assemble(theta_dot, phi_dot, zero)
        base = self.evaluate(q0, qd0)
        cxy = np.asarray(com_xy_m, dtype=float)
        vxy = np.asarray(com_velocity_xy_m_s, dtype=float)
        k = len(self.root_translations)
        if cxy.shape != (k,) or vxy.shape != (k,):
            raise BodyKinematicsError(f"COM position and velocity must have {k} components")
        t = cxy - base.human_com_L_m[:k]
        tdot = vxy - base.human_com_velocity_L_m_s[:k]
        return self.evaluate(self._assemble(theta, phi, t), self._assemble(theta_dot, phi_dot, tdot))

    def ranges(self) -> dict[str, tuple[float, float]]:
        """Template coordinate ranges of the free coordinates (rad or m)."""
        return {c: self.kin.ranges[c] for c in self.coordinates}


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TrajectoryKinematics:
    """Human-body-only quantities along a prescribed trajectory (one row per sample time)."""

    coordinates: tuple[str, ...]
    t_s: np.ndarray
    q: np.ndarray
    qdot: np.ndarray
    human_mass_kg: float
    human_com_L_m: np.ndarray
    human_com_velocity_L_m_s: np.ndarray
    human_angular_momentum_about_human_com_L_kg_m2_s: np.ndarray
    I_eff_kg_m2: np.ndarray | None
    h_shape_kg_m2_s: np.ndarray | None
    ranges: Mapping[str, tuple[float, float]]
    source: str

    @classmethod
    def from_arrays(cls, model: BodyKinematicsModel, t_s: Any, q: Any, qdot: Any,
                    source: str) -> TrajectoryKinematics:
        """Evaluate ``model`` at each row of ``q``/``qdot`` (``(k, n)``, model coordinate order)."""
        t = np.atleast_1d(np.asarray(t_s, dtype=float))
        qa = np.atleast_2d(np.asarray(q, dtype=float))
        qda = np.atleast_2d(np.asarray(qdot, dtype=float))
        n = len(model.coordinates)
        if qa.shape != (t.size, n) or qda.shape != (t.size, n):
            raise BodyKinematicsError(f"q and qdot must have shape ({t.size}, {n})")
        states = [model.evaluate(qa[i], qda[i]) for i in range(t.size)]
        decomposed = model.root_rotation is not None
        return cls(
            coordinates=model.coordinates, t_s=_ro(t), q=_ro(qa), qdot=_ro(qda), human_mass_kg=model.human_mass_kg,
            human_com_L_m=_ro([s.human_com_L_m for s in states]),
            human_com_velocity_L_m_s=_ro([s.human_com_velocity_L_m_s for s in states]),
            human_angular_momentum_about_human_com_L_kg_m2_s=_ro(
                [s.human_angular_momentum_about_human_com_L_kg_m2_s for s in states]),
            I_eff_kg_m2=_ro([s.I_eff_kg_m2 for s in states]) if decomposed else None,
            h_shape_kg_m2_s=_ro([s.h_shape_kg_m2_s for s in states]) if decomposed else None,
            ranges=model.ranges(), source=source)

    @classmethod
    def from_fit(cls, model: BodyKinematicsModel, fit: Any, t_s: Any) -> TrajectoryKinematics:
        """Evaluate a BIO-04 :class:`~.trajectory_fitting.TrajectoryFit` analytically (``q`` and ``q_dot``).

        Velocities come from the fit's analytic derivative, never from finite
        differences of angles. The fit must provide every free coordinate.
        """
        missing = sorted(set(model.coordinates) - set(fit.coordinate_names))
        if missing:
            raise BodyKinematicsError(f"the trajectory fit lacks free coordinates {missing}")
        t = np.atleast_1d(np.asarray(t_s, dtype=float))
        q = fit.evaluate(t, 0, model.coordinates)
        qd = fit.evaluate(t, 1, model.coordinates)
        return cls.from_arrays(model, t, q, qd, f"BIO-04 trajectory fit ({fit.settings.description})")

    def range_diagnostics(self) -> list[dict[str, Any]]:
        """Samples outside the template coordinate ranges (spec Section 33.1 S6(a)): flagged, never clamped."""
        out = []
        for j, c in enumerate(self.coordinates):
            lo, hi = self.ranges[c]
            below = np.flatnonzero(self.q[:, j] < lo)
            above = np.flatnonzero(self.q[:, j] > hi)
            out.append({"coordinate": c, "range": [lo, hi], "n_samples": int(self.t_s.size),
                        "n_below": int(below.size), "n_above": int(above.size),
                        "t_below_s": self.t_s[below].tolist(), "t_above_s": self.t_s[above].tolist()})
        return out

    def report(self) -> dict[str, Any]:
        """JSON-ready summary (human-body-only quantities; frame L; SI)."""
        rep: dict[str, Any] = {
            "schema": "rcv-bio05-body-kinematics/1",
            "source": self.source,
            "frame": "L = OpenSim ground: x forward, y up, z right; SI units",
            "mass_accounting": "human body only; shoe mass and momentum NOT included (spec Sections 3, 5, 33)",
            "human_mass_kg": self.human_mass_kg,
            "n_samples": int(self.t_s.size),
            "range_diagnostics": [d for d in self.range_diagnostics() if d["n_below"] or d["n_above"]],
        }
        if self.I_eff_kg_m2 is not None:
            rep["I_eff_kg_m2"] = {"min": float(self.I_eff_kg_m2.min()), "max": float(self.I_eff_kg_m2.max())}
            assert self.h_shape_kg_m2_s is not None
            rep["h_shape_kg_m2_s"] = {"min": float(self.h_shape_kg_m2_s.min()),
                                      "max": float(self.h_shape_kg_m2_s.max())}
        return rep
