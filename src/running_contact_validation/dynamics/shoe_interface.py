"""Shoe-component input contract: attachment motion and shoe definition (FE-09).

Pure NumPy. This module defines the **inputs** of the standalone shoe FE
component (issue #18): the prescribed foot–shoe attachment motion history and
the shoe definition (reference geometry, foam-region assignments, independent
material parameters, plate properties and contact configuration). The
time-stepping driver and the outputs are in
:mod:`running_contact_validation.dynamics.shoe_component`; the ground-wrench
resultants are in :mod:`running_contact_validation.dynamics.ground_wrench`.
The full conventions are documented in ``docs/shoe_component_interface.md``.

**Status: approved contract (FE-09).** The lab frame comes from
``docs/scientific_specification.md`` Sections 3 and 27. The attachment-frame
definition, the moment reference points and the kinematics policy below were
approved in the PR #37 review and are recorded in Section 30.

Frames (SI units, sagittal plane, counterclockwise rotation positive)
---------------------------------------------------------------------
* **Lab frame** ``L`` (approved, Sections 3 and 27): inertial, ``x`` forward,
  ``y`` upward. Every input and output time history is expressed in ``L``.
* **Shoe reference frame** ``S``: the frame in which the reference
  (undeformed, stress-free) FE geometry ``X`` is given. ``X_1`` is the
  heel-to-toe coordinate used by the width profiles ``b(X)``; ``X_2`` points
  from the outsole towards the upper. ``S`` is body-fixed to the foot.
* **Attachment frame** ``A`` (Section 30): rigidly fixed to the anatomical
  foot and coincident with ``S`` up to the choice of origin. Its origin is the
  shoe-frame point ``X_O`` (:attr:`ShoeDefinition.attachment_origin`). The
  prescribed motion gives the lab position ``r(t)`` of that origin and the
  rotation angle ``phi(t)`` from ``L``'s ``x`` axis to ``S``'s ``X_1`` axis.

Rigid foot–shoe attachment (approved initially, Section 6): every attachment
node follows the foot exactly,

    x_k(t)  = r(t) + R(phi) (X_k - X_O)
    v_k(t)  = v_r + omega k x (x_k - r)
    a_k(t)  = a_r + alpha k x (x_k - r) - omega^2 (x_k - r)

with ``R(phi) = [[cos, -sin], [sin, cos]]``, ``omega = phi_dot`` and
``alpha = phi_ddot`` (:func:`rigid_point_kinematics`).

Kinematics policy (Section 30; interpolation remains an open gate)
------------------------------------------------------------
Only the ``"sampled"`` policy exists: the caller supplies the pose **and** the
linear/angular velocity (optionally the accelerations) at every time of the
grid, the solver steps exactly between consecutive grid times, and nothing is
interpolated or numerically differentiated. :func:`check_kinematic_consistency`
rejects velocity histories that do not integrate to the pose history (wrong
units, sign or time alignment). An interpolation or differentiation policy is
**not** selected here.

Predictive-input boundary (spec Section 1)
------------------------------------------
No field accepts measured ground reaction forces, moments, centre of pressure
or force-derived gait events, and :meth:`AttachmentMotion.from_mapping`
rejects such channels by name (:class:`ProhibitedInputError`).

Units: m, s, rad, kg, N, m/s, rad/s, m/s^2, rad/s^2. Inputs must declare their
units, and anything other than the SI unit expected for each channel is
rejected (no conversion is performed).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from running_contact_validation.contact.friction_candidates import FrictionLaw
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.fe.foam_regions import FoamRegionMap
from running_contact_validation.fe.plate_section import PlateSection
from running_contact_validation.fe.width import WidthProfile

__all__ = [
    "CONTACT_METHODS",
    "KINEMATICS_POLICIES",
    "MOTION_UNITS",
    "PRODUCTION_FRICTION_LAWS",
    "PROHIBITED_INPUT_TOKENS",
    "AttachmentMotion",
    "ContactConfiguration",
    "InterfaceValidationError",
    "MassProperties",
    "PlateDefinition",
    "ProhibitedInputError",
    "ReferenceMesh",
    "ShoeDefinition",
    "UnitError",
    "check_kinematic_consistency",
    "rigid_point_kinematics",
    "rotation",
    "shoe_mass_properties",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

#: SI unit expected for each attachment-motion channel.
MOTION_UNITS: dict[str, str] = {
    "time": "s",
    "position": "m",
    "angle": "rad",
    "velocity": "m/s",
    "angular_velocity": "rad/s",
    "acceleration": "m/s^2",
    "angular_acceleration": "rad/s^2",
}

#: Kinematics policies. Only ``"sampled"`` (no interpolation) is implemented.
KINEMATICS_POLICIES = ("sampled",)

#: Normal-contact enforcement methods (spec Sections 25.3 and 26).
CONTACT_METHODS = ("exact", "penalty")

#: Tangential laws accepted by the shoe component (spec Section 32):
#: frictionless, or exact Coulomb with the exact normal contact.
PRODUCTION_FRICTION_LAWS = ("frictionless", "coulomb")

#: Lower-case name fragments that identify measured force-plate channels or
#: force-derived events. Any input channel containing one is refused.
PROHIBITED_INPUT_TOKENS = (
    "grf",
    "force",
    "moment",
    "torque",
    "cop",
    "pressure",
    "reaction",
    "wrench",
    "impulse",
    "force_plate",
    "event",
    "touchdown",
    "takeoff",
    "toe_off",
    "heel_strike",
)


class InterfaceValidationError(ValueError):
    """Inconsistent or incomplete shoe-component input."""


class UnitError(InterfaceValidationError):
    """A channel is not declared in the required SI unit."""


class ProhibitedInputError(InterfaceValidationError):
    """A measured GRF / moment / COP / force-derived channel was supplied as input."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _array(value, name: str, shape: tuple, dtype=np.float64) -> np.ndarray:
    """Copy ``value`` to a read-only array of ``shape`` (``-1`` = any) with finite entries."""
    try:
        a = np.array(value, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise InterfaceValidationError(f"{name} must be numeric") from exc
    if a.ndim != len(shape) or any(
        s != -1 and s != d for s, d in zip(shape, a.shape, strict=True)
    ):
        want = "(" + ", ".join("N" if s == -1 else str(s) for s in shape) + ")"
        raise InterfaceValidationError(f"{name} must have shape {want}; got {a.shape}")
    if dtype is np.float64 and not np.all(np.isfinite(a)):
        raise InterfaceValidationError(f"{name} must be finite")
    a.setflags(write=False)
    return a


def _vec2(value, name: str) -> tuple[float, float]:
    a = _array(value, name, (2,))
    return (float(a[0]), float(a[1]))


def rotation(phi: npt.ArrayLike) -> FloatArray:
    """``R(phi)`` (..., 2, 2) for counterclockwise angles ``phi`` [rad]."""
    p = np.asarray(phi, dtype=np.float64)
    c, s = np.cos(p), np.sin(p)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def _perp(v: FloatArray) -> FloatArray:
    """``k x v`` for planar vectors (..., 2)."""
    return np.stack([-v[..., 1], v[..., 0]], -1)


def rigid_point_kinematics(
    X: npt.ArrayLike,
    origin: npt.ArrayLike,
    position: npt.ArrayLike,
    angle: float,
    velocity: npt.ArrayLike,
    angular_velocity: float,
    acceleration: npt.ArrayLike | None = None,
    angular_acceleration: float | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray | None]:
    """Lab position, velocity and acceleration of shoe-frame points ``X`` (k, 2).

    ``origin`` is ``X_O`` (shoe frame); ``position``, ``angle``, ``velocity``,
    ``angular_velocity`` (and optionally the accelerations) describe the
    attachment frame in the lab frame. The acceleration is ``None`` unless
    both accelerations are given.
    """
    Xa = np.asarray(X, dtype=np.float64)
    rel = (Xa - np.asarray(origin, dtype=np.float64)) @ rotation(angle).T
    x = np.asarray(position, dtype=np.float64) + rel
    w = float(angular_velocity)
    v = np.asarray(velocity, dtype=np.float64) + w * _perp(rel)
    if acceleration is None or angular_acceleration is None:
        return x, v, None
    a = (
        np.asarray(acceleration, dtype=np.float64)
        + float(angular_acceleration) * _perp(rel)
        - w * w * rel
    )
    return x, v, a


# --------------------------------------------------------------------------
# Attachment motion
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AttachmentMotion:
    """Prescribed rigid foot–shoe attachment motion on a time grid (lab frame).

    Attributes
    ----------
    time:
        Strictly increasing time grid ``t_i`` (N,) [s], ``N >= 2``.
    position:
        Lab position ``r(t_i)`` of the attachment origin ``X_O`` (N, 2) [m].
    angle:
        Rotation ``phi(t_i)`` of the shoe frame relative to the lab frame (N,)
        [rad], counterclockwise positive and continuous (unwrapped: successive
        samples may not differ by more than pi).
    velocity, angular_velocity:
        ``r_dot`` (N, 2) [m/s] and ``phi_dot`` (N,) [rad/s] at the grid times.
    units:
        Declared unit of every supplied channel; must equal
        :data:`MOTION_UNITS` for each of them.
    acceleration, angular_acceleration:
        Optional ``r_ddot`` (N, 2) [m/s^2] and ``phi_ddot`` (N,) [rad/s^2];
        both or neither.
    frame:
        Must be ``"lab"`` (belt-frame input is not accepted; transform it
        with :func:`running_contact_validation.contact.ground_motion.to_frame`).
    policy:
        Kinematics policy; must be one of :data:`KINEMATICS_POLICIES`.
    """

    time: FloatArray
    position: FloatArray
    angle: FloatArray
    velocity: FloatArray
    angular_velocity: FloatArray
    units: Mapping[str, str]
    acceleration: FloatArray | None = None
    angular_acceleration: FloatArray | None = None
    frame: str = "lab"
    policy: str = "sampled"

    def __post_init__(self) -> None:
        t = _array(self.time, "time", (-1,))
        n = t.size
        if n < 2:
            raise InterfaceValidationError("the time grid needs at least two samples")
        if not np.all(np.diff(t) > 0.0):
            raise InterfaceValidationError(
                "the time grid must be strictly increasing (monotone, no repeats)"
            )
        object.__setattr__(self, "time", t)
        for name, shape in (
            ("position", (n, 2)),
            ("angle", (n,)),
            ("velocity", (n, 2)),
            ("angular_velocity", (n,)),
        ):
            object.__setattr__(self, name, _array(getattr(self, name), name, shape))
        has_a = self.acceleration is not None
        if has_a != (self.angular_acceleration is not None):
            raise InterfaceValidationError(
                "acceleration and angular_acceleration must be given together"
            )
        if has_a:
            object.__setattr__(
                self, "acceleration", _array(self.acceleration, "acceleration", (n, 2))
            )
            object.__setattr__(
                self,
                "angular_acceleration",
                _array(self.angular_acceleration, "angular_acceleration", (n,)),
            )
        if np.any(np.abs(np.diff(self.angle)) > math.pi):
            raise InterfaceValidationError(
                "angle jumps by more than pi between samples; supply an unwrapped angle"
            )
        if self.frame != "lab":
            raise InterfaceValidationError(
                f"attachment motion must be given in the lab frame; got frame={self.frame!r}"
            )
        if self.policy not in KINEMATICS_POLICIES:
            raise InterfaceValidationError(
                f"unknown kinematics policy {self.policy!r}; implemented: {KINEMATICS_POLICIES} "
                "(interpolation policies need approval)"
            )
        self._check_units()

    def _check_units(self) -> None:
        if not isinstance(self.units, Mapping):
            raise UnitError("units must be a mapping from channel name to unit string")
        channels = [k for k in MOTION_UNITS if getattr(self, k) is not None]
        unknown = sorted(set(self.units) - set(MOTION_UNITS))
        if unknown:
            raise UnitError(f"units given for unknown channels {unknown}")
        for k in channels:
            if k not in self.units:
                raise UnitError(f"no unit declared for channel {k!r}")
            if self.units[k] != MOTION_UNITS[k]:
                raise UnitError(
                    f"channel {k!r} must be in {MOTION_UNITS[k]!r} (SI); declared "
                    f"{self.units[k]!r}. Convert before calling; no conversion is applied."
                )
        extra = sorted(k for k in self.units if getattr(self, k) is None)
        if extra:
            raise UnitError(
                f"units declared for channels that were not supplied: {extra}"
            )
        object.__setattr__(self, "units", dict(self.units))

    # ----------------------------------------------------------- factories

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> AttachmentMotion:
        """Build from a mapping of channel arrays plus ``"units"`` (and optional ``"frame"``, ``"policy"``).

        Channels whose name identifies a measured force-plate quantity or a
        force-derived event (:data:`PROHIBITED_INPUT_TOKENS`) raise
        :class:`ProhibitedInputError`; other unknown keys raise
        :class:`InterfaceValidationError`.
        """
        allowed = set(MOTION_UNITS) | {"units", "frame", "policy"}
        for key in data:
            low = str(key).lower()
            if key not in allowed and any(
                tok in low for tok in PROHIBITED_INPUT_TOKENS
            ):
                raise ProhibitedInputError(
                    f"input channel {key!r} looks like a measured ground-reaction or "
                    "force-derived quantity; such data may not drive the shoe model "
                    "(docs/scientific_specification.md Section 1)"
                )
        unknown = sorted(str(k) for k in data if k not in allowed)
        if unknown:
            raise InterfaceValidationError(
                f"unknown attachment-motion channels {unknown}"
            )
        if "units" not in data:
            raise UnitError("attachment motion must declare its units")
        return cls(**{str(k): v for k, v in data.items()})  # type: ignore[arg-type]

    # ---------------------------------------------------------- properties

    @property
    def n_samples(self) -> int:
        return int(self.time.size)

    @property
    def has_acceleration(self) -> bool:
        return self.acceleration is not None

    def sample(self, i: int) -> dict[str, object]:
        """Pose, velocity (and acceleration) at grid index ``i``."""
        out: dict[str, object] = {
            "time": float(self.time[i]),
            "position": self.position[i],
            "angle": float(self.angle[i]),
            "velocity": self.velocity[i],
            "angular_velocity": float(self.angular_velocity[i]),
            "acceleration": None,
            "angular_acceleration": None,
        }
        if self.acceleration is not None and self.angular_acceleration is not None:
            out["acceleration"] = self.acceleration[i]
            out["angular_acceleration"] = float(self.angular_acceleration[i])
        return out


def check_kinematic_consistency(
    motion: AttachmentMotion,
    rtol: float = 1e-3,
    atol_position: float = 1e-12,
    atol_angle: float = 1e-12,
) -> dict[str, float]:
    """Check that the supplied rates integrate to the supplied pose history.

    Per interval ``h = t_{i+1} - t_i`` the residual is the trapezoidal rule,
    with the Euler–Maclaurin end correction when accelerations are supplied,

        e = q_{i+1} - q_i - h/2 (q_dot_i + q_dot_{i+1}) [+ h^2/12 (q_ddot_{i+1} - q_ddot_i)],

    which is O(h^3) (O(h^5) with the correction) for smooth motion. With
    accelerations, ``Delta q_dot`` is checked against ``h/2 (q_ddot_i +
    q_ddot_{i+1})`` the same way. A residual larger than ``rtol`` times the
    channel scale (the largest interval increment ``|Delta q| + h/2
    (|q_dot_i| + |q_dot_{i+1}|)`` over the grid, vector norms, so rates
    passing through zero are not over-weighted) plus the absolute tolerance
    raises :class:`InterfaceValidationError`. This is a
    **data-integrity** check (it catches unit, sign and time-alignment errors,
    e.g. a velocity in mm/s next to a position in m); it is not a scientific
    verification tolerance. Returns the largest residual relative to the
    channel scale, per check.
    """
    t = motion.time
    h = np.diff(t)
    checks = [
        (
            "position",
            motion.position,
            motion.velocity,
            motion.acceleration,
            atol_position,
        ),
        (
            "angle",
            motion.angle[:, None],
            motion.angular_velocity[:, None],
            None
            if motion.angular_acceleration is None
            else motion.angular_acceleration[:, None],
            atol_angle,
        ),
    ]
    if motion.acceleration is not None and motion.angular_acceleration is not None:
        checks += [
            ("velocity", motion.velocity, motion.acceleration, None, atol_position),
            (
                "angular_velocity",
                motion.angular_velocity[:, None],
                motion.angular_acceleration[:, None],
                None,
                atol_angle,
            ),
        ]
    worst: dict[str, float] = {}
    for name, q, qd, qdd, atol in checks:
        dq = np.diff(q, axis=0)
        mean_rate = 0.5 * (qd[1:] + qd[:-1])
        e = dq - h[:, None] * mean_rate
        if qdd is not None:
            e = e + (h * h / 12.0)[:, None] * (qdd[1:] - qdd[:-1])
        nrm = np.linalg.norm
        scale = (
            nrm(dq, axis=1) + 0.5 * h * (nrm(qd[1:], axis=1) + nrm(qd[:-1], axis=1))
        )[:, None]
        ref = float(np.max(scale))  # channel scale: largest interval increment
        bad = np.abs(e) > rtol * ref + atol
        worst[name] = float(np.max(np.abs(e))) / ref if ref > 0.0 else 0.0
        if np.any(bad):
            i = int(np.argwhere(bad)[0, 0])
            raise InterfaceValidationError(
                f"{name} rates are inconsistent with the {name} history on interval "
                f"[{t[i]:.6g}, {t[i + 1]:.6g}] s: residual {float(np.max(np.abs(e[i]))):.3e} "
                f"exceeds rtol={rtol:g} x channel scale {ref:.3e}. "
                "Check units, signs and time alignment."
            )
    return worst


# --------------------------------------------------------------------------
# Shoe definition
# --------------------------------------------------------------------------


def _index_set(value, name: str, n_nodes: int) -> IntArray:
    a = _array(value, name, (-1,), dtype=np.int64)
    if a.size == 0:
        raise InterfaceValidationError(f"{name} must not be empty")
    if np.unique(a).size != a.size:
        raise InterfaceValidationError(f"{name} must not contain repeated nodes")
    if a.min() < 0 or a.max() >= n_nodes:
        raise InterfaceValidationError(
            f"{name} contains node indices outside [0, {n_nodes})"
        )
    return a


@dataclass(frozen=True)
class ReferenceMesh:
    """Reference (undeformed) shoe geometry in the shoe frame ``S``.

    A conforming mesh of straight-sided triangles describing the foam domain
    (the plate slot is excluded, spec Section 28). The displacement element
    order used by an FE backend is a backend setting; these triangles define
    the reference geometry, the region assignment and the node sets of the
    interface.

    Attributes
    ----------
    nodes:
        Reference coordinates ``X`` (n, 2) [m].
    triangles:
        Node indices (m, 3), counterclockwise (positive area).
    cell_regions:
        Foam-region identifier of each triangle (m,), keys of the
        :class:`~running_contact_validation.fe.foam_regions.FoamRegionMap`.
    contact_nodes:
        Candidate ground-contact (outsole boundary) nodes.
    attachment_nodes:
        Nodes rigidly attached to the foot (upper interface).
    """

    nodes: FloatArray
    triangles: IntArray
    cell_regions: IntArray
    contact_nodes: IntArray
    attachment_nodes: IntArray

    def __post_init__(self) -> None:
        X = _array(self.nodes, "nodes", (-1, 2))
        n = X.shape[0]
        tri = _array(self.triangles, "triangles", (-1, 3), dtype=np.int64)
        if tri.shape[0] == 0:
            raise InterfaceValidationError("the mesh has no triangles")
        if tri.min() < 0 or tri.max() >= n:
            raise InterfaceValidationError(
                "triangles reference nodes outside the node array"
            )
        reg = _array(self.cell_regions, "cell_regions", (tri.shape[0],), dtype=np.int64)
        if reg.min() < 0:
            raise InterfaceValidationError(
                "cell region identifiers must be non-negative"
            )
        d1 = X[tri[:, 1]] - X[tri[:, 0]]
        d2 = X[tri[:, 2]] - X[tri[:, 0]]
        area2 = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        scale = np.max(np.ptp(X, axis=0)) ** 2
        if np.any(area2 <= 1e-14 * scale):
            k = int(np.argmin(area2))
            raise InterfaceValidationError(
                f"triangle {k} is inverted or degenerate (signed area {0.5 * area2[k]:.3e} m^2); "
                "triangles must be counterclockwise"
            )
        if np.unique(tri).size != n:
            raise InterfaceValidationError(
                "every node must belong to at least one triangle"
            )
        c = _index_set(self.contact_nodes, "contact_nodes", n)
        a = _index_set(self.attachment_nodes, "attachment_nodes", n)
        if np.intersect1d(c, a).size:
            raise InterfaceValidationError(
                "a node cannot be both a ground-contact node and a rigid attachment node"
            )
        for name, val in (
            ("nodes", X),
            ("triangles", tri),
            ("cell_regions", reg),
            ("contact_nodes", c),
            ("attachment_nodes", a),
        ):
            object.__setattr__(self, name, val)

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def regions(self) -> frozenset[int]:
        return frozenset(int(r) for r in np.unique(self.cell_regions))


@dataclass(frozen=True)
class PlateDefinition:
    """Whole-plate carbon beam: sectional properties and reference mid-line (shoe frame).

    ``midline`` (k, 2) [m] is the reference plate mid-line polyline ordered
    by increasing arc length ``S`` from ``S = 0``; ``thickness`` [m] is the
    slot thickness ``h`` (Section 28). ``section`` holds the whole-plate
    ``EA(S)``, ``EI(S)``, ``mu(S)``; they are never multiplied by a width.
    """

    section: PlateSection
    midline: FloatArray
    thickness: float

    def __post_init__(self) -> None:
        if not isinstance(self.section, PlateSection):
            raise InterfaceValidationError("plate section must be a PlateSection")
        m = _array(self.midline, "plate midline", (-1, 2))
        if m.shape[0] < 2:
            raise InterfaceValidationError(
                "the plate mid-line needs at least two points"
            )
        if np.any(np.linalg.norm(np.diff(m, axis=0), axis=1) <= 0.0):
            raise InterfaceValidationError("plate mid-line has repeated points")
        h = float(self.thickness)
        if not (math.isfinite(h) and h > 0.0):
            raise InterfaceValidationError(
                f"plate thickness must be finite and > 0 m; got {h}"
            )
        object.__setattr__(self, "midline", m)
        object.__setattr__(self, "thickness", h)

    @property
    def arc_length(self) -> FloatArray:
        """Reference arc length ``S`` at the mid-line points [m]."""
        return np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(self.midline, axis=0), axis=1))]
        )


@dataclass(frozen=True)
class ContactConfiguration:
    """Ground-contact configuration of the shoe component.

    ``ground`` is the flat rigid ground with its (constant) lab velocity
    (Section 27); ``contact_width`` the explicit contact width ``b_c(X)``
    (Section 26: never silently equated to the midsole width). ``method`` is
    ``"exact"`` (production, Section 26; level ground only) or ``"penalty"``
    (verification baseline, Section 25.3; requires ``penalty``).

    ``friction`` is the tangential law (Section 32). ``None`` or
    ``FrictionLaw.frictionless()`` keeps the frictionless model (Section 26),
    which is the default and the regression option. ``FrictionLaw.coulomb(mu)``
    selects exact Coulomb stick/slip/open on the belt-relative slip increment.
    It requires ``method="exact"``, and ``mu`` must come from independent
    tribology tests or a documented source, recorded in
    ``FrictionLaw.provenance`` (Section 1). The regularized and
    tangential-penalty candidates are not production laws and are refused.
    """

    ground: GroundMotion
    contact_width: WidthProfile
    method: str = "exact"
    penalty: NormalPenaltyParameters | None = None
    friction: FrictionLaw | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ground, GroundMotion):
            raise InterfaceValidationError("ground must be a GroundMotion")
        if not isinstance(self.contact_width, WidthProfile):
            raise InterfaceValidationError(
                "contact_width must be an explicit WidthProfile"
            )
        if self.method not in CONTACT_METHODS:
            raise InterfaceValidationError(
                f"unknown contact method {self.method!r}; expected one of {CONTACT_METHODS}"
            )
        if self.method == "exact":
            if self.ground.normal != (0.0, 1.0):
                raise InterfaceValidationError(
                    "exact unilateral contact requires level ground (normal (0, 1)); Section 26"
                )
            if self.penalty is not None:
                raise InterfaceValidationError(
                    "penalty parameters given with method='exact'"
                )
        elif not isinstance(self.penalty, NormalPenaltyParameters):
            raise InterfaceValidationError(
                "method='penalty' requires NormalPenaltyParameters"
            )
        if self.friction is not None:
            if not isinstance(self.friction, FrictionLaw):
                raise InterfaceValidationError(
                    "friction must be None or a FrictionLaw (spec Section 32)"
                )
            if self.friction.kind not in PRODUCTION_FRICTION_LAWS:
                raise InterfaceValidationError(
                    f"friction law {self.friction.kind!r} is not approved for the shoe "
                    f"component; use one of {PRODUCTION_FRICTION_LAWS} (spec Section 32)"
                )
            if self.friction.kind == "coulomb" and self.method != "exact":
                raise InterfaceValidationError(
                    "Coulomb friction requires the exact normal contact (method='exact'; Section 32)"
                )
        if not self.ground.is_tangential:
            raise InterfaceValidationError(
                "the ground velocity must be tangential to the surface (Section 27 gate 4)"
            )


@dataclass(frozen=True)
class ShoeDefinition:
    """Complete, independently parameterized definition of the shoe component.

    Attributes
    ----------
    mesh:
        Reference geometry, foam-region tags and interface node sets.
    foam:
        Independent parameters (density, hyperfoam, viscosity) of every foam
        region; its keys must equal the region tags used by ``mesh``.
    width:
        Midsole effective width ``b(X)`` (reference heel-to-toe coordinate).
    contact:
        Ground-contact configuration.
    plate:
        Whole-plate beam, or ``None`` for a plate-less benchmark.
    attachment_origin:
        Shoe-frame point ``X_O`` whose lab position is the prescribed
        ``r(t)`` [m].
    gravity:
        Lab-frame gravitational acceleration [m/s^2] (Section 3 default).
    """

    mesh: ReferenceMesh
    foam: FoamRegionMap
    width: WidthProfile
    contact: ContactConfiguration
    plate: PlateDefinition | None = None
    attachment_origin: tuple[float, float] = (0.0, 0.0)
    gravity: tuple[float, float] = (0.0, -9.80665)
    source: str = field(default="")

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, ReferenceMesh):
            raise InterfaceValidationError("mesh must be a ReferenceMesh")
        if not isinstance(self.foam, FoamRegionMap):
            raise InterfaceValidationError("foam must be a FoamRegionMap")
        if not isinstance(self.width, WidthProfile):
            raise InterfaceValidationError("width must be a WidthProfile")
        if not isinstance(self.contact, ContactConfiguration):
            raise InterfaceValidationError("contact must be a ContactConfiguration")
        if self.plate is not None and not isinstance(self.plate, PlateDefinition):
            raise InterfaceValidationError("plate must be a PlateDefinition or None")
        used, given = self.mesh.regions, frozenset(self.foam)
        if used - given:
            raise InterfaceValidationError(
                f"mesh regions {sorted(used - given)} have no foam material parameters"
            )
        if given - used:
            raise InterfaceValidationError(
                f"foam parameters for regions {sorted(given - used)} are not used by any cell"
            )
        X1 = self.mesh.nodes[:, 0]
        self._check_range(self.width, X1, "midsole width b(X)", "mesh")
        self._check_range(
            self.contact.contact_width,
            X1[self.mesh.contact_nodes],
            "contact width b_c(X)",
            "contact nodes",
        )
        object.__setattr__(
            self,
            "attachment_origin",
            _vec2(self.attachment_origin, "attachment_origin"),
        )
        object.__setattr__(self, "gravity", _vec2(self.gravity, "gravity"))

    @staticmethod
    def _check_range(
        profile: WidthProfile, X: FloatArray, what: str, where: str
    ) -> None:
        lo, hi = profile.X_range
        tol = 1e-12 * max(1.0, abs(lo), abs(hi))
        if X.min() < lo - tol or X.max() > hi + tol:
            raise InterfaceValidationError(
                f"{what} is defined on [{lo:.6g}, {hi:.6g}] m but the {where} span "
                f"[{X.min():.6g}, {X.max():.6g}] m (no extrapolation)"
            )


# --------------------------------------------------------------------------
# Mass accounting
# --------------------------------------------------------------------------

# Dunavant degree-4 rule on the reference triangle (barycentric, weights sum to 1).
_A, _B = 0.445948490915965, 0.091576213509771
_WA, _WB = 0.223381589678011, 0.109951743655322
_TRI_BARY = np.array(
    [
        [_A, _A, 1 - 2 * _A],
        [_A, 1 - 2 * _A, _A],
        [1 - 2 * _A, _A, _A],
        [_B, _B, 1 - 2 * _B],
        [_B, 1 - 2 * _B, _B],
        [1 - 2 * _B, _B, _B],
    ]
)
_TRI_W = np.array([_WA, _WA, _WA, _WB, _WB, _WB])
_GL_X, _GL_W = np.polynomial.legendre.leggauss(5)


@dataclass(frozen=True)
class MassProperties:
    """Reference-configuration mass bookkeeping of the shoe (shoe frame).

    Foam mass is ``sum_r int_r rho_r b(X) dA``; plate mass is ``int mu dS``;
    the foam mesh excludes the plate volume, so each is counted exactly once
    (Section 28). ``inertia`` is the polar moment of inertia about the shoe
    centre of mass ``center_of_mass`` [kg m^2] (plate rotary inertia ``j``
    included when given). The multibody model must use a foot segment mass
    that **excludes** the shoe; :meth:`total_with` adds the shoe once.
    """

    foam_region_masses: Mapping[int, float]
    foam_mass: float
    plate_mass: float
    mass: float
    center_of_mass: tuple[float, float]
    inertia: float

    def total_with(self, body_mass_excluding_shoe: float) -> float:
        """Whole-system mass ``m_body + m_shoe`` [kg]; ``m_body`` must exclude the shoe."""
        m = float(body_mass_excluding_shoe)
        if not (math.isfinite(m) and m >= 0.0):
            raise InterfaceValidationError("body mass must be finite and >= 0 kg")
        return m + self.mass


def shoe_mass_properties(definition: ShoeDefinition) -> MassProperties:
    """Mass, centre of mass and polar inertia of the reference shoe.

    Triangle integrals use a degree-4 quadrature at reference points, exact
    for ``rho b |X|^2`` with piecewise-linear ``b`` inside each cell (a width
    kink inside a cell is integrated approximately). Plate integrals use
    5-point Gauss–Legendre per mid-line segment.
    """
    mesh = definition.mesh
    X, tri = mesh.nodes, mesh.triangles
    P = np.einsum("qj,mjd->mqd", _TRI_BARY, X[tri])  # (m, q, 2)
    d1 = X[tri[:, 1]] - X[tri[:, 0]]
    d2 = X[tri[:, 2]] - X[tri[:, 0]]
    area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    rho = np.array([definition.foam[int(r)].density for r in mesh.cell_regions])
    b = np.asarray(definition.width(P[..., 0]), dtype=np.float64)
    w = (rho * area)[:, None] * _TRI_W[None, :] * b  # (m, q) [kg]
    region_m = {
        int(r): float(np.sum(w[mesh.cell_regions == r])) for r in definition.foam
    }
    m_f = float(np.sum(w))
    s0 = np.einsum("mq,mqd->d", w, P)
    s2 = float(np.einsum("mq,mqd->", w, P * P))
    m_p, sp0, sp2 = 0.0, np.zeros(2), 0.0
    if definition.plate is not None:
        pl = definition.plate
        S = pl.arc_length
        for k in range(S.size - 1):
            L = S[k + 1] - S[k]
            xi = 0.5 * (_GL_X + 1.0)
            Sq = S[k] + L * xi
            Pq = pl.midline[k] + xi[:, None] * (pl.midline[k + 1] - pl.midline[k])
            props = pl.section.evaluate(Sq)
            mu = props["mu"]
            jq = props.get("j", np.zeros_like(mu))
            wq = 0.5 * L * _GL_W
            m_p += float(np.sum(wq * mu))
            sp0 += np.einsum("q,qd->d", wq * mu, Pq)
            sp2 += float(np.sum(wq * mu * np.sum(Pq * Pq, axis=1)) + np.sum(wq * jq))
    m = m_f + m_p
    c = (s0 + sp0) / m
    inertia = s2 + sp2 - m * float(c @ c)
    return MassProperties(
        foam_region_masses=region_m,
        foam_mass=m_f,
        plate_mass=m_p,
        mass=m,
        center_of_mass=(float(c[0]), float(c[1])),
        inertia=float(inertia),
    )
