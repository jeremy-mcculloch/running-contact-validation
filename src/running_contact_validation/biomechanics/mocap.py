"""Motion-capture prediction-input schema (BIO-01).

Pure NumPy. This module defines the versioned internal representation of
motion-capture **marker trajectories** that may drive the prediction side of
the pipeline: marker labels, raw 3D positions with declared units, the time
base, missing-sample flags, trial metadata, subject anthropometry, and the
coordinate-frame declaration. The full conventions are documented in
``docs/mocap_input_schema.md``.

Scope (issue #28)
-----------------
* **No processing.** Marker samples are stored exactly as supplied. Nothing is
  filtered, interpolated, gap-filled, resampled, or smoothed here. Unit
  conversion (:meth:`MarkerTrial.in_units`) and re-expression in the project
  lab frame (:meth:`MarkerTrial.in_project_frame`) are explicit, return new
  objects, and leave the original object unchanged.
* **No OpenSim IK, model scaling or marker-to-model mapping.** The marker set
  and its mapping are open (spec Section 33, remaining gate 4; D11). Labels
  are therefore free-form; :class:`MarkerAliasMap` only renames labels the
  caller maps explicitly.

Predictive-input boundary (spec Section 1)
------------------------------------------
A :class:`MarkerTrial` has no field that can hold ground reaction forces,
ground moments, centre of pressure (COP) or force-derived gait events. Marker
labels, anthropometric measurement names and serialized array keys that look
like such channels (:data:`PROHIBITED_CHANNEL_TOKENS`) are refused with
:class:`ProhibitedChannelError`. Force channels in lab exports are handled in
:mod:`running_contact_validation.biomechanics.mocap_adapters` (ignored on the
prediction path) and :mod:`running_contact_validation.validation.force_data`
(the separate validation-only object).

Frames
------
The project laboratory frame ``L`` is that of spec Sections 3 and 27: ``x``
forward (the direction the runner faces), ``y`` upward, and ``z = x × y``,
which points to the runner's right (the OpenSim ground convention). A trial's
source frame is declared with :class:`FrameDeclaration`, which states the
anatomical/lab direction of each source axis. Re-expression in ``L`` is a
signed axis permutation, so it is exact (no rounding).

Units
-----
Positions are stored in their declared unit (``"m"``, ``"cm"`` or ``"mm"``);
timestamps in ``"s"`` or ``"ms"``. Anything else raises :class:`UnitError`.
Consumers that require SI call :meth:`MarkerTrial.require_si`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

__all__ = [
    "ANTHROPOMETRY_SOURCES",
    "DEFAULT_TIMING_RTOL",
    "DIRECTIONS",
    "LENGTH_UNITS",
    "MASS_ONLY_SOURCES",
    "PROHIBITED_CHANNEL_TOKENS",
    "PROJECT_FRAME",
    "SCHEMA_VERSION",
    "SPEED_SOURCES",
    "TIME_UNITS",
    "TRIAL_MODES",
    "AnthropometricMeasurement",
    "DataProvenance",
    "DuplicateMarkerError",
    "FrameDeclaration",
    "MarkerAliasMap",
    "MarkerTrial",
    "MocapDataStatus",
    "MocapSchemaError",
    "ProhibitedChannelError",
    "SubjectAnthropometry",
    "TimestampError",
    "TrialMetadata",
    "UnitError",
    "convert_length",
    "convert_time",
    "looks_like_force_channel",
]

#: Version string written to, and required from, every serialized trial.
SCHEMA_VERSION = "rcv-mocap-input/1"

#: Accepted position units and their exact value in metres.
LENGTH_UNITS: dict[str, Fraction] = {
    "m": Fraction(1),
    "cm": Fraction(1, 100),
    "mm": Fraction(1, 1000),
}

#: Accepted time units and their exact value in seconds.
TIME_UNITS: dict[str, Fraction] = {"s": Fraction(1), "ms": Fraction(1, 1000)}

#: Direction words for :class:`FrameDeclaration`, with their unit vector in
#: the project frame ``L`` (x forward, y up, z right).
DIRECTIONS: dict[str, tuple[int, int, int]] = {
    "forward": (1, 0, 0),
    "backward": (-1, 0, 0),
    "up": (0, 1, 0),
    "down": (0, -1, 0),
    "right": (0, 0, 1),
    "left": (0, 0, -1),
}

#: Trial modes (spec Sections 2 and 27).
TRIAL_MODES = ("overground", "treadmill")

#: Accepted provenance of the nominal running speed. None of them derives the
#: speed from force-plate data.
SPEED_SOURCES = ("treadmill_setting", "timing_gates", "marker_derived", "synthetic")

#: Accepted provenance of anthropometric measurements. ``"force_plate_static"``
#: (body weight from a static standing force-plate trial, ``m = W / g``) is
#: accepted for masses only (spec Section 34); dynamic-trial force data never are.
ANTHROPOMETRY_SOURCES = (
    "scale",
    "force_plate_static",
    "stadiometer",
    "anthropometer",
    "tape",
    "caliper",
    "static_marker_trial",
    "self_report",
    "literature",
    "synthetic",
)

#: Default relative timing tolerance for classifying a time base as uniform:
#: ``|dt_k - T| <= rtol * T``, with ``T`` the nominal sampling period. A
#: bookkeeping threshold (it changes no sample), adjustable per call.
DEFAULT_TIMING_RTOL = 1e-3

#: Lower-case name fragments that identify ground-reaction force, moment, COP
#: or force-derived event channels (spec Section 1). Matching is on the label
#: with non-alphanumerics removed, so ``"L_GRF"`` and ``"LGroundReactionForce"``
#: both match.
PROHIBITED_CHANNEL_TOKENS = (
    "grf",
    "force",
    "moment",
    "torque",
    "pressure",
    "reaction",
    "wrench",
    "impulse",
    "power",
    "forceplate",
    "event",
    "touchdown",
    "takeoff",
    "toeoff",
    "heelstrike",
    "footstrike",
)

#: Short channel names matched as a whole label (after removing a side prefix,
#: separators and a trailing plate number): ``COP``, ``LCOP``, ``Fx1``,
#: ``FP2``, ``Mz`` ...
_PROHIBITED_SHORT = re.compile(
    r"^(l|r|left|right)?(cop[xyz]?|cp[xyz]?|fp|f[xyz]|m[xyz]|t[xyz])\d*$"
)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")

PROJECT_FRAME_AXES = ("forward", "up", "right")


class MocapSchemaError(ValueError):
    """Invalid or inconsistent motion-capture input."""


class UnitError(MocapSchemaError):
    """An undeclared or unsupported unit."""


class TimestampError(MocapSchemaError):
    """Timestamps that are not finite and strictly increasing."""


class DuplicateMarkerError(MocapSchemaError):
    """Two marker labels that coincide (after alias resolution, ignoring case)."""


class ProhibitedChannelError(MocapSchemaError):
    """A force / moment / COP / force-derived channel offered as prediction input."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def looks_like_force_channel(label: str) -> bool:
    """True if ``label`` names a GRF / moment / COP / force-derived channel.

    Defence in depth only: the primary safeguard is that the prediction schema
    has no force fields and that adapters route only declared marker channels.
    """
    flat = re.sub(r"[^a-z0-9]", "", label.lower())
    if any(tok in flat for tok in PROHIBITED_CHANNEL_TOKENS):
        return True
    return bool(_PROHIBITED_SHORT.match(flat))


def _check_not_prohibited(label: str, what: str) -> None:
    if looks_like_force_channel(label):
        raise ProhibitedChannelError(
            f"{what} {label!r} looks like a ground-reaction force, moment, COP or "
            "force-derived event channel; such data are validation-only (spec "
            "Section 1) and cannot enter the prediction input"
        )


def _check_id(value: str, what: str) -> str:
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        raise MocapSchemaError(
            f"{what} must be a non-empty identifier of letters, digits, '_', '.', "
            f"'-' (pseudonymous; no personal names); got {value!r}"
        )
    return value


def _scale_exact(values: np.ndarray, factor: Fraction) -> np.ndarray:
    """Multiply by an exact rational ``p/q`` with p or q equal to 1 (correctly rounded)."""
    if factor == 1:
        return values.copy()
    if factor.numerator == 1:
        return values / float(factor.denominator)
    if factor.denominator == 1:
        return values * float(factor.numerator)
    return values * float(factor.numerator) / float(factor.denominator)


def convert_length(values: npt.ArrayLike, from_unit: str, to_unit: str) -> np.ndarray:
    """Convert lengths between :data:`LENGTH_UNITS` (exact power-of-ten factors)."""
    for u in (from_unit, to_unit):
        if u not in LENGTH_UNITS:
            raise UnitError(f"length unit {u!r} is not one of {sorted(LENGTH_UNITS)}")
    a = np.asarray(values, dtype=np.float64)
    return _scale_exact(a, LENGTH_UNITS[from_unit] / LENGTH_UNITS[to_unit])


def convert_time(values: npt.ArrayLike, from_unit: str, to_unit: str) -> np.ndarray:
    """Convert times between :data:`TIME_UNITS` (exact power-of-ten factors)."""
    for u in (from_unit, to_unit):
        if u not in TIME_UNITS:
            raise UnitError(f"time unit {u!r} is not one of {sorted(TIME_UNITS)}")
    a = np.asarray(values, dtype=np.float64)
    return _scale_exact(a, TIME_UNITS[from_unit] / TIME_UNITS[to_unit])


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


# --------------------------------------------------------------------------
# Frame declaration
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FrameDeclaration:
    """Declared orientation of the source (capture) coordinate frame.

    ``axis_directions[i]`` is the direction (one of :data:`DIRECTIONS`) that
    source axis ``i`` points to, relative to the runner's facing direction
    (``"forward"``) and gravity (``"up"``). For an overground trial run
    towards the lab's ``-X``, source ``X`` is ``"backward"``. The three axes
    must cover forward/backward, up/down and right/left once each and be
    right-handed (left-handed frames are rejected). ``origin`` describes the
    lab origin in words; it is a translation gauge and is never changed.
    """

    name: str
    axis_directions: tuple[str, str, str]
    origin: str = "unspecified"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MocapSchemaError("frame name must be a non-empty string")
        dirs = tuple(self.axis_directions)
        object.__setattr__(self, "axis_directions", dirs)
        if len(dirs) != 3 or any(d not in DIRECTIONS for d in dirs):
            raise MocapSchemaError(
                f"axis_directions must be three of {sorted(DIRECTIONS)}; got {dirs!r}"
            )
        m = self.matrix_to_source()
        if not np.array_equal(np.abs(m).sum(axis=0), np.ones(3)):
            raise MocapSchemaError(
                f"axis_directions {dirs!r} must cover forward/backward, up/down and "
                "right/left exactly once"
            )
        if round(np.linalg.det(m)) != 1:
            raise MocapSchemaError(
                f"axis_directions {dirs!r} define a left-handed frame; mocap frames "
                "must be right-handed"
            )

    def matrix_to_source(self) -> np.ndarray:
        """``A`` with row ``i`` = source axis ``i`` in ``L``, so ``p_src = A p_L``."""
        return np.array([DIRECTIONS[d] for d in self.axis_directions], dtype=np.float64)

    def matrix_to_project(self) -> np.ndarray:
        """Signed permutation ``Q = A^T`` with ``p_L = Q p_src`` (exact)."""
        return self.matrix_to_source().T.copy()

    @property
    def is_project_frame(self) -> bool:
        return self.axis_directions == PROJECT_FRAME_AXES

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "axis_directions": list(self.axis_directions),
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrameDeclaration:
        _require_keys(d, {"name", "axis_directions", "origin"}, "frame")
        return cls(d["name"], tuple(d["axis_directions"]), d["origin"])


#: The project laboratory frame ``L`` (spec Sections 3 and 27).
PROJECT_FRAME = FrameDeclaration("L", PROJECT_FRAME_AXES, "project lab frame L")


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------


def _require_keys(d: dict[str, Any], keys: set[str], what: str) -> None:
    if not isinstance(d, dict):
        raise MocapSchemaError(f"{what} must be a mapping")
    extra = set(d) - keys
    for k in extra:
        _check_not_prohibited(str(k), f"{what} field")
    missing = keys - set(d)
    if extra or missing:
        raise MocapSchemaError(
            f"{what}: unexpected fields {sorted(extra)}, missing fields {sorted(missing)}"
        )


def _optional_float(value: Any, what: str, *, nonnegative: bool = True) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise MocapSchemaError(f"{what} must be a number") from exc
    if not math.isfinite(v) or (nonnegative and v < 0):
        raise MocapSchemaError(f"{what} must be finite and nonnegative; got {value!r}")
    return v


@dataclasses.dataclass(frozen=True)
class TrialMetadata:
    """Trial-level metadata (closed schema: no other fields are accepted).

    ``belt_speed_m_s`` is ``V_belt >= 0`` of spec Section 27 and is required
    for treadmill trials and forbidden for overground trials. The nominal
    running speed, if given, must state a non-force ``speed_source``
    (:data:`SPEED_SOURCES`). Identifiers must be pseudonymous.
    """

    trial_id: str
    subject_id: str
    mode: Literal["overground", "treadmill"]
    belt_speed_m_s: float | None = None
    nominal_speed_m_s: float | None = None
    speed_source: str | None = None
    shoe_id: str | None = None
    capture_system: str = "unspecified"
    notes: str = ""

    def __post_init__(self) -> None:
        _check_id(self.trial_id, "trial_id")
        _check_id(self.subject_id, "subject_id")
        if self.shoe_id is not None:
            _check_id(self.shoe_id, "shoe_id")
        if self.mode not in TRIAL_MODES:
            raise MocapSchemaError(
                f"mode must be one of {TRIAL_MODES}; got {self.mode!r}"
            )
        belt = _optional_float(self.belt_speed_m_s, "belt_speed_m_s")
        object.__setattr__(self, "belt_speed_m_s", belt)
        if self.mode == "treadmill" and belt is None:
            raise MocapSchemaError("treadmill trials must declare belt_speed_m_s >= 0")
        if self.mode == "overground" and belt is not None:
            raise MocapSchemaError("overground trials must not declare a belt speed")
        speed = _optional_float(self.nominal_speed_m_s, "nominal_speed_m_s")
        object.__setattr__(self, "nominal_speed_m_s", speed)
        if (speed is None) != (self.speed_source is None):
            raise MocapSchemaError(
                "nominal_speed_m_s and speed_source must be given together"
            )
        if self.speed_source is not None and self.speed_source not in SPEED_SOURCES:
            raise MocapSchemaError(
                f"speed_source must be one of {SPEED_SOURCES}; got {self.speed_source!r}"
            )
        if not isinstance(self.capture_system, str) or not isinstance(self.notes, str):
            raise MocapSchemaError("capture_system and notes must be strings")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrialMetadata:
        _require_keys(d, {f.name for f in dataclasses.fields(cls)}, "trial metadata")
        return cls(**d)


@dataclasses.dataclass(frozen=True)
class AnthropometricMeasurement:
    """One additional independently measured anthropometric quantity (SI)."""

    name: str
    value: float
    unit: Literal["m", "kg"]
    source: str

    def __post_init__(self) -> None:
        _check_id(self.name, "measurement name")
        _check_not_prohibited(self.name, "anthropometric measurement")
        if self.unit not in ("m", "kg"):
            raise UnitError(
                f"measurement {self.name!r}: unit must be 'm' or 'kg' (convert "
                f"explicitly before construction); got {self.unit!r}"
            )
        v = _optional_float(self.value, f"measurement {self.name!r}")
        if v is None or v <= 0:
            raise MocapSchemaError(f"measurement {self.name!r} must be positive")
        object.__setattr__(self, "value", v)
        _check_source(self.source, f"measurement {self.name!r}", mass=self.unit == "kg")


#: Sources accepted only for masses (spec Section 34).
MASS_ONLY_SOURCES = ("force_plate_static",)


def _check_source(source: str, what: str, *, mass: bool = False) -> None:
    if source not in ANTHROPOMETRY_SOURCES:
        raise MocapSchemaError(
            f"{what}: source must be one of {ANTHROPOMETRY_SOURCES} (dynamic-trial "
            f"force data are not accepted); got {source!r}"
        )
    if source in MASS_ONLY_SOURCES and not mass:
        raise MocapSchemaError(f"{what}: source {source!r} is accepted for masses only")


@dataclasses.dataclass(frozen=True)
class SubjectAnthropometry:
    """Independently measured subject anthropometry (SI: kg, m).

    The body mass is ``m_subject`` of spec Section 33.1 (S3(i)); it must come
    from an independent measurement (:data:`ANTHROPOMETRY_SOURCES`). Static
    standing force-plate weighing (``"force_plate_static"``, ``m = W / g``) is
    approved for the mass (spec Section 34); force data from running trials
    never enter (Section 1).
    """

    subject_id: str
    body_mass_kg: float
    height_m: float | None
    mass_source: str
    height_source: str | None = None
    measurements: tuple[AnthropometricMeasurement, ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.subject_id, "subject_id")
        m = _optional_float(self.body_mass_kg, "body_mass_kg")
        if m is None or m <= 0:
            raise MocapSchemaError("body_mass_kg must be positive")
        object.__setattr__(self, "body_mass_kg", m)
        _check_source(self.mass_source, "body mass", mass=True)
        h = _optional_float(self.height_m, "height_m")
        if h is not None and h <= 0:
            raise MocapSchemaError("height_m must be positive")
        object.__setattr__(self, "height_m", h)
        if (h is None) != (self.height_source is None):
            raise MocapSchemaError("height_m and height_source must be given together")
        if self.height_source is not None:
            _check_source(self.height_source, "height")
        meas = tuple(self.measurements)
        object.__setattr__(self, "measurements", meas)
        names = [x.name for x in meas]
        if len(set(names)) != len(names):
            raise MocapSchemaError(f"duplicate anthropometric measurements: {names}")

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["measurements"] = [dataclasses.asdict(x) for x in self.measurements]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SubjectAnthropometry:
        _require_keys(d, {f.name for f in dataclasses.fields(cls)}, "anthropometry")
        meas = []
        for x in d["measurements"]:
            _require_keys(x, {"name", "value", "unit", "source"}, "measurement")
            meas.append(AnthropometricMeasurement(**x))
        return cls(**{**d, "measurements": tuple(meas)})


@dataclasses.dataclass(frozen=True)
class DataProvenance:
    """Where the samples came from and what the adapter did with the source.

    ``ignored_channels`` lists ``(label, kind)`` of every source channel the
    adapter did not import (force plates, analog, model outputs ...): only
    their names and kinds are recorded, never their data.
    ``label_aliases`` lists ``(source_label, canonical_label)`` for every
    renamed marker.
    """

    source_kind: Literal["synthetic", "trc", "c3d", "lab_export"]
    source_name: str = ""
    source_sha256: str | None = None
    adapter: str = ""
    label_aliases: tuple[tuple[str, str], ...] = ()
    ignored_channels: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.source_kind not in ("synthetic", "trc", "c3d", "lab_export"):
            raise MocapSchemaError(f"unknown source_kind {self.source_kind!r}")
        if self.source_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.source_sha256
        ):
            raise MocapSchemaError("source_sha256 must be 64 lower-case hex digits")
        object.__setattr__(
            self, "label_aliases", tuple(tuple(map(str, p)) for p in self.label_aliases)
        )
        object.__setattr__(
            self,
            "ignored_channels",
            tuple(tuple(map(str, p)) for p in self.ignored_channels),
        )
        for p in self.label_aliases + self.ignored_channels:
            if len(p) != 2:
                raise MocapSchemaError("provenance pairs must have two entries")

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["label_aliases"] = [list(p) for p in self.label_aliases]
        d["ignored_channels"] = [list(p) for p in self.ignored_channels]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DataProvenance:
        _require_keys(d, {f.name for f in dataclasses.fields(cls)}, "provenance")
        return cls(**d)


# --------------------------------------------------------------------------
# Marker labels
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MarkerAliasMap:
    """Explicit renaming of source marker labels to canonical labels.

    Labels are compared after stripping surrounding whitespace. Labels absent
    from the map keep their (stripped) name unless ``strict`` is true, in
    which case they are rejected. Chains (``A -> B`` with ``B`` also a key
    mapping elsewhere) are rejected as ambiguous. No canonical marker set is
    implied: the marker set is unresolved (spec Section 33, gate 4).
    """

    aliases: dict[str, str] = dataclasses.field(default_factory=dict)
    strict: bool = False

    def __post_init__(self) -> None:
        clean: dict[str, str] = {}
        for src, dst in dict(self.aliases).items():
            s, t = str(src).strip(), str(dst).strip()
            if not s or not t:
                raise MocapSchemaError("alias labels must be non-empty")
            if s in clean and clean[s] != t:
                raise MocapSchemaError(f"alias {s!r} maps to two labels")
            clean[s] = t
        for s, t in clean.items():
            if t in clean and clean[t] != t:
                raise MocapSchemaError(
                    f"alias chain {s!r} -> {t!r} -> {clean[t]!r} is ambiguous"
                )
        object.__setattr__(self, "aliases", clean)

    def resolve(
        self, labels: list[str] | tuple[str, ...]
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Return canonical labels and the ``(source, canonical)`` renames applied."""
        out, renamed = [], []
        for raw in labels:
            s = str(raw).strip()
            if s in self.aliases:
                t = self.aliases[s]
                if t != raw:
                    renamed.append((str(raw), t))
                out.append(t)
            elif self.strict:
                raise MocapSchemaError(f"marker label {raw!r} is not in the alias map")
            else:
                if s != raw:
                    renamed.append((str(raw), s))
                out.append(s)
        return tuple(out), tuple(renamed)


def _check_labels(labels: tuple[str, ...]) -> None:
    seen: dict[str, str] = {}
    for lab in labels:
        if not isinstance(lab, str) or not lab or lab != lab.strip():
            raise MocapSchemaError(
                f"marker label {lab!r} must be a non-empty string without "
                "surrounding whitespace"
            )
        _check_not_prohibited(lab, "marker label")
        key = lab.casefold()
        if key in seen:
            raise DuplicateMarkerError(
                f"duplicate marker label {lab!r} (coincides with {seen[key]!r}, "
                "ignoring case)"
            )
        seen[key] = lab


# --------------------------------------------------------------------------
# Data status
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MocapDataStatus:
    """Documented status of a trial's time base and missing samples.

    ``time_base`` is ``"uniform"`` when every interval satisfies
    ``|dt_k - T| <= rtol T`` (``T`` = nominal period, or the median interval
    if no rate is declared) and ``"nonuniform"`` otherwise; non-monotonic
    timestamps never reach this point (:class:`TimestampError`).
    ``irregular_intervals`` are indices ``k`` of intervals ``t[k+1] - t[k]``
    outside the tolerance (e.g. dropped frames).
    """

    n_frames: int
    n_markers: int
    time_base: Literal["uniform", "nonuniform", "single_frame"]
    nominal_period_s: float | None
    max_interval_deviation_s: float
    irregular_intervals: tuple[int, ...]
    missing_per_marker: dict[str, int]
    fully_missing_markers: tuple[str, ...]
    n_missing_samples: int

    @property
    def complete(self) -> bool:
        return self.n_missing_samples == 0


# --------------------------------------------------------------------------
# Marker trial
# --------------------------------------------------------------------------


_NPZ_KEYS = {"schema", "timestamps", "positions"}


@dataclasses.dataclass(frozen=True, eq=False)
class MarkerTrial:
    """Raw marker trajectories of one trial: the prediction-side mocap input.

    Attributes
    ----------
    metadata, anthropometry, frame, provenance
        See :class:`TrialMetadata`, :class:`SubjectAnthropometry`,
        :class:`FrameDeclaration`, :class:`DataProvenance`.
    marker_labels
        ``n_markers`` unique labels (case-insensitively unique).
    timestamps
        ``(n_frames,)`` finite, strictly increasing sample times in
        ``time_unit``. Nonuniform spacing is allowed and reported.
    positions
        ``(n_frames, n_markers, 3)`` raw positions in ``position_unit``,
        expressed in ``frame``. A missing sample is all-NaN (all three
        components); partially NaN or infinite samples are rejected.
    nominal_rate_hz
        Declared capture rate, if any (used only for status reporting).

    Arrays are read-only copies. Nothing is filtered or interpolated.
    """

    metadata: TrialMetadata
    anthropometry: SubjectAnthropometry
    frame: FrameDeclaration
    marker_labels: tuple[str, ...]
    timestamps: np.ndarray
    positions: np.ndarray
    position_unit: Literal["m", "cm", "mm"]
    time_unit: Literal["s", "ms"] = "s"
    nominal_rate_hz: float | None = None
    provenance: DataProvenance = DataProvenance("synthetic")
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise MocapSchemaError(
                f"schema_version {self.schema_version!r} is not supported "
                f"(expected {SCHEMA_VERSION!r})"
            )
        for name, typ in (
            ("metadata", TrialMetadata),
            ("anthropometry", SubjectAnthropometry),
            ("frame", FrameDeclaration),
            ("provenance", DataProvenance),
        ):
            if not isinstance(getattr(self, name), typ):
                raise MocapSchemaError(f"{name} must be a {typ.__name__}")
        if self.anthropometry.subject_id != self.metadata.subject_id:
            raise MocapSchemaError("anthropometry and trial metadata subject_id differ")
        if self.position_unit not in LENGTH_UNITS:
            raise UnitError(
                f"position_unit {self.position_unit!r} is not one of {sorted(LENGTH_UNITS)}"
            )
        if self.time_unit not in TIME_UNITS:
            raise UnitError(
                f"time_unit {self.time_unit!r} is not one of {sorted(TIME_UNITS)}"
            )
        labels = tuple(self.marker_labels)
        _check_labels(labels)
        object.__setattr__(self, "marker_labels", labels)

        try:
            t = np.array(self.timestamps, dtype=np.float64)
            p = np.array(self.positions, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MocapSchemaError("timestamps and positions must be numeric") from exc
        if t.ndim != 1 or t.size == 0:
            raise TimestampError(
                f"timestamps must be a non-empty 1-D array; got {t.shape}"
            )
        if not np.all(np.isfinite(t)):
            raise TimestampError("timestamps must be finite (no missing timestamps)")
        dt = np.diff(t)
        if np.any(dt <= 0):
            bad = np.flatnonzero(dt <= 0)
            raise TimestampError(
                "timestamps must be strictly increasing; non-increasing at intervals "
                f"{bad[:10].tolist()} (duplicate or out-of-order frames)"
            )
        if p.shape != (t.size, len(labels), 3):
            raise MocapSchemaError(
                f"positions must have shape (n_frames, n_markers, 3) = "
                f"{(t.size, len(labels), 3)}; got {p.shape}"
            )
        if np.any(np.isinf(p)):
            raise MocapSchemaError("positions must not contain infinities")
        nan = np.isnan(p)
        partial = nan.any(axis=2) & ~nan.all(axis=2)
        if np.any(partial):
            f, m = np.argwhere(partial)[0]
            raise MocapSchemaError(
                f"marker {labels[m]!r} frame {f} is partially missing; a missing "
                "sample must be NaN in all three components"
            )
        rate = _optional_float(self.nominal_rate_hz, "nominal_rate_hz")
        if rate is not None and rate <= 0:
            raise MocapSchemaError("nominal_rate_hz must be positive")
        object.__setattr__(self, "nominal_rate_hz", rate)
        object.__setattr__(self, "timestamps", _readonly(t))
        object.__setattr__(self, "positions", _readonly(p))

    # ---- basic accessors -------------------------------------------------

    @property
    def n_frames(self) -> int:
        return int(self.timestamps.size)

    @property
    def n_markers(self) -> int:
        return len(self.marker_labels)

    @property
    def missing(self) -> np.ndarray:
        """``(n_frames, n_markers)`` boolean mask of missing samples."""
        return _readonly(np.isnan(self.positions).all(axis=2))

    def marker(self, label: str) -> np.ndarray:
        """``(n_frames, 3)`` read-only raw trajectory of one marker."""
        try:
            i = self.marker_labels.index(label)
        except ValueError:
            raise KeyError(f"no marker {label!r}") from None
        return self.positions[:, i, :]

    def is_si(self) -> bool:
        return self.position_unit == "m" and self.time_unit == "s"

    def require_si(self) -> MarkerTrial:
        """Return ``self`` if in SI (m, s); otherwise raise :class:`UnitError`.

        Prediction-side consumers call this instead of converting silently.
        """
        if not self.is_si():
            raise UnitError(
                f"trial {self.metadata.trial_id!r} is in ({self.position_unit}, "
                f"{self.time_unit}); convert explicitly with in_units('m', 's')"
            )
        return self

    # ---- status ------------------------------------------------------------

    def data_status(self, *, rtol: float = DEFAULT_TIMING_RTOL) -> MocapDataStatus:
        """Time-base and missing-sample status (see :class:`MocapDataStatus`)."""
        missing = self.missing
        per = {
            lab: int(missing[:, i].sum()) for i, lab in enumerate(self.marker_labels)
        }
        full = tuple(lab for lab, c in per.items() if c == self.n_frames)
        if self.n_frames < 2:
            return MocapDataStatus(
                self.n_frames,
                self.n_markers,
                "single_frame",
                None,
                0.0,
                (),
                per,
                full,
                int(missing.sum()),
            )
        dt = convert_time(np.diff(self.timestamps), self.time_unit, "s")
        period = (
            1.0 / self.nominal_rate_hz
            if self.nominal_rate_hz is not None
            else float(np.median(dt))
        )
        dev = np.abs(dt - period)
        irregular = tuple(int(k) for k in np.flatnonzero(dev > rtol * period))
        return MocapDataStatus(
            n_frames=self.n_frames,
            n_markers=self.n_markers,
            time_base="nonuniform" if irregular else "uniform",
            nominal_period_s=period,
            max_interval_deviation_s=float(dev.max()),
            irregular_intervals=irregular,
            missing_per_marker=per,
            fully_missing_markers=full,
            n_missing_samples=int(missing.sum()),
        )

    # ---- explicit transformations (return new objects) ---------------------

    def in_units(self, position_unit: str = "m", time_unit: str = "s") -> MarkerTrial:
        """Return a copy with positions/timestamps converted to the given units.

        Conversion is an exact power-of-ten factor applied with one correctly
        rounded operation; NaN (missing) samples stay NaN. ``self`` is unchanged.
        """
        return dataclasses.replace(
            self,
            positions=convert_length(self.positions, self.position_unit, position_unit),
            position_unit=position_unit,
            timestamps=convert_time(self.timestamps, self.time_unit, time_unit),
            time_unit=time_unit,
        )

    def in_project_frame(self) -> MarkerTrial:
        """Return a copy with positions re-expressed in the project lab frame ``L``.

        ``p_L = Q p_src`` with the signed permutation ``Q`` of
        :meth:`FrameDeclaration.matrix_to_project`, applied by exact component
        reordering and sign changes (no rounding). The origin is unchanged.
        """
        q = self.frame.matrix_to_project()
        idx = np.argmax(np.abs(q), axis=1)
        sign = q[np.arange(3), idx]
        p = self.positions[:, :, idx] * sign
        return dataclasses.replace(
            self,
            positions=p,
            frame=FrameDeclaration("L", PROJECT_FRAME_AXES, self.frame.origin),
        )

    # ---- serialization -------------------------------------------------------

    def header_dict(self) -> dict[str, Any]:
        """JSON-serializable header (everything except the sample arrays)."""
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata.to_dict(),
            "anthropometry": self.anthropometry.to_dict(),
            "frame": self.frame.to_dict(),
            "marker_labels": list(self.marker_labels),
            "position_unit": self.position_unit,
            "time_unit": self.time_unit,
            "nominal_rate_hz": self.nominal_rate_hz,
            "provenance": self.provenance.to_dict(),
        }

    def to_npz_bytes(self) -> bytes:
        """Serialize to an uncompressed ``.npz`` (JSON header + two arrays)."""
        buf = io.BytesIO()
        np.savez(
            buf,
            schema=np.array(json.dumps(self.header_dict(), sort_keys=True)),
            timestamps=np.ascontiguousarray(self.timestamps),
            positions=np.ascontiguousarray(self.positions),
        )
        return buf.getvalue()

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(self.to_npz_bytes())

    @classmethod
    def from_npz_bytes(cls, data: bytes) -> MarkerTrial:
        """Inverse of :meth:`to_npz_bytes`; rejects unknown arrays and versions."""
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            keys = set(z.files)
            for k in keys - _NPZ_KEYS:
                _check_not_prohibited(k, "serialized array")
            if keys != _NPZ_KEYS:
                raise MocapSchemaError(
                    f"serialized trial must contain exactly {sorted(_NPZ_KEYS)}; "
                    f"got {sorted(keys)}"
                )
            header = json.loads(str(z["schema"][()]))
            t = z["timestamps"].copy()
            p = z["positions"].copy()
        return cls.from_header(header, t, p)

    @classmethod
    def from_header(
        cls, header: dict[str, Any], timestamps: np.ndarray, positions: np.ndarray
    ) -> MarkerTrial:
        keys = {
            "schema_version",
            "metadata",
            "anthropometry",
            "frame",
            "marker_labels",
            "position_unit",
            "time_unit",
            "nominal_rate_hz",
            "provenance",
        }
        _require_keys(header, keys, "trial header")
        if header["schema_version"] != SCHEMA_VERSION:
            raise MocapSchemaError(
                f"schema_version {header['schema_version']!r} is not supported "
                f"(expected {SCHEMA_VERSION!r})"
            )
        return cls(
            metadata=TrialMetadata.from_dict(header["metadata"]),
            anthropometry=SubjectAnthropometry.from_dict(header["anthropometry"]),
            frame=FrameDeclaration.from_dict(header["frame"]),
            marker_labels=tuple(header["marker_labels"]),
            timestamps=timestamps,
            positions=positions,
            position_unit=header["position_unit"],
            time_unit=header["time_unit"],
            nominal_rate_hz=header["nominal_rate_hz"],
            provenance=DataProvenance.from_dict(header["provenance"]),
            schema_version=header["schema_version"],
        )

    @classmethod
    def load(cls, path: str | Path) -> MarkerTrial:
        return cls.from_npz_bytes(Path(path).read_bytes())

    def content_sha256(self) -> str:
        """SHA-256 of the canonical serialization (header + raw sample bytes)."""
        h = hashlib.sha256()
        h.update(json.dumps(self.header_dict(), sort_keys=True).encode())
        h.update(np.ascontiguousarray(self.timestamps).tobytes())
        h.update(np.ascontiguousarray(self.positions).tobytes())
        return h.hexdigest()
