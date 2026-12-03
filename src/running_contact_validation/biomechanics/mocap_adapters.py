"""Lab-export adapter boundary for motion-capture input (BIO-01).

Pure NumPy (C3D reading also uses ``ezc3d``). A lab export (C3D, TRC, a vendor CSV ...) is
first read by a format-specific reader into the neutral :class:`LabExport`
container, which mirrors what such files can hold: 3D point channels (each
with a declared ``kind``), a point rate and time base, and analog channels
(force plates, EMG ...). Two separate routes leave a :class:`LabExport`:

* **Prediction route** (this module): :func:`marker_trial_from_export` builds a
  :class:`~running_contact_validation.biomechanics.mocap.MarkerTrial` from the
  point channels whose kind is ``"marker"`` only. It never reads
  :attr:`LabExport.analog` and never imports a non-marker point; those
  channels are listed by name and kind in the provenance as ignored.
* **Validation route**: :func:`running_contact_validation.validation.force_data.validation_record_from_export`
  copies force/COP channels into the separate validation-only object. The
  prediction-side packages never import that module.

Readers implemented here:

* TRC (plain text, the OpenSim marker format): :func:`read_trc`, :func:`write_trc`.
* C3D via ``ezc3d`` (dependency approved in spec Section 34): :func:`read_c3d`.
  ``POINT`` channels listed in the ``ANGLES``, ``FORCES``, ``MOMENTS``,
  ``POWERS``, ``SCALARS`` or ``REACTIONS`` parameters get non-marker kinds;
  unlisted points whose labels look like force/COP channels are classed as
  ``"force"`` (never imported to the prediction side); invalid samples
  (negative residual, NaN) are missing; analog channels are kept opaque; the
  ``EVENT`` section is never read (force-derived events are prohibited inputs).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from .mocap import (
    LENGTH_UNITS,
    DataProvenance,
    FrameDeclaration,
    MarkerAliasMap,
    MarkerTrial,
    MocapSchemaError,
    SubjectAnthropometry,
    TrialMetadata,
    UnitError,
    looks_like_force_channel,
)

__all__ = [
    "C3D_POINT_GROUP_KINDS",
    "POINT_KINDS",
    "AnalogChannels",
    "LabExport",
    "PointChannel",
    "marker_trial_from_export",
    "read_c3d",
    "read_trc",
    "write_trc",
]

#: Point-channel kinds. Only ``"marker"`` reaches the prediction input.
#: ``"model_output"`` covers computed joint centres, angles, powers ...;
#: ``"force"``, ``"moment"`` and ``"cop"`` are force-plate or inverse-dynamics
#: channels stored as points by some systems.
POINT_KINDS = ("marker", "virtual_marker", "model_output", "force", "moment", "cop")


@dataclasses.dataclass(frozen=True)
class PointChannel:
    """Label, kind (:data:`POINT_KINDS`) and unit of one 3D point channel."""

    label: str
    kind: str
    unit: str

    def __post_init__(self) -> None:
        if self.kind not in POINT_KINDS:
            raise MocapSchemaError(
                f"point kind must be one of {POINT_KINDS}; got {self.kind!r}"
            )


@dataclasses.dataclass(frozen=True, eq=False)
class AnalogChannels:
    """Analog channels of a lab export (force plates, EMG, triggers ...).

    Held only so that a reader can return everything a file contains. The
    prediction route never accesses this object.
    """

    labels: tuple[str, ...]
    units: tuple[str, ...]
    rate_hz: float
    data: np.ndarray  # (n_samples, n_channels)


@dataclasses.dataclass(frozen=True, eq=False)
class LabExport:
    """Neutral, format-independent content of a lab motion-capture export.

    ``points`` is ``(n_frames, n_points, 3)`` in the source frame and units of
    each channel; missing samples are all-NaN (readers convert their own
    missing-sample convention). ``timestamps`` are in seconds; if the source
    stores only a frame rate, readers build them as
    ``(first_frame + k) / point_rate_hz`` — see :func:`_frame_timestamps`.
    """

    source_kind: str
    source_name: str
    source_sha256: str | None
    point_rate_hz: float | None
    timestamps: np.ndarray
    channels: tuple[PointChannel, ...]
    points: np.ndarray
    analog: Any = None


def _frame_timestamps(first_frame: int, n_frames: int, rate_hz: float) -> np.ndarray:
    """``t_k = (first_frame + k) / rate`` [s] (exact integer numerators)."""
    return (first_frame + np.arange(n_frames, dtype=np.float64)) / float(rate_hz)


def marker_trial_from_export(
    export: LabExport,
    *,
    metadata: TrialMetadata,
    anthropometry: SubjectAnthropometry,
    frame: FrameDeclaration,
    aliases: MarkerAliasMap | None = None,
    markers: list[str] | tuple[str, ...] | None = None,
    adapter: str = "marker_trial_from_export",
) -> MarkerTrial:
    """Build the prediction-side :class:`MarkerTrial` from a lab export.

    Only point channels of kind ``"marker"`` are considered; all other point
    channels are recorded as ignored (name and kind only). The analog
    channels are not accessed at all. A marker-kind channel whose label looks
    like a force/COP channel raises
    :class:`~running_contact_validation.biomechanics.mocap.ProhibitedChannelError`
    (via the schema). ``markers`` optionally restricts the import to the given
    canonical labels (after aliasing); unselected markers are also listed as
    ignored. All marker channels must share one length unit, and samples are
    copied unchanged.
    """
    aliases = aliases or MarkerAliasMap()
    marker_idx = [i for i, c in enumerate(export.channels) if c.kind == "marker"]
    ignored = [(c.label, c.kind) for c in export.channels if c.kind != "marker"]
    if export.analog is not None:
        ignored.append(("<analog channels>", "analog"))
    raw_labels = [export.channels[i].label for i in marker_idx]
    labels, renamed = aliases.resolve(raw_labels)
    if markers is not None:
        wanted = list(markers)
        unknown = set(wanted) - set(labels)
        if unknown:
            raise MocapSchemaError(
                f"requested markers not in export: {sorted(unknown)}"
            )
        keep = [k for k, lab in enumerate(labels) if lab in wanted]
        ignored += [
            (raw_labels[k], "marker") for k in range(len(labels)) if k not in keep
        ]
        marker_idx = [marker_idx[k] for k in keep]
        renamed = tuple(p for p in renamed if p[1] in wanted)
        labels = tuple(labels[k] for k in keep)
    units = {export.channels[i].unit for i in marker_idx}
    if len(units) > 1:
        raise UnitError(f"marker channels declare mixed units {sorted(units)}")
    unit = units.pop() if units else "m"
    if unit not in LENGTH_UNITS:
        raise UnitError(f"marker unit {unit!r} is not one of {sorted(LENGTH_UNITS)}")
    positions = np.asarray(export.points, dtype=np.float64)[:, marker_idx, :]
    return MarkerTrial(
        metadata=metadata,
        anthropometry=anthropometry,
        frame=frame,
        marker_labels=labels,
        timestamps=np.asarray(export.timestamps, dtype=np.float64),
        positions=positions,
        position_unit=unit,
        time_unit="s",
        nominal_rate_hz=export.point_rate_hz,
        provenance=DataProvenance(
            source_kind=export.source_kind
            if export.source_kind in ("synthetic", "trc", "c3d")
            else "lab_export",
            source_name=export.source_name,
            source_sha256=export.source_sha256,
            adapter=adapter,
            label_aliases=renamed,
            ignored_channels=tuple(ignored),
        ),
    )


# --------------------------------------------------------------------------
# TRC (OpenSim marker file), plain text
# --------------------------------------------------------------------------


def read_trc(path: str | Path) -> LabExport:
    """Read a TRC marker file into a :class:`LabExport` (all channels ``"marker"``).

    The ``Time`` column is used as recorded (raw timestamps, seconds). Empty
    fields and ``NaN`` mark missing samples; a marker with some but not all of
    X/Y/Z empty is kept as partially missing and rejected by the schema.
    ``Units`` must be one of ``m``, ``cm``, ``mm`` (else :class:`UnitError`).
    """
    path = Path(path)
    raw = path.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    if len(lines) < 5 or not lines[0].startswith("PathFileType"):
        raise MocapSchemaError(f"{path.name}: not a TRC file (missing PathFileType)")
    keys = lines[1].split("\t")
    vals = lines[2].split("\t")
    header = dict(
        zip((k.strip() for k in keys), (v.strip() for v in vals), strict=False)
    )
    for k in ("DataRate", "NumFrames", "NumMarkers", "Units"):
        if k not in header:
            raise MocapSchemaError(f"{path.name}: TRC header lacks {k}")
    unit = header["Units"]
    if unit not in LENGTH_UNITS:
        raise UnitError(
            f"{path.name}: TRC Units {unit!r} is not one of {sorted(LENGTH_UNITS)}"
        )
    n_frames, n_markers = int(header["NumFrames"]), int(header["NumMarkers"])
    rate = float(header["DataRate"])
    names = lines[3].split("\t")
    if len(names) < 2 or names[0].strip() != "Frame#" or names[1].strip() != "Time":
        raise MocapSchemaError(
            f"{path.name}: TRC column header must start Frame#, Time"
        )
    labels = [names[2 + 3 * m] for m in range(n_markers) if 2 + 3 * m < len(names)]
    if len(labels) != n_markers:
        raise MocapSchemaError(f"{path.name}: expected {n_markers} marker names")
    rows = [ln for ln in lines[5:] if ln.strip()]
    if len(rows) != n_frames:
        raise MocapSchemaError(
            f"{path.name}: header declares {n_frames} frames, file has {len(rows)}"
        )
    t = np.empty(n_frames)
    p = np.full((n_frames, n_markers, 3), np.nan)
    for f, ln in enumerate(rows):
        fields = ln.split("\t")
        if len(fields) > 2 + 3 * n_markers:
            raise MocapSchemaError(f"{path.name}: row {f} has too many fields")
        fields += [""] * (2 + 3 * n_markers - len(fields))
        t[f] = float(fields[1])
        for j, s in enumerate(fields[2:]):
            s = s.strip()
            if s and s.lower() != "nan":
                p[f, j // 3, j % 3] = float(s)
    return LabExport(
        source_kind="trc",
        source_name=path.name,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        point_rate_hz=rate,
        timestamps=t,
        channels=tuple(PointChannel(lab, "marker", unit) for lab in labels),
        points=p,
    )


def write_trc(trial: MarkerTrial, path: str | Path) -> None:
    """Write a trial's raw samples to TRC (shortest round-trip float repr).

    Only marker samples, labels, timestamps (seconds) and the unit are
    written; trial metadata is not part of the TRC format.
    """
    path = Path(path)
    t = trial.in_units(trial.position_unit, "s").timestamps
    rate = trial.nominal_rate_hz
    if rate is None:
        rate = 1.0 / float(np.median(np.diff(t))) if t.size > 1 else 0.0
    n_f, n_m = trial.n_frames, trial.n_markers

    def fmt(x: float) -> str:
        return "" if math.isnan(x) else repr(float(x))

    out = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        (
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
            "OrigDataStartFrame\tOrigNumFrames"
        ),
        f"{rate!r}\t{rate!r}\t{n_f}\t{n_m}\t{trial.position_unit}\t{rate!r}\t1\t{n_f}",
        "Frame#\tTime\t" + "\t".join(f"{lab}\t\t" for lab in trial.marker_labels),
        "\t\t" + "\t".join(f"X{m + 1}\tY{m + 1}\tZ{m + 1}" for m in range(n_m)),
        "",
    ]
    for f in range(n_f):
        vals = [fmt(v) for v in trial.positions[f].reshape(-1)]
        out.append("\t".join([str(f + 1), repr(float(t[f]))] + vals))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# C3D (binary), via ezc3d
# --------------------------------------------------------------------------

#: C3D ``POINT`` parameters that list non-marker point labels, their point
#: kind, and the ``POINT`` parameter holding their unit.
C3D_POINT_GROUP_KINDS: dict[str, tuple[str, str]] = {
    "ANGLES": ("model_output", "ANGLE_UNITS"),
    "FORCES": ("force", "FORCE_UNITS"),
    "MOMENTS": ("moment", "MOMENT_UNITS"),
    "POWERS": ("model_output", "POWER_UNITS"),
    "SCALARS": ("model_output", "SCALAR_UNITS"),
    "REACTIONS": ("force", "REACTION_UNITS"),
}


def _c3d_param(group: dict, name: str) -> list:
    entry = group.get(name)
    if entry is None:
        return []
    return list(entry.get("value", []))


def _c3d_labels(group: dict, base: str, n: int) -> list[str]:
    """``LABELS`` + ``LABELS2`` + ... (C3D splits >255 labels), first ``n``."""
    labels = _c3d_param(group, base)
    k = 2
    while len(labels) < n and f"{base}{k}" in group:
        labels += _c3d_param(group, f"{base}{k}")
        k += 1
    if len(labels) < n:
        raise MocapSchemaError(f"C3D has {n} channels but only {len(labels)} {base}")
    return [str(x).strip() for x in labels[:n]]


def read_c3d(
    path: str | Path,
    *,
    marker_unit: str | None = None,
    point_kinds: dict[str, str] | None = None,
) -> LabExport:
    """Read a C3D file into a :class:`LabExport` (requires ``ezc3d``).

    Parameters
    ----------
    marker_unit
        Length unit of the marker points. Taken from ``POINT:UNITS`` when the
        file declares it; if it does not, it must be given here (no default
        unit is assumed). If both are present they must agree.
    point_kinds
        Explicit ``{label: kind}`` overrides of the automatic classification.

    Samples are copied as stored (C3D floats, converted to float64 exactly).
    A sample is missing (all-NaN) if ezc3d returns NaN for it or its residual
    is negative. Timestamps are ``(first_frame + k) / POINT:RATE`` with
    ezc3d's zero-based ``first_frame``. Analog channels are returned as an
    opaque :class:`AnalogChannels`. The ``EVENT`` section is not read.
    """
    import ezc3d  # local import: only C3D reading needs the dependency

    path = Path(path)
    raw = path.read_bytes()
    c3d = ezc3d.c3d(str(path))
    params = c3d["parameters"]
    pg = params["POINT"]
    pts = np.asarray(c3d["data"]["points"], dtype=np.float64)  # (4, n_points, n_frames)
    n_points, n_frames = pts.shape[1], pts.shape[2]
    rate_vals = _c3d_param(pg, "RATE")
    if not rate_vals or not float(rate_vals[0]) > 0:
        raise MocapSchemaError(
            f"{path.name}: C3D POINT:RATE is missing or not positive"
        )
    rate = float(rate_vals[0])
    labels = _c3d_labels(pg, "LABELS", n_points)

    declared = [str(u).strip() for u in _c3d_param(pg, "UNITS")]
    file_unit = declared[0] if declared and declared[0] else None
    if file_unit is not None and marker_unit is not None and file_unit != marker_unit:
        raise UnitError(
            f"{path.name}: marker_unit {marker_unit!r} contradicts POINT:UNITS {file_unit!r}"
        )
    unit = file_unit or marker_unit
    if unit is None:
        raise UnitError(f"{path.name}: C3D declares no POINT:UNITS; pass marker_unit")

    kinds: dict[str, tuple[str, str]] = {}
    for group, (kind, unit_param) in C3D_POINT_GROUP_KINDS.items():
        u = _c3d_param(pg, unit_param)
        for lab in _c3d_param(pg, group):
            kinds[str(lab).strip()] = (kind, str(u[0]).strip() if u else "unknown")
    overrides = dict(point_kinds or {})
    unknown = set(overrides) - set(labels)
    if unknown:
        raise MocapSchemaError(
            f"point_kinds names labels not in the file: {sorted(unknown)}"
        )
    channels = []
    for lab in labels:
        if lab in overrides:
            kind = overrides[lab]
            ch_unit = (
                unit
                if kind in ("marker", "virtual_marker")
                else kinds.get(lab, ("", "unknown"))[1]
            )
        elif lab in kinds:
            kind, ch_unit = kinds[lab]
        elif looks_like_force_channel(lab):
            kind, ch_unit = "force", "unknown"
        else:
            kind, ch_unit = "marker", unit
        channels.append(PointChannel(lab, kind, ch_unit))

    points = np.moveaxis(
        pts[:3], (0, 1, 2), (2, 1, 0)
    ).copy()  # (n_frames, n_points, 3)
    invalid = np.isnan(points).any(axis=2)
    resid = c3d["data"].get("meta_points", {}).get("residuals")
    if resid is not None and np.size(resid):
        invalid |= np.asarray(resid, dtype=np.float64)[0].T < 0
    points[invalid] = np.nan

    first = int(c3d["header"]["points"]["first_frame"])
    analog = None
    ag = params.get("ANALOG", {})
    an = np.asarray(c3d["data"].get("analogs", np.empty((1, 0, 0))), dtype=np.float64)
    if an.ndim == 3 and an.shape[1] > 0:
        a_labels = _c3d_labels(ag, "LABELS", an.shape[1])
        a_units = [str(u).strip() for u in _c3d_param(ag, "UNITS")]
        a_units += ["unknown"] * (an.shape[1] - len(a_units))
        a_rate = _c3d_param(ag, "RATE")
        analog = AnalogChannels(
            tuple(a_labels),
            tuple(a_units[: an.shape[1]]),
            float(a_rate[0]) if a_rate else float("nan"),
            an[0].T.copy(),
        )
    return LabExport(
        source_kind="c3d",
        source_name=path.name,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        point_rate_hz=rate,
        timestamps=_frame_timestamps(first, n_frames, rate),
        channels=tuple(channels),
        points=points,
        analog=analog,
    )
