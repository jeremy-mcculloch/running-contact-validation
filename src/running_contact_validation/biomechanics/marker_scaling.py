"""S2(i) marker-pair geometric scale factors from a static trial (BIO-02, spec Section 36).

This reproduces the measurement-based factor computation of OpenSim's
ScaleTool (``ModelScaler`` with ``scaling_order = measurements``), without
OpenSim:

1. **Static window.** Only frames with ``t0 <= t <= t1`` are used.
2. **Experimental distance** of a marker pair: the mean, over the window
   frames in which both markers are present, of the per-frame distance (m),
   as OpenSim 4.6 ``ModelScaler::processModel`` computes it (verified against
   it; averaging positions first differs by ~1e-5 relative with jitter).
   Missing samples are skipped and counted, never filled; a pair with no
   common frame is an error. Distances do not depend on the lab frame.
3. **Model distance**: the distance between the same two markers on the
   **unscaled** template in its default pose (default coordinate values,
   couplers evaluated).
4. **Measurement factor**: the mean over the measurement's marker pairs of
   ``d_experimental / d_model``.
5. **Application**: the factor is assigned to every ``(body, axis)`` the
   measurement lists. Each ``(body, axis)`` may be set by at most one
   measurement.

Departures from the ScaleTool, chosen so that nothing is set silently:

* Every template body axis needs a value. Axes that no measurement covers
  must be given explicitly, with a written reason (source ``explicit``);
  OpenSim would leave them at 1 without saying so.
* Left/right factors are not symmetrized. If the two sides differ, the
  asymmetry must be declared (:class:`~.scaling.ScaleFactorSet`), as spec
  Section 33.1 (S5) requires.

The marker-pair table itself depends on the dataset's marker set (D11) and is
an input with its own provenance. Model marker names must match the trial
labels exactly; aliasing belongs to BIO-01's ``MarkerAliasMap``. Only marker
positions are read: no force data can enter (``MarkerTrial`` has none).
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from running_contact_validation.biomechanics.mocap import MarkerTrial
from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics
from running_contact_validation.biomechanics.scaling import (
    TEMPLATE_PATH,
    ScaleFactorSet,
    ScalingError,
    SegmentScaleFactors,
    template_body_names,
)

AXES = "xyz"


@dataclasses.dataclass(frozen=True)
class MarkerPairMeasurement:
    """One ScaleTool measurement: marker pairs and the body axes they scale."""

    name: str
    marker_pairs: tuple[tuple[str, str], ...]
    body_axes: tuple[tuple[str, str], ...]  # (body, subset of "xyz")

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ScalingError("a measurement needs a name")
        pairs = tuple((str(a), str(b)) for a, b in self.marker_pairs)
        if not pairs:
            raise ScalingError(f"measurement {self.name!r} has no marker pairs")
        for a, b in pairs:
            if a == b:
                raise ScalingError(f"measurement {self.name!r}: pair ({a}, {b}) uses one marker twice")
        axes = tuple((str(b), str(ax)) for b, ax in self.body_axes)
        if not axes:
            raise ScalingError(f"measurement {self.name!r} scales no body axes")
        for body, ax in axes:
            if not ax or any(c not in AXES for c in ax) or len(set(ax)) != len(ax):
                raise ScalingError(f"measurement {self.name!r}: axes {ax!r} for {body} must be a subset of 'xyz'")
        object.__setattr__(self, "marker_pairs", pairs)
        object.__setattr__(self, "body_axes", axes)


@dataclasses.dataclass(frozen=True)
class MeasurementSet:
    """A marker-pair table with its provenance (e.g. the D11 marker set it was written for)."""

    measurements: tuple[MarkerPairMeasurement, ...]
    description: str

    def __post_init__(self) -> None:
        ms = tuple(self.measurements)
        names = [m.name for m in ms]
        if len(set(names)) != len(names):
            raise ScalingError(f"duplicate measurement names {names}")
        if not self.description.strip():
            raise ScalingError("a measurement set needs a description of its provenance")
        object.__setattr__(self, "measurements", ms)


@dataclasses.dataclass(frozen=True)
class PairResult:
    markers: tuple[str, str]
    model_distance_m: float
    experimental_distance_m: float
    frames_used: int
    distance_std_m: float

    @property
    def ratio(self) -> float:
        return self.experimental_distance_m / self.model_distance_m


@dataclasses.dataclass(frozen=True)
class MeasurementResult:
    name: str
    factor: float
    pairs: tuple[PairResult, ...]
    body_axes: tuple[tuple[str, str], ...]

    @property
    def ratio_spread(self) -> float:
        r = [p.ratio for p in self.pairs]
        return max(r) - min(r)


@dataclasses.dataclass(frozen=True)
class StaticMarkerSummary:
    """Per-marker averaging record over the static window (m)."""

    label: str
    frames_used: int
    frames_missing: int
    mean_position_m: tuple[float, float, float]
    max_deviation_m: float


@dataclasses.dataclass(frozen=True)
class MarkerScalingResult:
    scale_set: ScaleFactorSet
    measurements: tuple[MeasurementResult, ...]
    markers: tuple[StaticMarkerSummary, ...]
    trial_id: str
    trial_sha256: str
    time_window_s: tuple[float, float]
    frames_in_window: int
    measurement_set_description: str
    explicit_axes: tuple[tuple[str, str, float, str], ...]  # (body, axis, value, reason)

    def report(self) -> dict[str, Any]:
        return {
            "method": "S2(i) marker-pair scale factors (spec Section 36)",
            "static_trial": {"trial_id": self.trial_id, "content_sha256": self.trial_sha256,
                             "time_window_s": list(self.time_window_s), "frames_in_window": self.frames_in_window},
            "measurement_set": self.measurement_set_description,
            "measurements": [{
                "name": m.name, "factor": m.factor, "ratio_spread": m.ratio_spread,
                "body_axes": [list(x) for x in m.body_axes],
                "pairs": [{"markers": list(p.markers), "model_distance_m": p.model_distance_m,
                           "experimental_distance_m": p.experimental_distance_m, "ratio": p.ratio,
                           "frames_used": p.frames_used, "distance_std_m": p.distance_std_m}
                          for p in m.pairs],
            } for m in self.measurements],
            "explicit_axes": [{"body": b, "axis": a, "factor": v, "reason": r} for b, a, v, r in self.explicit_axes],
            "static_markers": [dataclasses.asdict(s) for s in self.markers],
            "force_data_used": False,
        }


def _window(trial: MarkerTrial, time_window_s: tuple[float, float]) -> np.ndarray:
    trial.require_si()
    t0, t1 = (float(x) for x in time_window_s)
    if not (math.isfinite(t0) and math.isfinite(t1) and t0 <= t1):
        raise ScalingError(f"invalid time window {time_window_s}")
    sel = (trial.timestamps >= t0) & (trial.timestamps <= t1)
    if not sel.any():
        raise ScalingError(f"no static-trial frames in {time_window_s} s")
    return sel


def experimental_distance(trial: MarkerTrial, time_window_s: tuple[float, float], a: str, b: str
                          ) -> tuple[float, int, float]:
    """Mean and standard deviation (m) of the per-frame ``a``-``b`` distance, and frames used."""
    sel = _window(trial, time_window_s)
    for lab in (a, b):
        if lab not in trial.marker_labels:
            raise ScalingError(f"static trial has no marker {lab!r}")
    d = np.linalg.norm(trial.marker(a)[sel] - trial.marker(b)[sel], axis=1)
    ok = ~np.isnan(d)
    if not ok.any():
        raise ScalingError(f"markers {a!r} and {b!r} are never both present in the static window")
    return float(d[ok].mean()), int(ok.sum()), float(d[ok].std())


def average_static_pose(
    trial: MarkerTrial, time_window_s: tuple[float, float], labels: Iterable[str]
) -> tuple[dict[str, np.ndarray], tuple[StaticMarkerSummary, ...], int]:
    """Window-averaged positions (m, trial frame) of ``labels`` (reporting); missing samples are skipped."""
    sel = _window(trial, time_window_s)
    n = int(sel.sum())
    means: dict[str, np.ndarray] = {}
    summaries = []
    for label in sorted(set(labels)):
        if label not in trial.marker_labels:
            raise ScalingError(f"static trial has no marker {label!r}")
        x = trial.marker(label)[sel]
        ok = ~np.isnan(x).all(axis=1)
        if not ok.any():
            raise ScalingError(f"marker {label!r} is missing in every frame of the static window")
        mean = x[ok].mean(axis=0)
        means[label] = mean
        dev = float(np.max(np.linalg.norm(x[ok] - mean, axis=1)))
        summaries.append(StaticMarkerSummary(label, int(ok.sum()), int((~ok).sum()),
                                             tuple(float(v) for v in mean), dev))  # type: ignore[arg-type]
    return means, tuple(summaries), n


def marker_pair_scale_factors(
    trial: MarkerTrial,
    measurement_set: MeasurementSet,
    time_window_s: tuple[float, float],
    explicit_axes: Mapping[tuple[str, str], tuple[float, str]] | None = None,
    declared_asymmetries: Iterable[tuple[str, str]] = (),
    template_path: str | pathlib.Path = TEMPLATE_PATH,
    max_marker_deviation_m: float | None = None,
) -> MarkerScalingResult:
    """Compute a complete :class:`ScaleFactorSet` from a static trial (S2(i)).

    ``explicit_axes`` maps ``(body, axis)`` to ``(factor, reason)`` for axes no
    measurement covers. ``max_marker_deviation_m``, if given, rejects a static
    window in which any used marker moves farther than that from its mean
    (OpenSim's ``max_marker_movement``).
    """
    bodies = template_body_names(template_path)
    kin = OsimKinematics(pathlib.Path(template_path).read_bytes())
    model_pos = kin.marker_positions()
    explicit = dict(explicit_axes or {})

    used = {m for ms in measurement_set.measurements for p in ms.marker_pairs for m in p}
    unknown = sorted(used - set(model_pos))
    if unknown:
        raise ScalingError(f"markers {unknown} are not on the template")
    _, summaries, n = average_static_pose(trial, time_window_s, used)
    if max_marker_deviation_m is not None:
        moving = [s.label for s in summaries if s.max_deviation_m > max_marker_deviation_m]
        if moving:
            raise ScalingError(f"markers {moving} move more than {max_marker_deviation_m} m in the static window")

    assigned: dict[tuple[str, str], tuple[float, str]] = {}
    results = []
    for ms in measurement_set.measurements:
        pairs = []
        for a, b in ms.marker_pairs:
            dm = float(np.linalg.norm(model_pos[a] - model_pos[b]))
            if dm <= 0.0:
                raise ScalingError(f"{ms.name}: model markers {a} and {b} coincide")
            de, used_frames, sd = experimental_distance(trial, time_window_s, a, b)
            pairs.append(PairResult((a, b), dm, de, used_frames, sd))
        factor = float(np.mean([p.ratio for p in pairs]))
        if not (math.isfinite(factor) and factor > 0.0):
            raise ScalingError(f"{ms.name}: invalid factor {factor}")
        for body, axes in ms.body_axes:
            if body not in bodies:
                raise ScalingError(f"{ms.name}: unknown body {body!r}")
            for ax in axes:
                key = (body, ax)
                if key in assigned:
                    raise ScalingError(f"{body} {ax} is set by both {assigned[key][1]!r} and {ms.name!r}")
                assigned[key] = (factor, ms.name)
        results.append(MeasurementResult(ms.name, factor, tuple(pairs), ms.body_axes))

    overlap = sorted(set(explicit) & set(assigned))
    if overlap:
        raise ScalingError(f"axes {overlap} are both measured and given explicitly")
    for (body, ax), (value, reason) in explicit.items():
        if body not in bodies or ax not in AXES:
            raise ScalingError(f"explicit axis {(body, ax)} is not a template body axis")
        if not reason.strip():
            raise ScalingError(f"explicit factor for {(body, ax)} needs a reason")

    segments = []
    for body in bodies:
        vals, notes, sources = [], [], set()
        for ax in AXES:
            if (body, ax) in assigned:
                v, src = assigned[(body, ax)]
                notes.append(f"{ax}: measurement {src}")
                sources.add("marker_pairs")
            elif (body, ax) in explicit:
                v, reason = explicit[(body, ax)]
                notes.append(f"{ax}: explicit ({reason})")
                sources.add("explicit")
            else:
                raise ScalingError(f"no measurement or explicit factor for {body} axis {ax} (no implicit default)")
            vals.append(float(v))
        source = "marker_pairs" if sources == {"marker_pairs"} else "explicit" if sources == {"explicit"} else "mixed"
        segments.append(SegmentScaleFactors(body, tuple(vals), source,  # type: ignore[arg-type]
                                            f"trial {trial.metadata.trial_id}: " + "; ".join(notes)))
    scale_set = ScaleFactorSet(tuple(segments), tuple(declared_asymmetries))
    return MarkerScalingResult(
        scale_set=scale_set,
        measurements=tuple(results),
        markers=summaries,
        trial_id=trial.metadata.trial_id,
        trial_sha256=trial.content_sha256(),
        time_window_s=(float(time_window_s[0]), float(time_window_s[1])),
        frames_in_window=n,
        measurement_set_description=measurement_set.description,
        explicit_axes=tuple((b, a, float(v), r) for (b, a), (v, r) in explicit.items()),
    )
