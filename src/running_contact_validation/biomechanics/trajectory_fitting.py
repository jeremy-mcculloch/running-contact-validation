"""Joint-trajectory smoothing, differentiation and periodic stride fitting (BIO-04, issue #31).

Pure NumPy/SciPy; no OpenSim, no force data. This module turns the per-frame
IK coordinate histories of BIO-03 (:class:`.IKResult`) into smooth, periodic
joint-angle histories ``theta(t)`` and their analytically consistent time
derivatives ``theta_dot(t)`` (spec Section 4: prescribed kinematics from a
smooth periodic fit to mocap; Section 7: the joint trajectory must be periodic
and sufficiently differentiable, and smoothing distortion must be reported).

**Nothing here is an approved scientific default.** The stride-phase
convention, the event source, the smoothing family, the weighting and the
acceptable fit error are unresolved (decision D13, spec Section 11; issue #31
approval gate). Every scientific choice is therefore an explicit input
(:class:`StrideWindow`, :class:`FitSettings`) carrying a provenance
description and an optional approval reference, and every result reports
whether its settings are approved.

Representation fitted on one complete stride ``[t0, t0 + T]`` (phase
``tau = (t - t0) / T``)::

    q(t) = p(tau mod 1) + b * (t - t0 - T/2)        b = 0 unless the coordinate
                                                    is declared "linear drift"

* ``p`` is periodic with period 1 in ``tau``. Candidate families (D13):

  - ``"fourier"``: ``p = a0 + sum_{k=1..N} a_k cos(2 pi k tau) + b_k sin(2 pi k tau)``
    (C-infinity, also at the stride boundary);
  - ``"periodic_spline"``: periodic uniform B-spline of degree ``d`` on ``n``
    intervals (C^(d-1) everywhere, also at the stride boundary).

* ``b`` (coordinate unit / s) is a secular rate for coordinates that are not
  periodic over a stride, e.g. ``pelvis_tx`` in overground running
  (``x(T) - x(0) = V T``, spec Section 7). It is fitted and **reported**, never
  imposed from an independently measured speed here.

Coefficients minimize the penalized weighted least-squares objective::

    J(c) = sum_i w_i (q(t_i) - y_i)^2 / sum_i w_i  +  lam * int_0^1 (d^m p / d tau^m)^2 d tau

over the valid samples ``t_i`` in the closed window (missing, NaN or
non-converged IK samples are skipped and counted, never filled; the time base
is used exactly as recorded, never resampled). ``lam`` is dimensionless
because ``tau`` is. ``lam = 0`` gives plain least squares (the truncation
``N`` or ``n`` is then the only smoothing).

Derivatives come from the same coefficients: ``d^r q / dt^r = T^-r d^r p /
d tau^r (+ b for r = 1)``. Angles and velocities are therefore exactly
consistent; no separate filter or finite difference is applied.

Residuals use the BIO-03 sign: fitted minus raw. The unsmoothed IK values are
kept, read-only and bit-identical, in :class:`CoordinateHistory`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from scipy.interpolate import BSpline, PPoly

__all__ = [
    "APPROVAL_D13_Q1_Q6",
    "APPROVED_EVENT_REFINE_HALF_WIDTH_S",
    "APPROVED_FLAG_THRESHOLDS",
    "APPROVED_LAMBDA_GRID",
    "APPROVED_MAX_KNOT_SPACING_S",
    "APPROVED_REFERENCE_SIDE",
    "EVENT_SOURCES",
    "FIT_STATUSES",
    "REPORT_SCHEMA",
    "CoordinateFit",
    "CoordinateHistory",
    "FitSettings",
    "ProhibitedEventSourceError",
    "StrideWindow",
    "TrajectoryFit",
    "TrajectoryFitError",
    "approved_fit_settings",
    "approved_strides",
    "bilateral_asymmetry",
    "coordinate_extremum_events",
    "fit_stride",
    "fit_stride_gcv",
    "fit_strides",
    "fit_strides_approved",
    "quality_flags",
    "ranges_from_ik_result",
    "smoothing_sensitivity",
    "stride_variability",
    "strides_from_events",
]

REPORT_SCHEMA = "rcv-bio04-trajectory-fit/1"

#: Allowed stride-event sources. All are kinematic or synthetic; there is no
#: force-plate, GRF, COP or force-derived source (spec Section 1).
#:
#: * ``coordinate_extremum``: :func:`coordinate_extremum_events` on the IK
#:   coordinate history (a candidate detector, not an approved convention);
#: * ``marker_kinematic``: derived elsewhere from marker positions only;
#: * ``manual_kinematic``: chosen by a person from kinematic data only;
#: * ``synthetic``: known boundaries of synthetic verification data.
EVENT_SOURCES = ("coordinate_extremum", "marker_kinematic", "manual_kinematic", "synthetic")

#: ``ok``: well-posed fit. ``underdetermined``: the penalized design matrix is
#: rank deficient (too few or badly placed samples; coefficients are the
#: minimum-norm solution and must not be used). ``insufficient_samples``:
#: fewer valid samples than coefficients (no fit; NaN).
FIT_STATUSES = ("ok", "underdetermined", "insufficient_samples")

#: Tokens that mark a label as force-, moment-, COP- or plate-derived.
_FORCE_TOKENS = ("grf", "force", "moment", "torque", "cop", "centerofpressure", "centreofpressure",
                 "plate", "reaction", "wrench", "impulse", "pressure", "loadcell", "threshold")


class TrajectoryFitError(ValueError):
    """Invalid trajectory-fitting input or configuration."""


class ProhibitedEventSourceError(TrajectoryFitError):
    """A stride event source that is (or looks) force-derived (spec Section 1)."""


def _ro(a: Any, dtype=float) -> np.ndarray:
    a = np.array(a, dtype=dtype)
    a.setflags(write=False)
    return a


def _looks_force_derived(text: str) -> bool:
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    return any(tok in flat for tok in _FORCE_TOKENS)


# ---------------------------------------------------------------------------
# Input: unsmoothed coordinate histories
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class CoordinateHistory:
    """Unsmoothed coordinate histories (preserved verbatim, read-only).

    * ``timestamps_s`` ``(n,)``: strictly increasing sample times (s), possibly
      irregular.
    * ``values`` ``(n, m)``: coordinate values in ``coordinate_units`` (rad or m).
    * ``valid`` ``(n, m)``: sample usable for fitting. ``False`` for missing,
      non-finite or non-converged IK samples. Invalid samples are never filled.
    """

    trial_id: str
    source_sha256: str
    timestamps_s: np.ndarray
    coordinate_names: tuple[str, ...]
    coordinate_units: tuple[str, ...]
    values: np.ndarray
    valid: np.ndarray
    provenance: str

    def __post_init__(self) -> None:
        t = np.asarray(self.timestamps_s, float)
        v = np.asarray(self.values, float)
        ok = np.asarray(self.valid, bool)
        if t.ndim != 1 or t.size < 2:
            raise TrajectoryFitError("timestamps_s must be a 1-D array with at least two samples")
        if not np.all(np.isfinite(t)):
            raise TrajectoryFitError("timestamps_s must be finite")
        if np.any(np.diff(t) <= 0.0):
            raise TrajectoryFitError("timestamps_s must be strictly increasing")
        m = len(self.coordinate_names)
        if v.shape != (t.size, m) or ok.shape != (t.size, m):
            raise TrajectoryFitError(f"values and valid must have shape ({t.size}, {m})")
        if len(self.coordinate_units) != m or len(set(self.coordinate_names)) != m:
            raise TrajectoryFitError("coordinate names must be unique and have one unit each")
        bad = [u for u in self.coordinate_units if u not in ("rad", "m")]
        if bad:
            raise TrajectoryFitError(f"coordinate units must be SI 'rad' or 'm', got {bad}")
        for name in self.coordinate_names:
            if _looks_force_derived(name):
                raise ProhibitedEventSourceError(f"coordinate {name!r} looks force-derived; not a kinematic input")
        ok = ok & np.isfinite(v)
        object.__setattr__(self, "timestamps_s", _ro(t))
        object.__setattr__(self, "values", _ro(v))
        object.__setattr__(self, "valid", _ro(ok, bool))

    @classmethod
    def from_ik_result(cls, result: Any, coordinates: Sequence[str] | None = None) -> CoordinateHistory:
        """Coordinate histories of a BIO-03 :class:`.IKResult`.

        ``coordinates`` defaults to the free (IK-determined) coordinates. A
        sample is valid only in ``converged`` frames and where finite; frames
        flagged ``underdetermined``, ``not_converged`` or ``no_markers`` are
        excluded and counted, never filled.
        """
        names = tuple(coordinates) if coordinates is not None else tuple(
            n for n, f in zip(result.coordinate_names, result.free, strict=True) if f)
        idx = [result.coordinate_names.index(n) for n in names]
        values = np.asarray(result.coordinates, float)[:, idx]
        valid = np.asarray(result.valid, bool)[:, None] & np.isfinite(values)
        return cls(result.trial_id, result.trial_sha256, result.timestamps_s, names,
                   tuple(result.coordinate_units[i] for i in idx), values, valid,
                   f"BIO-03 IKResult of trial {result.trial_id!r} (model sha256 {result.model_sha256[:12]}...)")

    def column(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        j = self.coordinate_names.index(name)
        return self.values[:, j], self.valid[:, j]

    @property
    def content_sha256(self) -> str:
        h = hashlib.sha256()
        for a in (self.timestamps_s, self.values, self.valid):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update("|".join(self.coordinate_names + self.coordinate_units).encode())
        return h.hexdigest()


def ranges_from_ik_result(result: Any) -> dict[str, tuple[float, float]]:
    """Template coordinate ranges recorded by BIO-03 (for :meth:`TrajectoryFit.range_diagnostics`)."""
    return {d.coordinate: tuple(d.range) for d in result.coordinate_diagnostics}


# ---------------------------------------------------------------------------
# Stride definition (no force data)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class StrideWindow:
    """One complete stride and its left/right phase metadata.

    * ``t_start_s``/``t_end_s``: consecutive occurrences of the same kinematic
      event on ``reference_side``; ``T = t_end_s - t_start_s``.
    * ``event_source``: one of :data:`EVENT_SOURCES` (never force-derived).
    * ``event_definition``: what the event is, e.g. ``"maximum of hip_flexion_r"``.
    * ``contralateral_phase``: phase in ``[0, 1)`` of the same event on the
      other side, if known (used only by :func:`bilateral_asymmetry`; it is not
      imposed on the fit).

    The phase convention (which event, which side) is unresolved (D13).
    """

    t_start_s: float
    t_end_s: float
    reference_side: Literal["right", "left"]
    event_source: str
    event_definition: str
    contralateral_phase: float | None = None
    approval_reference: str | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.t_start_s) and math.isfinite(self.t_end_s) and self.t_end_s > self.t_start_s):
            raise TrajectoryFitError("stride needs finite t_start_s < t_end_s")
        if self.reference_side not in ("right", "left"):
            raise TrajectoryFitError("reference_side must be 'right' or 'left'")
        for label in (self.event_source, self.event_definition):
            if _looks_force_derived(label):
                raise ProhibitedEventSourceError(
                    f"stride event {label!r} looks force-, COP- or plate-derived; force-derived gait events "
                    "cannot define strides on the prediction side (spec Section 1)")
        if self.event_source not in EVENT_SOURCES:
            raise TrajectoryFitError(f"event_source must be one of {EVENT_SOURCES}, got {self.event_source!r}")
        if not self.event_definition.strip():
            raise TrajectoryFitError("event_definition must describe the kinematic event")
        if self.contralateral_phase is not None and not 0.0 <= self.contralateral_phase < 1.0:
            raise TrajectoryFitError("contralateral_phase must lie in [0, 1)")

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s

    @property
    def approved(self) -> bool:
        return self.approval_reference is not None

    def phase(self, t: Any) -> np.ndarray:
        """Unwrapped phase ``(t - t0) / T`` (dimensionless)."""
        return (np.asarray(t, float) - self.t_start_s) / self.duration_s

    def to_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "duration_s": self.duration_s, "approved": self.approved}


def coordinate_extremum_events(history: CoordinateHistory, coordinate: str, kind: Literal["max", "min"],
                               min_separation_s: float, refine_half_width_s: float | None = None) -> np.ndarray:
    """Candidate kinematic event times: local extrema of one raw IK coordinate.

    A sample is an event if it is valid, both neighbours are valid, it is a
    strict local maximum (``kind="max"``) or minimum, and no larger (smaller)
    valid sample lies within ``min_separation_s`` of it (so noise ripples
    away from the true extremum are rejected; ties are resolved by keeping
    the first selected). Samples closer than ``min_separation_s`` to either
    end of the record are never events, because their dominance cannot be
    verified. The time is refined by the
    vertex of the parabola through the three samples (exact for irregular
    spacing). With ``refine_half_width_s`` the vertex is instead that of the
    least-squares quadratic through every valid sample within
    ``+-refine_half_width_s`` of the selected sample, which averages noise
    over the peak (falls back to the sample time if that quadratic is not
    concave/convex as required or its vertex lies outside the window). A
    systematic offset of the refined time from the true extremum (asymmetric
    peaks) is the same every stride and cancels in the stride duration. Uses only the coordinate history; no force
    data exist here.

    This is one **candidate** event definition for benchmarking, not an
    approved stride convention (D13).
    """
    if kind not in ("max", "min"):
        raise TrajectoryFitError("kind must be 'max' or 'min'")
    if not min_separation_s > 0.0:
        raise TrajectoryFitError("min_separation_s must be positive")
    if refine_half_width_s is not None and not refine_half_width_s > 0.0:
        raise TrajectoryFitError("refine_half_width_s must be positive")
    y, ok = history.column(coordinate)
    s = 1.0 if kind == "max" else -1.0
    z = s * np.asarray(y, float)
    t = history.timestamps_s
    zv = np.where(ok, z, -np.inf)
    cand = []
    for k in range(1, t.size - 1):
        if t[k] - min_separation_s < t[0] or t[k] + min_separation_s > t[-1]:
            continue  # dominance window truncated by the record end: cannot be verified
        if ok[k - 1] and ok[k] and ok[k + 1] and z[k] > z[k - 1] and z[k] >= z[k + 1]:
            lo = np.searchsorted(t, t[k] - min_separation_s, side="left")
            hi = np.searchsorted(t, t[k] + min_separation_s, side="right")
            if z[k] >= zv[lo:hi].max():  # dominant within +-min_separation_s (rejects noise ripples)
                cand.append(k)
    cand.sort(key=lambda k: -z[k])
    chosen: list[int] = []
    for k in cand:
        if all(abs(t[k] - t[j]) >= min_separation_s for j in chosen):
            chosen.append(k)
    out = []
    for k in sorted(chosen):
        if refine_half_width_s is not None:
            sel = ok & (np.abs(t - t[k]) <= refine_half_width_s)
            tc = t[sel] - t[k]
            if tc.size >= 3:
                a2, a1, _ = np.polyfit(tc, z[sel], 2)
                dv = -a1 / (2.0 * a2) if a2 < 0.0 else math.inf
                # a vertex outside the refinement window is not trusted: keep the sample time
                out.append(t[k] + dv if abs(dv) <= refine_half_width_s else t[k])
                continue
        t0, t1, t2 = t[k - 1], t[k], t[k + 1]
        z0, z1, z2 = z[k - 1], z[k], z[k + 1]
        den = (t0 - t1) * (t0 - t2) * (t1 - t2)
        a = (t2 * (z1 - z0) + t1 * (z0 - z2) + t0 * (z2 - z1)) / den
        b = (t2 ** 2 * (z0 - z1) + t1 ** 2 * (z2 - z0) + t0 ** 2 * (z1 - z2)) / den
        out.append(-b / (2.0 * a) if a < 0.0 else t1)
    return np.array(out, float)


def strides_from_events(event_times: Sequence[float], reference_side: Literal["right", "left"],
                        event_source: str, event_definition: str,
                        contralateral_events: Sequence[float] | None = None,
                        approval_reference: str | None = None) -> list[StrideWindow]:
    """Consecutive complete strides between successive same-side events.

    If ``contralateral_events`` are given, each stride's ``contralateral_phase``
    is the phase of the first contralateral event inside it (left as ``None``
    when there is none). Phases are reported, never adjusted.
    """
    ev = np.sort(np.asarray(event_times, float))
    other = None if contralateral_events is None else np.sort(np.asarray(contralateral_events, float))
    out = []
    for t0, t1 in itertools.pairwise(ev):
        ph = None
        if other is not None:
            inside = other[(other >= t0) & (other < t1)]
            if inside.size:
                ph = float((inside[0] - t0) / (t1 - t0))
        out.append(StrideWindow(float(t0), float(t1), reference_side, event_source, event_definition, ph,
                                approval_reference))
    return out


# ---------------------------------------------------------------------------
# Fit settings and periodic bases
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FitSettings:
    """Explicit candidate fitting configuration (D13: none of this is approved).

    * ``family``: ``"fourier"`` (needs ``n_harmonics``) or ``"periodic_spline"``
      (needs ``spline_degree`` and ``n_intervals``).
    * ``smoothing``: the dimensionless roughness weight ``lam >= 0``.
    * ``penalty_order``: derivative order ``m >= 1`` in the roughness penalty.
    * ``linear_drift_coordinates``: coordinates fitted as periodic plus a
      linear secular term (e.g. overground ``pelvis_tx``); all others are
      strictly periodic.
    * ``weighting``: ``"uniform"`` or ``"explicit"`` (sample weights passed to
      :func:`fit_stride`).
    * ``max_gap_phase``: a gap between consecutive valid samples (including the
      wrap-around gap) longer than this phase fraction is flagged, not filled.
    """

    family: Literal["fourier", "periodic_spline"]
    smoothing: float
    penalty_order: int
    linear_drift_coordinates: tuple[str, ...]
    weighting: Literal["uniform", "explicit"]
    max_gap_phase: float
    description: str
    n_harmonics: int | None = None
    spline_degree: int | None = None
    n_intervals: int | None = None
    approval_reference: str | None = None

    def __post_init__(self) -> None:
        if self.family == "fourier":
            if self.n_harmonics is None or self.n_harmonics < 1:
                raise TrajectoryFitError("fourier needs n_harmonics >= 1")
            if self.spline_degree is not None or self.n_intervals is not None:
                raise TrajectoryFitError("spline_degree/n_intervals do not apply to the fourier family")
        elif self.family == "periodic_spline":
            if self.spline_degree is None or self.spline_degree < 1:
                raise TrajectoryFitError("periodic_spline needs spline_degree >= 1")
            if self.n_intervals is None or self.n_intervals < self.spline_degree + 2:
                raise TrajectoryFitError("periodic_spline needs n_intervals >= spline_degree + 2")
            if self.penalty_order > self.spline_degree:
                raise TrajectoryFitError("penalty_order cannot exceed spline_degree")
            if self.n_harmonics is not None:
                raise TrajectoryFitError("n_harmonics does not apply to the periodic_spline family")
        else:
            raise TrajectoryFitError(f"unknown family {self.family!r}")
        if not (math.isfinite(self.smoothing) and self.smoothing >= 0.0):
            raise TrajectoryFitError("smoothing must be finite and >= 0")
        if self.penalty_order < 1:
            raise TrajectoryFitError("penalty_order must be >= 1")
        if self.weighting not in ("uniform", "explicit"):
            raise TrajectoryFitError("weighting must be 'uniform' or 'explicit'")
        if not 0.0 < self.max_gap_phase <= 1.0:
            raise TrajectoryFitError("max_gap_phase must lie in (0, 1]")
        if not self.description.strip():
            raise TrajectoryFitError("settings need a provenance description")
        object.__setattr__(self, "linear_drift_coordinates", tuple(self.linear_drift_coordinates))

    @property
    def approved(self) -> bool:
        return self.approval_reference is not None

    @property
    def n_periodic(self) -> int:
        return 2 * self.n_harmonics + 1 if self.family == "fourier" else int(self.n_intervals)

    @property
    def continuity_order(self) -> int | None:
        """Highest derivative order continuous everywhere (``None`` = all orders)."""
        return None if self.family == "fourier" else int(self.spline_degree) - 1

    def replace(self, **kw: Any) -> FitSettings:
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["linear_drift_coordinates"] = list(self.linear_drift_coordinates)
        d["approved"] = self.approved
        d["continuity_order"] = "infinite" if self.continuity_order is None else self.continuity_order
        return d


def _fourier_basis(tau: np.ndarray, n: int, order: int) -> np.ndarray:
    """``(len(tau), 2n+1)`` d^order/dtau^order of [1, cos(2 pi k tau), sin(2 pi k tau)]."""
    tau = np.asarray(tau, float)
    k = np.arange(1, n + 1)
    w = 2.0 * np.pi * k
    ang = np.outer(tau, w)
    # d^r cos(w t) = w^r cos(w t + r pi/2); d^r sin(w t) = w^r sin(w t + r pi/2)
    sh = order * np.pi / 2.0
    c = (w ** order) * np.cos(ang + sh)
    s = (w ** order) * np.sin(ang + sh)
    const = np.full((tau.size, 1), 1.0 if order == 0 else 0.0)
    return np.hstack([const, c, s])


def _fourier_penalty(n: int, m: int) -> np.ndarray:
    w = 2.0 * np.pi * np.arange(1, n + 1)
    return np.diag(np.concatenate([[0.0], 0.5 * w ** (2 * m), 0.5 * w ** (2 * m)]))


_CARDINAL_CACHE: dict[tuple[int, int], BSpline] = {}


def _cardinal(degree: int, order: int) -> BSpline:
    key = (degree, order)
    if key not in _CARDINAL_CACHE:
        b = BSpline.basis_element(np.arange(degree + 2, dtype=float), extrapolate=False)
        _CARDINAL_CACHE[key] = b.derivative(order) if order else b
    return _CARDINAL_CACHE[key]


def _spline_basis(tau: np.ndarray, n: int, degree: int, order: int) -> np.ndarray:
    """``(len(tau), n)`` d^order/dtau^order of the periodic uniform B-splines on [0, 1)."""
    if order > degree:
        return np.zeros((np.size(tau), n))
    x = np.mod(np.asarray(tau, float)[:, None] * n - np.arange(n)[None, :], n)
    inside = x < degree + 1
    vals = np.zeros_like(x)
    vals[inside] = _cardinal(degree, order)(x[inside])
    vals = np.nan_to_num(vals, nan=0.0)
    return vals * float(n) ** order


def _spline_penalty(n: int, degree: int, m: int) -> np.ndarray:
    """Exact ``int_0^1 B_i^(m) B_j^(m) dtau`` by Gauss-Legendre on each interval."""
    g, gw = np.polynomial.legendre.leggauss(degree + 1)
    h = 1.0 / n
    tau = np.concatenate([(j + 0.5 * (g + 1.0)) * h for j in range(n)])
    wq = np.tile(0.5 * h * gw, n)
    d = _spline_basis(tau, n, degree, m)
    return (d * wq[:, None]).T @ d


def _periodic_basis(settings: FitSettings, tau: np.ndarray, order: int) -> np.ndarray:
    if settings.family == "fourier":
        return _fourier_basis(tau, int(settings.n_harmonics), order)
    return _spline_basis(np.mod(tau, 1.0), int(settings.n_intervals), int(settings.spline_degree), order)


def _spline_basis_left_limit_at_one(n: int, degree: int, order: int) -> np.ndarray:
    """``(n,)`` left limits ``tau -> 1^-`` of d^order/dtau^order of the periodic B-splines.

    Evaluated from the polynomial piece that ends at ``tau = 1`` (exact, no
    finite offset), so a derivative jump at the stride boundary is visible.
    """
    if order > degree:
        return np.zeros(n)
    pp = PPoly.from_spline(BSpline.basis_element(np.arange(degree + 2, dtype=float), extrapolate=True))
    if order:
        pp = pp.derivative(order)
    out = np.zeros(n)
    for j in range(n):
        x_left = (n - j - 1) % n + 1  # in (0, n]; local coordinate of tau = 1 for basis j
        if x_left <= degree + 1:
            i = int(np.searchsorted(pp.x, x_left - 1.0, side="right") - 1)
            out[j] = float(np.polyval(pp.c[:, i], x_left - pp.x[i]))
    return out * float(n) ** order


def _periodic_basis_at_boundary(settings: FitSettings, order: int, side: Literal["start", "end"]) -> np.ndarray:
    """Periodic-basis derivative row at ``tau = 0^+`` (start) or ``tau = 1^-`` (end)."""
    if settings.family == "fourier":
        return _fourier_basis(np.array([0.0 if side == "start" else 1.0]), int(settings.n_harmonics), order)[0]
    n, d = int(settings.n_intervals), int(settings.spline_degree)
    if side == "start":
        return _spline_basis(np.array([0.0]), n, d, order)[0]
    return _spline_basis_left_limit_at_one(n, d, order)


def _periodic_penalty(settings: FitSettings) -> np.ndarray:
    if settings.family == "fourier":
        return _fourier_penalty(int(settings.n_harmonics), settings.penalty_order)
    return _spline_penalty(int(settings.n_intervals), int(settings.spline_degree), settings.penalty_order)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class CoordinateFit:
    """Fit of one coordinate over one stride.

    * ``sample_index`` ``(k,)``: history rows inside the closed stride window.
    * ``used`` ``(k,)``: rows that entered the fit (valid samples).
    * ``residuals`` ``(k,)``: fitted minus raw value at every window row (NaN
      where the raw sample is invalid), coordinate unit.
    * ``coefficients``: periodic-basis coefficients, then the drift rate if any.
    * ``drift_rate``: fitted secular rate ``b`` (unit / s), ``None`` if periodic.
    * ``effective_dof``: trace of the (weighted) hat matrix.
    * ``gcv``: generalized cross-validation score ``RSS_w / (1 - edf/n)^2``
      with ``RSS_w`` the weighted mean squared residual (weights normalized to
      sum 1; unit^2). Reported for comparison only; it selects nothing.
    * ``max_gap_phase``: largest phase gap between used samples, wrap included.
    """

    name: str
    unit: str
    status: str
    sample_index: np.ndarray
    used: np.ndarray
    residuals: np.ndarray
    coefficients: np.ndarray
    drift_rate: float | None
    n_parameters: int
    effective_dof: float
    rss_weighted: float
    gcv: float
    condition_number: float
    max_gap_phase: float
    gap_flagged: bool
    possible_angle_wrap: bool
    smoothing: float = math.nan

    @property
    def end_mismatch(self) -> float:
        """Largest |residual| of the first and last used samples of the window (unit).

        A wrong stride duration or a non-stationary stride shows up here first,
        where the forced periodicity meets the two stride ends.
        """
        r = self.residuals[self.used]
        return float(max(abs(r[0]), abs(r[-1]))) if r.size else math.nan

    @property
    def n_used(self) -> int:
        return int(self.used.sum())

    @property
    def n_missing(self) -> int:
        return int((~self.used).sum())

    @property
    def rms_residual(self) -> float:
        r = self.residuals[self.used]
        return float(np.sqrt(np.mean(r ** 2))) if r.size else math.nan

    @property
    def max_abs_residual(self) -> float:
        r = self.residuals[self.used]
        return float(np.max(np.abs(r))) if r.size else math.nan


@dataclasses.dataclass(frozen=True, eq=False)
class TrajectoryFit:
    """Smooth periodic fit of every coordinate over one stride.

    Evaluate with :meth:`evaluate` (any ``t``; outside the stride the periodic
    part repeats and the drift continues). ``history`` holds the unsmoothed
    input unchanged.
    """

    history: CoordinateHistory
    stride: StrideWindow
    settings: FitSettings
    coordinate_fits: tuple[CoordinateFit, ...]
    smoothing_selection: Mapping[str, Any] | None = None

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.coordinate_fits)

    @property
    def ok(self) -> bool:
        return all(f.status == "ok" for f in self.coordinate_fits)

    def fit(self, name: str) -> CoordinateFit:
        return self.coordinate_fits[self.coordinate_names.index(name)]

    def evaluate(self, t: Any, order: int = 0, coordinates: Sequence[str] | None = None) -> np.ndarray:
        """``(len(t), n_coords)`` d^order q / dt^order in unit / s^order."""
        if order < 0:
            raise TrajectoryFitError("order must be >= 0")
        t = np.atleast_1d(np.asarray(t, float))
        names = self.coordinate_names if coordinates is None else tuple(coordinates)
        T = self.stride.duration_s
        tau = self.stride.phase(t)
        basis = _periodic_basis(self.settings, tau, order) / T ** order
        mid = self.stride.t_start_s + 0.5 * T
        out = np.empty((t.size, len(names)))
        for j, name in enumerate(names):
            f = self.fit(name)
            npd = self.settings.n_periodic
            val = basis @ f.coefficients[:npd]
            if f.drift_rate is not None:
                if order == 0:
                    val = val + f.drift_rate * (t - mid)
                elif order == 1:
                    val = val + f.drift_rate
            out[:, j] = val
        return out

    def angles(self, t: Any) -> np.ndarray:
        return self.evaluate(t, 0)

    def velocities(self, t: Any) -> np.ndarray:
        return self.evaluate(t, 1)

    # -- diagnostics --------------------------------------------------------

    def boundary_continuity(self, max_order: int) -> dict[str, list[float]]:
        """Jump ``|d^r q(t0+T^-) - d^r q(t0^+)|`` for ``r = 0..max_order`` (unit / s^r).

        One-sided limits are exact: the end value comes from the basis piece
        that ends at the stride end. The secular term ``b T`` of drift
        coordinates is removed from the ``r = 0`` jump (it is the stride
        translation, not a discontinuity). Jumps above the family's declared
        continuity order are expected and show that order is exact.
        """
        T = self.stride.duration_s
        npd = self.settings.n_periodic
        out: dict[str, list[float]] = {name: [] for name in self.coordinate_names}
        for r in range(max_order + 1):
            a = _periodic_basis_at_boundary(self.settings, r, "start") / T ** r
            b = _periodic_basis_at_boundary(self.settings, r, "end") / T ** r
            for name in self.coordinate_names:
                c = self.fit(name).coefficients[:npd]
                out[name].append(float(abs((b - a) @ c)))
        return out

    def derivative_diagnostics(self) -> dict[str, dict[str, float]]:
        """Velocity diagnostics per coordinate (unit / s).

        * ``fd_consistency``: max |analytic velocity - central difference of the
          fitted angle| on a 2001-point stride grid (should be O(h^2) small;
          checks that angle and velocity come from one representation);
        * ``raw_fd_rms_difference``: RMS of (analytic velocity - three-point
          non-uniform finite difference of the raw samples) at raw samples whose
          two neighbours are valid; the raw finite difference amplifies noise,
          so this quantifies how much the fit smooths the velocity;
        * ``peak_velocity`` and ``peak_acceleration`` of the fit over the stride;
        * ``roughness``: ``int_0^1 (d^m p / d tau^m)^2 d tau`` (unit^2).
        """
        T = self.stride.duration_s
        tg = self.stride.t_start_s + T * np.linspace(0.0, 1.0, 2001)
        h = 1e-6 * T
        v = self.evaluate(tg, 1)
        fd = (self.evaluate(tg + h, 0) - self.evaluate(tg - h, 0)) / (2 * h)
        acc = self.evaluate(tg, 2)
        omega = _periodic_penalty(self.settings)
        out = {}
        t_all = self.history.timestamps_s
        for j, name in enumerate(self.coordinate_names):
            f = self.fit(name)
            y, ok = self.history.column(name)
            idx = f.sample_index
            diffs = []
            for k in idx:
                if 0 < k < t_all.size - 1 and ok[k - 1] and ok[k] and ok[k + 1]:
                    t0, t1, t2 = t_all[k - 1], t_all[k], t_all[k + 1]
                    d = (-(t2 - t1) / ((t1 - t0) * (t2 - t0)) * y[k - 1]
                         + ((t2 - t1) - (t1 - t0)) / ((t1 - t0) * (t2 - t1)) * y[k]
                         + (t1 - t0) / ((t2 - t1) * (t2 - t0)) * y[k + 1])
                    diffs.append(self.evaluate(np.array([t1]), 1, (name,))[0, 0] - d)
            c = f.coefficients[: self.settings.n_periodic]
            out[name] = {
                "fd_consistency": float(np.max(np.abs(v[:, j] - fd[:, j]))),
                "raw_fd_rms_difference": float(np.sqrt(np.mean(np.square(diffs)))) if diffs else math.nan,
                "peak_velocity": float(np.max(np.abs(v[:, j]))),
                "peak_acceleration": float(np.max(np.abs(acc[:, j]))),
                "roughness": float(c @ omega @ c),
            }
        return out

    def range_diagnostics(self, ranges: Mapping[str, tuple[float, float]]) -> list[dict[str, Any]]:
        """Fitted values outside coordinate ranges (spec Section 33.1 S6(a)).

        Counts raw-sample times (inside the stride) at which the **fitted**
        value is below/above ``ranges[name]``; values are never clamped.
        """
        out = []
        for name in self.coordinate_names:
            if name not in ranges:
                continue
            lo, hi = ranges[name]
            f = self.fit(name)
            t = self.history.timestamps_s[f.sample_index]
            q = self.evaluate(t, 0, (name,))[:, 0]
            out.append({"coordinate": name, "range": [float(lo), float(hi)],
                        "times_below_s": [float(x) for x in t[q < lo]],
                        "times_above_s": [float(x) for x in t[q > hi]],
                        "n_below": int(np.sum(q < lo)), "n_above": int(np.sum(q > hi)),
                        "fitted_min": float(q.min()), "fitted_max": float(q.max())})
        return out

    def report(self, max_continuity_order: int = 3,
               ranges: Mapping[str, tuple[float, float]] | None = None) -> dict[str, Any]:
        cont = self.boundary_continuity(max_continuity_order)
        deriv = self.derivative_diagnostics()
        t = self.history.timestamps_s
        rows = []
        for f in self.coordinate_fits:
            tu = t[f.sample_index][f.used]
            dt = np.diff(tu)
            rows.append({
                "name": f.name, "unit": f.unit, "status": f.status,
                "n_samples_window": int(f.sample_index.size), "n_used": f.n_used, "n_missing": f.n_missing,
                "dt_min_s": float(dt.min()) if dt.size else None, "dt_max_s": float(dt.max()) if dt.size else None,
                "max_gap_phase": f.max_gap_phase, "gap_flagged": f.gap_flagged,
                "possible_angle_wrap": f.possible_angle_wrap,
                "n_parameters": f.n_parameters, "effective_dof": f.effective_dof,
                "rms_residual": f.rms_residual, "max_abs_residual": f.max_abs_residual, "gcv": f.gcv,
                "condition_number": f.condition_number, "drift_rate_per_s": f.drift_rate,
                "smoothing": f.smoothing, "end_mismatch": f.end_mismatch,
                "boundary_jumps": cont[f.name], **{f"velocity_{k}": v for k, v in deriv[f.name].items()},
            })
        return {
            "schema": REPORT_SCHEMA,
            "method": "penalized weighted least-squares periodic fit over one complete stride (BIO-04)",
            "history": {"trial_id": self.history.trial_id, "source_sha256": self.history.source_sha256,
                        "content_sha256": self.history.content_sha256, "provenance": self.history.provenance},
            "force_data_used": False,
            "scientific_settings_approved": self.settings.approved and self.stride.approved,
            "stride": self.stride.to_dict(),
            "settings": self.settings.to_dict(),
            "smoothing_selection": None if self.smoothing_selection is None else dict(self.smoothing_selection),
            "coordinates": rows,
            "range_diagnostics": None if ranges is None else self.range_diagnostics(ranges),
        }

    def report_json(self, **kw: Any) -> str:
        return json.dumps(self.report(**kw), indent=1)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _max_gap_phase(tau_used: np.ndarray) -> float:
    if tau_used.size == 0:
        return 1.0
    p = np.sort(np.mod(tau_used, 1.0))
    # tau = 1 maps to 0; duplicates are harmless.
    gaps = np.diff(p)
    wrap = 1.0 - p[-1] + p[0]
    return float(max(gaps.max() if gaps.size else 0.0, wrap))


def _fit_coordinate(name: str, unit: str, t: np.ndarray, y: np.ndarray, ok: np.ndarray, w: np.ndarray,
                    idx: np.ndarray, stride: StrideWindow, settings: FitSettings,
                    omega: np.ndarray, omega_sqrt: np.ndarray) -> CoordinateFit:
    T = stride.duration_s
    tau = stride.phase(t)
    drift = name in settings.linear_drift_coordinates
    npd = settings.n_periodic
    n_par = npd + (1 if drift else 0)
    used = ok & (w > 0.0)
    nu = int(used.sum())
    wrap = bool(unit == "rad" and np.any(np.abs(np.diff(y[used])) > math.pi))
    gap = _max_gap_phase(tau[used])
    if nu < n_par:
        return CoordinateFit(name, unit, "insufficient_samples", _ro(idx, int), _ro(used, bool),
                             _ro(np.full(t.size, math.nan)), _ro(np.full(n_par, math.nan)),
                             math.nan if drift else None, n_par, math.nan, math.nan, math.nan, math.inf,
                             gap, gap > settings.max_gap_phase, wrap, settings.smoothing)
    A = _periodic_basis(settings, tau[used], 0)
    if drift:
        A = np.hstack([A, (t[used] - stride.t_start_s - 0.5 * T)[:, None]])
    wu = w[used] / w[used].sum()
    sw = np.sqrt(wu)
    Lp = np.zeros((omega_sqrt.shape[0], n_par))
    Lp[:, :npd] = math.sqrt(settings.smoothing) * omega_sqrt
    M = np.vstack([sw[:, None] * A, Lp])
    rhs = np.concatenate([sw * y[used], np.zeros(Lp.shape[0])])
    c, _, rank, sv = np.linalg.lstsq(M, rhs, rcond=None)
    cond = float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else math.inf
    tol = sv.size and sv[0] * max(M.shape) * np.finfo(float).eps
    rank_ok = rank == n_par and (sv[-1] > tol)
    status = "ok" if rank_ok else "underdetermined"
    # Hat-matrix trace: tr(sw A (M^T M)^-1 A^T sw).
    if rank_ok:
        G = np.linalg.solve(M.T @ M, (sw[:, None] * A).T)
        edf = float(np.trace((sw[:, None] * A) @ G))
    else:
        edf = math.nan
    A_full = _periodic_basis(settings, tau, 0)
    if drift:
        A_full = np.hstack([A_full, (t - stride.t_start_s - 0.5 * T)[:, None]])
    res = A_full @ c - y
    res = np.where(used, res, math.nan)
    rss_w = float(np.sum(wu * res[used] ** 2))
    gcv = float(rss_w / (1.0 - edf / nu) ** 2) if rank_ok and edf < nu else math.inf
    return CoordinateFit(name, unit, status, _ro(idx, int), _ro(used, bool), _ro(res), _ro(c),
                         float(c[-1]) if drift else None, n_par, edf, rss_w, gcv, cond, gap,
                         gap > settings.max_gap_phase, wrap, settings.smoothing)


def fit_stride(history: CoordinateHistory, stride: StrideWindow, settings: FitSettings,
               coordinates: Sequence[str] | None = None, sample_weights: np.ndarray | None = None) -> TrajectoryFit:
    """Fit every coordinate over one complete stride (closed window ``[t0, t0+T]``).

    ``sample_weights`` ``(n,)`` (history rows, >= 0) is required for
    ``weighting="explicit"`` and rejected for ``"uniform"``. This function has
    no force, moment, COP or force-event input.
    """
    names = history.coordinate_names if coordinates is None else tuple(coordinates)
    unknown = [n for n in (*names, *settings.linear_drift_coordinates) if n not in history.coordinate_names]
    if unknown:
        raise TrajectoryFitError(f"unknown coordinates {unknown}")
    if settings.weighting == "explicit":
        if sample_weights is None:
            raise TrajectoryFitError("weighting='explicit' needs sample_weights")
        sw_all = np.asarray(sample_weights, float)
        if sw_all.shape != history.timestamps_s.shape or np.any(~np.isfinite(sw_all)) or np.any(sw_all < 0):
            raise TrajectoryFitError("sample_weights must be finite, >= 0, one per history row")
    else:
        if sample_weights is not None:
            raise TrajectoryFitError("sample_weights given but weighting='uniform'")
        sw_all = np.ones_like(history.timestamps_s)
    t_all = history.timestamps_s
    span = 1e-9 * stride.duration_s
    idx = np.flatnonzero((t_all >= stride.t_start_s - span) & (t_all <= stride.t_end_s + span))
    if t_all[0] > stride.t_start_s + span or t_all[-1] < stride.t_end_s - span:
        raise TrajectoryFitError("the stride window extends beyond the recorded time base")
    omega = _periodic_penalty(settings)
    ev, evec = np.linalg.eigh(omega)
    omega_sqrt = (np.sqrt(np.clip(ev, 0.0, None))[:, None] * evec.T)
    fits = []
    for name in names:
        y, ok = history.column(name)
        j = history.coordinate_names.index(name)
        fits.append(_fit_coordinate(name, history.coordinate_units[j], t_all[idx], y[idx], ok[idx], sw_all[idx],
                                    idx, stride, settings, omega, omega_sqrt))
    return TrajectoryFit(history, stride, settings, tuple(fits))


def fit_strides(history: CoordinateHistory, strides: Sequence[StrideWindow], settings: FitSettings,
                coordinates: Sequence[str] | None = None) -> list[TrajectoryFit]:
    """Independent fits of several complete strides (variability is reported, not removed)."""
    return [fit_stride(history, s, settings, coordinates) for s in strides]


def fit_stride_gcv(history: CoordinateHistory, stride: StrideWindow, settings: FitSettings,
                   lambda_grid: Sequence[float], coordinates: Sequence[str] | None = None,
                   sample_weights: np.ndarray | None = None) -> TrajectoryFit:
    """Fit one stride, selecting ``lam`` per coordinate by minimum GCV over ``lambda_grid``.

    This is the smoothing-parameter rule approved for D13 Q3 (spec Section 38).
    For every coordinate the fit with the lowest GCV score among ``ok`` fits is
    kept; ``settings.smoothing`` is not used (the selected value is
    :attr:`CoordinateFit.smoothing`). The GCV curve and whether the minimum lies
    on an end of the grid (``at_grid_edge``, a flag: the grid may be too narrow)
    are recorded in :attr:`TrajectoryFit.smoothing_selection`.
    """
    grid = sorted({float(v) for v in lambda_grid})
    if len(grid) < 2 or not all(math.isfinite(v) and v >= 0.0 for v in grid):
        raise TrajectoryFitError("lambda_grid needs at least two distinct finite values >= 0")
    fits = [fit_stride(history, stride, settings.replace(smoothing=lam), coordinates, sample_weights)
            for lam in grid]
    chosen, sel = [], {}
    for j, name in enumerate(fits[0].coordinate_names):
        g = [f.coordinate_fits[j].gcv if f.coordinate_fits[j].status == "ok" else math.inf for f in fits]
        k = int(np.argmin(g)) if any(math.isfinite(v) for v in g) else len(grid) - 1
        chosen.append(fits[k].coordinate_fits[j])
        sel[name] = {"selected_smoothing": grid[k], "gcv": [float(v) for v in g],
                     "at_grid_edge": k in (0, len(grid) - 1)}
    return TrajectoryFit(history, stride, settings, tuple(chosen),
                         {"rule": "minimum GCV per coordinate per stride", "grid": grid, "coordinates": sel})


# ---------------------------------------------------------------------------
# Approved configuration (D13 Q1-Q6, spec Section 38)
# ---------------------------------------------------------------------------

#: Approval of the D13 recommendations Q1-Q6 of ``docs/bio04_trajectory_fitting.md`` Section 7.
APPROVAL_D13_Q1_Q6 = "PR #52 review 6208631807 (spec Section 38: D13 Q1-Q6)"

#: Q1: right-side hip-flexion maximum, least-squares vertex over +-0.1 s.
APPROVED_REFERENCE_SIDE: Literal["right"] = "right"
APPROVED_EVENT_REFINE_HALF_WIDTH_S = 0.1

#: Q3: dimensionless lam grid 10^-16 ... 10^-6 in half-decade steps; knot spacing <= 10 ms.
APPROVED_LAMBDA_GRID: tuple[float, ...] = tuple(float(10.0 ** (e / 2.0)) for e in range(-32, -11))
APPROVED_MAX_KNOT_SPACING_S = 0.01

#: Q6: provisional reporting flags (flag, never fail); final thresholds belong to D13/D17.
APPROVED_FLAG_THRESHOLDS: Mapping[str, float] = {
    "rms_residual_rad": math.radians(2.0),
    "rms_residual_m": 0.005,
    "max_gap_phase": 0.10,
    "end_mismatch_factor": 3.0,
    "stride_duration_relative": 0.03,
    "min_continuity_order": 2,
}


def approved_strides(history: CoordinateHistory, min_separation_s: float) -> list[StrideWindow]:
    """Strides by the approved event convention (Q1).

    Consecutive refined maxima of ``hip_flexion_r`` (``refine_half_width_s =
    0.1``) bound the strides; refined maxima of ``hip_flexion_l`` give the
    reported ``contralateral_phase`` when that coordinate is present.
    ``min_separation_s`` is approved as half the stride duration (about 0.35 s
    for running) and must be given explicitly.
    """
    events = coordinate_extremum_events(history, "hip_flexion_r", "max", min_separation_s,
                                        APPROVED_EVENT_REFINE_HALF_WIDTH_S)
    contra = None
    if "hip_flexion_l" in history.coordinate_names:
        contra = coordinate_extremum_events(history, "hip_flexion_l", "max", min_separation_s,
                                            APPROVED_EVENT_REFINE_HALF_WIDTH_S)
    return strides_from_events(events, APPROVED_REFERENCE_SIDE, "coordinate_extremum",
                               "refined maximum of hip_flexion_r (least-squares vertex over +-0.1 s)", contra,
                               APPROVAL_D13_Q1_Q6)


def approved_fit_settings(stride_duration_s: float, coordinates: Sequence[str], description: str) -> FitSettings:
    """Approved fit configuration (Q2, Q4, Q5; Q3 knots) for one stride.

    Periodic quintic B-spline, third-derivative penalty, ``n = ceil(T / 10 ms)``
    intervals, uniform weights, ``pelvis_tx`` with a linear drift term (overground
    and treadmill) when present, every other coordinate strictly periodic, gaps
    flagged above 10 % of the stride. ``smoothing`` is a placeholder: use
    :func:`fit_stride_gcv` with :data:`APPROVED_LAMBDA_GRID` (or
    :func:`fit_strides_approved`).
    """
    if not (math.isfinite(stride_duration_s) and stride_duration_s > 0.0):
        raise TrajectoryFitError("stride_duration_s must be positive")
    n = max(math.ceil(stride_duration_s / APPROVED_MAX_KNOT_SPACING_S - 1e-9), 7)
    drift = ("pelvis_tx",) if "pelvis_tx" in coordinates else ()
    return FitSettings("periodic_spline", 0.0, 3, drift, "uniform", APPROVED_FLAG_THRESHOLDS["max_gap_phase"],
                       description, spline_degree=5, n_intervals=n, approval_reference=APPROVAL_D13_Q1_Q6)


def fit_strides_approved(history: CoordinateHistory, strides: Sequence[StrideWindow],
                         coordinates: Sequence[str] | None = None) -> list[TrajectoryFit]:
    """Fit every stride with the approved settings and per-coordinate GCV (Q2-Q5, Q7 pending)."""
    names = history.coordinate_names if coordinates is None else tuple(coordinates)
    return [fit_stride_gcv(history, s, approved_fit_settings(s.duration_s, names,
                                                             "BIO-04 approved configuration (spec Section 38)"),
                           APPROVED_LAMBDA_GRID, names) for s in strides]


def quality_flags(fits: Sequence[TrajectoryFit],
                  ranges: Mapping[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """Approved Q6 reporting flags for a set of stride fits (flag, never fail or drop).

    Per stride and coordinate: ``not_ok`` (status), ``rms_residual`` (> 2 deg
    for rad, > 5 mm for m), ``gap`` (> 10 % of the stride), ``end_mismatch``
    (> 3x the RMS residual), ``out_of_range`` (any fitted sample outside
    ``ranges``), ``gcv_at_grid_edge``. Per stride: ``duration`` (> 3 % from the
    median stride duration of ``fits``) and ``continuity`` (family continuity
    order < 2).
    """
    th = APPROVED_FLAG_THRESHOLDS
    if not fits:
        raise TrajectoryFitError("need at least one stride fit")
    med = float(np.median([f.stride.duration_s for f in fits]))
    out = []
    for i, f in enumerate(fits):
        rd = {r["coordinate"]: r for r in f.range_diagnostics(ranges)} if ranges else {}
        sel = (f.smoothing_selection or {}).get("coordinates", {})
        coords = {}
        for c in f.coordinate_fits:
            flags = []
            if c.status != "ok":
                flags.append("not_ok")
            lim = th["rms_residual_rad"] if c.unit == "rad" else th["rms_residual_m"]
            if not c.rms_residual <= lim:
                flags.append("rms_residual")
            if c.max_gap_phase > th["max_gap_phase"]:
                flags.append("gap")
            if not c.end_mismatch <= th["end_mismatch_factor"] * c.rms_residual:
                flags.append("end_mismatch")
            if c.name in rd and (rd[c.name]["n_below"] or rd[c.name]["n_above"]):
                flags.append("out_of_range")
            if sel.get(c.name, {}).get("at_grid_edge"):
                flags.append("gcv_at_grid_edge")
            coords[c.name] = flags
        order = f.settings.continuity_order
        out.append({"stride_index": i, "t_start_s": f.stride.t_start_s, "duration_s": f.stride.duration_s,
                    "duration_flagged": abs(f.stride.duration_s - med) > th["stride_duration_relative"] * med,
                    "continuity_flagged": order is not None and order < th["min_continuity_order"],
                    "coordinates": coords})
    return {"thresholds": dict(th), "approval_reference": APPROVAL_D13_Q1_Q6, "median_duration_s": med,
            "strides": out}


# ---------------------------------------------------------------------------
# Comparative diagnostics
# ---------------------------------------------------------------------------


def smoothing_sensitivity(history: CoordinateHistory, stride: StrideWindow, settings: FitSettings,
                          parameter: Literal["smoothing", "n_harmonics", "n_intervals"],
                          values: Sequence[float], reference: float | None = None,
                          n_grid: int = 501) -> list[dict[str, Any]]:
    """Sweep one fitting parameter and report how the fit and its velocity change.

    For every value: per coordinate RMS residual, effective DOF, GCV score and
    the max |change| of angle and velocity over the stride relative to the fit
    at ``reference`` (default: the first value). Nothing is selected.
    """
    grid = stride.t_start_s + stride.duration_s * np.linspace(0.0, 1.0, n_grid)
    fits = {}
    for v in values:
        val = int(v) if parameter in ("n_harmonics", "n_intervals") else float(v)
        fits[v] = fit_stride(history, stride, settings.replace(**{parameter: val}))
    ref = fits[values[0] if reference is None else reference]
    q0, v0 = ref.evaluate(grid, 0), ref.evaluate(grid, 1)
    out = []
    for v, f in fits.items():
        q, vel = f.evaluate(grid, 0), f.evaluate(grid, 1)
        out.append({parameter: v, "coordinates": {
            c.name: {"status": c.status, "rms_residual": c.rms_residual, "effective_dof": c.effective_dof,
                     "gcv": c.gcv, "max_angle_change": float(np.max(np.abs(q[:, j] - q0[:, j]))),
                     "max_velocity_change": float(np.max(np.abs(vel[:, j] - v0[:, j])))}
            for j, c in enumerate(f.coordinate_fits)}})
    return out


def bilateral_asymmetry(fit: TrajectoryFit, pairs: Sequence[tuple[str, str]] | None = None,
                        contralateral_phase: float | None = None, n_grid: int = 501) -> list[dict[str, Any]]:
    """Foot-exchange asymmetry ``q_ref(tau) - q_other(tau + phi)``, reported, not imposed.

    ``pairs`` default: every ``(<name>_r, <name>_l)`` present, ordered so the
    first is on the stride's reference side. ``phi`` defaults to the stride's
    ``contralateral_phase``; there is no implicit 0.5. Returns RMS and max
    differences of angle and velocity over the stride.
    """
    phi = fit.stride.contralateral_phase if contralateral_phase is None else contralateral_phase
    if phi is None:
        raise TrajectoryFitError("no contralateral_phase on the stride; pass one explicitly")
    names = fit.coordinate_names
    ref, oth = ("_r", "_l") if fit.stride.reference_side == "right" else ("_l", "_r")
    if pairs is None:
        pairs = [(n, n[:-2] + oth) for n in names if n.endswith(ref) and n[:-2] + oth in names]
    T = fit.stride.duration_s
    tg = fit.stride.t_start_s + T * np.linspace(0.0, 1.0, n_grid, endpoint=False)
    out = []
    for a, b in pairs:
        qa, va = fit.evaluate(tg, 0, (a,))[:, 0], fit.evaluate(tg, 1, (a,))[:, 0]
        qb, vb = fit.evaluate(tg + phi * T, 0, (b,))[:, 0], fit.evaluate(tg + phi * T, 1, (b,))[:, 0]
        out.append({"pair": [a, b], "contralateral_phase": phi,
                    "angle_rms_difference": float(np.sqrt(np.mean((qa - qb) ** 2))),
                    "angle_max_difference": float(np.max(np.abs(qa - qb))),
                    "velocity_rms_difference": float(np.sqrt(np.mean((va - vb) ** 2))),
                    "velocity_max_difference": float(np.max(np.abs(va - vb)))})
    return out


def stride_variability(fits: Sequence[TrajectoryFit], n_grid: int = 201) -> dict[str, dict[str, float]]:
    """Between-stride spread on a common phase grid (angles and velocities).

    Returns per coordinate the RMS over phase of the between-stride standard
    deviation (``ddof=1``) of the angle and of the velocity. Drift coordinates
    (e.g. overground ``pelvis_tx``) are compared after removing each stride's
    secular term and its stride-mean position (the translation gauge).
    """
    if len(fits) < 2:
        raise TrajectoryFitError("need at least two stride fits")
    names = fits[0].coordinate_names
    ph = np.linspace(0.0, 1.0, n_grid, endpoint=False)
    out = {}
    for name in names:
        qs, vs = [], []
        for f in fits:
            t = f.stride.t_start_s + ph * f.stride.duration_s
            q = f.evaluate(t, 0, (name,))[:, 0]
            cf = f.fit(name)
            if cf.drift_rate is not None:
                q = q - cf.drift_rate * (t - f.stride.t_start_s - 0.5 * f.stride.duration_s)
                q = q - q.mean()
            qs.append(q)
            vs.append(f.evaluate(t, 1, (name,))[:, 0])
        out[name] = {"angle_rms_sd": float(np.sqrt(np.mean(np.var(qs, axis=0, ddof=1)))),
                     "velocity_rms_sd": float(np.sqrt(np.mean(np.var(vs, axis=0, ddof=1))))}
    return out
