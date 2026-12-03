"""Marker-to-model mapping and marker-based inverse kinematics (BIO-03, issue #30).

Pure NumPy/SciPy; OpenSim is **not** a runtime or test dependency (the same
pattern as the approved scaling tool, spec Sections 33.1 S4(ii) and 36). The
solver reproduces the marker objective of OpenSim's ``InverseKinematicsSolver``
and is checked against OpenSim 4.6 results generated offline
(``scripts/bio03_opensim_ik_reference.py``).

Problem solved, independently at every frame ``k``::

    q_k = argmin_q  sum_{i present at k} w_i || x_i(q) - y_ik ||^2
          subject to  q_j = c_j for every locked coordinate j
                      (and lo_j <= q_j <= hi_j if coordinate_bounds = "template_ranges")

* ``y_ik``: experimental position (m) of marker ``i`` at frame ``k``, expressed
  in the project lab frame ``L`` (x forward, y up, z right; spec Sections 3/27),
  which is the model ground frame ``O`` (``data/models/stingel2026/name_mapping.json``).
* ``x_i(q)``: the mapped model marker in ground for coordinates ``q``
  (:mod:`.osim_kinematics`; coupled coordinates are evaluated, never prescribed).
* ``w_i > 0``: marker weight. Missing samples (NaN) are skipped, never filled.

The minimizer is SciPy's trust-region-reflective least squares with the exact
chain-rule Jacobian of :meth:`.OsimKinematics.marker_jacobian`, warm-started
from the previous converged frame (as OpenSim's IK tool does). A cold-started
frame (the first, or one after a failed frame) first fits the free
translations alone from the initial guess; this changes only the starting
point. A local minimizer can still land on a 2*pi-equivalent or another local
minimum; such frames show up in :class:`CoordinateDiagnostics` (outside the
range) and in the residuals, and are never corrected silently.

Inputs are **marker positions only**: the trial must be a
:class:`~.mocap.MarkerTrial`, which cannot hold GRFs, moments, COP or
force-derived events (spec Section 1). Nothing here reads force data.

Unapproved scientific settings (issue #30 approval gate; spec Section 36 gate 1,
Section 33.1 gates 3-4): the marker set and its anatomical mapping, marker
weights, coordinate locking (including ``mtp_angle``) and coordinate bounds.
They have **no defaults**: :class:`MarkerMapping` and :class:`IKSettings` must
be given explicitly, carry a provenance description, and report whether an
approval reference is attached. Frames that fail (not converged, coordinates
not determined by the present markers, no markers) are **flagged, never
regularized or filled**.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from scipy.optimize import least_squares

from running_contact_validation.biomechanics.mocap import (
    MarkerTrial,
    looks_like_force_channel,
)
from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics

__all__ = [
    "FRAME_STATUSES",
    "REPORT_SCHEMA",
    "CoordinateDiagnostics",
    "CoordinateLock",
    "IKError",
    "IKResult",
    "IKSettings",
    "MarkerCorrespondence",
    "MarkerMapping",
    "solve_inverse_kinematics",
]

REPORT_SCHEMA = "rcv-bio03-ik-report/1"

#: ``converged``: solver success and the free coordinates are determined by the
#: present markers. ``underdetermined``: the weighted marker Jacobian has rank
#: < number of free coordinates (e.g. dropout), so some coordinates are not
#: determined by the data. ``not_converged``: the solver stopped without meeting
#: its tolerances. ``no_markers``: no mapped marker present (coordinates NaN).
FRAME_STATUSES = ("converged", "underdetermined", "not_converged", "no_markers")

_NAME_MAPPING_PATH = pathlib.Path(__file__).resolve().parents[3] / "data" / "models" / "stingel2026" / "name_mapping.json"


class IKError(ValueError):
    """Invalid inverse-kinematics input or configuration."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MarkerCorrespondence:
    """One experimental marker mapped to one model marker.

    ``anatomical_landmark`` documents the physical correspondence (e.g. "right
    anterior superior iliac spine"); ``weight`` is the dimensionless IK weight.
    """

    experimental_label: str
    model_marker: str
    anatomical_landmark: str
    weight: float

    def __post_init__(self) -> None:
        for name in ("experimental_label", "model_marker", "anatomical_landmark"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v.strip() or v != v.strip():
                raise IKError(f"{name} must be a non-empty string without surrounding whitespace; got {v!r}")
        if looks_like_force_channel(self.experimental_label):
            raise IKError(f"experimental label {self.experimental_label!r} looks like a force/COP channel")
        w = float(self.weight)
        if not (math.isfinite(w) and w > 0.0):
            raise IKError(f"weight of {self.experimental_label!r} must be finite and positive; got {self.weight}")
        object.__setattr__(self, "weight", w)


@dataclasses.dataclass(frozen=True)
class MarkerMapping:
    """A marker set: experimental-to-model correspondences, weights and provenance.

    ``approval_reference`` cites the approval (e.g. a review ID) of the marker
    set and weights; ``None`` means unapproved (e.g. a verification fixture).
    """

    entries: tuple[MarkerCorrespondence, ...]
    description: str
    approval_reference: str | None = None

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not entries:
            raise IKError("a marker mapping needs at least one entry")
        if not isinstance(self.description, str) or not self.description.strip():
            raise IKError("a marker mapping needs a description of its provenance")
        for attr in ("experimental_label", "model_marker"):
            vals = [getattr(e, attr) for e in entries]
            dup = sorted({v for v in vals if vals.count(v) > 1})
            if dup:
                raise IKError(f"duplicate {attr} in marker mapping: {dup}")
            folded = [v.casefold() for v in vals]
            if attr == "experimental_label" and len(set(folded)) != len(folded):
                raise IKError("experimental labels must be unique ignoring case")
        object.__setattr__(self, "entries", entries)

    @property
    def approved(self) -> bool:
        return bool(self.approval_reference and self.approval_reference.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "approval_reference": self.approval_reference,
            "entries": [dataclasses.asdict(e) for e in self.entries],
        }


@dataclasses.dataclass(frozen=True)
class CoordinateLock:
    """A coordinate held at ``value`` (rad or m) during IK, with the reason."""

    value: float
    reason: str

    def __post_init__(self) -> None:
        v = float(self.value)
        if not math.isfinite(v):
            raise IKError(f"locked value must be finite; got {self.value}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise IKError("a locked coordinate needs a reason")
        object.__setattr__(self, "value", v)


@dataclasses.dataclass(frozen=True)
class IKSettings:
    """IK configuration. Every independent model coordinate must be either free
    or locked explicitly (no implicit defaults).

    ``coordinate_bounds``:

    * ``"none"``: unconstrained; frames outside the model coordinate ranges are
      reported by :class:`CoordinateDiagnostics` (never clamped);
    * ``"template_ranges"``: the free coordinates are bounded by the model's
      ``<range>`` (what OpenSim does for ``clamped`` coordinates); frames at a
      bound are reported.

    Numerical settings: ``ftol``/``xtol``/``gtol`` and ``max_nfev`` are passed
    to ``scipy.optimize.least_squares``; ``rank_rtol`` is the relative
    singular-value threshold below which the weighted marker Jacobian is
    declared rank deficient (frame ``underdetermined``).
    ``initial_coordinates`` (free coordinates only) start the first frame and
    any frame after a failed one; otherwise the model defaults are used.
    """

    free_coordinates: tuple[str, ...]
    locked_coordinates: Mapping[str, CoordinateLock]
    coordinate_bounds: Literal["none", "template_ranges"]
    description: str
    approval_reference: str | None = None
    initial_coordinates: Mapping[str, float] | None = None
    ftol: float = 1e-12
    xtol: float = 1e-12
    gtol: float = 1e-12
    max_nfev: int = 200
    rank_rtol: float = 1e-9

    def __post_init__(self) -> None:
        free = tuple(str(c) for c in self.free_coordinates)
        if not free:
            raise IKError("at least one coordinate must be free")
        if len(set(free)) != len(free):
            raise IKError(f"duplicate free coordinates {free}")
        locked = dict(self.locked_coordinates)
        for k, v in locked.items():
            if not isinstance(v, CoordinateLock):
                raise IKError(f"locked coordinate {k!r} must be a CoordinateLock")
        both = sorted(set(free) & set(locked))
        if both:
            raise IKError(f"coordinates {both} are both free and locked")
        if self.coordinate_bounds not in ("none", "template_ranges"):
            raise IKError(f"coordinate_bounds must be 'none' or 'template_ranges'; got {self.coordinate_bounds!r}")
        if not isinstance(self.description, str) or not self.description.strip():
            raise IKError("IK settings need a description of their provenance")
        init = None if self.initial_coordinates is None else {str(k): float(v) for k, v in
                                                              dict(self.initial_coordinates).items()}
        if init is not None:
            extra = sorted(set(init) - set(free))
            if extra:
                raise IKError(f"initial_coordinates {extra} are not free coordinates")
            if not all(math.isfinite(v) for v in init.values()):
                raise IKError("initial coordinates must be finite")
        if self.max_nfev < 1 or not all(t > 0 for t in (self.ftol, self.xtol, self.gtol, self.rank_rtol)):
            raise IKError("solver tolerances and max_nfev must be positive")
        object.__setattr__(self, "free_coordinates", free)
        object.__setattr__(self, "locked_coordinates", locked)
        object.__setattr__(self, "initial_coordinates", init)

    @property
    def approved(self) -> bool:
        return bool(self.approval_reference and self.approval_reference.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "approval_reference": self.approval_reference,
            "free_coordinates": list(self.free_coordinates),
            "locked_coordinates": {k: {"value": v.value, "reason": v.reason}
                                   for k, v in self.locked_coordinates.items()},
            "coordinate_bounds": self.coordinate_bounds,
            "initial_coordinates": self.initial_coordinates,
            "solver": {"method": "scipy.optimize.least_squares(method='trf'), exact chain-rule Jacobian",
                       "ftol": self.ftol, "xtol": self.xtol, "gtol": self.gtol, "max_nfev": self.max_nfev,
                       "rank_rtol": self.rank_rtol},
        }


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CoordinateDiagnostics:
    """Range diagnostics of one free coordinate over the valid (converged) frames."""

    coordinate: str
    project_id: str | None
    unit: str
    range: tuple[float, float]
    clamped_in_model: bool
    frames_below_range: tuple[int, ...]
    frames_above_range: tuple[int, ...]
    frames_at_bound: tuple[int, ...]
    min_value: float
    max_value: float

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for k in ("frames_below_range", "frames_above_range", "frames_at_bound"):
            d[k] = list(d[k])
        d["range"] = list(self.range)
        return d


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a)
    a.setflags(write=False)
    return a


@dataclasses.dataclass(frozen=True, eq=False)
class IKResult:
    """Per-frame IK output.

    * ``coordinates`` ``(n_frames, n_coords)``: every independent model
      coordinate (free and locked) in ``coordinate_names`` order, rad or m.
      Free coordinates are NaN in ``no_markers`` frames.
    * ``residuals_m`` ``(n_frames, n_markers, 3)``: model minus experimental
      marker position in ``L`` (m), in ``mapping`` order; NaN where missing.
    * ``status``: one of :data:`FRAME_STATUSES` per frame; ``valid`` is
      ``status == "converged"``.
    """

    trial_id: str
    trial_sha256: str
    model_sha256: str
    timestamps_s: np.ndarray
    coordinate_names: tuple[str, ...]
    coordinate_units: tuple[str, ...]
    project_ids: tuple[str | None, ...]
    free: tuple[bool, ...]
    coordinates: np.ndarray
    marker_labels: tuple[str, ...]
    model_markers: tuple[str, ...]
    weights: np.ndarray
    residuals_m: np.ndarray
    status: tuple[str, ...]
    iterations: np.ndarray
    jacobian_rank: np.ndarray
    jacobian_condition: np.ndarray
    weighted_cost_m2: np.ndarray
    coordinate_diagnostics: tuple[CoordinateDiagnostics, ...]
    absent_markers: tuple[str, ...]
    unused_trial_markers: tuple[str, ...]
    mapping: MarkerMapping
    settings: IKSettings

    @property
    def valid(self) -> np.ndarray:
        return np.array([s == "converged" for s in self.status])

    @property
    def residual_norm_m(self) -> np.ndarray:
        """``(n_frames, n_markers)`` marker distance error (m); NaN where missing."""
        return np.linalg.norm(self.residuals_m, axis=2)

    def coordinate(self, name: str) -> np.ndarray:
        return self.coordinates[:, self.coordinate_names.index(name)]

    def as_mapping(self, frame: int) -> dict[str, float]:
        return {c: float(v) for c, v in zip(self.coordinate_names, self.coordinates[frame], strict=True)}

    def marker_summary(self) -> list[dict[str, Any]]:
        e = self.residual_norm_m
        out = []
        for i, lab in enumerate(self.marker_labels):
            col = e[:, i]
            ok = ~np.isnan(col)
            out.append({"experimental_label": lab, "model_marker": self.model_markers[i],
                        "weight": float(self.weights[i]), "frames_present": int(ok.sum()),
                        "frames_missing": int((~ok).sum()),
                        "rms_m": float(np.sqrt(np.mean(col[ok] ** 2))) if ok.any() else None,
                        "max_m": float(col[ok].max()) if ok.any() else None})
        return out

    def frame_summary(self) -> list[dict[str, Any]]:
        e = self.residual_norm_m
        out = []
        for k in range(len(self.status)):
            row = e[k]
            ok = ~np.isnan(row)
            out.append({"frame": k, "time_s": float(self.timestamps_s[k]), "status": self.status[k],
                        "markers_present": int(ok.sum()),
                        "rms_m": float(np.sqrt(np.mean(row[ok] ** 2))) if ok.any() else None,
                        "max_m": float(row[ok].max()) if ok.any() else None,
                        "weighted_cost_m2": float(self.weighted_cost_m2[k]),
                        "iterations": int(self.iterations[k]), "jacobian_rank": int(self.jacobian_rank[k]),
                        "jacobian_condition": float(self.jacobian_condition[k])})
        return out

    def report(self) -> dict[str, Any]:
        counts = {s: int(sum(1 for x in self.status if x == s)) for s in FRAME_STATUSES}
        return {
            "schema": REPORT_SCHEMA,
            "method": "per-frame weighted marker least squares (OpenSim IK marker objective), spec BIO-03",
            "trial": {"trial_id": self.trial_id, "content_sha256": self.trial_sha256,
                      "n_frames": len(self.status)},
            "model_sha256": self.model_sha256,
            "frame": "project lab frame L = model ground O (x forward, y up, z right), metres",
            "force_data_used": False,
            "scientific_settings_approved": self.mapping.approved and self.settings.approved,
            "marker_mapping": self.mapping.to_dict(),
            "settings": self.settings.to_dict(),
            "status_counts": counts,
            "absent_markers": list(self.absent_markers),
            "unused_trial_markers": list(self.unused_trial_markers),
            "coordinates": [{"name": n, "project_id": p, "unit": u, "free": f}
                            for n, p, u, f in zip(self.coordinate_names, self.project_ids,
                                                  self.coordinate_units, self.free, strict=True)],
            "coordinate_diagnostics": [d.to_dict() for d in self.coordinate_diagnostics],
            "markers": self.marker_summary(),
            "frames": self.frame_summary(),
        }

    def report_json(self) -> str:
        return json.dumps(self.report(), indent=1, sort_keys=False)


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


def _project_ids() -> dict[str, str]:
    if not _NAME_MAPPING_PATH.exists():
        return {}
    d = json.loads(_NAME_MAPPING_PATH.read_text())
    return {c["model_coordinate"]: c["id"] for c in d.get("coordinates", [])}


def _model_xml(model: Any) -> bytes:
    if isinstance(model, bytes):
        return model
    if isinstance(model, (str, pathlib.Path)):
        return pathlib.Path(model).read_bytes()
    xml = getattr(model, "osim_xml", None)  # a BIO-02 ScaledModel
    if isinstance(xml, bytes):
        return xml
    raise IKError("model must be .osim bytes, a path, or a ScaledModel")


def solve_inverse_kinematics(
    trial: MarkerTrial,
    model: Any,
    mapping: MarkerMapping,
    settings: IKSettings,
    frames: slice | np.ndarray | None = None,
) -> IKResult:
    """Run marker-only IK on ``trial`` (see the module docstring).

    ``model`` is the ``.osim`` XML (bytes or path) or a BIO-02
    :class:`~.scaling.ScaledModel` (its scaled ``osim_xml``). ``trial`` must be
    in SI units; it is re-expressed in ``L`` with its declared frame and is
    not modified. ``frames`` optionally selects frames (e.g. a static window).
    """
    if not isinstance(trial, MarkerTrial):
        raise IKError("IK input must be a MarkerTrial (marker positions only)")
    trial.require_si()
    xml = _model_xml(model)
    kin = OsimKinematics(xml)
    indep = kin.independent_coordinates

    missing_cfg = sorted(set(indep) - set(settings.free_coordinates) - set(settings.locked_coordinates))
    if missing_cfg:
        raise IKError(f"coordinates {missing_cfg} are neither free nor locked (no implicit defaults)")
    unknown = sorted((set(settings.free_coordinates) | set(settings.locked_coordinates)) - set(indep))
    if unknown:
        raise IKError(f"coordinates {unknown} are not independent coordinates of the model")
    unknown_m = sorted({e.model_marker for e in mapping.entries} - set(kin.markers))
    if unknown_m:
        raise IKError(f"model markers {unknown_m} are not on the model")

    free = settings.free_coordinates
    lo = np.array([kin.ranges[c][0] for c in free])
    hi = np.array([kin.ranges[c][1] for c in free])
    bounded = settings.coordinate_bounds == "template_ranges"
    base = {c: lk.value for c, lk in settings.locked_coordinates.items()}
    q0 = np.array([(settings.initial_coordinates or {}).get(c, kin.defaults[c]) for c in free])
    if bounded and np.any((q0 < lo) | (q0 > hi)):
        bad = [c for c, v, a, b in zip(free, q0, lo, hi, strict=True) if not a <= v <= b]
        raise IKError(f"initial coordinates {bad} are outside the model ranges (not clipped)")

    trial_l = trial.in_project_frame()
    sel = np.arange(trial.n_frames)[frames] if frames is not None else np.arange(trial.n_frames)
    labels = tuple(e.experimental_label for e in mapping.entries)
    model_markers = tuple(e.model_marker for e in mapping.entries)
    weights = np.array([e.weight for e in mapping.entries])
    absent = tuple(lab for lab in labels if lab not in trial.marker_labels)
    unused = tuple(lab for lab in trial.marker_labels if lab not in labels)
    y = np.full((sel.size, len(labels), 3), np.nan)
    for i, lab in enumerate(labels):
        if lab in trial.marker_labels:
            y[:, i, :] = trial_l.marker(lab)[sel]
    sqrt_w = np.sqrt(weights)

    n, m = sel.size, len(labels)
    q_out = np.full((n, len(indep)), np.nan)
    res_out = np.full((n, m, 3), np.nan)
    status: list[str] = []
    iters = np.zeros(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    cond = np.full(n, np.inf)
    cost = np.full(n, np.nan)
    free_idx = [indep.index(c) for c in free]
    locked_idx = [(indep.index(c), v) for c, v in base.items()]
    x_start = q0.copy()
    cold = True

    for k in range(n):
        present = ~np.isnan(y[k]).any(axis=1)
        for j, v in locked_idx:
            q_out[k, j] = v
        if not present.any():
            status.append("no_markers")
            x_start, cold = q0.copy(), True
            continue
        pm = tuple(mm for mm, p in zip(model_markers, present, strict=True) if p)
        yk = y[k, present]
        swk = sqrt_w[present][:, None]

        def full_q(x: np.ndarray) -> dict[str, float]:
            q = dict(base)
            q.update(zip(free, (float(v) for v in x), strict=True))
            return q

        def fun(x: np.ndarray, pm=pm, yk=yk, swk=swk) -> np.ndarray:
            pos, _ = kin.marker_jacobian(full_q(x), pm, ())
            return (swk * (pos - yk)).ravel()

        def jac(x: np.ndarray, pm=pm, swk=swk) -> np.ndarray:
            _, jm = kin.marker_jacobian(full_q(x), pm, free)
            return (swk[:, :, None] * jm).reshape(-1, len(free))

        if cold:
            # Cold start (first frame, or after a failed frame): fit the free
            # translations alone first, so that a distant lab origin does not
            # drive the rotations into a 2*pi-equivalent or wrong local minimum.
            # This only changes the starting point, not the objective.
            tr = [j for j, c in enumerate(free) if kin.motion_types[c] == "translational"]
            if tr:
                x_cold = x_start.copy()

                def fun_t(xt: np.ndarray, x0=x_cold, tr=tr) -> np.ndarray:
                    x = x0.copy()
                    x[tr] = xt
                    return fun(x)

                def jac_t(xt: np.ndarray, x0=x_cold, tr=tr) -> np.ndarray:
                    x = x0.copy()
                    x[tr] = xt
                    return jac(x)[:, tr]

                pre = least_squares(fun_t, x_start[tr], jac=jac_t, method="trf",
                                    bounds=(lo[tr], hi[tr]) if bounded else (-np.inf, np.inf),
                                    max_nfev=settings.max_nfev)
                x_start = x_start.copy()
                x_start[tr] = pre.x
        sol = least_squares(fun, x_start, jac=jac, method="trf",
                            bounds=(lo, hi) if bounded else (-np.inf, np.inf),
                            ftol=settings.ftol, xtol=settings.xtol, gtol=settings.gtol,
                            max_nfev=settings.max_nfev, x_scale=1.0)
        x = sol.x
        pos, jm = kin.marker_jacobian(full_q(x), pm, free)
        jw = (swk[:, :, None] * jm).reshape(-1, len(free))
        s = np.linalg.svd(jw, compute_uv=False)
        r = int(np.sum(s > settings.rank_rtol * (s[0] if s.size else 0.0))) if s.size else 0
        rank[k] = r
        cond[k] = float(s[0] / s[-1]) if s.size == len(free) and s[-1] > 0 else math.inf
        iters[k] = int(sol.nfev)
        e = pos - yk
        res_out[k, present] = e
        cost[k] = float(np.sum((swk * e) ** 2))
        q_out[k, free_idx] = x
        if not sol.success:
            status.append("not_converged")
            x_start, cold = q0.copy(), True
        elif r < len(free):
            status.append("underdetermined")
            x_start, cold = q0.copy(), True
        else:
            status.append("converged")
            x_start, cold = x.copy(), False

    ids = _project_ids()
    valid = np.array([s == "converged" for s in status])
    diags = []
    for c, a, b in zip(free, lo, hi, strict=True):
        col = q_out[:, indep.index(c)]
        tol_a, tol_b = 1e-9 * max(1.0, abs(a)), 1e-9 * max(1.0, abs(b))
        below = tuple(int(i) for i in np.flatnonzero(valid & (col < a)))
        above = tuple(int(i) for i in np.flatnonzero(valid & (col > b)))
        at = tuple(int(i) for i in np.flatnonzero(valid & ((np.abs(col - a) <= tol_a) | (np.abs(col - b) <= tol_b))))
        vv = col[valid]
        diags.append(CoordinateDiagnostics(c, ids.get(c), "m" if kin.motion_types[c] == "translational" else "rad",
                                           (float(a), float(b)), kin.clamped[c], below, above, at,
                                           float(vv.min()) if vv.size else math.nan,
                                           float(vv.max()) if vv.size else math.nan))

    return IKResult(
        trial_id=trial.metadata.trial_id,
        trial_sha256=trial.content_sha256(),
        model_sha256=hashlib.sha256(xml).hexdigest(),
        timestamps_s=_ro(trial.timestamps[sel]),
        coordinate_names=indep,
        coordinate_units=tuple("m" if kin.motion_types[c] == "translational" else "rad" for c in indep),
        project_ids=tuple(ids.get(c) for c in indep),
        free=tuple(c in free for c in indep),
        coordinates=_ro(q_out),
        marker_labels=labels,
        model_markers=model_markers,
        weights=_ro(weights),
        residuals_m=_ro(res_out),
        status=tuple(status),
        iterations=_ro(iters),
        jacobian_rank=_ro(rank),
        jacobian_condition=_ro(cond),
        weighted_cost_m2=_ro(cost),
        coordinate_diagnostics=tuple(diags),
        absent_markers=absent,
        unused_trial_markers=unused,
        mapping=mapping,
        settings=settings,
    )
