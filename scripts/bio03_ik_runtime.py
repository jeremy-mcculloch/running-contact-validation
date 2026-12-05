"""BIO-03: runtime of the OpenSim vs least-squares IK backends (PR #51 review 6180393804).

Synthetic trials only (``tests/unit/ik_fixtures.py`` running-like poses on the
Rajagopal template, 1 mm iid noise, fixture mapping and locks). For each case,
both backends of ``solve_inverse_kinematics`` run on the same trial and
settings. The script reports:

* ``end_to_end_s``: the whole ``solve_inverse_kinematics`` call (model parsing,
  solve and the shared post-processing: residuals, Jacobian rank, diagnostics);
* ``opensim_core_s``: ``opensim_ik.solve_frames`` alone (model load from XML,
  ``initSystem``, ``MarkersReference``, ``assemble``/``track`` of every frame);
* ``least_squares_core_s``: end-to-end minus the post-processing time, which is
  measured as (OpenSim end-to-end - OpenSim core);
* the coordinate difference between the backends and the RMS error against the
  truth.

Each timing is the median of ``REPEATS`` runs on one process (wall clock,
``time.perf_counter``). Results go to ``data/models/rajagopal2016/bio03_ik_runtime.json``.
Timings are machine dependent; the JSON records the platform.

Usage::

    uv run python scripts/bio03_ik_runtime.py
"""

from __future__ import annotations

import json
import pathlib
import platform
import statistics
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import ik_fixtures as fx

from running_contact_validation.biomechanics import inverse_kinematics as ik
from running_contact_validation.biomechanics import opensim_ik
from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics.mocap import (
    FrameDeclaration,
    MarkerTrial,
    SubjectAnthropometry,
    TrialMetadata,
)
from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics

OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio03_ik_runtime.json"
REPEATS = 3
RATE_HZ = 100.0
SEED = 20261231


def build(n_frames: int):
    xml = sc.TEMPLATE_PATH.read_bytes()
    kin = OsimKinematics(xml)
    weights = fx.marker_weights(kin.markers)
    labels = tuple(weights)
    poses = fx.running_poses(n_frames, RATE_HZ)
    p = np.array([[kin.marker_positions({**fx.LOCKED, **q})[m] for m in labels] for q in poses])
    p = p + 1e-3 * np.random.default_rng(SEED).standard_normal(p.shape)
    trial = MarkerTrial(TrialMetadata("RUNTIME", "SYN03", "overground"),
                        SubjectAnthropometry("SYN03", 70.0, 1.75, "synthetic", "synthetic"),
                        FrameDeclaration("O", ("forward", "up", "right")), labels,
                        np.arange(n_frames) / RATE_HZ, p, "m", nominal_rate_hz=RATE_HZ)
    mapping = ik.MarkerMapping(tuple(ik.MarkerCorrespondence(m, m, f"template marker {m}", weights[m])
                                     for m in labels), "BIO-03 verification fixture")
    return xml, trial, mapping, poses


def settings(bounds: str) -> ik.IKSettings:
    return ik.IKSettings(fx.FREE, {k: ik.CoordinateLock(v, "fixture") for k, v in fx.LOCKED.items()},
                         bounds, "BIO-03 runtime benchmark (fixture)")  # type: ignore[arg-type]


def median_time(fn, repeats: int = REPEATS):
    times, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times), out


def run_case(n_frames: int, bounds: str, accuracy: float) -> dict:
    xml, trial, mapping, poses = build(n_frames)
    st = settings(bounds)
    t_ls, r_ls = median_time(lambda: ik.solve_inverse_kinematics(trial, xml, mapping, st))
    t_os, r_os = median_time(lambda: ik.solve_inverse_kinematics(trial, xml, mapping, st, backend="opensim",
                                                                 opensim_accuracy=accuracy))
    kin = OsimKinematics(xml)
    labels = [e.model_marker for e in mapping.entries]
    y = trial.positions
    q0 = {c: kin.defaults[c] for c in fx.FREE}
    t_core, _ = median_time(lambda: opensim_ik.solve_frames(
        xml, fx.FREE, fx.LOCKED, q0, bounds == "template_ranges", labels,
        [e.weight for e in mapping.entries], list(trial.timestamps), y, accuracy))
    post = max(t_os - t_core, 0.0)
    free_idx = [r_ls.coordinate_names.index(c) for c in fx.FREE]
    truth = np.array([[p[c] for c in fx.FREE] for p in poses])
    return {
        "n_frames": n_frames,
        "n_markers": len(labels),
        "n_free": len(fx.FREE),
        "coordinate_bounds": bounds,
        "opensim_accuracy": accuracy,
        "status_least_squares": sorted(set(r_ls.status)),
        "status_opensim": sorted(set(r_os.status)),
        "end_to_end_s": {"least_squares": t_ls, "opensim": t_os},
        "opensim_core_s": t_core,
        "post_processing_s": post,
        "least_squares_core_s": max(t_ls - post, 0.0),
        "per_frame_core_ms": {"least_squares": 1e3 * max(t_ls - post, 0.0) / n_frames,
                              "opensim": 1e3 * t_core / n_frames},
        "max_abs_coordinate_difference": float(np.max(np.abs(r_ls.coordinates[:, free_idx]
                                                             - r_os.coordinates[:, free_idx]))),
        "rms_error_vs_truth": {"least_squares": float(np.sqrt(np.mean((r_ls.coordinates[:, free_idx] - truth) ** 2))),
                               "opensim": float(np.sqrt(np.mean((r_os.coordinates[:, free_idx] - truth) ** 2)))},
        "max_weighted_cost_ratio_ls_over_opensim": float(np.max(r_ls.weighted_cost_m2 / r_os.weighted_cost_m2)),
    }


def main() -> None:
    cases = [run_case(n, b, a) for n in (30, 200) for b in ("none",) for a in (1e-5, 1e-10)]
    cases.append(run_case(30, "template_ranges", 1e-10))
    data = {
        "generator": "scripts/bio03_ik_runtime.py",
        "note": "SYNTHETIC trials and fixture settings; wall-clock medians of "
                f"{REPEATS} runs on one machine (machine dependent).",
        "opensim_version": opensim_ik.opensim_version(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cases": cases,
    }
    OUT.write_text(json.dumps(data, indent=1))
    for c in cases:
        print(f"n={c['n_frames']:4d} bounds={c['coordinate_bounds']:16s} acc={c['opensim_accuracy']:.0e} "
              f"core ms/frame LS={c['per_frame_core_ms']['least_squares']:.1f} "
              f"OS={c['per_frame_core_ms']['opensim']:.1f}  e2e LS={c['end_to_end_s']['least_squares']:.2f}s "
              f"OS={c['end_to_end_s']['opensim']:.2f}s  |dq|max={c['max_abs_coordinate_difference']:.1e}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
