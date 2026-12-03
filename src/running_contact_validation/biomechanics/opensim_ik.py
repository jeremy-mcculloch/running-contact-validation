"""OpenSim 4.6 inverse-kinematics backend (BIO-03, PR #51 review 6180393804).

This module holds every OpenSim call for IK and nothing else, so the internal
data/API layer (:mod:`.inverse_kinematics`) never imports OpenSim. It is used
through ``solve_inverse_kinematics(..., backend="opensim")``, which applies the
same mapping, weights, locks and bounds, and the same post-processing
(status, Jacobian rank, residuals, range diagnostics), as the least-squares
backend.

What it runs: OpenSim's ``InverseKinematicsSolver`` (the solver behind the IK
tool) with a ``MarkersReference`` built in memory from the mapped markers in the
lab frame ``L`` = model ground (m), per-marker weights, no coordinate tasks and
an infinite constraint weight. Locked coordinates are ``locked`` at their values.
Free coordinates are ``clamped`` to the model range only for
``coordinate_bounds = "template_ranges"`` and unclamped for ``"none"``.
The first frame (and any frame after a failure) is ``assemble``d from the model
defaults (or ``initial_coordinates``); later frames are ``track``ed. A frame
whose assembly raises is reported as not converged; nothing is retried with a
looser accuracy.
"""

from __future__ import annotations

import math
import pathlib
import tempfile
from collections.abc import Mapping, Sequence

import numpy as np
import opensim as osim


def opensim_version() -> str:
    return str(osim.GetVersionAndDate())


def solve_frames(
    xml: bytes,
    free: Sequence[str],
    locked: Mapping[str, float],
    initial: Mapping[str, float],
    clamp_free: bool,
    model_markers: Sequence[str],
    weights: Sequence[float],
    times: Sequence[float],
    positions: np.ndarray,
    accuracy: float,
) -> list[tuple[np.ndarray, bool]]:
    """OpenSim IK of the frames given (each with at least one present marker).

    ``positions`` is ``(n_frames, n_markers, 3)`` in ``L`` (m), NaN where missing,
    in ``model_markers`` order. Returns, per frame, the free coordinates and
    whether OpenSim's assembler succeeded.
    """
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "model.osim"
        path.write_bytes(xml)
        model = osim.Model(str(path))
    cs = model.getCoordinateSet()
    for name, value in locked.items():
        c = cs.get(name)
        c.setDefaultValue(float(value))
        c.setDefaultLocked(True)
    for name in free:
        c = cs.get(name)
        c.setDefaultLocked(False)
        c.setDefaultClamped(bool(clamp_free))
        if name in initial:
            c.setDefaultValue(float(initial[name]))
    model.finalizeConnections()

    table = osim.TimeSeriesTableVec3()
    table.setColumnLabels(list(model_markers))
    for k, t in enumerate(times):
        row = osim.RowVectorVec3(len(model_markers))
        for i in range(len(model_markers)):
            row[i] = osim.Vec3(*(float(v) for v in positions[k, i]))
        table.appendRow(float(t), row)
    table.addTableMetaDataString("Units", "m")
    mw = osim.SetMarkerWeights()
    for name, w in zip(model_markers, weights, strict=True):
        mw.cloneAndAppend(osim.MarkerWeight(name, float(w)))
    solver = osim.InverseKinematicsSolver(model, osim.MarkersReference(table, mw),
                                          osim.SimTKArrayCoordinateReference(), math.inf)
    solver.setAccuracy(float(accuracy))
    state = model.initSystem()

    out: list[tuple[np.ndarray, bool]] = []
    cold = True
    for t in times:
        state.setTime(float(t))
        try:
            if cold:
                solver.assemble(state)
            else:
                solver.track(state)
            ok = True
        except RuntimeError:
            ok = False
        out.append((np.array([cs.get(c).getValue(state) for c in free]), ok))
        cold = not ok
        if not ok:
            state = model.initSystem()
    return out
