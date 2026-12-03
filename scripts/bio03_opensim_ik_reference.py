"""BIO-03: OpenSim 4.6 inverse-kinematics reference on synthetic marker trials.

Requires the OpenSim Python bindings (a project dependency since spec Section 37, P4; the committed
reference was generated with OpenSim 4.6 on CPython 3.13)
plus NumPy/SciPy, and imports the project's ``src`` and the verification
fixture ``tests/unit/ik_fixtures.py`` by path. For each case it

1. builds the model (the Rajagopal 2016 template, or a BIO-02 non-uniformly
   scaled model written by ``biomechanics.scaling.scale_model``),
2. locks the fixture's locked coordinates at their values,
3. evaluates the fixture markers in ground with OpenSim at known synthetic
   running-like poses, adds deterministic Gaussian noise and removes some
   samples (dropout),
4. runs OpenSim's ``InverseKinematicsSolver`` (the solver behind the IK tool)
   with the fixture marker weights, ``accuracy = 1e-10`` and the model's own
   ``clamped`` coordinate ranges, assembling at the first frame and tracking
   the rest,

and writes the trial, the truth and OpenSim's coordinates and marker errors
to ``data/models/rajagopal2016/bio03_opensim_ik_reference.json``.
``tests/unit/test_bio03_inverse_kinematics.py`` compares
``biomechanics.inverse_kinematics`` with it (no OpenSim needed there).

All data are synthetic; the fixture is **not** an approved marker set or IK
configuration.

Usage::

    uv venv -p 3.13 /tmp/osimenv
    uv pip install -p /tmp/osimenv/bin/python opensim==4.6 numpy scipy
    /tmp/osimenv/bin/python scripts/bio03_opensim_ik_reference.py
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import ik_fixtures as fx
import opensim as osim

from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics.mocap import SubjectAnthropometry

OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio03_opensim_ik_reference.json"
SEED = 20261230
RATE_HZ = 100.0
ACCURACY = 1e-10
SCALED_FACTORS = {  # illustrative non-uniform factors (synthetic subject)
    "pelvis": (1.05, 0.97, 1.08), "torso": (1.02, 1.06, 1.0),
    "femur_r": (1.04, 1.04, 1.04), "femur_l": (1.04, 1.04, 1.04),
    "tibia_r": (0.97, 0.97, 0.97), "tibia_l": (0.97, 0.97, 0.97),
}


def scaled_xml() -> bytes:
    bodies = sc.template_body_names()
    factors = {b: SCALED_FACTORS.get(b, (1.01, 1.01, 1.01)) for b in bodies}
    ss = sc.ScaleFactorSet.from_mapping(factors, "synthetic", "BIO-03 reference (synthetic)")
    return sc.scale_model(SubjectAnthropometry("SYN03", 68.0, 1.78, "synthetic", "synthetic"), ss).osim_xml


def build_model(xml: bytes, clamped: bool = True) -> osim.Model:
    """The model with the fixture locks; ``clamped=False`` (truth generation only) frees the ranges."""
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "m.osim"
        p.write_bytes(xml)
        model = osim.Model(str(p))
    for name, value in fx.LOCKED.items():
        c = model.getCoordinateSet().get(name)
        c.setDefaultValue(value)
        c.setDefaultLocked(True)
    if not clamped:
        for i in range(model.getCoordinateSet().getSize()):
            model.getCoordinateSet().get(i).setDefaultClamped(False)
    model.finalizeConnections()
    return model


def marker_positions(model: osim.Model, state, pose: dict, names: list[str]) -> np.ndarray:
    for name, value in pose.items():
        model.getCoordinateSet().get(name).setValue(state, value, False)
    model.assemble(state)
    model.realizePosition(state)
    ms = model.getMarkerSet()
    return np.array([[ms.get(n).getLocationInGround(state).get(i) for i in range(3)] for n in names])


def run_case(label: str, xml: bytes, poses: list[dict], noise_m: float, dropout: list[tuple[int, str]],
             rng: np.random.Generator, accuracy: float = ACCURACY) -> dict:
    truth_model = build_model(xml, clamped=False)
    truth_state = truth_model.initSystem()
    names = list(fx.marker_weights([truth_model.getMarkerSet().get(i).getName()
                                    for i in range(truth_model.getMarkerSet().getSize())]))
    weights = fx.marker_weights(names)
    truth = np.array([marker_positions(truth_model, truth_state, p, names) for p in poses])
    model = build_model(xml)
    y = truth + noise_m * rng.standard_normal(truth.shape)
    for k, m in dropout:
        y[k, names.index(m)] = np.nan
    times = np.arange(len(poses)) / RATE_HZ

    table = osim.TimeSeriesTableVec3()
    table.setColumnLabels(names)
    for k, t in enumerate(times):
        row = osim.RowVectorVec3(len(names))
        for i in range(len(names)):
            row[i] = osim.Vec3(*[float(v) for v in y[k, i]])
        table.appendRow(float(t), row)
    table.addTableMetaDataString("Units", "m")
    mw = osim.SetMarkerWeights()
    for n, w in weights.items():
        mw.cloneAndAppend(osim.MarkerWeight(n, w))
    mref = osim.MarkersReference(table, mw)
    solver = osim.InverseKinematicsSolver(model, mref, osim.SimTKArrayCoordinateReference(), math.inf)
    solver.setAccuracy(accuracy)
    state = model.initSystem()
    coords = [model.getCoordinateSet().get(i).getName() for i in range(model.getCoordinateSet().getSize())]
    q_out, err_out = [], []
    for k, t in enumerate(times):
        state.setTime(float(t))
        if k == 0:
            solver.assemble(state)
        else:
            solver.track(state)
        q_out.append({c: model.getCoordinateSet().get(c).getValue(state) for c in coords})
        errs = osim.SimTKArrayDouble()
        solver.computeCurrentMarkerErrors(errs)
        err_by_name = {solver.getMarkerNameForIndex(i): errs.getElt(i) for i in range(errs.size())}
        err_out.append({n: (err_by_name.get(n)) for n in names})
    return {
        "label": label,
        "model_sha256": hashlib.sha256(xml).hexdigest(),
        "noise_std_m": noise_m,
        "accuracy": accuracy,
        "dropout": [[k, m] for k, m in dropout],
        "marker_labels": names,
        "weights": weights,
        "timestamps_s": times.tolist(),
        "positions_m": [[[None if math.isnan(v) else float(v) for v in p] for p in fr] for fr in y],
        "true_coordinates": poses,
        "opensim_coordinates": q_out,
        "opensim_marker_errors_m": err_out,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    template = sc.TEMPLATE_PATH.read_bytes()
    poses = fx.running_poses(30, RATE_HZ)
    out_of_range = [dict(p) for p in fx.running_poses(6, RATE_HZ)]
    for k, p in enumerate(out_of_range):
        p["knee_angle_r"] = 2.15 + 0.02 * k  # beyond the template range 2.0944 rad
    cases = [
        run_case("template_noise_dropout", template, poses, 1e-3,
                 [(3, "RCAL"), (4, "RCAL"), (5, "RCAL"), (10, "LASI"), (17, "RTB2"), (17, "RTB3")], rng),
        run_case("scaled_noise", scaled_xml(), poses[:15], 1e-3, [], rng),
        # With a coordinate at its bound OpenSim's assembler cannot reach 1e-10; it needs a looser accuracy.
        run_case("template_knee_beyond_range", template, out_of_range, 0.0, [], rng, accuracy=1e-7),
    ]
    data = {
        "generator": "scripts/bio03_opensim_ik_reference.py",
        "opensim_version": osim.GetVersionAndDate(),
        "python": sys.version.split()[0],
        "template_sha256": hashlib.sha256(template).hexdigest(),
        "note": "SYNTHETIC trials; ik_fixtures.py is a verification fixture, not an approved marker set "
                "or IK configuration. OpenSim enforces the model's clamped coordinate ranges.",
        "seed": SEED,
        "accuracy_default": ACCURACY,
        "locked": fx.LOCKED,
        "free": list(fx.FREE),
        "scaled_factors": {k: list(v) for k, v in SCALED_FACTORS.items()},
        "cases": cases,
    }
    OUT.write_text(json.dumps(data, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
