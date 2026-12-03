"""BIO-02: OpenSim 4.6 reference for the in-project scaling reimplementation.

Requires the OpenSim Python bindings, which are **not** a project dependency
(spec Section 33.1, S4(ii): OpenSim is used offline only). The committed JSON
(``data/models/rajagopal2016/bio02_opensim_scaling_reference.json``) is
compared with ``running_contact_validation.biomechanics.scaling`` in
``tests/unit/test_bio02_scaling.py``, which runs without OpenSim.

Usage (scratch environment outside the project lock file)::

    uv venv -p 3.13 /tmp/osimenv
    uv pip install -p /tmp/osimenv/bin/python opensim==4.6 numpy
    /tmp/osimenv/bin/python scripts/bio02_opensim_scaling_reference.py

For each synthetic case the template is scaled with
``Model::scale(state, scaleSet, preserveMassDist=True, finalMass)``, which is
what OpenSim's ScaleTool calls with ``preserve_mass_distribution = true``.
The scaled model is printed, reloaded, and evaluated at synthetic poses. Every
scale factor and pose is synthetic (deterministic seed); no measured data and
no force data are used.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data" / "models" / "rajagopal2016" / "Rajagopal2016.osim"
OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio02_opensim_scaling_reference.json"
SEED = 20261203


def body_names(model) -> list[str]:
    return [model.getBodySet().get(i).getName() for i in range(model.getBodySet().getSize())]


def synthetic_cases(names: list[str]) -> list[dict]:
    """Deterministic synthetic scale-factor sets (dimensionless, body frames)."""
    rng = np.random.default_rng(SEED)
    stems = sorted({n[:-2] for n in names if n.endswith(("_r", "_l"))})
    central = [n for n in names if not n.endswith(("_r", "_l"))]

    def mirrored(draw):
        f = {}
        for c in central:
            f[c] = draw()
        for s in stems:
            f[f"{s}_r"] = f[f"{s}_l"] = draw()
        return f

    cases = [
        {"label": "identity_template_mass", "mass_kg": 75.337, "factors": {n: [1.0, 1.0, 1.0] for n in names},
         "declared_asymmetries": []},
        {"label": "uniform_global_1p07", "mass_kg": 70.0, "factors": {n: [1.07, 1.07, 1.07] for n in names},
         "declared_asymmetries": []},
        {"label": "uniform_per_segment_mirrored", "mass_kg": 81.3,
         "factors": mirrored(lambda: [float(rng.uniform(0.85, 1.2))] * 3), "declared_asymmetries": []},
        {"label": "nonuniform_mirrored", "mass_kg": 64.2,
         "factors": mirrored(lambda: rng.uniform(0.85, 1.2, 3).tolist()), "declared_asymmetries": []},
        {"label": "nonuniform_asymmetric", "mass_kg": 92.5,
         "factors": {n: rng.uniform(0.85, 1.2, 3).tolist() for n in names},
         "declared_asymmetries": [[s, "synthetic asymmetric verification case"] for s in stems]},
    ]
    for c in cases:  # canonical order
        c["factors"] = {n: [float(x) for x in c["factors"][n]] for n in names}
    return cases


def synthetic_poses(model, state, n: int) -> list[dict]:
    rng = np.random.default_rng(SEED + 1)
    cs = model.getCoordinateSet()
    poses = [{}]
    for _ in range(n):
        q = {}
        for i in range(cs.getSize()):
            c = cs.get(i)
            if c.isDependent(state):
                continue
            lo, hi = c.getRangeMin(), c.getRangeMax()
            if c.getName() in ("pelvis_tx", "pelvis_tz"):
                lo, hi = -1.0, 1.0
            elif c.getName() == "pelvis_ty":
                lo, hi = 0.8, 1.1
            q[c.getName()] = float(0.5 * (lo + hi) + 0.4 * (hi - lo) * rng.uniform(-1, 1))
        poses.append(q)
    return poses


def evaluate(osim, model_path: pathlib.Path, poses: list[dict]) -> dict:
    model = osim.Model(str(model_path))
    state = model.initSystem()
    cs = model.getCoordinateSet()
    couplers = {}
    for i in range(model.getConstraintSet().getSize()):
        con = osim.CoordinateCouplerConstraint.safeDownCast(model.getConstraintSet().get(i))
        couplers[con.getDependentCoordinateName()] = con.getIndependentCoordinateNames().get(0)
    matter = model.getMatterSubsystem()
    records = []
    for q in poses:
        for i in range(cs.getSize()):
            c = cs.get(i)
            c.setLocked(state, False)
            c.setValue(state, q.get(c.getName(), c.getDefaultValue()), False)
            c.setSpeedValue(state, 0.0)
        for dep, ind in couplers.items():  # identity LinearFunction couplers
            cs.get(dep).setValue(state, cs.get(ind).getValue(state), False)
        cs.get("pelvis_tilt").setSpeedValue(state, 1.0)
        for dep, ind in couplers.items():
            cs.get(dep).setSpeedValue(state, cs.get(ind).getSpeedValue(state))
        model.realizeVelocity(state)
        bodies = {}
        for i in range(model.getBodySet().getSize()):
            b = model.getBodySet().get(i)
            tr = b.getTransformInGround(state)
            rot = tr.R().asMat33()
            bodies[b.getName()] = {"R_OB": [[rot.get(r, c) for c in range(3)] for r in range(3)],
                                   "p_OB_m": tr.p().to_numpy().tolist()}
        markers = {}
        ms = model.getMarkerSet()
        for i in range(ms.getSize()):
            mk = ms.get(i)
            markers[mk.getName()] = mk.getLocationInGround(state).to_numpy().tolist()
        records.append({
            "q": {cs.get(i).getName(): cs.get(i).getValue(state) for i in range(cs.getSize())},
            "com_O_m": model.calcMassCenterPosition(state).to_numpy().tolist(),
            "I_eff_pelvis_tilt_kg_m2": matter.calcSystemCentralMomentum(state).get(0).to_numpy()[2],
            "bodies": bodies,
            "markers_O_m": markers,
        })
    return {"total_mass_kg": model.getTotalMass(state), "poses": records}


def scaled_properties(osim, model) -> dict:
    out = {"bodies": {}, "joint_frames": {}, "markers": {}, "translation_multipliers": {}}
    for i in range(model.getBodySet().getSize()):
        b = model.getBodySet().get(i)
        inertia = b.getInertia()
        out["bodies"][b.getName()] = {
            "mass_kg": b.getMass(),
            "com_m": b.getMassCenter().to_numpy().tolist(),
            "inertia_kg_m2": inertia.getMoments().to_numpy().tolist() + inertia.getProducts().to_numpy().tolist(),
        }
    for i in range(model.getJointSet().getSize()):
        j = model.getJointSet().get(i)
        frames = {}
        for fr in (j.getParentFrame(), j.getChildFrame()):
            pof = osim.PhysicalOffsetFrame.safeDownCast(fr)
            frames[pof.getName()] = pof.get_translation().to_numpy().tolist()
        out["joint_frames"][j.getName()] = frames
        cj = osim.CustomJoint.safeDownCast(j)
        if cj is None:
            continue
        st = cj.getSpatialTransform()
        mult = {}
        for k in range(3, 6):
            ta = st.getTransformAxis(k)
            if not ta.hasFunction():
                continue
            mf = osim.MultiplierFunction.safeDownCast(ta.getFunction())
            if mf is not None:
                mult[ta.getName()] = mf.getScale()
        if mult:
            out["translation_multipliers"][j.getName()] = mult
    ms = model.getMarkerSet()
    for i in range(ms.getSize()):
        mk = ms.get(i)
        out["markers"][mk.getName()] = mk.get_location().to_numpy().tolist()
    return out


def main() -> None:
    import opensim as osim

    osim.Logger.removeFileSink()

    base = osim.Model(str(TEMPLATE))
    base_state = base.initSystem()
    names = body_names(base)
    poses = synthetic_poses(base, base_state, 4)
    cases = synthetic_cases(names)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            model = osim.Model(str(TEMPLATE))
            state = model.initSystem()
            ss = osim.ScaleSet()
            for n in names:
                sc = osim.Scale()
                sc.setSegmentName(n)
                sc.setScaleFactors(osim.Vec3(*case["factors"][n]))
                sc.setApply(True)
                ss.cloneAndAppend(sc)
            model.scale(state, ss, True, case["mass_kg"])
            props = scaled_properties(osim, model)
            path = pathlib.Path(tmp) / f"{case['label']}.osim"
            model.printToXML(str(path))
            results.append({**case, "opensim": props, "evaluation": evaluate(osim, path, poses)})
    out = {
        "generator": "scripts/bio02_opensim_scaling_reference.py",
        "opensim_version": osim.GetVersionAndDate(),
        "python": sys.version.split()[0],
        "template_file": TEMPLATE.name,
        "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
        "call": "Model::scale(state, scaleSet, preserveMassDist=true, finalMass=mass_kg)",
        "seed": SEED,
        "units": "SI: m, kg, kg m^2; inertia [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] about the COM in the body frame",
        "frame": "OpenSim model ground O: x forward, y up, z right",
        "poses_note": "pose 0 is the default pose; poses carry pelvis_tilt rate 1 rad/s only (I_eff)",
        "cases": results,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(results)} cases)")


if __name__ == "__main__":
    main()
