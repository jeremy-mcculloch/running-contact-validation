"""BIO-02: OpenSim 4.6 ScaleTool reference for S2(i) marker-pair factors (spec Section 36).

Requires the OpenSim Python bindings (offline only; not a project dependency).
It builds a **synthetic** static trial: the template is scaled by known
per-segment factors with ``Model::scale``, its markers are evaluated in ground
at the default pose, and deterministic sub-millimetre jitter is added over 21
frames at 100 Hz. OpenSim's ``ModelScaler`` (``scaling_order =
measurements, manualScale``) then computes the factors from an illustrative
bilateral marker-pair table. The trial, the table and OpenSim's factors are
written to ``data/models/rajagopal2016/bio02_opensim_marker_scaling_reference.json``,
which ``tests/unit/test_bio02_marker_scaling.py`` compares with
``biomechanics.marker_scaling`` (no OpenSim needed there).

The pair table is a verification fixture, **not** the D11 marker-pair table.

Usage::

    /tmp/osimenv/bin/python scripts/bio02_opensim_marker_scaling_reference.py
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
OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio02_opensim_marker_scaling_reference.json"
SEED = 20261204
RATE_HZ = 100.0
N_FRAMES = 21
JITTER_M = 5e-4

SIDES = ("r", "l")
MEASUREMENTS = [
    ("pelvis_width", [("RASI", "LASI"), ("RPSI", "LPSI")], [("pelvis", "z")]),
    ("pelvis_depth", [("RASI", "RPSI"), ("LASI", "LPSI")], [("pelvis", "x")]),
    ("pelvis_height", [("RASI", "RHJC"), ("LASI", "LHJC")], [("pelvis", "y")]),
    ("thigh", [("RHJC", "RKJC"), ("LHJC", "LKJC")], [(f"{b}_{s}", "xyz") for b in ("femur", "patella") for s in SIDES]),
    ("shank", [("RKJC", "RAJC"), ("LKJC", "LAJC")], [(f"tibia_{s}", "xyz") for s in SIDES]),
    ("foot", [("RCAL", "RTOE"), ("LCAL", "LTOE")],
     [(f"{b}_{s}", "xyz") for b in ("talus", "calcn", "toes") for s in SIDES]),
    ("torso_depth", [("C7", "CLAV")], [("torso", "x")]),
    ("torso_height", [("RACR", "RASI"), ("LACR", "LASI")], [("torso", "y")]),
    ("torso_width", [("RACR", "LACR")], [("torso", "z")]),
    ("upper_arm", [("RSJC", "REJC"), ("LSJC", "LEJC")], [(f"humerus_{s}", "xyz") for s in SIDES]),
    ("forearm", [("REJC", "RFAradius"), ("LEJC", "LFAradius")],
     [(f"{b}_{s}", "xyz") for b in ("ulna", "radius") for s in SIDES]),
]
MANUAL = {f"hand_{s}": (1.0, "no hand markers in the template marker set") for s in SIDES}
TRUE_FACTORS = {"pelvis": (1.08, 0.95, 1.12), "torso": (1.04, 1.06, 1.10)}
for _s in SIDES:
    TRUE_FACTORS |= {f"femur_{_s}": (1.05,) * 3, f"patella_{_s}": (1.05,) * 3, f"tibia_{_s}": (0.97,) * 3,
                     f"talus_{_s}": (1.02,) * 3, f"calcn_{_s}": (1.02,) * 3, f"toes_{_s}": (1.02,) * 3,
                     f"humerus_{_s}": (1.01,) * 3, f"ulna_{_s}": (0.99,) * 3, f"radius_{_s}": (0.99,) * 3,
                     f"hand_{_s}": (1.0,) * 3}


def main() -> None:
    import opensim as osim

    osim.Logger.removeFileSink()
    rng = np.random.default_rng(SEED)
    # 1. synthetic subject: template scaled by TRUE_FACTORS, markers at the default pose
    subj = osim.Model(str(TEMPLATE))
    s = subj.initSystem()
    ss = osim.ScaleSet()
    for body, f in TRUE_FACTORS.items():
        sc = osim.Scale()
        sc.setSegmentName(body)
        sc.setScaleFactors(osim.Vec3(*f))
        sc.setApply(True)
        ss.cloneAndAppend(sc)
    subj.scale(s, ss, True, 70.0)
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "subject.osim"
        subj.printToXML(str(p))
        subj = osim.Model(str(p))
        s = subj.initSystem()
        ms = subj.getMarkerSet()
        labels = [ms.get(i).getName() for i in range(ms.getSize())]
        base = np.array([ms.get(i).getLocationInGround(s).to_numpy() for i in range(ms.getSize())])
        times = np.arange(N_FRAMES) / RATE_HZ
        pos = base[None] + rng.uniform(-JITTER_M, JITTER_M, (N_FRAMES, len(labels), 3))

        # 2. TRC (mm) for OpenSim, written by OpenSim's own TRC adapter
        trc = pathlib.Path(tmp) / "static.trc"
        table = osim.TimeSeriesTableVec3()
        cl = osim.StdVectorString()
        for lab in labels:
            cl.append(lab)
        table.setColumnLabels(cl)
        for k in range(N_FRAMES):
            row = osim.RowVectorVec3(len(labels))
            for i in range(len(labels)):
                row[i] = osim.Vec3(*(1000.0 * pos[k, i]))
            table.appendRow(float(times[k]), row)
        table.addTableMetaDataString("DataRate", repr(RATE_HZ))
        table.addTableMetaDataString("Units", "mm")
        osim.TRCFileAdapter.write(table, str(trc))

        # 3. OpenSim ModelScaler with the measurement table
        tool = osim.ScaleTool()
        tool.setSubjectMass(70.0)
        scaler = tool.getModelScaler()
        scaler.setApply(True)
        order = osim.ArrayStr()
        order.append("measurements")
        order.append("manualScale")
        scaler.setScalingOrder(order)
        scaler.setMarkerFileName(str(trc))
        tr = osim.ArrayDouble()
        tr.append(float(times[0]))
        tr.append(float(times[-1]))
        scaler.setTimeRange(tr)
        scaler.setPreserveMassDist(True)
        out_scale = pathlib.Path(tmp) / "scale_set.xml"
        scaler.setOutputScaleFileName(str(out_scale))
        mset = scaler.getMeasurementSet()
        for name, pairs, body_axes in MEASUREMENTS:
            m = osim.Measurement()
            m.setName(name)
            m.setApply(True)
            for a, b in pairs:
                m.getMarkerPairSet().cloneAndAppend(osim.MarkerPair(a, b))
            for body, axes in body_axes:
                bs = osim.BodyScale()
                bs.setName(body)
                arr = osim.ArrayStr()
                for ax in axes:
                    arr.append(ax.upper())
                bs.setAxisNames(arr)
                m.getBodyScaleSet().cloneAndAppend(bs)
            mset.cloneAndAppend(m)
        manual = scaler.getScaleSet()
        for body, (v, _) in MANUAL.items():
            sc = osim.Scale()
            sc.setSegmentName(body)
            sc.setScaleFactors(osim.Vec3(v, v, v))
            sc.setApply(True)
            manual.cloneAndAppend(sc)
        generic = osim.Model(str(TEMPLATE))
        generic.initSystem()
        if not scaler.processModel(generic, "", 70.0):
            raise RuntimeError("ModelScaler failed")
        sset = osim.ScaleSet(str(out_scale))
        bodies = {generic.getBodySet().get(i).getName() for i in range(generic.getBodySet().getSize())}
        factors = {sset.get(i).getSegmentName(): sset.get(i).getScaleFactors().to_numpy().tolist()
                   for i in range(sset.getSize()) if sset.get(i).getSegmentName() in bodies}
        # Full-precision factors of processModel's scaled model: for each body axis, the ratio of the
        # largest-magnitude template component (COM, offset frame on the body, or marker) to its scaled value.
        template = osim.Model(str(TEMPLATE))
        template.initSystem()
        full = {}
        for i in range(generic.getBodySet().getSize()):
            name = generic.getBodySet().get(i).getName()
            pairs = [(template.getBodySet().get(name).getMassCenter().to_numpy(),
                      generic.getBodySet().get(name).getMassCenter().to_numpy())]
            for j in range(generic.getJointSet().getSize()):
                for getter in ("getParentFrame", "getChildFrame"):
                    fg = osim.PhysicalOffsetFrame.safeDownCast(getattr(generic.getJointSet().get(j), getter)())
                    ft = osim.PhysicalOffsetFrame.safeDownCast(getattr(template.getJointSet().get(j), getter)())
                    if fg.getParentFrame().getName() == name:
                        pairs.append((ft.get_translation().to_numpy(), fg.get_translation().to_numpy()))
            for k in range(generic.getMarkerSet().getSize()):
                mg, mt = generic.getMarkerSet().get(k), template.getMarkerSet().get(k)
                if mg.getParentFrameName().split("/")[-1] == name:
                    pairs.append((mt.get_location().to_numpy(), mg.get_location().to_numpy()))
            f = []
            for ax in range(3):
                t_v, g_v = max(pairs, key=lambda pr, ax=ax: abs(pr[0][ax]))
                f.append(float(g_v[ax] / t_v[ax]) if abs(t_v[ax]) > 1e-6 else None)
            full[name] = f

    out = {
        "generator": "scripts/bio02_opensim_marker_scaling_reference.py",
        "opensim_version": osim.GetVersionAndDate(),
        "python": sys.version.split()[0],
        "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
        "note": "synthetic static trial; the pair table is a verification fixture, not the D11 table",
        "seed": SEED,
        "true_factors": {k: list(v) for k, v in TRUE_FACTORS.items()},
        "measurements": [{"name": n, "marker_pairs": [list(p) for p in pr], "body_axes": [list(b) for b in ba]}
                         for n, pr, ba in MEASUREMENTS],
        "manual": {k: {"factor": v, "reason": r} for k, (v, r) in MANUAL.items()},
        "trial": {"frame": "OpenSim ground (x forward, y up, z right)", "unit": "m",
                  "labels": labels, "timestamps_s": times.tolist(), "positions_m": pos.tolist()},
        "time_window_s": [float(times[0]), float(times[-1])],
        "opensim_factors_full_precision": full,
        "opensim_factors_full_precision_note": "recovered from the scaled model's geometry (null: no template "
                                               "component on that axis); experimental distance = mean over "
                                               "frames of the per-frame marker distance",
        "opensim_scale_factors": factors,
        "opensim_scale_factors_note": "as printed by OpenSim to the output scale-set file (6 significant digits)",
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
