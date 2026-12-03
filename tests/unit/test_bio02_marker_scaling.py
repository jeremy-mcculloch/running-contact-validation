"""BIO-02 verification of S2(i) marker-pair scale factors (spec Section 36).

* The position-level kinematics used for model marker distances reproduce
  OpenSim 4.6 and the independent BIO-00 evaluator.
* The factors reproduce OpenSim 4.6 ``ModelScaler::processModel`` (ScaleTool)
  on a synthetic static trial (committed reference generated offline by
  ``scripts/bio02_opensim_marker_scaling_reference.py``).
* Analytic synthetic trials with known factors, frame invariance, missing
  samples, and the no-implicit-default / asymmetry rules.

All marker data are synthetic. No force data are used.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

from running_contact_validation.biomechanics import marker_scaling as ms
from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics.mocap import (
    FrameDeclaration,
    MarkerTrial,
    SubjectAnthropometry,
    TrialMetadata,
    UnitError,
)
from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools  # independent .osim evaluator from BIO-00

REF_DIR = ROOT / "data" / "models" / "rajagopal2016"
MREF = json.loads((REF_DIR / "bio02_opensim_marker_scaling_reference.json").read_text())
SREF = json.loads((REF_DIR / "bio02_opensim_scaling_reference.json").read_text())
BODIES = sc.template_body_names()
KIN = OsimKinematics(sc.TEMPLATE_PATH.read_bytes())
ANTHRO = SubjectAnthropometry("SYN01", 70.0, 1.75, "synthetic", "synthetic")
OPENSIM_FRAME = FrameDeclaration("opensim_ground", ("forward", "up", "right"))


def make_trial(labels, times, positions, frame=OPENSIM_FRAME, unit="m") -> MarkerTrial:
    return MarkerTrial(TrialMetadata("STATIC01", "SYN01", "overground"), ANTHRO, frame, tuple(labels),
                       np.asarray(times, float), np.asarray(positions, float), unit)


def ref_trial() -> MarkerTrial:
    t = MREF["trial"]
    return make_trial(t["labels"], t["timestamps_s"], t["positions_m"])


def ref_measurements() -> ms.MeasurementSet:
    return ms.MeasurementSet(tuple(
        ms.MarkerPairMeasurement(m["name"], tuple(map(tuple, m["marker_pairs"])), tuple(map(tuple, m["body_axes"])))
        for m in MREF["measurements"]), "verification fixture (not the D11 table)")


def ref_explicit() -> dict:
    return {(b, a): (v["factor"], v["reason"]) for b, v in MREF["manual"].items() for a in "xyz"}


def static_trial_from(model_xml: bytes, n_frames: int = 3) -> MarkerTrial:
    pos = OsimKinematics(model_xml).marker_positions()
    labels = sorted(pos)
    p = np.array([pos[k] for k in labels])
    return make_trial(labels, np.arange(n_frames) / 100.0, np.repeat(p[None], n_frames, axis=0))


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", SREF["cases"], ids=lambda c: c["label"])
def test_marker_positions_match_opensim(case):
    ss = sc.ScaleFactorSet.from_mapping(case["factors"], "synthetic", "x",
                                        [tuple(x) for x in case["declared_asymmetries"]])
    anthro = SubjectAnthropometry("SYN01", case["mass_kg"], 1.75, "synthetic", "synthetic")
    kin = OsimKinematics(sc.scale_model(anthro, ss).osim_xml)
    for pose in case["evaluation"]["poses"]:
        q = {k: v for k, v in pose["q"].items() if k not in kin.couplers}
        got = kin.marker_positions(q)
        for name, x in pose["markers_O_m"].items():
            np.testing.assert_allclose(got[name], x, rtol=0, atol=1e-13)


def test_body_poses_match_bio00_evaluator():
    model = tools.load_osim(sc.TEMPLATE_PATH)
    for pose in SREF["cases"][0]["evaluation"]["poses"]:
        q = {k: v for k, v in pose["q"].items() if k not in KIN.couplers}
        ks = tools.kinematic_state(model, q)
        ours = KIN.body_poses(q)
        for b in model.bodies:
            np.testing.assert_allclose(ours[b][0], ks.R[b], rtol=0, atol=1e-14)
            np.testing.assert_allclose(ours[b][1], ks.p[b], rtol=0, atol=1e-14)


def test_kinematics_rejects_dependent_and_unknown_coordinates():
    with pytest.raises(ValueError, match="dependent"):
        KIN.marker_positions({"knee_angle_r_beta": 0.1})
    with pytest.raises(KeyError):
        KIN.marker_positions({"no_such": 0.0})


# ---------------------------------------------------------------------------
# OpenSim ScaleTool agreement
# ---------------------------------------------------------------------------


def test_reference_provenance():
    assert MREF["template_sha256"] == sc.TEMPLATE_SHA256
    assert MREF["opensim_version"].startswith("version 4.6")
    assert "not the D11" in MREF["note"]


def test_factors_match_opensim_scaletool():
    res = ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit())
    got = res.scale_set.as_dict()
    assert set(got) == set(BODIES)
    for body, f in MREF["opensim_factors_full_precision"].items():
        for k, v in enumerate(f):
            if v is not None:
                assert got[body].factors[k] == pytest.approx(v, rel=1e-14), (body, k)
    for body, f in MREF["opensim_scale_factors"].items():  # printed to 6 significant digits
        np.testing.assert_allclose(got[body].factors, f, rtol=6e-6)
    # ... and close to the synthetic truth for uniformly scaled limbs (0.5 mm jitter). The
    # non-uniform pelvis/torso truths are not recovered: oblique and cross-body pairs mix
    # axes, a property of marker-pair scaling (and of the fixture's pair table), not a bug.
    for body, f in MREF["true_factors"].items():
        if len(set(f)) == 1:
            np.testing.assert_allclose(got[body].factors, f, rtol=2e-3)
    assert got["pelvis"].source == "marker_pairs"
    assert got["hand_r"].source == "explicit"


# ---------------------------------------------------------------------------
# Analytic synthetic trials
# ---------------------------------------------------------------------------


SAME_BODY = ms.MeasurementSet((
    ms.MarkerPairMeasurement("pelvis", (("RASI", "LASI"), ("RPSI", "LPSI")), (("pelvis", "xyz"),)),
    ms.MarkerPairMeasurement("thigh", (("RTH1", "RLFC"), ("LTH1", "LLFC")), (("femur_r", "xyz"), ("femur_l", "xyz"))),
), "analytic same-body pairs")


def explicit_rest(covered: set[str], value: float = 1.0) -> dict:
    return {(b, a): (value, "not measured in this synthetic test") for b in BODIES if b not in covered for a in "xyz"}


def test_same_body_pairs_recover_uniform_segment_factors_exactly():
    truth = {b: 1.0 for b in BODIES} | {"pelvis": 1.13, "femur_r": 0.94, "femur_l": 0.94}
    model = sc.scale_model(ANTHRO, sc.ScaleFactorSet.from_mapping({b: (v,) * 3 for b, v in truth.items()},
                                                                  "synthetic", "truth"))
    trial = static_trial_from(model.osim_xml)
    res = ms.marker_pair_scale_factors(trial, SAME_BODY, (0.0, 1.0), explicit_rest({"pelvis", "femur_r", "femur_l"}))
    got = res.scale_set.as_dict()
    for b in ("pelvis", "femur_r", "femur_l"):
        np.testing.assert_allclose(got[b].factors, (truth[b],) * 3, rtol=1e-14)
    for m in res.measurements:
        assert m.ratio_spread < 1e-14
        assert all(p.frames_used == 3 and p.distance_std_m < 1e-15 for p in m.pairs)


def test_global_uniform_scale_is_recovered_by_cross_body_pairs_and_round_trips():
    s = 1.06
    model = sc.scale_model(ANTHRO, sc.ScaleFactorSet.uniform(BODIES, s, "synthetic", "global"))
    trial = static_trial_from(model.osim_xml)
    res = ms.marker_pair_scale_factors(trial, ref_measurements(), (0.0, 1.0), ref_explicit())
    for b, seg in res.scale_set.as_dict().items():
        expected = 1.0 if b.startswith("hand") else s
        np.testing.assert_allclose(seg.factors, (expected,) * 3, rtol=1e-13)
    for m in res.measurements:
        for p in m.pairs:
            assert p.ratio == pytest.approx(s, rel=1e-13)


def test_factors_do_not_depend_on_the_lab_frame():
    trial = ref_trial()
    # Re-express in a z-up lab frame: (forward, left, up) source axes, p_src = Q^T p_L.
    frame = FrameDeclaration("lab_z_up", ("forward", "left", "up"))
    q = frame.matrix_to_project()
    src = np.einsum("ij,fmj->fmi", q.T, trial.positions)
    other = make_trial(trial.marker_labels, trial.timestamps, src, frame=frame)
    a = ms.marker_pair_scale_factors(trial, ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit())
    b = ms.marker_pair_scale_factors(other, ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit())
    for body, seg in a.scale_set.as_dict().items():
        np.testing.assert_allclose(b.scale_set.as_dict()[body].factors, seg.factors, rtol=1e-14)


def test_units_must_be_si():
    t = MREF["trial"]
    mm = make_trial(t["labels"], t["timestamps_s"], 1000.0 * np.array(t["positions_m"]), unit="mm")
    with pytest.raises(UnitError):
        ms.marker_pair_scale_factors(mm, ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit())


def test_missing_samples_are_skipped_never_filled():
    trial = ref_trial()
    pos = np.array(trial.positions)
    i = trial.marker_labels.index("RASI")
    pos[[2, 5, 9], i] = np.nan
    gappy = make_trial(trial.marker_labels, trial.timestamps, pos)
    res = ms.marker_pair_scale_factors(gappy, ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit())
    width = next(m for m in res.measurements if m.name == "pelvis_width")
    rasi_pair = next(p for p in width.pairs if "RASI" in p.markers)
    assert rasi_pair.frames_used == trial.n_frames - 3
    keep = np.ones(trial.n_frames, bool)
    keep[[2, 5, 9]] = False
    d = np.linalg.norm(pos[keep, i] - pos[keep, trial.marker_labels.index("LASI")], axis=1).mean()
    assert rasi_pair.experimental_distance_m == pytest.approx(d, rel=1e-15)
    summary = next(s for s in res.markers if s.label == "RASI")
    assert (summary.frames_used, summary.frames_missing) == (trial.n_frames - 3, 3)
    pos[:, i] = np.nan
    with pytest.raises(sc.ScalingError, match="never both present|missing in every frame"):
        ms.marker_pair_scale_factors(make_trial(trial.marker_labels, trial.timestamps, pos), ref_measurements(),
                                     tuple(MREF["time_window_s"]), ref_explicit())


# ---------------------------------------------------------------------------
# Rules: no implicit default, single assignment, asymmetry, window
# ---------------------------------------------------------------------------


def test_uncovered_axis_is_an_error_not_a_default():
    with pytest.raises(sc.ScalingError, match="no measurement or explicit factor for hand_r"):
        ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]))
    ex = ref_explicit()
    ex[("hand_r", "x")] = (1.0, " ")
    with pytest.raises(sc.ScalingError, match="needs a reason"):
        ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]), ex)


def test_double_assignment_and_overlap_are_errors():
    dup = ms.MeasurementSet(ref_measurements().measurements + (
        ms.MarkerPairMeasurement("again", (("RASI", "LASI"),), (("pelvis", "z"),)),), "dup")
    with pytest.raises(sc.ScalingError, match="set by both"):
        ms.marker_pair_scale_factors(ref_trial(), dup, tuple(MREF["time_window_s"]), ref_explicit())
    ex = ref_explicit() | {("pelvis", "x"): (1.0, "both")}
    with pytest.raises(sc.ScalingError, match="both measured and given explicitly"):
        ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]), ex)


def test_invalid_measurements_rejected():
    with pytest.raises(sc.ScalingError, match="no marker pairs"):
        ms.MarkerPairMeasurement("m", (), (("pelvis", "x"),))
    with pytest.raises(sc.ScalingError, match="subset of 'xyz'"):
        ms.MarkerPairMeasurement("m", (("RASI", "LASI"),), (("pelvis", "w"),))
    with pytest.raises(sc.ScalingError, match="uses one marker twice"):
        ms.MarkerPairMeasurement("m", (("RASI", "RASI"),), (("pelvis", "x"),))
    bad = ms.MeasurementSet((ms.MarkerPairMeasurement("m", (("RASI", "NOPE"),), (("pelvis", "x"),)),), "x")
    with pytest.raises(sc.ScalingError, match="not on the template"):
        ms.marker_pair_scale_factors(ref_trial(), bad, (0.0, 1.0), {})


def test_per_side_measurements_require_a_declared_asymmetry():
    split = []
    for m in ref_measurements().measurements:
        if m.name == "thigh":
            split += [ms.MarkerPairMeasurement("thigh_r", (("RHJC", "RKJC"),), (("femur_r", "xyz"), ("patella_r", "xyz"))),
                      ms.MarkerPairMeasurement("thigh_l", (("LHJC", "LKJC"),), (("femur_l", "xyz"), ("patella_l", "xyz")))]
        else:
            split.append(m)
    mset = ms.MeasurementSet(tuple(split), "per-side thigh")
    res = ms.marker_pair_scale_factors(ref_trial(), mset, tuple(MREF["time_window_s"]), ref_explicit())
    with pytest.raises(sc.AsymmetryError):
        sc.scale_model(ANTHRO, res.scale_set)
    declared = ms.marker_pair_scale_factors(ref_trial(), mset, tuple(MREF["time_window_s"]), ref_explicit(),
                                            declared_asymmetries=[("femur", "per-side static measurement"),
                                                                  ("patella", "per-side static measurement")])
    assert sc.scale_model(ANTHRO, declared.scale_set).all_checks_passed


def test_window_and_marker_movement_checks():
    with pytest.raises(sc.ScalingError, match="no static-trial frames"):
        ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), (5.0, 6.0), ref_explicit())
    with pytest.raises(sc.ScalingError, match="invalid time window"):
        ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), (0.2, 0.0), ref_explicit())
    with pytest.raises(sc.ScalingError, match="move more than"):
        ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit(),
                                     max_marker_deviation_m=1e-4)
    ok = ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit(),
                                      max_marker_deviation_m=2e-3)
    assert ok.frames_in_window == len(MREF["trial"]["timestamps_s"])


def test_end_to_end_scaling_and_report():
    res = ms.marker_pair_scale_factors(ref_trial(), ref_measurements(), tuple(MREF["time_window_s"]), ref_explicit())
    model = sc.scale_model(ANTHRO, res.scale_set)
    assert model.all_checks_passed
    rep = json.loads(json.dumps(res.report()))
    assert rep["force_data_used"] is False
    assert rep["static_trial"]["content_sha256"] == ref_trial().content_sha256()
    assert {m["name"] for m in rep["measurements"]} == {m["name"] for m in MREF["measurements"]}
    assert len(rep["explicit_axes"]) == 6
    assert model.report()["derived"]["segments"][0]["factor_source"] in sc.FACTOR_SOURCES
