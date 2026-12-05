"""BIO-03 verification of marker-to-model mapping and inverse kinematics (issue #30).

* The chain-rule marker Jacobian equals a full finite difference.
* Noise-free synthetic trials generated from known configurations (template
  and a BIO-02 non-uniformly scaled model) are recovered to 1e-9 rad / m.
* Agreement with OpenSim 4.6 ``InverseKinematicsSolver`` on synthetic noisy
  trials with dropout, including a coordinate beyond its range (reference
  generated offline by ``scripts/bio03_opensim_ik_reference.py``).
* Rigid transformations of the lab data, source-frame declarations and the
  sign conventions of the approved identifiers.
* Documented dropout / noise behaviour and residual reporting.
* A trial whose file also holds force channels gives bit-identical IK.
* Configuration rules: no implicit defaults, marker-only inputs, raw input
  preserved.

All marker data are synthetic. The mapping and settings come from
``ik_fixtures.py`` and are NOT approved scientific settings.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib

import ik_fixtures as fx
import numpy as np
import pytest

from running_contact_validation.biomechanics import inverse_kinematics as ik
from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics.mocap import (
    FrameDeclaration,
    MarkerTrial,
    SubjectAnthropometry,
    TrialMetadata,
    UnitError,
)
from running_contact_validation.biomechanics.mocap_adapters import (
    AnalogChannels,
    LabExport,
    PointChannel,
    marker_trial_from_export,
)
from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics

ROOT = pathlib.Path(__file__).resolve().parents[2]
REF = json.loads((ROOT / "data" / "models" / "rajagopal2016" / "bio03_opensim_ik_reference.json").read_text())
TEMPLATE_XML = sc.TEMPLATE_PATH.read_bytes()
KIN = OsimKinematics(TEMPLATE_XML)
WEIGHTS = fx.marker_weights(KIN.markers)
LABELS = tuple(WEIGHTS)
ANTHRO = SubjectAnthropometry("SYN03", 70.0, 1.75, "synthetic", "synthetic")
O_FRAME = FrameDeclaration("opensim_ground", ("forward", "up", "right"))

#: Declared recovery tolerance for noise-free synthetic markers (rad for
#: rotations, m for translations) and the corresponding marker residual (m).
RECOVERY_TOL = 1e-9
RESIDUAL_TOL_M = 1e-10


def mapping(weights=None, labels=LABELS, approval=None) -> ik.MarkerMapping:
    w = weights or WEIGHTS
    return ik.MarkerMapping(tuple(ik.MarkerCorrespondence(m, m, f"template marker {m} (fixture)", w[m])
                                  for m in labels), "BIO-03 verification fixture (not the D11 marker set)",
                            approval)


def settings(bounds="none", **kw) -> ik.IKSettings:
    return ik.IKSettings(fx.FREE, {k: ik.CoordinateLock(v, "fixture lock (Section 33.1 configuration / MTP)")
                                   for k, v in fx.LOCKED.items()}, bounds,
                         "BIO-03 verification fixture (not approved)", **kw)


def make_trial(positions, labels=LABELS, frame=O_FRAME, rate=100.0, unit="m", trial_id="IK01") -> MarkerTrial:
    p = np.asarray(positions, float)
    return MarkerTrial(TrialMetadata(trial_id, "SYN03", "overground"), ANTHRO, frame, tuple(labels),
                       np.arange(p.shape[0]) / rate, p, unit, nominal_rate_hz=rate)


def synth(poses, xml=TEMPLATE_XML, labels=LABELS) -> np.ndarray:
    kin = OsimKinematics(xml)
    return np.array([[kin.marker_positions({**fx.LOCKED, **p})[m] for m in labels] for p in poses])


def scaled_xml() -> bytes:
    f = {b: tuple(REF["scaled_factors"].get(b, (1.01, 1.01, 1.01))) for b in sc.template_body_names()}
    ss = sc.ScaleFactorSet.from_mapping(f, "synthetic", "BIO-03 reference (synthetic)")
    return sc.scale_model(SubjectAnthropometry("SYN03", 68.0, 1.78, "synthetic", "synthetic"), ss).osim_xml


POSES = fx.running_poses(8, 100.0)


@pytest.fixture(scope="module")
def clean_result():
    return ik.solve_inverse_kinematics(make_trial(synth(POSES)), TEMPLATE_XML, mapping(), settings())


def max_q_error(result: ik.IKResult, poses, coords=fx.FREE) -> float:
    return max(abs(result.as_mapping(k)[c] - p[c]) for k, p in enumerate(poses) for c in coords)


# ---------------------------------------------------------------------------
# Kinematics Jacobian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xml", [TEMPLATE_XML, None], ids=["template", "scaled"])
def test_marker_jacobian_matches_finite_difference(xml):
    kin = OsimKinematics(xml or scaled_xml())
    coords = kin.independent_coordinates
    q = {**fx.LOCKED, **POSES[3], "hip_adduction_r": 0.1, "subtalar_angle_l": -0.1, "wrist_flex_r": 0.2}
    x, jac = kin.marker_jacobian(q, tuple(kin.markers), coords)
    pos = kin.marker_positions(q)
    np.testing.assert_array_equal(x, np.array([pos[m] for m in kin.markers]))
    h = 1e-6
    qc = kin.complete(q)
    for j, c in enumerate(coords):
        qp, qm = dict(q), dict(q)
        qp[c], qm[c] = qc[c] + h, qc[c] - h
        pp, pm = kin.marker_positions(qp), kin.marker_positions(qm)
        fd = np.array([(pp[m] - pm[m]) / (2 * h) for m in kin.markers])
        np.testing.assert_allclose(jac[:, :, j], fd, rtol=0, atol=2e-9, err_msg=c)


def test_coordinate_metadata():
    assert len(KIN.independent_coordinates) == 37  # 39 minus the two knee_angle_beta couplers
    assert KIN.motion_types["pelvis_tx"] == "translational"
    assert KIN.motion_types["knee_angle_r"] == "rotational"  # walker knee: rotation + spline translations
    assert KIN.ranges["knee_angle_r"] == (0.0, 2.0944) and KIN.clamped["knee_angle_r"]


# ---------------------------------------------------------------------------
# Recovery of known configurations
# ---------------------------------------------------------------------------


def test_noise_free_recovery_template(clean_result):
    r = clean_result
    assert r.status == ("converged",) * len(POSES)
    assert max_q_error(r, POSES) <= RECOVERY_TOL
    assert np.nanmax(r.residual_norm_m) <= RESIDUAL_TOL_M
    for c, v in fx.LOCKED.items():
        assert np.all(r.coordinate(c) == v)
    assert all(r.jacobian_rank == len(fx.FREE))


def test_noise_free_recovery_scaled_model_and_static_window():
    xml = scaled_xml()
    poses = fx.running_poses(6, 100.0)
    trial = make_trial(synth(poses, xml))
    r = ik.solve_inverse_kinematics(trial, xml, mapping(), settings("template_ranges"))
    assert set(r.status) == {"converged"}
    assert max_q_error(r, poses) <= RECOVERY_TOL
    assert r.model_sha256 == hashlib.sha256(xml).hexdigest()
    # a frame window (e.g. the static window of a calibration trial) is supported
    rw = ik.solve_inverse_kinematics(trial, xml, mapping(), settings(), frames=slice(2, 5))
    assert len(rw.status) == 3 and np.array_equal(rw.timestamps_s, trial.timestamps[2:5])
    assert max_q_error(rw, poses[2:5]) <= RECOVERY_TOL
    # the template model does not fit markers of the scaled subject: residuals are reported, not hidden
    rt = ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(), settings(), frames=slice(0, 1))
    assert rt.marker_summary()[0]["rms_m"] > 1e-3


# ---------------------------------------------------------------------------
# OpenSim 4.6 agreement
# ---------------------------------------------------------------------------


def ref_inputs(case):
    xml = TEMPLATE_XML if case["label"].startswith("template") else scaled_xml()
    assert hashlib.sha256(xml).hexdigest() == case["model_sha256"]
    labels = tuple(case["marker_labels"])
    trial = make_trial(np.array(case["positions_m"], dtype=float), labels)
    return xml, trial, mapping(case["weights"], labels), labels


def opensim_errors(case, labels):
    return np.array([[np.nan if e[m] is None else e[m] for m in labels] for e in case["opensim_marker_errors_m"]])


def test_reference_provenance():
    assert REF["opensim_version"].startswith("version 4.6")
    assert REF["template_sha256"] == sc.TEMPLATE_SHA256
    assert REF["locked"] == fx.LOCKED and tuple(REF["free"]) == fx.FREE
    assert "not an approved marker set" in REF["note"]


@pytest.mark.parametrize("label", ["template_noise_dropout", "scaled_noise"])
@pytest.mark.parametrize("bounds", ["none", "template_ranges"])
def test_matches_opensim_ik(label, bounds):
    case = next(c for c in REF["cases"] if c["label"] == label)
    xml, trial, mp, labels = ref_inputs(case)
    r = ik.solve_inverse_kinematics(trial, xml, mp, settings(bounds))
    assert set(r.status) == {"converged"}
    os_q = case["opensim_coordinates"]
    for k in range(len(r.status)):
        for c in fx.FREE + tuple(fx.LOCKED):
            assert abs(r.as_mapping(k)[c] - os_q[k][c]) <= 5e-7, (k, c)
        assert abs(KIN.complete(r.as_mapping(k))["knee_angle_r_beta"] - os_q[k]["knee_angle_r_beta"]) <= 5e-7
    # OpenSim reports a 0.0 error for a missing marker; here it is NaN (missing, never filled)
    os_err = opensim_errors(case, labels)
    missing = trial.missing
    assert np.all(os_err[missing] == 0.0) and np.all(np.isnan(r.residual_norm_m[missing]))
    os_err[missing] = np.nan
    np.testing.assert_allclose(r.residual_norm_m, os_err, rtol=0, atol=5e-8)
    # our weighted cost is never worse than OpenSim's
    os_cost = np.nansum(np.array(list(case["weights"].values()))[None] * os_err ** 2, axis=1)
    assert np.all(r.weighted_cost_m2 <= os_cost * (1 + 1e-9) + 1e-15)
    for k, m in case["dropout"]:
        assert np.isnan(r.residual_norm_m[k, labels.index(m)])


def test_coordinate_beyond_range_bounded_vs_unbounded():
    case = next(c for c in REF["cases"] if c["label"] == "template_knee_beyond_range")
    xml, trial, mp, _ = ref_inputs(case)
    truth = case["true_coordinates"]
    # unbounded: the true knee angle (> 2.0944 rad) is recovered and FLAGGED, not clamped
    r = ik.solve_inverse_kinematics(trial, xml, mp, settings("none"))
    assert set(r.status) == {"converged"} and max_q_error(r, truth) <= RECOVERY_TOL
    d = {x.coordinate: x for x in r.coordinate_diagnostics}["knee_angle_r"]
    assert d.frames_above_range == tuple(range(len(truth))) and d.frames_at_bound == ()
    assert d.project_id == "theta.knee_flexion_r" and d.clamped_in_model
    # bounded by the template ranges (as OpenSim's clamped coordinates): knee at the bound, reported
    rb = ik.solve_inverse_kinematics(trial, xml, mp, settings("template_ranges"))
    db = {x.coordinate: x for x in rb.coordinate_diagnostics}["knee_angle_r"]
    assert db.frames_at_bound == tuple(range(len(truth))) and db.frames_above_range == ()
    assert np.all(np.abs(rb.coordinate("knee_angle_r") - 2.0944) <= 1e-9)
    assert np.all(rb.residual_norm_m.max(axis=1) > 1e-3)  # the misfit is reported
    os_q = case["opensim_coordinates"]  # OpenSim at accuracy 1e-7 sits within 3e-5 of the bound
    for k in range(len(truth)):
        for c in fx.FREE:
            assert abs(rb.as_mapping(k)[c] - os_q[k][c]) <= 2e-4, (k, c)
    os_cost = (np.array(list(case["weights"].values()))[None] * opensim_errors(case, mp_labels(mp)) ** 2).sum(1)
    assert np.all(rb.weighted_cost_m2 <= os_cost * (1 + 1e-6))


def mp_labels(mp):
    return tuple(e.experimental_label for e in mp.entries)


# ---------------------------------------------------------------------------
# Rigid transformations, frames and sign conventions
# ---------------------------------------------------------------------------


def test_lab_translation_shifts_only_pelvis_translation(clean_result):
    shift = np.array([12.3, -0.4, 0.0])  # z translation is not absorbable: pelvis_tz is locked
    r = ik.solve_inverse_kinematics(make_trial(synth(POSES) + shift), TEMPLATE_XML, mapping(), settings())
    for k in range(len(POSES)):
        for c in fx.FREE:
            expect = clean_result.as_mapping(k)[c] + {"pelvis_tx": shift[0], "pelvis_ty": shift[1]}.get(c, 0.0)
            assert abs(r.as_mapping(k)[c] - expect) <= RECOVERY_TOL, c


def test_sagittal_rotation_adds_to_pelvis_tilt_only(clean_result):
    beta, centre = 0.3, np.array([1.0, 0.5, 0.0])
    rz = np.array([[math.cos(beta), -math.sin(beta), 0], [math.sin(beta), math.cos(beta), 0], [0, 0, 1.0]])
    p = (synth(POSES) - centre) @ rz.T + centre
    r = ik.solve_inverse_kinematics(make_trial(p), TEMPLATE_XML, mapping(), settings())
    assert set(r.status) == {"converged"}
    for k, pose in enumerate(POSES):
        q = r.as_mapping(k)
        assert abs(q["pelvis_tilt"] - (pose["pelvis_tilt"] + beta)) <= RECOVERY_TOL
        o = rz @ (np.array([pose["pelvis_tx"], pose["pelvis_ty"], 0.0]) - centre) + centre
        assert abs(q["pelvis_tx"] - o[0]) <= RECOVERY_TOL and abs(q["pelvis_ty"] - o[1]) <= RECOVERY_TOL
        for c in set(fx.FREE) - {"pelvis_tilt", "pelvis_tx", "pelvis_ty"}:
            assert abs(q[c] - pose[c]) <= RECOVERY_TOL, c


@pytest.mark.parametrize("axes", [("forward", "left", "up"), ("backward", "right", "up"), ("right", "up", "backward")])
def test_source_frame_declaration_is_exact(clean_result, axes):
    frame = FrameDeclaration("lab", axes)
    p_src = synth(POSES) @ frame.matrix_to_source().T  # p_src = A p_L
    r = ik.solve_inverse_kinematics(make_trial(p_src, frame=frame), TEMPLATE_XML, mapping(), settings())
    np.testing.assert_array_equal(r.coordinates, clean_result.coordinates)
    np.testing.assert_array_equal(r.residuals_m, clean_result.residuals_m)


def test_units_must_be_si_and_explicit_conversion_is_equivalent(clean_result):
    mm = make_trial(synth(POSES) * 1000.0, unit="mm")
    with pytest.raises(UnitError):
        ik.solve_inverse_kinematics(mm, TEMPLATE_XML, mapping(), settings())
    r = ik.solve_inverse_kinematics(mm.in_units("m", "s"), TEMPLATE_XML, mapping(), settings())
    assert max_q_error(r, POSES) <= RECOVERY_TOL


def test_sign_conventions_of_project_identifiers(clean_result):
    q = {**fx.LOCKED, **{c: 0.0 for c in fx.FREE}, "pelvis_ty": 0.95}
    names = ("RASI", "RLFC", "RCAL", "RTOE")
    _, jac = KIN.marker_jacobian(q, names, ("pelvis_tilt", "hip_flexion_r", "knee_angle_r", "ankle_angle_r"))
    assert jac[0, 1, 0] > 0  # root.phi CCW (+z_O, viewed from the right): anterior pelvis rises
    assert jac[1, 0, 1] > 0  # hip flexion moves the knee forward
    assert jac[2, 0, 2] < 0  # knee flexion moves the heel backward
    assert jac[3, 1, 3] > 0  # ankle dorsiflexion raises the toe marker
    ids = dict(zip(clean_result.coordinate_names, clean_result.project_ids, strict=True))
    assert ids["pelvis_tilt"] == "root.phi" and ids["knee_angle_r"] == "theta.knee_flexion_r"
    assert dict(zip(clean_result.coordinate_names, clean_result.coordinate_units, strict=True))["pelvis_tx"] == "m"


# ---------------------------------------------------------------------------
# Dropout and noise: documented behaviour and residual reporting
# ---------------------------------------------------------------------------


def test_single_marker_dropout_is_skipped_and_reported():
    p = synth(POSES)
    p[2:5, LABELS.index("RCAL")] = np.nan
    r = ik.solve_inverse_kinematics(make_trial(p), TEMPLATE_XML, mapping(), settings())
    assert set(r.status) == {"converged"} and max_q_error(r, POSES) <= RECOVERY_TOL
    assert np.all(np.isnan(r.residuals_m[2:5, LABELS.index("RCAL")]))
    summ = {m["experimental_label"]: m for m in r.marker_summary()}
    assert summ["RCAL"]["frames_missing"] == 3 and summ["RCAL"]["frames_present"] == len(POSES) - 3
    assert r.frame_summary()[3]["markers_present"] == len(LABELS) - 1


def test_segment_dropout_is_flagged_underdetermined_and_never_filled():
    p = synth(POSES)
    foot_r = [m for m in LABELS if KIN.markers[m][0] == "calcn_r"]
    assert sorted(foot_r) == ["RCAL", "RMT5", "RTOE"]
    for m in foot_r:
        p[3, LABELS.index(m)] = np.nan
    p[5, :] = np.nan  # every marker missing
    r = ik.solve_inverse_kinematics(make_trial(p), TEMPLATE_XML, mapping(), settings())
    assert r.status[3] == "underdetermined" and r.jacobian_rank[3] == len(fx.FREE) - 1
    assert r.status[5] == "no_markers" and np.all(np.isnan(r.coordinates[5, list(r.free)]))
    assert not r.valid[3] and not r.valid[5]
    # the other frames (including those after a failed frame) are unaffected
    ok = [k for k in range(len(POSES)) if k not in (3, 5)]
    assert all(r.status[k] == "converged" for k in ok)
    for k in ok:
        assert all(abs(r.as_mapping(k)[c] - POSES[k][c]) <= RECOVERY_TOL for c in fx.FREE)
    rep = r.report()
    assert rep["status_counts"] == {"converged": len(ok), "underdetermined": 1, "not_converged": 0, "no_markers": 1}
    # diagnostics only use valid frames
    d = {x.coordinate: x for x in r.coordinate_diagnostics}["ankle_angle_r"]
    assert d.min_value == pytest.approx(min(POSES[k]["ankle_angle_r"] for k in ok), abs=1e-9)


def test_absent_and_unused_markers_are_listed():
    p = synth(POSES)
    keep = [m for m in LABELS if m != "LTOE"]
    trial = make_trial(np.concatenate([p[:, [LABELS.index(m) for m in keep]], p[:, :1] + 0.1], axis=1),
                       labels=(*keep, "EXTRA1"))
    r = ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(), settings())
    assert r.absent_markers == ("LTOE",) and r.unused_trial_markers == ("EXTRA1",)
    assert set(r.status) == {"converged"} and max_q_error(r, POSES) <= RECOVERY_TOL


def test_noise_residual_statistics_and_linear_sensitivity():
    poses = fx.running_poses(12, 100.0)
    clean = synth(poses)
    eps = np.random.default_rng(7).standard_normal(clean.shape)
    sigma = 2e-4
    uniform = mapping({m: 1.0 for m in LABELS})
    r1 = ik.solve_inverse_kinematics(make_trial(clean + sigma * eps), TEMPLATE_XML, uniform, settings())
    r2 = ik.solve_inverse_kinematics(make_trial(clean + 2 * sigma * eps), TEMPLATE_XML, uniform, settings())
    assert set(r1.status) == set(r2.status) == {"converged"}
    # E[sum |r|^2] = sigma^2 (3 n - p) for uniform weights and isotropic iid noise
    n_obs = 3 * len(LABELS) * len(poses)
    dof = n_obs - len(fx.FREE) * len(poses)
    ratio = float(np.sum(r1.residual_norm_m ** 2)) / (sigma ** 2 * dof)
    assert abs(ratio - 1.0) < 4.0 * math.sqrt(2.0 / dof)
    # small-noise regime: coordinate error is linear in the noise amplitude
    e1 = np.array([[r1.as_mapping(k)[c] - p[c] for c in fx.FREE] for k, p in enumerate(poses)])
    e2 = np.array([[r2.as_mapping(k)[c] - p[c] for c in fx.FREE] for k, p in enumerate(poses)])
    np.testing.assert_allclose(e2, 2 * e1, rtol=0, atol=0.02 * np.abs(e1).max())


# ---------------------------------------------------------------------------
# Force-channel independence
# ---------------------------------------------------------------------------


def _export(points_mm, with_force: bool) -> LabExport:
    n = points_mm.shape[0]
    chans = [PointChannel(m, "marker", "mm") for m in LABELS]
    pts = points_mm
    analog = None
    if with_force:
        rng = np.random.default_rng(3)
        chans = chans[:5] + [PointChannel("RGroundReactionForce", "force", "N"),
                             PointChannel("LCOP", "force", "mm")] + chans[5:]
        extra = rng.normal(size=(n, 2, 3)) * 500.0
        pts = np.concatenate([points_mm[:, :5], extra, points_mm[:, 5:]], axis=1)
        analog = AnalogChannels(("Fz1", "Fx1"), ("N", "N"), 1000.0, rng.normal(size=(n * 10, 2)))
    return LabExport("synthetic", "bio03", None, 100.0, np.arange(n) / 100.0, tuple(chans), pts, analog)


def test_force_channels_in_the_file_do_not_change_ik():
    frame = FrameDeclaration("lab", ("forward", "left", "up"))
    p_src = synth(POSES) @ frame.matrix_to_source().T * 1000.0
    meta = TrialMetadata("IK-F", "SYN03", "overground")
    trials = [marker_trial_from_export(_export(p_src, f), metadata=meta, anthropometry=ANTHRO,
                                       frame=frame).in_units("m", "s") for f in (False, True)]
    assert dict(trials[1].provenance.ignored_channels) == {"RGroundReactionForce": "force", "LCOP": "force",
                                                           "<analog channels>": "analog"}
    res = [ik.solve_inverse_kinematics(t, TEMPLATE_XML, mapping(), settings()) for t in trials]
    np.testing.assert_array_equal(res[0].coordinates, res[1].coordinates)
    np.testing.assert_array_equal(res[0].residuals_m, res[1].residuals_m)
    assert res[0].status == res[1].status
    assert max_q_error(res[0], POSES) <= 1e-8  # mm -> m conversion rounding only


def test_force_channels_in_a_c3d_file_do_not_change_ik(tmp_path):
    ezc3d = pytest.importorskip("ezc3d")
    from running_contact_validation.biomechanics.mocap_adapters import read_c3d

    frame = FrameDeclaration("lab", ("forward", "left", "up"))
    p_src = (synth(POSES[:4]) @ frame.matrix_to_source().T * 1000.0).astype(np.float32).astype(float)

    def write(path, with_force):
        c = ezc3d.c3d()
        labels = list(LABELS) + (["LGroundReactionForce", "LCOP"] if with_force else [])
        c["parameters"]["POINT"]["RATE"]["value"] = [100.0]
        c["parameters"]["POINT"]["LABELS"]["value"] = labels
        c["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
        pts = np.ones((4, len(labels), 4))
        pts[:3, :len(LABELS), :] = p_src.transpose(2, 1, 0)
        if with_force:
            pts[:3, len(LABELS):, :] = np.random.default_rng(5).normal(size=(3, 2, 4)) * 300.0
            c.add_parameter("POINT", "FORCES", ["LGroundReactionForce"])
            c["parameters"]["ANALOG"]["RATE"]["value"] = [1000.0]
            c["parameters"]["ANALOG"]["LABELS"]["value"] = ("Fz1",)
            c["parameters"]["ANALOG"]["UNITS"]["value"] = ["N"]
            c["data"]["analogs"] = np.random.default_rng(6).normal(size=(1, 1, 40))
        c["data"]["points"] = pts
        c.write(str(path))

    meta = TrialMetadata("IK-C3D", "SYN03", "overground")
    res = []
    for f in (False, True):
        path = tmp_path / f"t{int(f)}.c3d"
        write(path, f)
        t = marker_trial_from_export(read_c3d(path), metadata=meta, anthropometry=ANTHRO, frame=frame)
        res.append(ik.solve_inverse_kinematics(t.in_units("m", "s"), TEMPLATE_XML, mapping(), settings()))
    np.testing.assert_array_equal(res[0].coordinates, res[1].coordinates)
    np.testing.assert_array_equal(res[0].residuals_m, res[1].residuals_m)


# ---------------------------------------------------------------------------
# Configuration rules, raw input and report
# ---------------------------------------------------------------------------


def test_no_implicit_defaults_and_marker_only_inputs():
    trial = make_trial(synth(POSES[:1]))
    locks = {k: ik.CoordinateLock(v, "x") for k, v in fx.LOCKED.items() if k != "pelvis_tz"}
    with pytest.raises(ik.IKError, match="neither free nor locked"):
        ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(), ik.IKSettings(fx.FREE, locks, "none", "x"))
    with pytest.raises(ik.IKError, match="dependent|independent"):
        ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(), dataclasses.replace(
            settings(), locked_coordinates={**settings().locked_coordinates,
                                            "knee_angle_r_beta": ik.CoordinateLock(0.0, "x")}))
    with pytest.raises(ik.IKError, match="both free and locked"):
        ik.IKSettings(fx.FREE, {"pelvis_tilt": ik.CoordinateLock(0.0, "x")}, "none", "x")
    with pytest.raises(ik.IKError, match="coordinate_bounds"):
        ik.IKSettings(fx.FREE, {}, "clamp", "x")  # type: ignore[arg-type]
    with pytest.raises(ik.IKError, match="reason"):
        ik.CoordinateLock(0.0, " ")
    with pytest.raises(ik.IKError, match="force"):
        ik.MarkerCorrespondence("LGroundReactionForce", "RASI", "x", 1.0)
    with pytest.raises(ik.IKError, match="positive"):
        ik.MarkerCorrespondence("RASI", "RASI", "x", 0.0)
    with pytest.raises(ik.IKError, match="duplicate"):
        ik.MarkerMapping((ik.MarkerCorrespondence("A", "RASI", "x", 1.0),
                          ik.MarkerCorrespondence("B", "RASI", "x", 1.0)), "x")
    with pytest.raises(ik.IKError, match="not on the model"):
        ik.solve_inverse_kinematics(trial, TEMPLATE_XML, ik.MarkerMapping(
            (ik.MarkerCorrespondence("RASI", "NOPE", "x", 1.0),), "x"), settings())
    with pytest.raises(ik.IKError, match="outside the model ranges"):
        ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(),
                                    settings("template_ranges", initial_coordinates={"knee_angle_r": 2.5}))
    with pytest.raises(ik.IKError, match="MarkerTrial"):
        ik.solve_inverse_kinematics(synth(POSES[:1]), TEMPLATE_XML, mapping(), settings())  # type: ignore[arg-type]


def test_raw_input_preserved_and_report(clean_result):
    p = synth(POSES)
    trial = make_trial(p)
    sha = trial.content_sha256()
    r = ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(), settings())
    assert trial.content_sha256() == sha == r.trial_sha256
    np.testing.assert_array_equal(trial.positions, p)
    assert not r.coordinates.flags.writeable and not r.residuals_m.flags.writeable
    rep = json.loads(r.report_json())
    assert rep["force_data_used"] is False and rep["scientific_settings_approved"] is False
    assert rep["schema"] == ik.REPORT_SCHEMA and len(rep["frames"]) == len(POSES)
    assert rep["marker_mapping"]["approval_reference"] is None
    assert {c["name"] for c in rep["coordinates"] if c["free"]} == set(fx.FREE)
    approved = ik.solve_inverse_kinematics(trial, TEMPLATE_XML, mapping(approval="review X"),
                                           dataclasses.replace(settings(), approval_reference="review Y"))
    assert approved.report()["scientific_settings_approved"] is True


def test_two_pi_equivalent_solution_is_flagged_not_corrected():
    start = {"ankle_angle_r": POSES[0]["ankle_angle_r"] + 2 * math.pi}
    r = ik.solve_inverse_kinematics(make_trial(synth(POSES[:2])), TEMPLATE_XML, mapping(),
                                    settings(initial_coordinates=start))
    assert set(r.status) == {"converged"}
    assert abs(r.coordinate("ankle_angle_r")[0] - start["ankle_angle_r"]) <= RECOVERY_TOL
    assert np.nanmax(r.residual_norm_m) <= RESIDUAL_TOL_M  # same marker positions...
    d = {x.coordinate: x for x in r.coordinate_diagnostics}["ankle_angle_r"]
    assert d.frames_above_range == (0, 1)  # ...but reported outside the template range


# ---------------------------------------------------------------------------
# Approved configuration (spec Section 37) and the OpenSim backend
# ---------------------------------------------------------------------------


def test_approved_sagittal_settings_match_section_37():
    st = ik.approved_sagittal_settings("synthetic check")
    assert st.coordinate_bounds == "none" and st.approved
    assert set(st.free_coordinates) == set(ik.SAGITTAL_COORDINATES) - {"mtp_angle_r", "mtp_angle_l"}
    assert st.free_coordinates == fx.FREE
    assert {k: v.value for k, v in st.locked_coordinates.items()} == fx.LOCKED
    assert set(st.free_coordinates) | set(st.locked_coordinates) == set(KIN.independent_coordinates)
    toe = ik.approved_sagittal_settings("synthetic check", toe_segment_markers=True)
    assert "mtp_angle_r" in toe.free_coordinates and len(toe.free_coordinates) == 16
    # the approved settings work as-is on the template (mapping P1 is still an input)
    r = ik.solve_inverse_kinematics(make_trial(synth(POSES[:3])), TEMPLATE_XML, mapping(), st)
    assert set(r.status) == {"converged"} and max_q_error(r, POSES[:3]) <= RECOVERY_TOL
    assert r.report()["scientific_settings_approved"] is False  # the fixture mapping is not approved


def test_internal_layer_does_not_import_opensim():
    import subprocess
    import sys

    code = ("import sys; import running_contact_validation.biomechanics.inverse_kinematics; "
            "print('opensim' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("label", ["template_noise_dropout", "scaled_noise"])
def test_opensim_backend_matches_least_squares_and_reference(label):
    pytest.importorskip("opensim")
    case = next(c for c in REF["cases"] if c["label"] == label)
    xml, trial, mp, _ = ref_inputs(case)
    r_os = ik.solve_inverse_kinematics(trial, xml, mp, settings("none"), backend="opensim")
    r_ls = ik.solve_inverse_kinematics(trial, xml, mp, settings("none"))
    assert r_os.status == r_ls.status and set(r_os.status) == {"converged"}
    assert np.all(r_os.iterations == 0)
    np.testing.assert_allclose(r_os.coordinates, r_ls.coordinates, rtol=0, atol=5e-7)
    for k, q in enumerate(case["opensim_coordinates"]):
        for c in fx.FREE:
            assert abs(r_os.as_mapping(k)[c] - q[c]) <= 5e-7, (k, c)
    assert np.all(r_ls.weighted_cost_m2 <= r_os.weighted_cost_m2 * (1 + 1e-9) + 1e-15)


def test_opensim_backend_bounds_and_failure_reporting():
    pytest.importorskip("opensim")
    case = next(c for c in REF["cases"] if c["label"] == "template_knee_beyond_range")
    xml, trial, mp, _ = ref_inputs(case)
    # unclamped ("none"): the true knee angle beyond the range is recovered and flagged
    r = ik.solve_inverse_kinematics(trial, xml, mp, settings("none"), backend="opensim")
    assert set(r.status) == {"converged"}
    assert max(abs(r.coordinate("knee_angle_r")[k] - p["knee_angle_r"]) for k, p in
               enumerate(case["true_coordinates"])) <= 1e-7
    d = {x.coordinate: x for x in r.coordinate_diagnostics}["knee_angle_r"]
    assert d.frames_above_range == tuple(range(len(case["true_coordinates"])))
    # clamped at accuracy 1e-10 OpenSim's assembler cannot converge: reported, not retried
    rb = ik.solve_inverse_kinematics(trial, xml, mp, settings("template_ranges"), backend="opensim")
    assert "not_converged" in rb.status and not rb.valid.all()
    rb7 = ik.solve_inverse_kinematics(trial, xml, mp, settings("template_ranges"), backend="opensim",
                                      opensim_accuracy=1e-7)
    assert set(rb7.status) == {"converged"}
    for k, q in enumerate(case["opensim_coordinates"]):
        assert abs(rb7.as_mapping(k)["knee_angle_r"] - q["knee_angle_r"]) <= 1e-6


def test_backend_name_is_checked():
    with pytest.raises(ik.IKError, match="backend"):
        ik.solve_inverse_kinematics(make_trial(synth(POSES[:1])), TEMPLATE_XML, mapping(), settings(),
                                    backend="ipopt")  # type: ignore[arg-type]


def test_default_backend_is_least_squares():
    import inspect

    # spec Section 37: least squares is the production backend (review 6206609597)
    assert inspect.signature(ik.solve_inverse_kinematics).parameters["backend"].default == "least_squares"
