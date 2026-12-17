"""BIO-06 D12 verification: weighted planar Procrustes attachment projection.

Oracles:
- exact planar rigid motions, where the projection must be exact and
  independent of the landmark set and weights;
- finite differences of the projected pose along smooth 3D template
  trajectories, which check the analytic rates and Jacobians;
- an independent brute-force minimization of the Procrustes objective;
- the FE-09 kinematic-consistency check.

All data are synthetic. The landmark sets are illustrative test sets, not
approved landmark coordinates or weights.
"""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from running_contact_validation.biomechanics import foot_kinematics as fk
from running_contact_validation.biomechanics import foot_projection as fp
from running_contact_validation.biomechanics import foot_registration as fr
from running_contact_validation.biomechanics import segment_kinematics as sk
from running_contact_validation.dynamics.shoe_interface import (
    check_kinematic_consistency,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "data" / "models" / "rajagopal2016" / "Rajagopal2016.osim"
SYNTH = "synthetic test landmarks (not an approved landmark set)"
WHY = "test only: spread over the attachment region"
EST = {"r": "estimated", "l": "estimated"}

ROUND_OFF = 1e-12
FD_RTOL = 1e-6

#: Illustrative calcn points (template RCAL, RTOE and RMT5 locations, plus a navicular-like point) and toes points.
CALCN_PTS = np.array([[-0.025, 0.02, -0.005], [0.205, 0.0297, -0.03], [0.145, 0.0249, 0.059], [0.09, 0.03, -0.02]])
TOES_PTS = np.array([[0.05, -0.005, -0.03], [0.04, -0.005, 0.03], [0.02, 0.0, 0.0]])


@pytest.fixture(scope="module")
def template():
    model = sk.SegmentKinematicModel(TEMPLATE)
    return model, fk.foot_topology(model)


def stride(model, t, mtp_amp=0.3):
    w = 2 * np.pi / 0.7
    q = {c: 0.0 for c in model.coordinates}
    qd = {c: 0.0 for c in model.coordinates}
    q["pelvis_ty"] = 0.95
    q["pelvis_tx"], qd["pelvis_tx"] = 3.0 * t, 3.0
    for s, ph in (("r", 0.0), ("l", np.pi)):
        for c, (a, b, p0) in {"hip_flexion": (0.25, 0.45, 0.0), "knee_angle": (0.8, 0.6, -1.5),
                              "ankle_angle": (-0.05, 0.3, 0.8), "mtp_angle": (0.0, mtp_amp, 0.4)}.items():
            q[f"{c}_{s}"] = a + b * math.sin(w * t + ph + p0)
            qd[f"{c}_{s}"] = b * w * math.cos(w * t + ph + p0)
    return q, qd


def feet_at(model, top, t):
    q, qd = stride(model, t)
    return fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)


def registered_set(body: fk.FootBodyKinematics, pts, weights=None, offset=(0.0, 0.0, 0.0)):
    """Synthetic 'registration': shoe-frame reference = lab coordinates at a reference sample (+ offset)."""
    ref = np.array([body.point(x)[0] for x in pts]) + np.asarray(offset)
    w = np.ones(len(pts)) if weights is None else np.asarray(weights, float)
    return fp.LandmarkSet(body.body, tuple(f"L{i}" for i in range(len(pts))), pts, ref, w, WHY, SYNTH)


def planar_body(alpha, alpha_dot, p, v, name="calcn_r") -> fk.FootBodyKinematics:
    """A rigid body in exact planar motion: R = Rz(alpha), origin p in the x-y plane; q = (x, y, alpha)."""
    R = Rotation.from_euler("z", alpha).as_matrix()
    jw = np.zeros((3, 3))
    jw[2, 2] = 1.0
    jo = np.zeros((3, 3))
    jo[0, 0] = jo[1, 1] = 1.0
    qd = np.array([v[0], v[1], alpha_dot])
    return fk.FootBodyKinematics(name, "rearfoot_r", "proximal", ("x", "y", "alpha"), R,
                                 np.array([p[0], p[1], 0.0]), jw @ qd, jo @ qd, jw, jo, qd)


# ---------------------------------------------------------------------------


def test_reference_pose_maps_to_attachment_origin():
    ref = planar_body(0.3, 0.0, (0.1, 0.2), (0, 0))
    lm = registered_set(ref, CALCN_PTS)
    origin = np.array([0.05, 0.03])
    pose = fp.project_attachment(ref, lm, origin)
    assert abs(pose.angle_rad) < ROUND_OFF and np.allclose(pose.position_m, origin, atol=ROUND_OFF)
    assert pose.rms_residual_m < ROUND_OFF and pose.conditioning == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(pose.out_of_plane_z_m, 0.0, atol=ROUND_OFF)
    assert pose.approval == fp.APPROVAL_D12


def test_planar_motion_is_exact_and_independent_of_landmark_selection_and_weights():
    ref = planar_body(0.3, 0.0, (0.1, 0.2), (0, 0))
    lm = registered_set(ref, CALCN_PTS)
    origin = np.array([0.05, 0.03])
    body = planar_body(0.3 + 0.4, 2.5, (0.6, 0.15), (3.0, -0.4))
    pose = fp.project_attachment(body, lm, origin)
    # Exact: the shoe frame moves with the body's planar rigid motion.
    rot = Rotation.from_euler("z", 0.4).as_matrix()[:2, :2]
    p_ref, p_now = np.array([0.1, 0.2]), np.array([0.6, 0.15])
    r_exact = p_now + rot @ (origin - p_ref)
    assert pose.angle_rad == pytest.approx(0.4, abs=ROUND_OFF)
    assert np.allclose(pose.position_m, r_exact, atol=ROUND_OFF)
    assert pose.angular_velocity_rad_s == pytest.approx(2.5, abs=ROUND_OFF)  # = omega_z only for planar motion
    v_exact = np.array([3.0, -0.4]) + 2.5 * np.array([-(r_exact - p_now)[1], (r_exact - p_now)[0]])
    assert np.allclose(pose.velocity_m_s, v_exact, atol=1e-12)
    assert pose.rms_residual_m < ROUND_OFF
    sens = fp.projection_sensitivity(body, lm, origin)
    for table in ("leave_one_out", "weight_perturbation"):
        assert sens[table] and all(v["angle_rad"] < 1e-13 and v["position_m"] < 1e-13
                                   for v in sens[table].values())


def test_projection_minimizes_the_weighted_procrustes_objective(template):
    model, top = template
    lm = registered_set(feet_at(model, top, 0.0)["r"].proximal, CALCN_PTS, weights=[1.0, 2.0, 0.5, 1.5])
    body = feet_at(model, top, 0.23)["r"].proximal
    pose = fp.project_attachment(body, lm, (0.05, 0.0))
    a = lm.reference_S_m[:, :2]
    b = np.array([body.point(x)[0][:2] for x in lm.x_B_m])
    w = lm.weights

    def obj(th):
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        a_bar, b_bar = w @ a / w.sum(), w @ b / w.sum()
        return float(np.sum(w * np.sum(((a - a_bar) @ rot.T + b_bar - b) ** 2, axis=1)))
    best = minimize_scalar(obj, bounds=(pose.angle_rad - 0.5, pose.angle_rad + 0.5), method="bounded",
                           options={"xatol": 1e-12})
    assert pose.angle_rad == pytest.approx(best.x, abs=1e-8)
    assert math.sqrt(obj(pose.angle_rad) / w.sum()) == pytest.approx(pose.rms_residual_m, rel=1e-12)


@pytest.mark.parametrize("side,role,pts", [("r", "proximal", CALCN_PTS), ("r", "distal", TOES_PTS),
                                           ("l", "proximal", CALCN_PTS * [1, 1, -1]),
                                           ("l", "distal", TOES_PTS * [1, 1, -1])])
def test_analytic_rates_and_jacobians_match_finite_differences_of_the_projection(template, side, role, pts):
    model, top = template
    lm = registered_set(getattr(feet_at(model, top, 0.0)[side], role), pts, weights=np.linspace(0.6, 1.4, len(pts)))
    origin = (0.12, 0.01)
    h = 1e-6
    for t in (0.11, 0.37, 0.58):
        q, qd = stride(model, t)
        st = model.evaluate(q, qd)
        pose = fp.project_attachment(getattr(fk.bilateral_foot_kinematics(st, top, EST)[side], role), lm, origin)
        pp = fp.project_attachment(getattr(feet_at(model, top, t + h)[side], role), lm, origin)
        pm = fp.project_attachment(getattr(feet_at(model, top, t - h)[side], role), lm, origin)
        dth = (pp.angle_rad - pm.angle_rad) / (2 * h)
        dr = (pp.position_m - pm.position_m) / (2 * h)
        assert pose.angular_velocity_rad_s == pytest.approx(dth, rel=FD_RTOL, abs=1e-7)
        assert np.allclose(pose.velocity_m_s, dr, rtol=FD_RTOL, atol=1e-7)
        qv = st.qdot
        assert pose.angular_velocity_rad_s == pytest.approx(float(pose.J_angle @ qv), abs=1e-13)
        assert np.allclose(pose.velocity_m_s, pose.J_position @ qv, atol=1e-13)
        # Jacobian columns against coordinate-wise finite differences.
        for c in ("hip_flexion_" + side, "ankle_angle_" + side, "mtp_angle_" + side, "pelvis_tilt"):
            k = model.coordinates.index(c)
            qp, qm = dict(q), dict(q)
            qp[c] += h
            qm[c] -= h
            fpp = fp.project_attachment(getattr(fk.bilateral_foot_kinematics(model.evaluate(qp), top, EST)[side],
                                                role), lm, origin)
            fmm = fp.project_attachment(getattr(fk.bilateral_foot_kinematics(model.evaluate(qm), top, EST)[side],
                                                role), lm, origin)
            assert pose.J_angle[k] == pytest.approx((fpp.angle_rad - fmm.angle_rad) / (2 * h), abs=1e-7)
            assert np.allclose(pose.J_position[:, k], (fpp.position_m - fmm.position_m) / (2 * h), atol=1e-7)


def test_projected_rate_is_not_the_3d_sagittal_angular_velocity(template):
    model, top = template
    lm = registered_set(feet_at(model, top, 0.0)["r"].distal, TOES_PTS)
    diffs = []
    for t in np.linspace(0.05, 0.65, 13):
        f = feet_at(model, top, t)["r"].distal
        pose = fp.project_attachment(f, lm, (0.0, 0.0))
        diffs.append(abs(pose.angular_velocity_rad_s - f.omega_rad_s[2]))
        assert pose.rms_residual_m > 1e-6  # genuine 3D motion leaves an in-plane misfit
        assert np.abs(pose.out_of_plane_z_m).max() > 1e-4
        assert np.linalg.norm(pose.out_of_plane_omega_rad_s) > 0.0
    assert max(diffs) > 1e-2  # substituting omega_z would be wrong by this much


def test_sensitivity_to_landmark_selection_and_weighting_is_reported_and_continuous(template):
    model, top = template
    lm = registered_set(feet_at(model, top, 0.0)["r"].proximal, CALCN_PTS)
    body = feet_at(model, top, 0.41)["r"].proximal
    big = fp.projection_sensitivity(body, lm, (0.05, 0.0), 0.2)
    small = fp.projection_sensitivity(body, lm, (0.05, 0.0), 0.02)
    assert set(big["leave_one_out"]) == set(lm.names) and set(big["weight_perturbation"]) == set(lm.names)
    assert max(v["angle_rad"] for v in big["leave_one_out"].values()) > 1e-5
    for name in lm.names:
        a_big, a_small = big["weight_perturbation"][name]["angle_rad"], small["weight_perturbation"][name]["angle_rad"]
        assert a_big > 0 and a_small < 0.2 * a_big  # linear response (ratio ~0.1), no jumps
    # Invariances: uniform weight scaling and landmark order do not change the pose.
    base = big["base"]
    scaled = fp.project_attachment(body, lm.with_weights(lm.weights * 7.3), (0.05, 0.0))
    perm = fp.project_attachment(body, lm.subset([2, 0, 3, 1]), (0.05, 0.0))
    for p in (scaled, perm):
        assert p.angle_rad == pytest.approx(base.angle_rad, abs=1e-14)
        assert np.allclose(p.position_m, base.position_m, atol=1e-15)


def test_projected_history_is_a_consistent_fe09_attachment_motion(template):
    model, top = template
    lm = registered_set(feet_at(model, top, 0.0)["r"].proximal, CALCN_PTS)
    t = np.linspace(0.0, 0.7, 281)
    poses = [fp.project_attachment(feet_at(model, top, tt)["r"].proximal, lm, (0.05, 0.0)) for tt in t]
    motion = fp.attachment_motion(t, poses)
    rep = check_kinematic_consistency(motion)
    assert all(v < 1e-3 for v in rep.values())
    res = np.array([p.rms_residual_m for p in poses])
    assert res.shape == (281,) and np.all(np.isfinite(res))  # per-sample residuals reported


def test_landmark_set_requires_justification_provenance_and_rejects_force_sources():
    pts = CALCN_PTS[:3]
    with pytest.raises(fp.ProjectionError, match="justification"):
        fp.LandmarkSet("calcn_r", ("a", "b", "c"), pts, pts, np.ones(3), " ", SYNTH)
    with pytest.raises(fp.ProjectionError, match="provenance"):
        fp.LandmarkSet("calcn_r", ("a", "b", "c"), pts, pts, np.ones(3), WHY, "")
    for bad in ("weights tuned to running GRF", "chosen to match COP", "dynamic trial"):
        with pytest.raises(fp.ProjectionError, match="independent static"):
            fp.LandmarkSet("calcn_r", ("a", "b", "c"), pts, pts, np.ones(3), WHY, bad)
    with pytest.raises(fp.ProjectionError, match="positive"):
        fp.LandmarkSet("calcn_r", ("a", "b", "c"), pts, pts, np.array([1.0, 0.0, 1.0]), WHY, SYNTH)
    with pytest.raises(fp.ProjectionError, match="coincide"):
        fp.LandmarkSet("calcn_r", ("a", "b"), pts[:2], np.array([[0.1, 0.0, 0.0], [0.1, 0.0, 0.05]]),
                       np.ones(2), WHY, SYNTH)
    lm = fp.LandmarkSet("calcn_r", ("a", "b", "c"), pts, pts, np.ones(3), WHY, SYNTH)
    with pytest.raises(fp.ProjectionError, match="not 'toes_r'"):
        fp.project_attachment(planar_body(0, 0, (0, 0), (0, 0), name="toes_r"), lm, (0, 0))


def test_landmark_set_from_registration_fit():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 3)) * 0.05
    rot = Rotation.from_rotvec([0.0, 0.0, 0.2]).as_matrix()
    y = x @ rot.T + [0.1, 0.02, 0.0]
    fit = fr.fit_rigid_registration("calcn_r", ("a", "b", "c", "d"), x, y, 1e-3, "synthetic static digitization")
    lm = fp.landmark_set_from_registration(fit, ("a", "b", "c", "d"), x, np.ones(4), WHY)
    assert np.allclose(lm.reference_S_m, y, atol=1e-13) and lm.body == "calcn_r"


def test_projection_module_reads_no_validation_force_data():
    tree = ast.parse(pathlib.Path(fp.__file__).read_text())
    mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    assert not any(m.startswith("running_contact_validation.validation") for m in mods)
