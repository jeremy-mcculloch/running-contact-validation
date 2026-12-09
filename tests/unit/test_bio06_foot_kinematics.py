"""BIO-06 verification: bilateral two-rigid-body foot kinematics, MTP status and registration.

Oracles: an independent SciPy forward model of a synthetic articulated foot
(written here), finite differences of positions, the exactly mirror-symmetric
Rajagopal 2016 template, and closed-form rigid transforms. All data are
synthetic; nothing reads force data.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from running_contact_validation.biomechanics import foot_kinematics as fk
from running_contact_validation.biomechanics import foot_registration as fr
from running_contact_validation.biomechanics import segment_kinematics as sk
from running_contact_validation.biomechanics.inverse_kinematics import (
    approved_sagittal_settings,
)
from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bio05_fixtures as fx

TEMPLATE = ROOT / "data" / "models" / "rajagopal2016" / "Rajagopal2016.osim"

#: Declared tolerances.
ROUND_OFF = 1e-12  # poses (m, matrix entries) and analytic rates against the independent model
FD_RTOL = 1e-7  # central differences, step 1e-6
SYMMETRY_TOL = 1e-12  # Rajagopal 2016 bodies/offsets are mirror-symmetric to round-off ...
#: ... except the MTP parent offset, whose X orientation is -3.14159 (pi to 5 digits) on BOTH sides, so
#: mirroring leaves a 2 * 2.65e-6 rad difference (a property of the file, not of this code).
MTP_FILE_ASYMMETRY_TOL = 1e-5

# Synthetic foot geometry (body-fixed XYZ orientations, metres)
ANKLE = ((0.0, -0.9, 0.08), (0.17, -0.1, 0.02), (0.0, 0.03, 0.0))
SUBTALAR = ((-0.05, -0.04, 0.008), (0.1, 0.3, -0.2))
MTP = ((0.18, -0.002, 0.001), (-3.14159, 0.62, 0.0), (0.0, 0.0, 0.0))


def _mirror_t(t):
    return (t[0], t[1], -t[2])


def _mirror_o(o):
    return (-o[0], -o[1], o[2])


def foot_model(rng: np.random.Generator) -> bytes:
    bodies = [fx.body_xml("base", 10.0, (0, 0, 0), fx.random_inertia(rng))]
    joints = [fx.root_joint("base")]
    for s, mt, mo in (("r", lambda t: t, lambda o: o), ("l", _mirror_t, _mirror_o)):
        for b in ("talus", "calcn", "toes"):
            bodies.append(fx.body_xml(f"{b}_{s}", float(rng.uniform(0.1, 1.5)), rng.normal(size=3) * 0.02,
                                      fx.random_inertia(rng, 0.01)))
        joints.append(fx.pin_joint(f"ankle_{s}", "base", f"talus_{s}", f"ankle_angle_{s}", mt(ANKLE[0]),
                                   mo(ANKLE[1]), mt(ANKLE[2])))
        joints.append(fx.weld_joint(f"subtalar_{s}", f"talus_{s}", f"calcn_{s}", mt(SUBTALAR[0]), mo(SUBTALAR[1])))
        joints.append(fx.pin_joint(f"mtp_{s}", f"calcn_{s}", f"toes_{s}", f"mtp_angle_{s}", mt(MTP[0]),
                                   mo(MTP[1]), mt(MTP[2])))
    return fx.model_xml(bodies, joints)


def _xyz(a) -> np.ndarray:
    return Rotation.from_euler("XYZ", a).as_matrix()


def _rz(a) -> np.ndarray:
    return Rotation.from_euler("z", a).as_matrix()


def independent_foot_poses(q: dict) -> dict:
    """Independent forward model of :func:`foot_model` (SciPy rotations)."""
    r0 = (Rotation.from_euler("z", q["root_tilt"]) * Rotation.from_euler("x", q["root_list"])
          * Rotation.from_euler("y", q["root_rot"])).as_matrix()
    p0 = np.array([q["root_tx"], q["root_ty"], q["root_tz"]])
    out = {}
    for s, mt, mo in (("r", lambda t: t, lambda o: o), ("l", _mirror_t, _mirror_o)):
        def pin(rp, pp, pt, po, ct, angle):
            r = rp @ _xyz(po) @ _rz(angle) @ _xyz(po).T  # pin_joint uses the parent orientation for the child offset
            return r, pp + rp @ np.array(pt) - r @ np.array(ct)
        rt, pt = pin(r0, p0, mt(ANKLE[0]), mo(ANKLE[1]), mt(ANKLE[2]), q[f"ankle_angle_{s}"])
        rc = rt @ _xyz(mo(SUBTALAR[1]))  # weld: child offset is identity in the fixture
        pc = pt + rt @ np.array(mt(SUBTALAR[0]))
        rd, pd = pin(rc, pc, mt(MTP[0]), mo(MTP[1]), mt(MTP[2]), q[f"mtp_angle_{s}"])
        out[f"calcn_{s}"] = (rc, pc)
        out[f"toes_{s}"] = (rd, pd)
    return out


@pytest.fixture(scope="module")
def synth():
    xml = foot_model(np.random.default_rng(6))
    model = sk.SegmentKinematicModel(xml, fixed_coordinates={}, root_rotation="root_tilt")
    return model, fk.foot_topology(model)


@pytest.fixture(scope="module")
def template():
    model = sk.SegmentKinematicModel(TEMPLATE)
    return model, fk.foot_topology(model)


def _random_q(model, rng, amp=0.5):
    return ({c: float(rng.uniform(-amp, amp)) for c in model.coordinates},
            {c: float(rng.uniform(-3, 3)) for c in model.coordinates})


def _template_q(model, rng):
    q = {c: float(rng.uniform(-0.3, 0.3)) for c in model.coordinates}
    q["pelvis_ty"] = 0.95
    for s in fk.SIDES:
        q[f"knee_angle_{s}"] = float(rng.uniform(0.1, 1.5))
    return q, {c: float(rng.uniform(-3, 3)) for c in model.coordinates}


EST = {"r": "estimated", "l": "estimated"}


# ---------------------------------------------------------------------------
# Mapping and topology
# ---------------------------------------------------------------------------


def test_approved_mapping_is_calcn_proximal_and_toes_distal():
    maps = fk.approved_foot_mappings()
    for s in fk.SIDES:
        m = maps[s]
        assert (m.proximal_body, m.proximal_id, m.distal_body, m.distal_id) == (
            f"calcn_{s}", f"rearfoot_{s}", f"toes_{s}", f"toes_{s}")
        assert (m.mtp_joint, m.mtp_coordinate, m.mtp_id, m.mtp_model_to_project_sign) == (
            f"mtp_{s}", f"mtp_angle_{s}", f"theta.mtp_{s}", 1)
        assert "metatarsal" in m.note and "no independent" in m.note


def test_template_topology_two_rigid_bodies_oblique_mtp_and_mirror_symmetry(template):
    _, top = template
    r, left = top["r"], top["l"]
    for t in (r, left):
        assert t.proximal_parent == f"talus_{t.mapping.side}"
        assert t.proximal_joint_coordinates == (f"subtalar_angle_{t.mapping.side}",)
        assert np.isclose(np.linalg.norm(t.mtp_axis_P), 1.0, atol=1e-15)
        assert np.degrees(t.mtp_axis_angle_from_lab_z_default_rad) == pytest.approx(35.5, abs=0.1)
    mirror = np.diag([1.0, 1.0, -1.0])
    # Axial vectors mirror as -M a; the MTP axis is only defined up to sign by the joint.
    assert np.allclose(left.mtp_axis_P, -mirror @ r.mtp_axis_P, atol=MTP_FILE_ASYMMETRY_TOL)
    assert not np.allclose(left.mtp_axis_P, -mirror @ r.mtp_axis_P, atol=1e-7)  # the documented file asymmetry
    assert np.allclose(left.mtp_center_P_m, mirror @ r.mtp_center_P_m, atol=SYMMETRY_TOL)


def test_topology_rejects_metatarsal_body_or_non_pin_mtp(synth):
    rng = np.random.default_rng(1)
    xml = foot_model(rng).decode()
    extra = fx.body_xml("metatarsal_r", 0.1, (0, 0, 0), fx.random_inertia(rng, 0.01))
    joint = fx.weld_joint("met_r", "calcn_r", "metatarsal_r", (0.1, 0, 0), (0, 0, 0))
    bad = xml.replace("</objects></BodySet>", extra + "</objects></BodySet>").replace(
        "</objects></JointSet>", joint + "</objects></JointSet>")
    with pytest.raises(fk.FootKinematicsError, match="two-rigid-body"):
        fk.foot_topology(OsimKinematics(bad.encode()))
    weld = xml.replace('<PinJoint name="mtp_r">', '<WeldJoint name="mtp_r">')
    i = weld.index('<WeldJoint name="mtp_r">')
    j = weld.index("</PinJoint>", i)
    weld = weld[:j] + "</WeldJoint>" + weld[j + len("</PinJoint>"):]
    with pytest.raises(fk.FootKinematicsError, match="PinJoint"):
        fk.foot_topology(OsimKinematics(weld.encode()))


# ---------------------------------------------------------------------------
# Poses, velocities and Jacobians
# ---------------------------------------------------------------------------


def test_synthetic_poses_match_independent_forward_model(synth):
    model, top = synth
    rng = np.random.default_rng(2)
    for _ in range(5):
        q, qd = _random_q(model, rng)
        feet = fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)
        ref = independent_foot_poses(q)
        for s in fk.SIDES:
            for body in (feet[s].proximal, feet[s].distal):
                r, p = ref[body.body]
                assert np.allclose(body.R_LB, r, atol=ROUND_OFF, rtol=0)
                assert np.allclose(body.p_LB_m, p, atol=ROUND_OFF, rtol=0)


def test_synthetic_velocities_match_finite_differences_of_independent_model(synth):
    model, top = synth
    rng = np.random.default_rng(3)
    q, qd = _random_q(model, rng)
    feet = fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)
    h = 1e-6
    qp = {c: q[c] + h * qd[c] for c in q}
    qm = {c: q[c] - h * qd[c] for c in q}
    rp, rm = independent_foot_poses(qp), independent_foot_poses(qm)
    for s in fk.SIDES:
        for body in (feet[s].proximal, feet[s].distal):
            dr = (rp[body.body][0] - rm[body.body][0]) / (2 * h)
            w_hat = dr @ body.R_LB.T
            w = np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]])
            v = (rp[body.body][1] - rm[body.body][1]) / (2 * h)
            assert np.allclose(body.omega_rad_s, w, rtol=FD_RTOL, atol=FD_RTOL * np.abs(w).max())
            assert np.allclose(body.v_origin_m_s, v, rtol=FD_RTOL, atol=FD_RTOL * np.abs(v).max())


@pytest.mark.parametrize("which", ["synthetic", "template"])
def test_point_jacobian_velocities_agree_with_finite_differences(which, synth, template):
    model, top = synth if which == "synthetic" else template
    rng = np.random.default_rng(4)
    q, qd = _random_q(model, rng) if which == "synthetic" else _template_q(model, rng)
    pts = {"proximal": np.array([0.15, -0.02, 0.03]), "distal": np.array([0.04, -0.01, 0.01])}
    feet = fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)
    h = 1e-6
    fp = fk.bilateral_foot_kinematics(model.evaluate({c: q[c] + h * qd[c] for c in q}, qd), top, EST)
    fm = fk.bilateral_foot_kinematics(model.evaluate({c: q[c] - h * qd[c] for c in q}, qd), top, EST)
    for s in fk.SIDES:
        for role in ("proximal", "distal"):
            _, v, jac = getattr(feet[s], role).point(pts[role])
            v_fd = (getattr(fp[s], role).point(pts[role])[0] - getattr(fm[s], role).point(pts[role])[0]) / (2 * h)
            assert np.allclose(v, jac @ np.array([qd[c] for c in model.coordinates]), atol=1e-14)
            assert np.allclose(v, v_fd, rtol=FD_RTOL, atol=FD_RTOL * np.abs(v_fd).max())


def test_mtp_rotation_moves_distal_relative_to_proximal_and_zero_recovers_rigid_limit(synth):
    model, top = synth
    rng = np.random.default_rng(5)
    q, qd = _random_q(model, rng)
    po = _xyz(MTP[1])
    for s in fk.SIDES:
        q0, qd0 = dict(q), dict(qd)
        q0[f"mtp_angle_{s}"], qd0[f"mtp_angle_{s}"] = 0.0, 0.0
        f0 = fk.bilateral_foot_kinematics(model.evaluate(q0, qd0), top, EST)[s]
        po_s = po if s == "r" else _xyz(_mirror_o(MTP[1]))
        # Zero MTP angle and rate: distal pose is the fixed rigid relative pose, no relative rotation.
        assert np.allclose(f0.relative_rotation, np.eye(3), atol=ROUND_OFF)
        assert np.allclose(f0.relative_angular_velocity_P, 0.0, atol=ROUND_OFF)
        x_tip = np.array([0.05, 0.0, 0.0])
        _, v_tip, _ = f0.distal.point(x_tip)
        x_l = f0.distal.point(x_tip)[0]
        v_rigid = f0.proximal.v_origin_m_s + np.cross(f0.proximal.omega_rad_s, x_l - f0.proximal.p_LB_m)
        assert np.allclose(v_tip, v_rigid, atol=1e-12)
        # Non-zero MTP: relative rotation about the body-fixed MTP axis by exactly the angle.
        f = fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)[s]
        th, thd = q[f"mtp_angle_{s}"], qd[f"mtp_angle_{s}"]
        assert np.allclose(f.relative_rotation, po_s @ _rz(th) @ po_s.T, atol=ROUND_OFF)
        assert np.allclose(f.relative_angular_velocity_P, top[s].mtp_axis_P * thd, atol=ROUND_OFF)
        assert not np.allclose(f.distal.R_LB, f0.distal.R_LB)
        assert np.allclose(f.proximal.R_LB, f0.proximal.R_LB, atol=0)  # proximal foot unaffected
        assert np.allclose(f.mtp_center_L_m, f.distal.point(top[s].mtp_center_D_m)[0], atol=ROUND_OFF)


def test_rigid_global_translation_and_rotation_transform_outputs_consistently(template):
    model, top = template
    rng = np.random.default_rng(7)
    q, qd = _template_q(model, rng)
    base = fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)
    dphi, dt = 0.37, np.array([0.2, -0.05, 0.0])
    q2 = dict(q)
    q2["pelvis_tilt"] += dphi
    q2["pelvis_tx"] += dt[0]
    q2["pelvis_ty"] += dt[1]
    moved = fk.bilateral_foot_kinematics(model.evaluate(q2, qd), top, EST)
    rot = _rz(dphi)
    p0 = np.array([q["pelvis_tx"], q["pelvis_ty"], 0.0])
    for s in fk.SIDES:
        for role in ("proximal", "distal"):
            a, b = getattr(base[s], role), getattr(moved[s], role)
            assert np.allclose(b.R_LB, rot @ a.R_LB, atol=ROUND_OFF)
            assert np.allclose(b.p_LB_m, p0 + dt + rot @ (a.p_LB_m - p0), atol=ROUND_OFF)
            assert np.allclose(b.omega_rad_s, rot @ a.omega_rad_s, atol=1e-11)
            # pelvis rates are unchanged: the translation rate stays, the rest rotates with the body
            w_root = np.array([0, 0, qd["pelvis_tilt"]])
            v_t = np.array([qd["pelvis_tx"], qd["pelvis_ty"], 0.0])
            v_expect = v_t + rot @ (a.v_origin_m_s - v_t - np.cross(w_root, a.p_LB_m - p0)) + np.cross(
                w_root, b.p_LB_m - p0 - dt)
            assert np.allclose(b.v_origin_m_s, v_expect, atol=1e-11)
        assert np.allclose(moved[s].relative_rotation, base[s].relative_rotation, atol=ROUND_OFF)
        assert moved[s].mtp.angle_rad == base[s].mtp.angle_rad


def test_left_right_mirror_symmetry_and_mtp_sign_convention(template):
    model, top = template
    q = {c: 0.0 for c in model.coordinates}
    q["pelvis_ty"] = 0.95
    for k, v in {"hip_flexion": 0.3, "knee_angle": 0.6, "ankle_angle": -0.2, "mtp_angle": 0.25}.items():
        q[f"{k}_r"] = q[f"{k}_l"] = v
    qd = {c: 0.0 for c in model.coordinates}
    for k, v in {"hip_flexion": 2.0, "knee_angle": -3.0, "ankle_angle": 1.5, "mtp_angle": 4.0}.items():
        qd[f"{k}_r"] = qd[f"{k}_l"] = v
    feet = fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST)
    m = np.diag([1.0, 1.0, -1.0])
    for role, tol in (("proximal", SYMMETRY_TOL), ("distal", MTP_FILE_ASYMMETRY_TOL)):
        r, left = getattr(feet["r"], role), getattr(feet["l"], role)
        assert np.allclose(left.p_LB_m, m @ r.p_LB_m, atol=tol)
        assert np.allclose(left.R_LB, m @ r.R_LB @ m, atol=tol)
        assert np.allclose(left.v_origin_m_s, m @ r.v_origin_m_s, atol=max(tol, 1e-11) * 10)
        assert np.allclose(left.omega_rad_s, -m @ r.omega_rad_s, atol=max(tol, 1e-11) * 10)  # axial vector
    # Sign: positive mtp_angle moves the toe tip downward relative to the foot (name_mapping.json).
    tip = np.array([0.05, 0.0, 0.0])
    for s in fk.SIDES:
        q0 = dict(q)
        q0[f"mtp_angle_{s}"] = 0.0
        y0 = fk.bilateral_foot_kinematics(model.evaluate(q0), top, EST)[s].distal.point(tip)[0][1]
        q1 = dict(q0)
        q1[f"mtp_angle_{s}"] = 0.2
        y1 = fk.bilateral_foot_kinematics(model.evaluate(q1), top, EST)[s].distal.point(tip)[0][1]
        assert y1 < y0
        assert feet[s].mtp.project_angle_rad == feet[s].mtp.angle_rad == 0.25


# ---------------------------------------------------------------------------
# MTP status, observability, data isolation
# ---------------------------------------------------------------------------


def test_mtp_status_from_ik_settings_and_unobserved_cannot_be_prescribed(synth):
    assert fk.mtp_status_from_ik_settings(approved_sagittal_settings("t")) == {"r": "unobserved", "l": "unobserved"}
    assert fk.mtp_status_from_ik_settings(approved_sagittal_settings("t", toe_segment_markers=True)) == EST
    xml = foot_model(np.random.default_rng(6))
    fixed = sk.SegmentKinematicModel(xml, fixed_coordinates={"mtp_angle_r": 0.0, "mtp_angle_l": 0.0},
                                     root_rotation="root_tilt")
    top = fk.foot_topology(fixed)
    q, qd = _random_q(fixed, np.random.default_rng(8))
    feet = fk.bilateral_foot_kinematics(fixed.evaluate(q, qd), top, {"r": "unobserved", "l": "unobserved"})
    for s in fk.SIDES:
        ch = feet[s].mtp
        assert ch.status == "unobserved" and ch.ik_convention == fk.FIXED_FOR_IK
        assert not ch.is_physical_trajectory
        with pytest.raises(fk.UnobservedMTPError):
            ch.prescribed_trajectory()
    with pytest.raises(fk.FootKinematicsError, match="held fixed"):
        fk.bilateral_foot_kinematics(fixed.evaluate(q, qd), top, EST)
    model, top2 = synth
    q2, qd2 = _random_q(model, np.random.default_rng(9))
    with pytest.raises(fk.FootKinematicsError, match="non-zero"):
        fk.bilateral_foot_kinematics(model.evaluate(q2, qd2), top2, {"r": "unobserved", "l": "estimated"})
    with pytest.raises(fk.FootKinematicsError, match="no default"):
        fk.bilateral_foot_kinematics(model.evaluate(q2, qd2), top2, {"r": "estimated"})
    est = fk.bilateral_foot_kinematics(model.evaluate(q2, qd2), top2, EST)
    assert est["r"].mtp.prescribed_trajectory() == (q2["mtp_angle_r"], qd2["mtp_angle_r"])


def test_template_marker_set_leaves_mtp_unobservable_and_toe_marker_makes_it_observable(template):
    model, _ = template
    kin = model.kinematics
    free = approved_sagittal_settings("t", toe_segment_markers=True).free_coordinates
    q = {c: 0.0 for c in kin.independent_coordinates}
    q.update({"pelvis_ty": 0.95, "knee_angle_r": 0.4, "knee_angle_l": 0.4})
    obs = fk.mtp_observability(kin, tuple(kin.markers), free, q)
    for s in fk.SIDES:
        assert obs[s].toe_markers == () and obs[s].column_norm_m == 0.0 and not obs[s].observable
    xml = TEMPLATE.read_bytes().decode()
    extra = ('<Marker name="RHLX"><socket_parent_frame>/bodyset/toes_r</socket_parent_frame>'
             '<location>0.05 0.0 0.0</location></Marker>')
    i = xml.index("<MarkerSet")
    i = xml.index("<objects>", i) + len("<objects>")
    kin2 = OsimKinematics((xml[:i] + extra + xml[i:]).encode())
    obs2 = fk.mtp_observability(kin2, tuple(kin2.markers), free, q)
    assert obs2["r"].toe_markers == ("RHLX",) and obs2["r"].observable
    assert obs2["r"].column_norm_m > 0.01 and obs2["r"].independence > 0.5
    assert not obs2["l"].observable


def test_out_of_plane_motion_is_quantified_and_projection_candidates_agree_only_when_planar(template, synth):
    model, top = template
    t = np.linspace(0.0, 0.7, 36)
    w = 2 * np.pi / 0.7
    states = []
    for tt in t:
        q = {c: 0.0 for c in model.coordinates}
        qd = {c: 0.0 for c in model.coordinates}
        q["pelvis_ty"] = 0.95
        for s, ph in (("r", 0.0), ("l", np.pi)):
            for c, a, b in (("hip_flexion", 0.3, 0.5), ("knee_angle", 0.9, 0.7), ("ankle_angle", -0.1, 0.3),
                            ("mtp_angle", 0.0, 0.3)):
                q[f"{c}_{s}"] = a + b * np.sin(w * tt + ph)
                qd[f"{c}_{s}"] = b * w * np.cos(w * tt + ph)
        states.append(fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, EST))
    pts = np.array([[-0.025, 0.02, -0.005], [0.205, 0.0297, -0.03], [0.145, 0.0249, 0.059]])  # RCAL/RTOE/RMT5
    for role in ("proximal", "distal"):
        b = [getattr(f["r"], role) for f in states]
        rep = fk.out_of_plane_report(np.array([x.R_LB for x in b]), np.array([x.p_LB_m for x in b]),
                                     np.array([x.omega_rad_s for x in b]), np.array([x.v_origin_m_s for x in b]),
                                     pts)
        assert rep["max_abs_z_excursion_m"] > 1e-3 and rep["max_tilt_rad"] > 1e-2
        cand = fk.planar_projection_candidates(np.array([x.R_LB for x in b]), np.array([x.p_LB_m for x in b]), pts)
        assert set(cand) == {"axis_projection", "euler_z_first", "planar_procrustes"}
        assert fk.projection_spread(cand)["max_angle_difference_rad"] > 1e-4
    # Purely planar motion (rotation about z, translation in x-y): no out-of-plane motion, candidates agree.
    ang = 0.6 * np.sin(np.linspace(0, 3, 20))
    R = np.array([_rz(a) for a in ang])
    p = np.stack([np.linspace(0, 1, 20), 0.1 * np.cos(ang), np.zeros(20)], axis=1)
    om = np.zeros((20, 3))
    rep = fk.out_of_plane_report(R, p, om, np.zeros((20, 3)), pts)
    assert rep["max_abs_z_excursion_m"] < 1e-15 and rep["max_tilt_rad"] < 1e-7
    spread = fk.projection_spread(fk.planar_projection_candidates(R, p, pts))
    assert spread["max_angle_difference_rad"] < 1e-12 and spread["max_position_difference_m"] < 1e-12


def test_prediction_side_modules_do_not_import_validation_force_data():
    for mod in (fk, fr):
        tree = ast.parse(pathlib.Path(mod.__file__).read_text())
        names = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
        names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not any("validation" in n.split(".")[1:] for n in names if n.startswith("running_contact"))


# ---------------------------------------------------------------------------
# Registration (proposed method)
# ---------------------------------------------------------------------------


def test_registration_fit_recovers_known_transform_and_reports_uncertainty():
    rng = np.random.default_rng(11)
    rot = Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix()
    t = np.array([0.03, 0.01, -0.02])
    x = rng.normal(size=(6, 3)) * 0.05
    y = x @ rot.T + t
    names = tuple(f"L{i}" for i in range(6))
    fit = fr.fit_rigid_registration("calcn_r", names, x, y, 1e-3, "synthetic static digitization")
    assert np.allclose(fit.R, rot, atol=1e-13) and np.allclose(fit.t_m, t, atol=1e-14)
    assert fit.rms_residual_m < 1e-14
    sigma = 5e-4
    est = []
    for _ in range(400):
        fit_n = fr.fit_rigid_registration("calcn_r", names, x, y + rng.normal(size=y.shape) * sigma, sigma,
                                          "synthetic static digitization")
        est.append(fit_n.t_m)
    sd_mc = np.std(np.array(est), axis=0)
    fit_s = fr.fit_rigid_registration("calcn_r", names, x, y, sigma, "synthetic static digitization")
    assert np.allclose(sd_mc, fit_s.translation_sd_m, rtol=0.15)
    assert fit_s.point_sd_m([0, 0, 0]).shape == (3,)
    assert "PROPOSED" in fit.status
    with pytest.raises(fr.RegistrationError, match="collinear"):
        fr.fit_rigid_registration("toes_r", names[:3], np.outer(np.arange(3), [1.0, 0, 0]), y[:3], sigma, "static")
    with pytest.raises(fr.RegistrationError, match="static"):
        fr.fit_rigid_registration("toes_r", names, x, y, sigma, "dynamic running trial COP")
    with pytest.raises(fr.RegistrationError, match="required"):
        fr.fit_rigid_registration("toes_r", names, x, y, sigma, " ")
