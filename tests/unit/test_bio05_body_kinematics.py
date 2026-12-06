"""BIO-05 verification: segment kinematics, human-body COM and shape angular momentum (issue #32).

All models other than the approved template are synthetic ``.osim`` fixtures;
all coordinates and rates are synthetic. No force data are used. All
quantities are human-body only.

Independent references:

* closed-form single-body and planar two-body mechanics;
* the BIO-00 evaluator ``scripts/bio00_osim_tools.py`` (separate parser,
  complex-step derivatives, separate momentum code);
* OpenSim 4.6: the committed reference states
  ``data/models/rajagopal2016/opensim_reference_states.json`` and, when the
  ``opensim`` package is importable, live evaluation of a non-uniformly
  scaled model;
* central finite differences of positions along smooth synthetic
  trajectories (O(h^2) truncation).

Declared tolerances: closed-form, BIO-00 and OpenSim comparisons 1e-12
relative to the quantity's scale (round-off; observed <= ~1e-13);
finite-difference comparisons 1e-7 relative (h = 1e-5 s, truncation ~1e-9).
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from running_contact_validation.biomechanics import body_kinematics as bk
from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics import trajectory_fitting as tf
from running_contact_validation.biomechanics.inverse_kinematics import (
    SAGITTAL_COORDINATES,
    SECTION_33_CONFIGURATION,
)
from running_contact_validation.biomechanics.mocap import SubjectAnthropometry
from running_contact_validation.biomechanics.osim_kinematics import (
    OsimKinematics,
    _simm_spline,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools  # independent BIO-00 evaluator

REFERENCE = json.loads((ROOT / "data" / "models" / "rajagopal2016" / "opensim_reference_states.json").read_text())
TEMPLATE_XML = sc.TEMPLATE_PATH.read_bytes()
RTOL = 1e-12
FD_RTOL = 1e-7
EZ = np.array([0.0, 0.0, 1.0])


def rot(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def vee(s):
    return 0.5 * np.array([s[2, 1] - s[1, 2], s[0, 2] - s[2, 0], s[1, 0] - s[0, 1]])


def xyz(a):
    return rot([1, 0, 0], a[0]) @ rot([0, 1, 0], a[1]) @ rot([0, 0, 1], a[2])


# ---------------------------------------------------------------------------
# Synthetic .osim fixtures
# ---------------------------------------------------------------------------


def _v(x):
    return " ".join(repr(float(v)) for v in x)


def _coord(name, rng=(-3.0, 3.0)):
    return f"<Coordinate name='{name}'><default_value>0</default_value><range>{rng[0]} {rng[1]}</range></Coordinate>"


def _frame(name, parent, t=(0, 0, 0), o=(0, 0, 0)):
    path = "/ground" if parent == "ground" else f"/bodyset/{parent}"
    return (f"<PhysicalOffsetFrame name='{name}'><socket_parent>{path}</socket_parent>"
            f"<translation>{_v(t)}</translation><orientation>{_v(o)}</orientation></PhysicalOffsetFrame>")


def _axis(name, coord, axis, fn="<LinearFunction name='function'><coefficients>1 0</coefficients></LinearFunction>"):
    c = f"<coordinates>{coord}</coordinates>" if coord else "<coordinates></coordinates>"
    return f"<TransformAxis name='{name}'>{c}<axis>{_v(axis)}</axis>{fn}</TransformAxis>"


def free_root(ground_orientation=(0, 0, 0), first="tilt"):
    order = {"tilt": [("pelvis_tilt", (0, 0, 1)), ("pelvis_list", (1, 0, 0)), ("pelvis_rotation", (0, 1, 0))],
             "list": [("pelvis_list", (1, 0, 0)), ("pelvis_tilt", (0, 0, 1)), ("pelvis_rotation", (0, 1, 0))]}[first]
    rots = "".join(_axis(f"rotation{k + 1}", c, a) for k, (c, a) in enumerate(order))
    trans = "".join(_axis(f"translation{k + 1}", c, a) for k, (c, a) in
                    enumerate([("pelvis_tx", (1, 0, 0)), ("pelvis_ty", (0, 1, 0)), ("pelvis_tz", (0, 0, 1))]))
    coords = "".join(_coord(c) for c in ("pelvis_tilt", "pelvis_list", "pelvis_rotation",
                                         "pelvis_tx", "pelvis_ty", "pelvis_tz"))
    return (f"<CustomJoint name='ground_pelvis'><socket_parent_frame>ground_offset</socket_parent_frame>"
            f"<socket_child_frame>pelvis_offset</socket_child_frame><coordinates>{coords}</coordinates>"
            f"<frames>{_frame('ground_offset', 'ground', o=ground_orientation)}{_frame('pelvis_offset', 'pelvis')}"
            f"</frames><SpatialTransform>{rots}{trans}</SpatialTransform></CustomJoint>")


def pin(name, parent, child, coord, t_parent, o_parent=(0, 0, 0), t_child=(0, 0, 0), o_child=(0, 0, 0)):
    return (f"<PinJoint name='{name}'><socket_parent_frame>{parent}_offset</socket_parent_frame>"
            f"<socket_child_frame>{child}_offset</socket_child_frame><coordinates>{_coord(coord)}</coordinates>"
            f"<frames>{_frame(parent + '_offset', parent, t_parent, o_parent)}"
            f"{_frame(child + '_offset', child, t_child, o_child)}</frames></PinJoint>")


def body(name, mass, com, inertia6):
    return (f"<Body name='{name}'><mass>{mass!r}</mass><mass_center>{_v(com)}</mass_center>"
            f"<inertia>{_v(inertia6)}</inertia></Body>")


def osim(bodies, joints, constraints=""):
    return (f"<OpenSimDocument Version='40000'><Model name='synthetic'><BodySet><objects>{''.join(bodies)}"
            f"</objects></BodySet><JointSet><objects>{''.join(joints)}</objects></JointSet>"
            f"<ConstraintSet><objects>{constraints}</objects></ConstraintSet><ForceSet><objects/></ForceSet>"
            f"</Model></OpenSimDocument>").encode()


PELVIS = ("pelvis", 11.0, (-0.07, 0.02, 0.01), (0.10, 0.09, 0.06, 0.004, -0.003, 0.002))
ROOT_COORDS = ("pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz")


def single_body_xml(ground_orientation=(0, 0, 0)):
    return osim([body(*PELVIS)], [free_root(ground_orientation)])


def chain_xml(ground_orientation=(0, 0, 0), first="tilt"):
    """Pelvis + thigh (pin) + shank (pin, oblique frame) + a coupled 'patella' with spline translations."""
    spline = ("<SimmSpline name='function'><x>-2 -1 0 0.5 1 2 3</x><y>0.01 0.02 0.035 0.03 0.022 0.01 -0.004</y>"
              "</SimmSpline>")
    spline2 = "<SimmSpline name='function'><x>-2 -1 0 1 2 3</x><y>-0.02 -0.03 -0.045 -0.05 -0.04 -0.03</y></SimmSpline>"
    patella = (f"<CustomJoint name='patella_j'><socket_parent_frame>thigh_offset</socket_parent_frame>"
               f"<socket_child_frame>patella_offset</socket_child_frame><coordinates>{_coord('knee_beta')}"
               f"</coordinates><frames>{_frame('thigh_offset', 'thigh', (0.01, -0.38, 0.0))}"
               f"{_frame('patella_offset', 'patella')}</frames><SpatialTransform>"
               f"{_axis('rotation1', 'knee_beta', (0, 0, 1))}{_axis('rotation2', '', (1, 0, 0), '')}"
               f"{_axis('rotation3', '', (0, 1, 0), '')}"
               f"{_axis('translation1', 'knee_beta', (1, 0, 0), spline)}"
               f"{_axis('translation2', 'knee_beta', (0, 1, 0), spline2)}"
               f"{_axis('translation3', '', (0, 0, 1), '')}</SpatialTransform></CustomJoint>")
    coupler = ("<CoordinateCouplerConstraint name='knee_beta_c'><isEnforced>true</isEnforced>"
               "<coupled_coordinates_function><LinearFunction><coefficients>-0.8 0.1</coefficients></LinearFunction>"
               "</coupled_coordinates_function><independent_coordinate_names>knee</independent_coordinate_names>"
               "<dependent_coordinate_name>knee_beta</dependent_coordinate_name><scale_factor>1</scale_factor>"
               "</CoordinateCouplerConstraint>")
    bodies = [body(*PELVIS), body("thigh", 8.0, (0.0, -0.17, 0.0), (0.12, 0.03, 0.12, 0.001, 0.0, -0.002)),
              body("shank", 3.5, (0.0, -0.19, 0.01), (0.05, 0.006, 0.05, 0.0, 0.0005, 0.0)),
              body("patella", 0.08, (0.0, 0.0, 0.0), (1e-5, 1e-5, 1e-5, 0, 0, 0))]
    joints = [free_root(ground_orientation, first),
              pin("hip", "pelvis", "thigh", "hip", (-0.06, -0.07, 0.08), (0.0, 0.0, 0.05)),
              pin("knee", "thigh", "shank", "knee", (-0.005, -0.40, 0.0), (0.03, -0.12, 0.0),
                  (0.0, 0.01, 0.0), (0.0, 0.0, 0.0)),
              patella]
    return osim(bodies, joints, coupler)


CHAIN_COORDS = (*ROOT_COORDS, "hip", "knee")
SAG_CHAIN = ("pelvis_tilt", "pelvis_tx", "pelvis_ty", "hip", "knee")
OUT_OF_PLANE_ROOT = {"pelvis_list": 0.0, "pelvis_rotation": 0.0, "pelvis_tz": 0.0}


def model3d(xml, coords):
    return bk.BodyKinematicsModel(xml, coords, {}, "synthetic fixture", root_rotation=None)


def sagittal_chain():
    return bk.BodyKinematicsModel(chain_xml(), SAG_CHAIN, OUT_OF_PLANE_ROOT, "synthetic chain")


def rand_state(model, rng, rate=2.0):
    q = {c: (rng.uniform(-0.5, 0.5) if not c.endswith(("_tx", "_ty", "_tz")) else rng.uniform(-1, 1))
         for c in model.coordinates}
    if "pelvis_ty" in q:
        q["pelvis_ty"] += 1.0
    qd = {c: rng.normal(0, rate) for c in model.coordinates}
    return q, qd


def close(a, b, scale=None, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = max(np.abs(b).max(), 1.0) if scale is None else scale
    assert np.abs(a - b).max() <= rtol * s, (np.abs(a - b).max(), rtol * s)


# ---------------------------------------------------------------------------
# Scaled approved model (synthetic subject, non-uniform factors)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scaled():
    bodies = sc.template_body_names()
    rng = np.random.default_rng(32)
    factors = {b: tuple(rng.uniform(0.85, 1.2, 3)) for b in bodies if not b.endswith(("_r", "_l"))}
    for st in sorted({b[:-2] for b in bodies if b.endswith(("_r", "_l"))}):
        factors[f"{st}_r"] = factors[f"{st}_l"] = tuple(rng.uniform(0.85, 1.2, 3))
    subj = SubjectAnthropometry("SYN05", 68.0, 1.74, "synthetic", "synthetic")
    return sc.scale_model(subj, sc.ScaleFactorSet.from_mapping(factors, "synthetic", "BIO-05 non-uniform fixture"))


@pytest.fixture(scope="module")
def sag(scaled):
    return bk.BodyKinematicsModel.from_scaled_model(scaled)


def sagittal_pose(model, rng):
    q = {}
    for c in model.coordinates:
        lo, hi = model.kin.ranges[c]
        if c == "pelvis_tx":
            lo, hi = -1.0, 1.0
        elif c == "pelvis_ty":
            lo, hi = 0.85, 1.05
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        q[c] = mid + 0.8 * half * rng.uniform(-1, 1)
    qd = {c: rng.normal(0, 1.5 if c in ("pelvis_tx", "pelvis_ty") else 4.0) for c in model.coordinates}
    return q, qd


# ---------------------------------------------------------------------------
# 1. Single rigid body
# ---------------------------------------------------------------------------


def test_single_rigid_body_recovers_com_inertia_and_angular_momentum():
    m = model3d(single_body_xml(), ROOT_COORDS)
    rng = np.random.default_rng(1)
    _, mass, com_b, i6 = PELVIS
    ib = np.array([[i6[0], i6[3], i6[4]], [i6[3], i6[1], i6[5]], [i6[4], i6[5], i6[2]]])
    for _ in range(5):
        q, qd = rand_state(m, rng)
        st = m.evaluate(q, qd)
        r = rot(EZ, q["pelvis_tilt"]) @ rot([1, 0, 0], q["pelvis_list"]) @ rot([0, 1, 0], q["pelvis_rotation"])
        p = np.array([q["pelvis_tx"], q["pelvis_ty"], q["pelvis_tz"]])
        w = (EZ * qd["pelvis_tilt"] + rot(EZ, q["pelvis_tilt"]) @ np.array([1.0, 0, 0]) * qd["pelvis_list"]
             + rot(EZ, q["pelvis_tilt"]) @ rot([1, 0, 0], q["pelvis_list"]) @ np.array([0, 1.0, 0])
             * qd["pelvis_rotation"])
        v = np.array([qd["pelvis_tx"], qd["pelvis_ty"], qd["pelvis_tz"]]) + np.cross(w, r @ com_b)
        assert st.human_mass_kg == mass
        close(st.segments["pelvis"].rotation_LB, r)
        close(st.human_com_L_m, p + r @ com_b)
        close(st.human_com_velocity_L_m_s, v)
        close(st.human_locked_inertia_about_human_com_L_kg_m2, r @ ib @ r.T)
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, r @ ib @ r.T @ w)
        close(st.human_linear_momentum_L_kg_m_s, mass * v)
        close(st.segments["pelvis"].com_rel_human_com_L_m, np.zeros(3), scale=1.0)


def test_single_rigid_body_sagittal_decomposition():
    m = bk.BodyKinematicsModel(single_body_xml(), ("pelvis_tilt", "pelvis_tx", "pelvis_ty"), OUT_OF_PLANE_ROOT,
                               "single body")
    _, _, _, i6 = PELVIS
    ib = np.array([[i6[0], i6[3], i6[4]], [i6[3], i6[1], i6[5]], [i6[4], i6[5], i6[2]]])
    for phi, phid in [(0.0, 1.0), (0.4, -2.0), (-1.1, 0.3)]:
        st = m.evaluate([phi, 0.3, 1.0], [phid, 2.0, -1.0])
        assert st.theta_coordinates == ()
        assert st.I_eff_kg_m2 == pytest.approx(ib[2, 2], rel=RTOL)  # rotation about z keeps I_zz
        assert st.h_shape_kg_m2_s == 0.0
        assert st.H_z_kg_m2_s == pytest.approx(ib[2, 2] * phid, rel=RTOL)


# ---------------------------------------------------------------------------
# 2. Two- and multi-segment articulated models
# ---------------------------------------------------------------------------


def test_planar_two_segment_closed_form():
    """Pelvis + one pin segment, sagittal: I_eff = I1 + I2 + mu |r|^2, h = (I2 + mu r.(c2 - J)) theta_dot."""
    b1 = ("pelvis", 10.0, (0.05, 0.10, 0.0), (0.2, 0.2, 0.31, 0, 0, 0))
    b2 = ("leg", 6.0, (0.02, -0.25, 0.0), (0.1, 0.1, 0.17, 0, 0, 0))
    joint_at = np.array([-0.04, -0.08, 0.0])
    xml = osim([body(*b1), body(*b2)], [free_root(), pin("hip", "pelvis", "leg", "hip", joint_at)])
    m = bk.BodyKinematicsModel(xml, ("pelvis_tilt", "pelvis_tx", "pelvis_ty", "hip"), OUT_OF_PLANE_ROOT, "2-body")
    mu = 10.0 * 6.0 / 16.0
    for phi, th, phid, thd in [(0.0, 0.0, 1.0, 0.0), (0.3, -0.7, 1.3, -2.2), (-0.5, 1.2, -0.4, 3.0)]:
        st = m.evaluate([phi, 0.1, 0.9, th], [phid, 0.5, -0.2, thd])
        r1 = rot(EZ, phi)
        c1 = np.array([0.1, 0.9, 0]) + r1 @ np.array(b1[2])
        jt = np.array([0.1, 0.9, 0]) + r1 @ joint_at
        c2 = jt + rot(EZ, phi + th) @ np.array(b2[2])
        r = c2 - c1
        assert st.I_eff_kg_m2 == pytest.approx(0.31 + 0.17 + mu * (r @ r), rel=RTOL)
        assert st.h_shape_kg_m2_s == pytest.approx((0.17 + mu * r @ (c2 - jt)) * thd, rel=RTOL, abs=1e-15)
        assert st.H_z_kg_m2_s == pytest.approx(st.I_eff_kg_m2 * phid + st.h_shape_kg_m2_s, rel=RTOL)
        close(st.human_com_L_m, (10 * c1 + 6 * c2) / 16)


def _bio00_reference(xml: bytes, tmp_path: pathlib.Path, q: dict, qd: dict, fixed: dict | None = None):
    path = tmp_path / "model.osim"
    path.write_bytes(xml)
    om = tools.load_osim(path)
    if fixed:
        om = om.with_fixed(fixed)
    ks = tools.kinematic_state(om, q)
    qdv = tools.ordered_qdot(ks, qd)
    return om, ks, tools.mass_state(om, ks, qdv)


def test_multisegment_chain_matches_independent_bio00_evaluator(tmp_path):
    m = model3d(chain_xml(), CHAIN_COORDS)
    rng = np.random.default_rng(2)
    for _ in range(6):
        q, qd = rand_state(m, rng)
        st = m.evaluate(q, qd)
        om, ks, ms = _bio00_reference(chain_xml(), tmp_path, q, qd)
        assert st.human_mass_kg == pytest.approx(om.total_mass, rel=1e-15)
        close(st.human_com_L_m, ms.com)
        close(st.human_com_velocity_L_m_s, ms.com_velocity)
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, ms.h_com)
        for b in om.bodies:
            close(st.segments[b].com_L_m, ms.body_com[b])
            close(st.segments[b].angular_velocity_L_rad_s,
                  tools.body_angular_velocity(ks, b, tools.ordered_qdot(ks, qd)))


def test_multisegment_mass_weighted_and_momentum_sums():
    """Independent sums over segments: COM, linear momentum, H about COM and about the origin."""
    m = model3d(chain_xml(), CHAIN_COORDS)
    rng = np.random.default_rng(3)
    for _ in range(5):
        st = m.evaluate(*rand_state(m, rng))
        segs = st.segments.values()
        mtot = sum(s.mass_kg for s in segs)
        com = sum(s.mass_kg * s.com_L_m for s in segs) / mtot
        p = sum(s.mass_kg * s.com_velocity_L_m_s for s in segs)
        h_c = sum(s.inertia_about_com_L_kg_m2 @ s.angular_velocity_L_rad_s
                  + s.mass_kg * np.cross(s.com_L_m - com, s.com_velocity_L_m_s) for s in segs)
        h_o = sum(s.inertia_about_com_L_kg_m2 @ s.angular_velocity_L_rad_s
                  + s.mass_kg * np.cross(s.com_L_m, s.com_velocity_L_m_s) for s in segs)
        close(st.human_com_L_m, com)
        close(st.human_linear_momentum_L_kg_m_s, p)
        close(st.human_linear_momentum_L_kg_m_s, mtot * st.human_com_velocity_L_m_s)
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, h_c)
        close(h_o, h_c + np.cross(com, p))  # transfer theorem
        close(sum(s.angular_momentum_about_human_com_L_kg_m2_s for s in segs), h_c)
        close(sum(s.mass_kg * s.com_rel_human_com_L_m for s in segs), np.zeros(3), scale=mtot)
        close(sum(s.mass_kg * s.com_velocity_rel_human_com_L_m_s for s in segs), np.zeros(3), scale=mtot * 10)


def test_template_matches_opensim_reference_states():
    """The approved template (all 39 coordinates free) against committed OpenSim 4.6 results."""
    ind = OsimKinematics(TEMPLATE_XML).independent_coordinates
    m = bk.BodyKinematicsModel(TEMPLATE_XML, ind, {}, "Rajagopal 2016 template", root_rotation=None)
    assert m.human_mass_kg == pytest.approx(REFERENCE["total_mass_kg"], rel=1e-15)
    for s in REFERENCE["states"]:
        st = m.evaluate({c: s["q"][c] for c in ind}, {c: s["qdot"][c] for c in ind})
        close(st.human_com_L_m, s["com_O_m"])
        close(st.human_com_velocity_L_m_s, s["com_velocity_O_m_s"])
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, s["central_angular_momentum_O_kg_m2_s"])
        close(st.human_linear_momentum_L_kg_m_s, s["linear_momentum_O_kg_m_s"])
        close(st.human_locked_inertia_about_human_com_L_kg_m2[2, 2], s["I_eff_pelvis_tilt_kg_m2"])
        ip = ind.index("pelvis_tilt")
        close(st.human_centroidal_momentum_matrix_L[2, ip], s["I_eff_pelvis_tilt_kg_m2"])
        for b, v in s["bodies"].items():
            close(st.segments[b].rotation_LB, v["R_OB"])
            close(st.segments[b].origin_L_m, v["p_OB_m"])
            close(st.segments[b].angular_velocity_L_rad_s, v["omega_O_rad_s"])
        for v in s["stations"].values():
            x, xd, _ = st.station(v["body"], v["location_m"])
            close(x, v["position_O_m"])
            close(xd, v["velocity_O_m_s"])


def test_scaled_sagittal_model_matches_bio00_evaluator(sag, scaled, tmp_path):
    rng = np.random.default_rng(4)
    fixed = dict(SECTION_33_CONFIGURATION)
    for _ in range(4):
        q, qd = sagittal_pose(sag, rng)
        st = sag.evaluate(q, qd)
        om, ks, ms = _bio00_reference(scaled.osim_xml, tmp_path, q, qd, fixed)
        close(st.human_com_L_m, ms.com)
        close(st.human_com_velocity_L_m_s, ms.com_velocity)
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, ms.h_com)
        i_eff, h = tools.sagittal_inertia_terms(om, ks, tools.ordered_qdot(ks, qd), "pelvis_tilt")
        assert st.I_eff_kg_m2 == pytest.approx(i_eff, rel=RTOL)
        assert st.I_eff_kg_m2 == pytest.approx(tools.sagittal_inertia_closed_form(om, ks), rel=RTOL)
        assert st.h_shape_kg_m2_s == pytest.approx(h, rel=1e-11, abs=1e-12)


@pytest.mark.skipif(importlib.util.find_spec("opensim") is None, reason="opensim not installed")
def test_scaled_model_matches_live_opensim(sag, scaled, tmp_path):
    """Non-uniformly scaled model (affine inertias) evaluated by OpenSim 4.6 directly."""
    import opensim as osim

    path = scaled.write_osim(tmp_path / "scaled.osim")
    om = osim.Model(str(path))
    state = om.initSystem()
    cs = om.getCoordinateSet()
    matter = om.getMatterSubsystem()
    rng = np.random.default_rng(5)
    for _ in range(3):
        q, qd = sagittal_pose(sag, rng)
        full = {**SECTION_33_CONFIGURATION, **q}
        for i in range(cs.getSize()):
            c = cs.get(i)
            c.setLocked(state, False)
        for name, val in full.items():
            cs.get(name).setValue(state, val, False)
            cs.get(name).setSpeedValue(state, qd.get(name, 0.0))
        for side in ("r", "l"):
            cs.get(f"knee_angle_{side}_beta").setValue(state, full[f"knee_angle_{side}"], False)
            cs.get(f"knee_angle_{side}_beta").setSpeedValue(state, qd[f"knee_angle_{side}"])
        om.realizeVelocity(state)
        st = sag.evaluate(q, qd)
        mom = matter.calcSystemCentralMomentum(state)
        close(st.human_com_L_m, om.calcMassCenterPosition(state).to_numpy())
        close(st.human_com_velocity_L_m_s, om.calcMassCenterVelocity(state).to_numpy())
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, mom.get(0).to_numpy())
        assert om.getTotalMass(state) == pytest.approx(st.human_mass_kg, rel=1e-14)
        for i in range(om.getBodySet().getSize()):
            b = om.getBodySet().get(i)
            close(st.segments[b.getName()].angular_velocity_L_rad_s,
                  b.getAngularVelocityInGround(state).to_numpy())
            close(st.segments[b.getName()].origin_L_m, b.getTransformInGround(state).p().to_numpy())


# ---------------------------------------------------------------------------
# 3. Translation invariance
# ---------------------------------------------------------------------------


def test_common_translation_moves_com_only(sag):
    rng = np.random.default_rng(6)
    q, qd = sagittal_pose(sag, rng)
    a = sag.evaluate(q, qd)
    shift = {"pelvis_tx": 3.7, "pelvis_ty": -0.4}
    b = sag.evaluate({**q, **{k: q[k] + v for k, v in shift.items()}},
                     {**qd, "pelvis_tx": qd["pelvis_tx"] + 1.9, "pelvis_ty": qd["pelvis_ty"] - 0.6})
    close(b.human_com_L_m - a.human_com_L_m, [3.7, -0.4, 0.0], scale=1.0)
    close(b.human_com_velocity_L_m_s - a.human_com_velocity_L_m_s, [1.9, -0.6, 0.0], scale=1.0)
    for name, sa in a.segments.items():
        sb = b.segments[name]
        close(sb.com_rel_human_com_L_m, sa.com_rel_human_com_L_m, scale=1.0)
        close(sb.com_velocity_rel_human_com_L_m_s, sa.com_velocity_rel_human_com_L_m_s, scale=10.0)
        close(sb.rotation_LB, sa.rotation_LB, scale=1.0)
    close(b.human_angular_momentum_about_human_com_L_kg_m2_s, a.human_angular_momentum_about_human_com_L_kg_m2_s)
    close(b.human_locked_inertia_about_human_com_L_kg_m2, a.human_locked_inertia_about_human_com_L_kg_m2)
    assert b.h_shape_kg_m2_s == pytest.approx(a.h_shape_kg_m2_s, rel=RTOL)
    assert b.I_eff_kg_m2 == pytest.approx(a.I_eff_kg_m2, rel=RTOL)
    for c in ("pelvis_tx", "pelvis_ty"):  # translation rates carry no momentum about the COM
        close(a.human_centroidal_momentum_matrix_L[:, sag.coordinates.index(c)], np.zeros(3), scale=1.0)


def test_com_state_recovers_root_translation(sag):
    rng = np.random.default_rng(7)
    q, qd = sagittal_pose(sag, rng)
    ref = sag.evaluate(q, qd)
    th = {c: q[c] for c in sag.theta_coordinates}
    thd = {c: qd[c] for c in sag.theta_coordinates}
    st = sag.evaluate_com_state(th, thd, q["pelvis_tilt"], qd["pelvis_tilt"], ref.human_com_L_m[:2],
                                ref.human_com_velocity_L_m_s[:2])
    for c in ("pelvis_tx", "pelvis_ty"):
        i = sag.coordinates.index(c)
        assert st.q[i] == pytest.approx(q[c], abs=1e-14)
        assert st.qdot[i] == pytest.approx(qd[c], abs=1e-13)
    close(st.human_com_L_m[:2], ref.human_com_L_m[:2])
    other = sag.evaluate_com_state(th, thd, q["pelvis_tilt"], qd["pelvis_tilt"], [12.0, 0.95], [3.5, 0.1])
    close(other.human_com_L_m[:2], [12.0, 0.95])
    close(other.human_com_velocity_L_m_s[:2], [3.5, 0.1])
    assert other.h_shape_kg_m2_s == pytest.approx(ref.h_shape_kg_m2_s, rel=RTOL)
    with pytest.raises(bk.BodyKinematicsError, match="theta"):
        sag.evaluate_com_state({}, thd, 0.0, 0.0, [0, 1], [0, 0])


# ---------------------------------------------------------------------------
# 4. Common rigid rotation
# ---------------------------------------------------------------------------


def test_phi_rotation_rotates_vectors_and_tensors_and_keeps_ieff_h(sag):
    rng = np.random.default_rng(8)
    q, qd = sagittal_pose(sag, rng)
    a = sag.evaluate(q, qd)
    dphi = 0.37
    b = sag.evaluate({**q, "pelvis_tilt": q["pelvis_tilt"] + dphi}, qd)
    rz = rot(EZ, dphi)
    for name, sa in a.segments.items():
        sb = b.segments[name]
        close(sb.com_rel_human_com_L_m, rz @ sa.com_rel_human_com_L_m, scale=1.0)
        close(sb.com_velocity_rel_human_com_L_m_s, rz @ sa.com_velocity_rel_human_com_L_m_s, scale=10.0)
        close(sb.rotation_LB, rz @ sa.rotation_LB, scale=1.0)
        close(sb.angular_velocity_L_rad_s, rz @ sa.angular_velocity_L_rad_s, scale=10.0)
        close(sb.inertia_about_com_L_kg_m2, rz @ sa.inertia_about_com_L_kg_m2 @ rz.T)
    close(b.human_angular_momentum_about_human_com_L_kg_m2_s, rz @ a.human_angular_momentum_about_human_com_L_kg_m2_s)
    close(b.human_locked_inertia_about_human_com_L_kg_m2, rz @ a.human_locked_inertia_about_human_com_L_kg_m2 @ rz.T)
    assert b.I_eff_kg_m2 == pytest.approx(a.I_eff_kg_m2, rel=RTOL)
    assert b.h_shape_kg_m2_s == pytest.approx(a.h_shape_kg_m2_s, rel=RTOL)


def test_general_3d_rigid_rotation_transforms_consistently():
    """Rotating the root parent frame by Q: vectors -> Q v, tensors -> Q I Q^T (all bodies, all rates)."""
    angles = (0.4, -0.9, 1.3)
    qmat = xyz(angles)
    a_m = model3d(chain_xml(), CHAIN_COORDS)
    b_m = model3d(chain_xml(ground_orientation=angles), CHAIN_COORDS)
    rng = np.random.default_rng(9)
    for _ in range(3):
        q, qd = rand_state(a_m, rng)
        a, b = a_m.evaluate(q, qd), b_m.evaluate(q, qd)
        close(b.human_com_L_m, qmat @ a.human_com_L_m)
        close(b.human_com_velocity_L_m_s, qmat @ a.human_com_velocity_L_m_s)
        close(b.human_angular_momentum_about_human_com_L_kg_m2_s, qmat @ a.human_angular_momentum_about_human_com_L_kg_m2_s)
        close(b.human_locked_inertia_about_human_com_L_kg_m2,
              qmat @ a.human_locked_inertia_about_human_com_L_kg_m2 @ qmat.T)
        close(b.human_centroidal_momentum_matrix_L, qmat @ a.human_centroidal_momentum_matrix_L)
        for name, sa in a.segments.items():
            sb = b.segments[name]
            close(sb.rotation_LB, qmat @ sa.rotation_LB, scale=1.0)
            close(sb.angular_velocity_L_rad_s, qmat @ sa.angular_velocity_L_rad_s, scale=10.0)
            close(sb.inertia_about_com_L_kg_m2, qmat @ sa.inertia_about_com_L_kg_m2 @ qmat.T)
            close(sb.com_jacobian_L, qmat @ sa.com_jacobian_L, scale=1.0)
    # The rotated root no longer makes phi a rotation about z_L: the decomposition is refused.
    with pytest.raises(bk.AmbiguousDecompositionError, match="aligned"):
        bk.BodyKinematicsModel(chain_xml(ground_orientation=angles), SAG_CHAIN, OUT_OF_PLANE_ROOT, "rotated")


# ---------------------------------------------------------------------------
# 5. Jacobians and velocities vs finite differences on smooth trajectories
# ---------------------------------------------------------------------------


def _traj(model, t, seed=10):
    rng = np.random.default_rng(seed)
    q0, _ = sagittal_pose(model, rng)
    amp = {c: (0.05 if c in ("pelvis_tx", "pelvis_ty") else 0.4) for c in model.coordinates}
    w = rng.uniform(4.0, 12.0, len(model.coordinates))
    ph = rng.uniform(0, 2 * np.pi, len(model.coordinates))
    base = np.array([q0[c] for c in model.coordinates])
    a = np.array([amp[c] for c in model.coordinates])
    return base + a * np.sin(w * t + ph), a * w * np.cos(w * t + ph)


@pytest.mark.parametrize("which", ["sagittal_scaled", "chain_3d"])
def test_velocities_and_jacobians_match_finite_differences(which, sag):
    model = sag if which == "sagittal_scaled" else model3d(chain_xml(), CHAIN_COORDS)
    h = 1e-5
    for t in (0.0, 0.137, 0.42):
        q, qd = _traj(model, t)
        st = model.evaluate(q, qd)
        sp = model.evaluate(_traj(model, t + h)[0], qd)
        sm = model.evaluate(_traj(model, t - h)[0], qd)
        close(st.human_com_velocity_L_m_s, (sp.human_com_L_m - sm.human_com_L_m) / (2 * h), scale=10.0, rtol=FD_RTOL)
        h_fd = np.zeros(3)
        for name, s in st.segments.items():
            rdot = (sp.segments[name].rotation_LB - sm.segments[name].rotation_LB) / (2 * h)
            w_fd = vee(rdot @ s.rotation_LB.T)
            v_fd = (sp.segments[name].com_L_m - sm.segments[name].com_L_m) / (2 * h)
            close(s.angular_velocity_L_rad_s, w_fd, scale=10.0, rtol=FD_RTOL)
            close(s.com_velocity_L_m_s, v_fd, scale=10.0, rtol=FD_RTOL)
            vc_fd = (sp.human_com_L_m - sm.human_com_L_m) / (2 * h)
            h_fd += s.inertia_about_com_L_kg_m2 @ w_fd + s.mass_kg * np.cross(s.com_rel_human_com_L_m, v_fd - vc_fd)
        close(st.human_angular_momentum_about_human_com_L_kg_m2_s, h_fd, scale=max(10.0, np.abs(h_fd).max()),
              rtol=FD_RTOL)
        # Jacobian columns against coordinate finite differences
        qv = np.asarray(q)
        for k in range(len(model.coordinates)):
            e = np.zeros_like(qv)
            e[k] = 1e-6
            cp, cm = model.evaluate(qv + e, qd), model.evaluate(qv - e, qd)
            close(st.human_com_jacobian_L[:, k], (cp.human_com_L_m - cm.human_com_L_m) / 2e-6, scale=1.0, rtol=FD_RTOL)
            for name in ("pelvis", "patella", "toes_r", "hand_l", "shank"):
                if name in st.segments:
                    close(st.segments[name].origin_jacobian_L[:, k],
                          (cp.segments[name].origin_L_m - cm.segments[name].origin_L_m) / 2e-6, scale=1.0,
                          rtol=FD_RTOL)


def test_simm_spline_derivative_matches_finite_differences():
    x = np.array([0.0, 0.3, 0.7, 1.2, 1.6, 2.09])
    y = np.array([0.0, 0.01, 0.03, 0.02, -0.01, -0.02])
    f = _simm_spline(x, y)
    h = 1e-6
    for v in (-0.5, 0.15, 0.3, 0.9, 1.59, 2.5):  # smooth points and knots (C2 there)
        assert f.derivative(v) == pytest.approx((f(v + h) - f(v - h)) / (2 * h), abs=1e-8)
    # End knots: the second derivative jumps to the linear extrapolation, so use
    # second-order one-sided differences from the spline side.
    assert f.derivative(0.0) == pytest.approx((-3 * f(0.0) + 4 * f(h) - f(2 * h)) / (2 * h), abs=1e-8)
    assert f.derivative(2.09) == pytest.approx((3 * f(2.09) - 4 * f(2.09 - h) + f(2.09 - 2 * h)) / (2 * h), abs=1e-8)


def test_trajectory_fit_velocities_are_analytic(sag):
    """BIO-04 fit -> BIO-05 kinematics: COM velocity from fitted rates equals d/dt of COM from fitted angles."""
    period = 0.7
    t = np.linspace(0.0, period, 141)
    w = 2 * np.pi / period
    rng = np.random.default_rng(11)
    q0, _ = sagittal_pose(sag, rng)
    vals = []
    for k, c in enumerate(sag.coordinates):
        if c == "pelvis_tx":
            vals.append(q0[c] + 3.5 * t + 0.01 * np.sin(2 * w * t))
        else:
            amp = 0.02 if c == "pelvis_ty" else 0.3
            vals.append(q0[c] + amp * np.sin(w * t + k) + 0.2 * amp * np.cos(2 * w * t + 0.5 * k))
    units = tuple("m" if c in ("pelvis_tx", "pelvis_ty") else "rad" for c in sag.coordinates)
    hist = tf.CoordinateHistory("SYN05", "synthetic", t, sag.coordinates, units, np.column_stack(vals),
                                np.ones((t.size, len(sag.coordinates)), bool), "BIO-05 synthetic fixture")
    stride = tf.StrideWindow(0.0, period, "right", "synthetic", "known synthetic period")
    settings = tf.approved_fit_settings(period, sag.coordinates, "BIO-05 test of the approved configuration")
    fit = tf.fit_stride(hist, stride, settings.replace(smoothing=1e-12))
    ts = np.array([0.05, 0.31, 0.6])
    traj = bk.TrajectoryKinematics.from_fit(sag, fit, ts)
    h = 1e-5
    up = bk.TrajectoryKinematics.from_fit(sag, fit, ts + h)
    dn = bk.TrajectoryKinematics.from_fit(sag, fit, ts - h)
    close(traj.human_com_velocity_L_m_s, (up.human_com_L_m - dn.human_com_L_m) / (2 * h), scale=10.0, rtol=FD_RTOL)
    assert traj.human_mass_kg == sag.human_mass_kg
    assert traj.I_eff_kg_m2 is not None and np.all(traj.I_eff_kg_m2 > 0)
    rep = traj.report()
    assert rep["mass_accounting"].startswith("human body only")
    json.dumps(rep)


# ---------------------------------------------------------------------------
# 6. I_eff > 0 and identities across representative configurations
# ---------------------------------------------------------------------------


def test_ieff_positive_and_momentum_identities(sag):
    rng = np.random.default_rng(12)
    ip = sag.coordinates.index("pelvis_tilt")
    idx = [sag.coordinates.index(c) for c in sag.theta_coordinates]
    assert len(sag.theta_coordinates) == 13
    for _ in range(25):
        q, qd = sagittal_pose(sag, rng)
        st = sag.evaluate(q, qd)
        i_c = st.human_locked_inertia_about_human_com_L_kg_m2
        assert st.I_eff_kg_m2 > 0.0
        assert np.all(np.linalg.eigvalsh(i_c) > 0.0)
        a = st.human_centroidal_momentum_matrix_L
        assert a[2, ip] == pytest.approx(st.I_eff_kg_m2, rel=RTOL)
        close(a[:, ip], i_c @ EZ)  # phi is a rigid rotation about z_L
        assert st.H_z_kg_m2_s == pytest.approx(st.I_eff_kg_m2 * qd["pelvis_tilt"] + st.h_shape_kg_m2_s,
                                               rel=RTOL, abs=1e-12)
        shape = sag.evaluate(q, {**{c: 0.0 for c in sag.coordinates}, **{c: qd[c] for c in sag.theta_coordinates}})
        assert shape.H_z_kg_m2_s == pytest.approx(st.h_shape_kg_m2_s, rel=RTOL, abs=1e-12)
        assert st.h_shape_kg_m2_s == pytest.approx(float(a[2, idx] @ st.qdot[idx]), rel=RTOL, abs=1e-12)
        for phi in (-0.6, 0.9):
            other = sag.evaluate({**q, "pelvis_tilt": phi}, qd)
            assert other.I_eff_kg_m2 == pytest.approx(st.I_eff_kg_m2, rel=RTOL)
            assert other.h_shape_kg_m2_s == pytest.approx(st.h_shape_kg_m2_s, rel=RTOL, abs=1e-12)


def test_default_pose_has_zero_shape_momentum(sag):
    st = sag.evaluate({c: 0.0 if c != "pelvis_ty" else 0.94 for c in sag.coordinates},
                      {c: 0.0 for c in sag.coordinates})
    # Coarse sanity bound only (template: 13.76 kg m^2 at 75.3 kg). The S5 comparison
    # with anthropometric norms needs a literature source that is not yet chosen.
    assert 8.0 < st.I_eff_kg_m2 < 20.0
    assert st.h_shape_kg_m2_s == 0.0


# ---------------------------------------------------------------------------
# 7. Mass accounting: every segment exactly once
# ---------------------------------------------------------------------------


def test_masses_counted_exactly_once(scaled, sag):
    assert set(sag.inertia) == set(scaled.segments)
    assert len(sag.inertia) == 22
    assert sag.human_mass_kg == pytest.approx(scaled.total_mass_kg, rel=1e-15)
    assert sag.human_mass_kg == pytest.approx(68.0, rel=1e-12)
    st = sag.evaluate(*sagittal_pose(sag, np.random.default_rng(13)))
    assert set(st.segments) == set(scaled.segments)
    assert math.fsum(s.mass_kg for s in st.segments.values()) == pytest.approx(68.0, rel=1e-12)


def test_duplicate_or_untreed_bodies_are_rejected():
    dup = osim([body(*PELVIS), body(*PELVIS)], [free_root()])
    with pytest.raises(bk.BodyKinematicsError, match="more than once"):
        bk.parse_segment_inertia(dup)
    orphan = osim([body(*PELVIS), body("orphan", 1.0, (0, 0, 0), (1, 1, 1, 0, 0, 0))], [free_root()])
    with pytest.raises(bk.BodyKinematicsError, match="BodySet and joint tree differ"):
        model3d(orphan, ROOT_COORDS)


def test_scaled_model_inertia_cross_check(scaled):
    root = ET.fromstring(scaled.osim_xml)
    b = root.find("Model/BodySet/objects/Body[@name='femur_r']")
    assert b is not None
    b.find("mass").text = repr(float(b.findtext("mass")) * 1.01)  # type: ignore[union-attr]
    tampered = type(scaled)(**{**scaled.__dict__, "osim_xml": ET.tostring(root)})
    with pytest.raises(bk.BodyKinematicsError, match="femur_r"):
        bk.BodyKinematicsModel.from_scaled_model(tampered)


def test_coordinate_coverage_is_explicit():
    xml = chain_xml()
    with pytest.raises(bk.BodyKinematicsError, match="neither free nor fixed"):
        bk.BodyKinematicsModel(xml, SAG_CHAIN, {"pelvis_list": 0.0}, "x")
    with pytest.raises(bk.BodyKinematicsError, match="both free and fixed"):
        bk.BodyKinematicsModel(xml, SAG_CHAIN, {**OUT_OF_PLANE_ROOT, "hip": 0.0}, "x")
    with pytest.raises(bk.BodyKinematicsError, match="dependent"):
        bk.BodyKinematicsModel(xml, (*SAG_CHAIN, "knee_beta"), OUT_OF_PLANE_ROOT, "x")
    with pytest.raises(bk.BodyKinematicsError, match="provenance"):
        bk.BodyKinematicsModel(xml, SAG_CHAIN, OUT_OF_PLANE_ROOT, " ")
    m = sagittal_chain()
    with pytest.raises(bk.BodyKinematicsError, match="missing"):
        m.evaluate({"hip": 0.0}, np.zeros(5))
    with pytest.raises(bk.BodyKinematicsError, match="finite"):
        m.evaluate([0, 0, 1, np.nan, 0], np.zeros(5))


def test_ambiguous_root_decomposition_is_refused():
    with pytest.raises(bk.AmbiguousDecompositionError, match="outermost"):
        bk.BodyKinematicsModel(chain_xml(first="list"), SAG_CHAIN, OUT_OF_PLANE_ROOT, "list first")
    with pytest.raises(bk.AmbiguousDecompositionError, match="only"):
        bk.BodyKinematicsModel(chain_xml(), (*SAG_CHAIN, "pelvis_list"),
                               {"pelvis_rotation": 0.0, "pelvis_tz": 0.0}, "list free")
    with pytest.raises(bk.AmbiguousDecompositionError, match="free coordinate"):
        bk.BodyKinematicsModel(chain_xml(), ("pelvis_tx", "pelvis_ty", "hip", "knee"),
                               {**OUT_OF_PLANE_ROOT, "pelvis_tilt": 0.0}, "phi fixed")


def test_approved_configuration_is_the_section_33_one(sag):
    assert sag.coordinates == SAGITTAL_COORDINATES
    assert sag.fixed == {k: float(v) for k, v in SECTION_33_CONFIGURATION.items()}
    assert sag.root_rotation == "pelvis_tilt"
    assert bk.APPROVAL_SAGITTAL_CONFIGURATION in sag.source


# ---------------------------------------------------------------------------
# 8. Out-of-range diagnostics (Section 33.1 S6(a)): flagged, never clamped
# ---------------------------------------------------------------------------


def test_out_of_range_samples_are_flagged_not_clamped(sag):
    k = sag.coordinates.index("knee_angle_r")
    _, hi = sag.kin.ranges["knee_angle_r"]
    q = np.zeros((3, len(sag.coordinates)))
    q[:, sag.coordinates.index("pelvis_ty")] = 0.94
    q[:, k] = [0.5, hi + 0.2, hi + 0.4]
    traj = bk.TrajectoryKinematics.from_arrays(sag, [0.0, 0.01, 0.02], q, np.zeros_like(q), "synthetic")
    diag = {d["coordinate"]: d for d in traj.range_diagnostics()}
    assert diag["knee_angle_r"]["n_above"] == 2
    assert diag["knee_angle_r"]["t_above_s"] == [0.01, 0.02]
    assert traj.q[2, k] == hi + 0.4  # unchanged
    assert not np.allclose(traj.human_com_L_m[1], traj.human_com_L_m[2])  # evaluated as given (extrapolated)
    assert [d["coordinate"] for d in traj.report()["range_diagnostics"]] == ["knee_angle_r"]
