"""BIO-05 verification: segment kinematics, human-only COM, I_eff and shape momentum.

Oracles (all independent of the production Jacobian path in
``biomechanics/segment_kinematics.py``):

* closed-form single-body and pin-chain solutions (SciPy rotations, written here);
* OpenSim 4.6 states committed in ``data/models/rajagopal2016/opensim_reference_states.json``;
* the BIO-00 complex-step evaluator (``scripts/bio00_osim_tools.py``);
* finite differences of the position-level evaluator along smooth synthetic
  trajectories, including the residual angular-momentum oracle.

All data are synthetic; nothing here reads force data.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics import segment_kinematics as sk
from running_contact_validation.biomechanics import trajectory_fitting as tf
from running_contact_validation.biomechanics.mocap import SubjectAnthropometry
from running_contact_validation.biomechanics.osim_kinematics import (
    _function,
    _function_derivative,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import bio00_osim_tools as tools
import bio05_fixtures as fx

REFERENCE = json.loads((ROOT / "data" / "models" / "rajagopal2016" / "opensim_reference_states.json").read_text())
E_Z = np.array([0.0, 0.0, 1.0])

#: Declared tolerances. Analytic paths agree to round-off; FD oracles to their truncation error.
ROUND_OFF_POSE = 1e-12  # m and rotation-matrix entries
ROUND_OFF_RATE = 1e-11  # rad/s and m/s
ROUND_OFF_H = 1e-10  # kg m^2/s
ROUND_OFF_I = 1e-12  # kg m^2 (relative to |I_C|)
FD_RTOL = 1e-8  # fourth-order central differences, dt = 1e-4 s

SAGITTAL_RANGES = {  # representative running envelopes (rad / m), inside the template ranges
    "pelvis_tilt": (-0.35, 0.2), "pelvis_tx": (-0.5, 0.5), "pelvis_ty": (0.85, 1.05),
    "lumbar_extension": (-0.3, 0.2), "hip_flexion": (-0.45, 1.0), "knee_angle": (0.05, 1.9),
    "ankle_angle": (-0.6, 0.35), "mtp_angle": (-0.4, 0.4), "arm_flex": (-0.8, 0.6), "elbow_flex": (0.3, 1.9),
}


def _range(c: str) -> tuple[float, float]:
    return SAGITTAL_RANGES.get(c, SAGITTAL_RANGES.get(c[:-2], (-0.2, 0.2)))


def random_state(model: sk.SegmentKinematicModel, rng: np.random.Generator, rate: float = 3.0):
    q = {c: float(rng.uniform(*_range(c))) for c in model.coordinates}
    qd = {c: float(rng.uniform(-rate, rate)) for c in model.coordinates}
    return q, qd


def bilateral_factors(rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    for b in sc.template_body_names():
        key = b[:-2] if b.endswith(("_r", "_l")) else b
        if key not in out:
            out[key] = tuple(float(x) for x in rng.uniform(0.9, 1.15, 3))
    return {b: out[b[:-2] if b.endswith(("_r", "_l")) else b] for b in sc.template_body_names()}


@pytest.fixture(scope="module")
def scaled() -> sc.ScaledModel:
    rng = np.random.default_rng(5)
    subject = SubjectAnthropometry("SYN05", 68.2, 1.74, "synthetic", "synthetic")
    return sc.scale_model(subject, sc.ScaleFactorSet.from_mapping(bilateral_factors(rng), "synthetic",
                                                                   "BIO-05 synthetic non-uniform factors"))


@pytest.fixture(scope="module")
def model(scaled) -> sk.SegmentKinematicModel:
    return sk.SegmentKinematicModel(scaled)


@pytest.fixture(scope="module")
def template_model() -> sk.SegmentKinematicModel:
    return sk.SegmentKinematicModel(sc.TEMPLATE_PATH)


# ---------------------------------------------------------------------------
# Single rigid body (closed form)
# ---------------------------------------------------------------------------


def test_single_rigid_body_recovers_com_inertia_momentum_and_ieff():
    rng = np.random.default_rng(1)
    xml, p = fx.single_body_model(rng)
    m = sk.SegmentKinematicModel(xml, fixed_coordinates={}, root_rotation="root_tilt")
    for _ in range(5):
        q = dict(zip(m.coordinates, rng.normal(size=6), strict=True))
        qd = dict(zip(m.coordinates, rng.normal(size=6) * 2, strict=True))
        s = m.state(q, qd)
        tilt, lst, rot = q["root_tilt"], q["root_list"], q["root_rot"]
        R = Rotation.from_euler("ZXY", [tilt, lst, rot]).as_matrix()  # intrinsic z, x, y sequence
        t = np.array([q["root_tx"], q["root_ty"], q["root_tz"]])
        r = t + R @ p["com"]
        rz = Rotation.from_rotvec(E_Z * tilt).as_matrix()
        rzx = rz @ Rotation.from_rotvec([lst, 0, 0]).as_matrix()
        w = E_Z * qd["root_tilt"] + rz @ [1, 0, 0] * qd["root_list"] + rzx @ [0, 1, 0] * qd["root_rot"]
        v = np.array([qd["root_tx"], qd["root_ty"], qd["root_tz"]]) + np.cross(w, R @ p["com"])
        i_l = R @ p["inertia"] @ R.T
        assert np.allclose(s.kinematics.R_LB[0], R, atol=ROUND_OFF_POSE)
        assert np.allclose(s.quantities.com_m, r, atol=ROUND_OFF_POSE)
        assert np.allclose(s.quantities.com_velocity_m_s, v, atol=ROUND_OFF_RATE)
        assert np.allclose(s.kinematics.omega_rad_s[0], w, atol=ROUND_OFF_RATE)
        assert np.allclose(s.quantities.composite_inertia_kg_m2, i_l, atol=ROUND_OFF_I)
        assert np.allclose(s.angular_momentum_kg_m2_s, i_l @ w, atol=ROUND_OFF_H)  # off-diagonals included
        assert s.effective_inertia_kg_m2 == pytest.approx(E_Z @ i_l @ E_Z, abs=ROUND_OFF_I)
        # h: the tilt rate removed; the remaining (list, rotation) rates spin the body.
        w_shape = w - E_Z * qd["root_tilt"]
        assert np.allclose(s.quantities.shape_momentum_kg_m2_s, i_l @ w_shape, atol=ROUND_OFF_H)
        assert abs(s.decomposition_residual_z) < ROUND_OFF_H
        assert s.quantities.total_mass_kg == p["mass"]


# ---------------------------------------------------------------------------
# Articulated chain with oblique axes, a weld and a spline/coupler body
# ---------------------------------------------------------------------------


def _xyz(a) -> np.ndarray:
    return Rotation.from_euler("XYZ", a).as_matrix()  # OpenSim body-fixed X-Y-Z


def _chain_poses(q: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Independent forward kinematics of ``fx.chain_model`` (SciPy, written from the XML)."""
    rb = Rotation.from_euler("ZXY", [q["root_tilt"], q["root_list"], q["root_rot"]]).as_matrix()
    pb = np.array([q["root_tx"], q["root_ty"], q["root_tz"]])
    out = {"base": (rb, pb)}

    def pin(parent, pt, po, ct, angle):
        rp, pp = out[parent]
        rf = rp @ _xyz(po)
        rc = rf @ Rotation.from_rotvec(E_Z * angle).as_matrix() @ _xyz(po).T
        return rc, pp + rp @ np.asarray(pt) - rc @ np.asarray(ct)

    out["link1"] = pin("base", (0.1, -0.2, 0.05), fx.OBLIQUE, (0.0, 0.25, 0.0), q["q1"])
    out["link2"] = pin("link1", (0.02, -0.4, 0.01), (-0.2, 0.5, 1.1), (0.0, 0.2, 0.0), q["q2"])
    r2, p2 = out["link2"]
    out["tip"] = (r2 @ _xyz((0.3, 0.2, -0.1)), p2 + r2 @ np.array([0.0, -0.35, 0.02]))
    return out, 0.8 * q["q1"]  # the cap (spline joint) is checked through the position evaluator


def test_two_and_multi_segment_chain_matches_independent_mass_weighted_sums():
    rng = np.random.default_rng(2)
    xml, props = fx.chain_model(rng)
    m = sk.SegmentKinematicModel(xml, fixed_coordinates={}, root_rotation="root_tilt")
    assert m.coordinates == ("root_tilt", "root_list", "root_rot", "root_tx", "root_ty", "root_tz", "q1", "q2")
    assert set(m.bodies) == {"base", "link1", "link2", "tip", "cap"}
    for _ in range(4):
        q = dict(zip(m.coordinates, rng.normal(size=8) * 0.7, strict=True))
        qd = dict(zip(m.coordinates, rng.normal(size=8) * 2, strict=True))
        s = m.state(q, qd)
        poses, beta = _chain_poses(q)
        assert s.kinematics.complete_coordinates["beta"] == pytest.approx(beta, abs=1e-15)
        # Pin chain and weld: poses, analytic angular velocities and the cap via the position evaluator.
        rz = Rotation.from_rotvec(E_Z * q["root_tilt"]).as_matrix()
        rzx = rz @ Rotation.from_rotvec([q["root_list"], 0, 0]).as_matrix()
        w_base = E_Z * qd["root_tilt"] + rz @ [1, 0, 0] * qd["root_list"] + rzx @ [0, 1, 0] * qd["root_rot"]
        w1 = w_base + poses["base"][0] @ _xyz(fx.OBLIQUE) @ E_Z * qd["q1"]
        w2 = w1 + poses["link1"][0] @ _xyz((-0.2, 0.5, 1.1)) @ E_Z * qd["q2"]
        expected_w = {"base": w_base, "link1": w1, "link2": w2, "tip": w2}
        for b, (R, p) in poses.items():
            i = s.kinematics.index(b)
            assert np.allclose(s.kinematics.R_LB[i], R, atol=ROUND_OFF_POSE), b
            assert np.allclose(s.kinematics.p_LB_m[i], p, atol=ROUND_OFF_POSE), b
            assert np.allclose(s.kinematics.omega_rad_s[i], expected_w[b], atol=ROUND_OFF_RATE), b
        # Independent mass-weighted COM / H with FD velocities of the independent poses (cap included).
        dt = 1e-4

        def all_poses(tt, q=q, qd=qd):
            qq = {c: q[c] + tt * qd[c] for c in m.coordinates}
            ps, _ = _chain_poses(qq)
            ps["cap"] = m.kinematics.body_poses(qq)["cap"]
            return ps

        stencil = [all_poses(k * dt) for k in (-2, -1, 1, 2)]
        wts = np.array([1, -8, 8, -1]) / (12 * dt)
        P0 = all_poses(0.0)
        mt = sum(props[b][0] for b in P0)
        rc = sum(props[b][0] * (P0[b][1] + P0[b][0] @ props[b][1]) for b in P0) / mt
        vel = {b: sum(w * (S[b][1] + S[b][0] @ props[b][1]) for w, S in zip(wts, stencil, strict=True)) for b in P0}
        omg = {b: tools._vee(sum(w * S[b][0] for w, S in zip(wts, stencil, strict=True)) @ P0[b][0].T) for b in P0}
        vc = sum(props[b][0] * vel[b] for b in P0) / mt
        H = sum(props[b][0] * np.cross(P0[b][1] + P0[b][0] @ props[b][1] - rc, vel[b] - vc)
                + P0[b][0] @ props[b][2] @ P0[b][0].T @ omg[b] for b in P0)
        assert np.allclose(s.quantities.com_m, rc, atol=ROUND_OFF_POSE)
        assert np.allclose(s.quantities.com_velocity_m_s, vc, atol=1e-9)
        assert np.allclose(s.angular_momentum_kg_m2_s, H, atol=1e-9 * max(1.0, np.abs(H).max()))
        assert abs(s.decomposition_residual_z) < ROUND_OFF_H


def test_oblique_axis_case_recovers_analytic_momentum_with_off_diagonal_inertia():
    """One body on an oblique pin from a fixed base: H_C = I^L omega, omega along the oblique axis."""
    rng = np.random.default_rng(3)
    inertia = fx.random_inertia(rng, 0.2)
    assert np.abs(inertia - np.diag(np.diag(inertia))).max() > 1e-3  # genuinely off-diagonal
    xml = fx.model_xml(
        [fx.body_xml("base", 1e3, (0, 0, 0), np.eye(3) * 10.0), fx.body_xml("rotor", 2.5, (0, 0, 0), inertia)],
        [fx.root_joint("base"), fx.pin_joint("pin", "base", "rotor", "q", (0.0, 0.0, 0.0), fx.OBLIQUE)])
    m = sk.SegmentKinematicModel(xml, fixed_coordinates={"root_list": 0.0, "root_rot": 0.0, "root_tz": 0.0},
                                 root_rotation="root_tilt")
    q = {"root_tilt": 0.0, "root_tx": 0.0, "root_ty": 0.0, "q": 0.6}
    qd = {"root_tilt": 0.0, "root_tx": 0.0, "root_ty": 0.0, "q": 4.0}
    s = m.state(q, qd)
    axis = _xyz(fx.OBLIQUE) @ E_Z
    assert abs(axis[0]) > 0.1 and abs(axis[1]) > 0.1  # not the sagittal axis
    R = _xyz(fx.OBLIQUE) @ Rotation.from_rotvec(E_Z * 0.6).as_matrix() @ _xyz(fx.OBLIQUE).T
    i_l = R @ inertia @ R.T
    H = i_l @ (axis * 4.0)  # both COMs at the common origin: no orbital term
    assert np.allclose(s.angular_momentum_kg_m2_s, H, atol=ROUND_OFF_H)
    assert np.allclose(s.quantities.shape_momentum_kg_m2_s, H, atol=ROUND_OFF_H)
    assert np.abs(H[:2]).max() > 0.05  # genuinely 3D; x,y components retained
    assert s.shape_momentum_z == pytest.approx(H[2], abs=ROUND_OFF_H)


# ---------------------------------------------------------------------------
# Full model against OpenSim 4.6 and the BIO-00 complex-step evaluator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state", REFERENCE["states"], ids=lambda s: s["label"])
def test_full_model_matches_opensim_reference(state, template_model):
    m = template_model if "stingel" in state["label"] or state["label"].startswith("default") else \
        sk.SegmentKinematicModel(sc.TEMPLATE_PATH, fixed_coordinates={})
    if m is template_model:
        for c, v in m.fixed_coordinates.items():
            if not state["label"].startswith("default"):
                assert state["q"][c] == pytest.approx(v, abs=1e-12)
    if state["label"].startswith("default"):
        m = sk.SegmentKinematicModel(sc.TEMPLATE_PATH, fixed_coordinates={})
    s = m.state({c: state["q"][c] for c in m.coordinates}, {c: state["qdot"][c] for c in m.coordinates})
    k = s.kinematics
    assert len(state["bodies"]) == 22 == len(k.bodies)
    for b, ref in state["bodies"].items():
        i = k.index(b)
        assert np.allclose(k.R_LB[i], ref["R_OB"], atol=ROUND_OFF_POSE)
        assert np.allclose(k.p_LB_m[i], ref["p_OB_m"], atol=ROUND_OFF_POSE)
        assert np.allclose(k.omega_rad_s[i], ref["omega_O_rad_s"], atol=ROUND_OFF_RATE)
    assert np.allclose(s.quantities.com_m, state["com_O_m"], atol=ROUND_OFF_POSE)
    assert np.allclose(s.quantities.com_velocity_m_s, state["com_velocity_O_m_s"], atol=ROUND_OFF_RATE)
    assert np.allclose(s.quantities.linear_momentum_kg_m_s, state["linear_momentum_O_kg_m_s"], atol=1e-10)
    assert np.allclose(s.angular_momentum_kg_m2_s, state["central_angular_momentum_O_kg_m2_s"], atol=ROUND_OFF_H)
    assert s.effective_inertia_kg_m2 == pytest.approx(state["I_eff_pelvis_tilt_kg_m2"], rel=ROUND_OFF_I)
    for name, st in state["stations"].items():
        x, v, _ = k.station(st["body"], st["location_m"])
        assert np.allclose(x, st["position_O_m"], atol=ROUND_OFF_POSE), name
        assert np.allclose(v, st["velocity_O_m_s"], atol=ROUND_OFF_RATE), name


def test_scaled_model_matches_bio00_complex_step_evaluator(scaled, model, tmp_path):
    path = scaled.write_osim(tmp_path / "scaled.osim")
    ref_model = tools.load_osim(path).with_fixed(dict(sk.APPROVED_FIXED_COORDINATES))
    rng = np.random.default_rng(11)
    for _ in range(4):
        q, qd = random_state(model, rng)
        s = model.state(q, qd)
        ks = tools.kinematic_state(ref_model, q)
        qdv = tools.ordered_qdot(ks, qd)
        ms = tools.mass_state(ref_model, ks, qdv)
        i_eff, h = tools.sagittal_inertia_terms(ref_model, ks, qdv, "pelvis_tilt")
        assert np.allclose(s.quantities.com_m, ms.com, atol=ROUND_OFF_POSE)
        assert np.allclose(s.quantities.com_velocity_m_s, ms.com_velocity, atol=ROUND_OFF_RATE)
        assert np.allclose(s.angular_momentum_kg_m2_s, ms.h_com, atol=ROUND_OFF_H)
        assert s.effective_inertia_kg_m2 == pytest.approx(i_eff, rel=ROUND_OFF_I)
        assert s.effective_inertia_kg_m2 == pytest.approx(tools.sagittal_inertia_closed_form(ref_model, ks),
                                                          rel=ROUND_OFF_I)
        assert s.shape_momentum_z == pytest.approx(h, abs=ROUND_OFF_H)
        perm = [ks.coords.index(c) for c in model.coordinates]  # column order by coordinate name
        for b in model.bodies:  # Jacobians against the complex-step derivatives
            i = s.kinematics.index(b)
            _, jac = tools.station_jacobian(ks, b, scaled.segments[b].com_m)
            assert np.allclose(s.kinematics.J_v[i], jac[:, perm], atol=1e-12), b
            assert np.allclose(s.kinematics.J_omega[i], tools.angular_velocity_jacobian(ks, b)[:, perm],
                               atol=1e-12), b


# ---------------------------------------------------------------------------
# Direct h versus the residual oracle; Jacobian velocities versus FD
# ---------------------------------------------------------------------------


def _trajectory(model, rng, amp=0.35):
    base = {c: 0.5 * sum(_range(c)) for c in model.coordinates}
    return fx.sinusoid_trajectory(model.coordinates, rng, base, amp)


def test_direct_shape_momentum_agrees_with_residual_oracle(model):
    rng = np.random.default_rng(13)
    for _ in range(3):
        q_of_t, qd_of_t = _trajectory(model, rng)
        for t in (0.0, 0.137, 0.42):
            s = model.state(q_of_t(t), qd_of_t(t))
            o = sk.residual_angular_momentum_oracle(model, q_of_t, t, dt=1e-4)
            H = s.angular_momentum_kg_m2_s
            scale = max(1.0, float(np.abs(H).max()))
            assert np.allclose(o["angular_momentum_kg_m2_s"], H, atol=FD_RTOL * scale)
            assert o["effective_inertia_kg_m2"] == pytest.approx(s.effective_inertia_kg_m2, rel=1e-13)
            assert o["phi_dot_rad_s"] == pytest.approx(s.phi_dot_rad_s, abs=FD_RTOL)
            assert o["residual_shape_momentum_z"] == pytest.approx(s.shape_momentum_z, abs=FD_RTOL * scale)
            assert np.allclose(o["residual_shape_momentum_kg_m2_s"], s.quantities.shape_momentum_kg_m2_s,
                               atol=FD_RTOL * scale)
            assert abs(s.decomposition_residual_z) < ROUND_OFF_H
            assert np.allclose(s.root_momentum_per_rate, s.quantities.composite_inertia_kg_m2 @ E_Z,
                               atol=ROUND_OFF_H)


def test_jacobian_velocities_agree_with_finite_differences(model):
    rng = np.random.default_rng(17)
    q_of_t, qd_of_t = _trajectory(model, rng, amp=0.5)
    dt = 1e-4
    for t in (0.05, 0.31):
        s = model.state(q_of_t(t), qd_of_t(t)).kinematics
        st = [model.evaluate(q_of_t(t + k * dt)) for k in (-2, -1, 1, 2)]
        w = np.array([1, -8, 8, -1]) / (12 * dt)
        v_fd = sum(wk * x.com_m for wk, x in zip(w, st, strict=True))
        rdot = sum(wk * x.R_LB for wk, x in zip(w, st, strict=True))
        w_fd = np.array([tools._vee(rdot[i] @ s.R_LB[i].T) for i in range(len(s.bodies))])
        assert np.allclose(s.com_velocity_m_s, v_fd, atol=1e-8)
        assert np.allclose(s.omega_rad_s, w_fd, atol=1e-8)
        x_fd = sum(wk * x.station("calcn_r", [0.2, 0.0, -0.03])[0] for wk, x in zip(w, st, strict=True))
        assert np.allclose(s.station("calcn_r", [0.2, 0.0, -0.03])[1], x_fd, atol=1e-8)


def test_spline_and_coupler_derivatives_are_analytic():
    """Derivatives of every transform-axis function and coupler in the template (incl. extrapolation)."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(sc.TEMPLATE_PATH.read_bytes())
    elems = [e for e in root.iter() if e.tag in ("SimmSpline", "LinearFunction", "MultiplierFunction")]
    assert any(e.tag == "SimmSpline" for e in elems)
    h = 1e-6
    for e in elems:
        f, df = _function(e), _function_derivative(e)
        for x in (-0.5, 0.05, 0.3, 1.0, 2.05, 2.5):  # knee splines are defined on 0..2.094 rad
            fd = (f(x + h) - f(x - h)) / (2 * h)
            assert df(x) == pytest.approx(fd, abs=1e-7), e.tag
        if e.tag == "SimmSpline":  # end knots join the linear extrapolation: C1, so check one-sided limits
            for x0 in (float(e.findtext("x").split()[0]), float(e.findtext("x").split()[-1])):
                for side in (-1.0, 1.0):
                    fd = (f(x0 + side * h) - f(x0)) / (side * h)
                    assert df(x0) == pytest.approx(fd, abs=1e-5), e.tag


# ---------------------------------------------------------------------------
# Invariance
# ---------------------------------------------------------------------------


def test_common_rigid_translation(model):
    rng = np.random.default_rng(19)
    q, qd = random_state(model, rng)
    s0 = model.state(q, qd)
    shift = np.array([0.73, -0.11, 0.0])
    q1 = {**q, "pelvis_tx": q["pelvis_tx"] + shift[0], "pelvis_ty": q["pelvis_ty"] + shift[1]}
    s1 = model.state(q1, qd)
    assert np.allclose(s1.quantities.com_m - s0.quantities.com_m, shift, atol=ROUND_OFF_POSE)
    assert np.allclose(s1.quantities.rho_m, s0.quantities.rho_m, atol=ROUND_OFF_POSE)
    assert np.allclose(s1.kinematics.R_LB, s0.kinematics.R_LB, atol=ROUND_OFF_POSE)
    assert s1.effective_inertia_kg_m2 == pytest.approx(s0.effective_inertia_kg_m2, rel=1e-13)
    assert np.allclose(s1.quantities.shape_momentum_kg_m2_s, s0.quantities.shape_momentum_kg_m2_s, atol=1e-12)
    assert np.allclose(s1.angular_momentum_kg_m2_s, s0.angular_momentum_kg_m2_s, atol=1e-12)
    # Root translation rates move every body uniformly: they change v_C but not rho_dot, H_C or h.
    qd2 = {**qd, "pelvis_tx": qd["pelvis_tx"] + 3.0, "pelvis_ty": qd["pelvis_ty"] - 1.0}
    s2 = model.state(q, qd2)
    assert np.allclose(s2.quantities.com_velocity_m_s - s0.quantities.com_velocity_m_s, [3.0, -1.0, 0.0],
                       atol=ROUND_OFF_RATE)
    assert np.allclose(s2.quantities.rho_dot_m_s, s0.quantities.rho_dot_m_s, atol=ROUND_OFF_RATE)
    assert np.allclose(s2.quantities.shape_momentum_kg_m2_s, s0.quantities.shape_momentum_kg_m2_s, atol=1e-12)
    assert np.allclose(s2.angular_momentum_kg_m2_s, s0.angular_momentum_kg_m2_s, atol=1e-12)


def test_common_rigid_rotation_about_z_transforms_vectors_and_tensors(model):
    rng = np.random.default_rng(23)
    q, qd = random_state(model, rng)
    qd = {**qd, "pelvis_tx": 0.0, "pelvis_ty": 0.0}
    s0 = model.state(q, qd)
    a = 0.37
    Q = Rotation.from_rotvec(E_Z * a).as_matrix()
    s1 = model.state({**q, "pelvis_tilt": q["pelvis_tilt"] + a}, qd)
    q0, q1 = s0.quantities, s1.quantities
    assert np.allclose(q1.rho_m, q0.rho_m @ Q.T, atol=ROUND_OFF_POSE)
    assert np.allclose(q1.angular_momentum_kg_m2_s, Q @ q0.angular_momentum_kg_m2_s, atol=1e-12)
    assert np.allclose(q1.shape_momentum_kg_m2_s, Q @ q0.shape_momentum_kg_m2_s, atol=1e-12)
    assert np.allclose(q1.composite_inertia_kg_m2, Q @ q0.composite_inertia_kg_m2 @ Q.T, atol=1e-12)
    assert np.allclose(s1.kinematics.omega_rad_s, s0.kinematics.omega_rad_s @ Q.T, atol=1e-12)
    assert q1.effective_inertia_kg_m2 == pytest.approx(q0.effective_inertia_kg_m2, rel=1e-13)
    assert q1.shape_momentum_z == pytest.approx(q0.shape_momentum_z, abs=1e-12)


def test_common_rigid_rotation_out_of_plane_full_vector():
    """Rotate the whole body about ground x (pelvis_list with tilt = 0): full H, I_C rotate; I_eff follows e_z^T Q I Q^T e_z."""
    m = sk.SegmentKinematicModel(sc.TEMPLATE_PATH, fixed_coordinates={
        k: v for k, v in sk.APPROVED_FIXED_COORDINATES.items() if k != "pelvis_list"})
    rng = np.random.default_rng(29)
    q, qd = random_state(m, rng)
    q.update(pelvis_tilt=0.0, pelvis_list=0.0)
    qd.update(pelvis_tilt=0.0, pelvis_list=0.0, pelvis_tx=0.0, pelvis_ty=0.0)
    s0 = m.state(q, qd)
    a = 0.29
    Q = Rotation.from_rotvec([a, 0.0, 0.0]).as_matrix()
    s1 = m.state({**q, "pelvis_list": a}, qd)
    assert np.allclose(s1.angular_momentum_kg_m2_s, Q @ s0.angular_momentum_kg_m2_s, atol=1e-12)
    ic = Q @ s0.quantities.composite_inertia_kg_m2 @ Q.T
    assert np.allclose(s1.quantities.composite_inertia_kg_m2, ic, atol=1e-12)
    assert s1.effective_inertia_kg_m2 == pytest.approx(ic[2, 2], rel=1e-13)
    # the sagittal projection is the z-component of the full calculation
    assert s1.shape_momentum_z == s1.quantities.shape_momentum_kg_m2_s[2]
    assert s1.quantities.angular_momentum_z == s1.angular_momentum_kg_m2_s[2]


def test_model_independent_core_is_rotation_covariant():
    rng = np.random.default_rng(31)
    n = 6
    masses = rng.uniform(0.5, 8.0, n)
    ib = np.array([fx.random_inertia(rng) for _ in range(n)])
    R = Rotation.random(n, random_state=3).as_matrix()
    r, v, w = rng.normal(size=(3, n, 3))
    vs, ws = rng.normal(size=(2, n, 3))
    base = sk.human_inertial_quantities(masses, ib, R, r, v, w, vs, ws)
    Q = Rotation.random(random_state=4).as_matrix()
    d = rng.normal(size=3)
    rot = sk.human_inertial_quantities(masses, ib, Q @ R, r @ Q.T + d, v @ Q.T, w @ Q.T, vs @ Q.T, ws @ Q.T)
    assert np.allclose(rot.com_m, Q @ base.com_m + d)
    assert np.allclose(rot.angular_momentum_kg_m2_s, Q @ base.angular_momentum_kg_m2_s)
    assert np.allclose(rot.shape_momentum_kg_m2_s, Q @ base.shape_momentum_kg_m2_s)
    assert np.allclose(rot.composite_inertia_kg_m2, Q @ base.composite_inertia_kg_m2 @ Q.T)
    # independent loop
    mt = masses.sum()
    rc, vc = masses @ r / mt, masses @ v / mt
    H = sum(masses[i] * np.cross(r[i] - rc, v[i] - vc) + R[i] @ ib[i] @ R[i].T @ w[i] for i in range(n))
    assert np.allclose(base.angular_momentum_kg_m2_s, H, atol=1e-13)


# ---------------------------------------------------------------------------
# Physical admissibility and bookkeeping
# ---------------------------------------------------------------------------


def test_ieff_positive_inertias_admissible_and_relative_momentum_zero(model):
    rng = np.random.default_rng(37)
    assert all(c.passed for c in model.inertia.checks())
    for _ in range(8):
        q, qd = random_state(model, rng)
        s = model.state(q, qd)
        qq = s.quantities
        assert qq.effective_inertia_kg_m2 > 0
        assert all(c.passed for c in sc.inertia_checks("I_C", qq.composite_inertia_kg_m2))
        for i, b in enumerate(model.bodies):
            assert all(c.passed for c in sc.inertia_checks(b, qq.inertia_L_kg_m2[i]))
            ev_b = np.linalg.eigvalsh(model.inertia_B[i])
            assert np.allclose(np.linalg.eigvalsh(qq.inertia_L_kg_m2[i]), ev_b, rtol=1e-13)
        m = model.masses[:, None]
        assert np.abs((m * qq.rho_dot_m_s).sum(axis=0)).max() < 1e-12 * qq.total_mass_kg
        assert np.abs((m * qq.rho_dot_shape_m_s).sum(axis=0)).max() < 1e-12 * qq.total_mass_kg
        assert np.abs((m * qq.rho_m).sum(axis=0)).max() < 1e-13 * qq.total_mass_kg
        # segment contributions sum to the totals
        assert np.allclose((qq.segment_orbital_momentum + qq.segment_spin_momentum).sum(axis=0),
                           qq.angular_momentum_kg_m2_s, atol=1e-13)
        assert sum(r["I_eff_contribution_kg_m2"] for r in s.segment_table()) == pytest.approx(
            qq.effective_inertia_kg_m2, rel=1e-13)


EXPECTED_BODIES = {
    "pelvis", "femur_r", "patella_r", "tibia_r", "talus_r", "calcn_r", "toes_r",
    "femur_l", "patella_l", "tibia_l", "talus_l", "calcn_l", "toes_l", "torso",
    "humerus_r", "ulna_r", "radius_r", "hand_r", "humerus_l", "ulna_l", "radius_l", "hand_l",
}


def test_every_body_counted_exactly_once_and_bio02_values_consumed_unchanged(scaled, model):
    assert set(model.bodies) == EXPECTED_BODIES and len(model.bodies) == 22
    assert model.inertia.source == "bio02_scaled_model"
    assert model.total_mass_kg == pytest.approx(scaled.anthropometry.body_mass_kg, rel=1e-14)
    s = model.state(*random_state(model, np.random.default_rng(41)))
    assert s.quantities.total_mass_kg == pytest.approx(scaled.anthropometry.body_mass_kg, rel=1e-14)
    assert s.human_only
    for i, b in enumerate(model.bodies):
        seg = scaled.segments[b]
        assert model.masses[i] == seg.mass_kg
        assert np.array_equal(model.com_B[i], seg.com_m)
        assert np.array_equal(model.inertia_B[i], seg.inertia_kg_m2)
    assert model.segment_ids[model.bodies.index("calcn_r")] == "rearfoot_r"
    assert dict(zip(model.coordinates, model.coordinate_ids, strict=True))["pelvis_tilt"] == "root.phi"
    # dependent, welded/fixed bodies move with the model: patella with the knee, hand held at pro_sup
    q, _ = random_state(model, np.random.default_rng(43))
    a = model.evaluate({**q, "knee_angle_r": 0.3})
    b = model.evaluate({**q, "knee_angle_r": 1.2})
    i = model.bodies.index("patella_r")
    assert np.linalg.norm(a.com_m[i] - b.com_m[i]) > 0.01
    assert a.complete_coordinates["knee_angle_r_beta"] == pytest.approx(0.3)
    assert a.complete_coordinates["pro_sup_r"] == 1.48353


def test_inertial_set_rejects_missing_extra_shoe_and_duplicate_bodies(scaled):
    full = sk.HumanInertialSet.from_scaled_model(scaled)
    shoe = sk.SegmentInertia("shoe_r", None, 0.25, np.zeros(3), np.eye(3) * 1e-4)
    with pytest.raises(sk.SegmentKinematicsError, match="extra"):
        sk.SegmentKinematicModel(scaled, sk.HumanInertialSet((*full.segments, shoe), "test"))
    with pytest.raises(sk.SegmentKinematicsError, match="missing"):
        sk.SegmentKinematicModel(scaled, sk.HumanInertialSet(full.segments[1:], "test"))
    with pytest.raises(sk.SegmentKinematicsError, match="more than once"):
        sk.HumanInertialSet((*full.segments, full.segments[0]), "test")


def test_input_coordinate_rules(model):
    q, _ = random_state(model, np.random.default_rng(47))
    with pytest.raises(sk.SegmentKinematicsError, match="dependent"):
        model.evaluate({**q, "knee_angle_r_beta": 0.1})
    with pytest.raises(sk.SegmentKinematicsError, match="fixed"):
        model.evaluate({**q, "pelvis_list": 0.0})
    missing = dict(q)
    del missing["mtp_angle_l"]
    with pytest.raises(sk.SegmentKinematicsError, match="missing"):
        model.evaluate(missing)
    with pytest.raises(sk.SegmentKinematicsError, match="not independent"):
        sk.SegmentKinematicModel(sc.TEMPLATE_PATH, fixed_coordinates={"knee_angle_r_beta": 0.0})
    # the approved coordinate set: 16 sagittal coordinates
    assert len(model.coordinates) == 16


def test_root_rotation_must_be_rigid_rotation_about_ground_z():
    xml = fx.model_xml([fx.body_xml("b", 1.0, (0, 0, 0), np.eye(3))],
                       [fx.root_joint("b", order=("list", "tilt", "rot"))])
    with pytest.raises(sk.SegmentKinematicsError, match="first rotation"):
        sk.SegmentKinematicModel(xml, fixed_coordinates={}, root_rotation="root_tilt")


def test_oblique_axes_are_not_planarized(model):
    """Pure sagittal coordinate motion moves the foot out of the plane and gives H_x, H_y != 0."""
    q, _ = random_state(model, np.random.default_rng(53))
    i = model.bodies.index("calcn_r")
    z = [model.evaluate({**q, "knee_angle_r": k, "ankle_angle_r": a}).com_m[i, 2]
         for k, a in ((0.1, -0.4), (1.6, 0.3))]
    assert abs(z[1] - z[0]) > 0.005
    qd = {c: 0.0 for c in model.coordinates}
    qd.update(knee_angle_r=8.0, ankle_angle_r=-6.0)
    H = model.state(q, qd).angular_momentum_kg_m2_s
    assert np.abs(H[:2]).max() > 1e-3


def test_out_of_range_frames_are_counted_and_timed_never_clamped(model):
    t = np.linspace(0.0, 0.2, 5)
    base, _ = random_state(model, np.random.default_rng(59))
    qarr = np.tile([base[c] for c in model.coordinates], (t.size, 1))
    k = model.coordinates.index("knee_angle_r")
    qarr[:, k] = [1.0, 2.2, 2.4, 1.5, 2.3]  # template knee range is 0..120 deg (2.0944 rad)
    traj = model.trajectory(t, qarr, np.zeros_like(qarr))
    rep = traj.range_report
    row = next(r for r in rep["coordinates"] if r["coordinate"] == "knee_angle_r")
    assert row["n_above"] == 3 and row["times_above_s"] == pytest.approx([0.05, 0.1, 0.2])
    assert rep["n_frames_out_of_range"] == 3 and rep["clamped"] is False
    assert traj.q[2, k] == 2.4  # stored as given
    assert traj.states[2].kinematics.complete_coordinates["knee_angle_r_beta"] == 2.4
    assert not np.allclose(traj.segment_com_m[1], traj.segment_com_m[2])  # 2.2 vs 2.4 evaluated, not clamped


def test_trajectory_api_matches_single_state_and_bio04_fit(model):
    rng = np.random.default_rng(61)
    q_of_t, qd_of_t = _trajectory(model, rng, amp=0.2)
    t = np.linspace(0.0, 0.7, 141)
    names = model.coordinates[::-1]  # column order is taken from the names
    qarr = np.array([[q_of_t(x)[c] for c in names] for x in t])
    qdarr = np.array([[qd_of_t(x)[c] for c in names] for x in t])
    traj = model.trajectory(t, qarr, qdarr, names)
    s = model.state(q_of_t(t[7]), qd_of_t(t[7]))
    assert traj.effective_inertia_kg_m2[7] == s.effective_inertia_kg_m2
    assert np.array_equal(traj.shape_momentum_kg_m2_s[7], s.quantities.shape_momentum_kg_m2_s)
    assert traj.human_only and traj.total_mass_kg == model.total_mass_kg
    # BIO-04 fit -> analytic q, qdot -> BIO-05 trajectory
    units = tuple("m" if c in ("pelvis_tx", "pelvis_ty") else "rad" for c in names)
    hist = tf.CoordinateHistory("SYN05", "0" * 64, t, names, units, qarr, np.ones(qarr.shape, dtype=bool),
                                "synthetic BIO-05 test trajectory")
    stride = tf.StrideWindow(0.0, 0.7, "right", "synthetic", "synthetic test window")
    settings = tf.approved_fit_settings(0.7, names, "synthetic BIO-05 test").replace(smoothing=1e-12)
    fit = tf.fit_stride(hist, stride, settings)
    tt = np.linspace(0.05, 0.6, 5)
    ft = model.trajectory_from_fit(fit, tt)
    direct = model.trajectory(tt, fit.evaluate(tt, 0), fit.evaluate(tt, 1), names)
    assert np.array_equal(ft.shape_momentum_kg_m2_s, direct.shape_momentum_kg_m2_s)


def test_prediction_side_module_does_not_import_validation_force_data():
    src = (ROOT / "src" / "running_contact_validation" / "biomechanics" / "segment_kinematics.py").read_text()
    tree = ast.parse(src)
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if "validation." in m.replace("running_contact_validation", "")]
    assert "force_data" not in src


# ---------------------------------------------------------------------------
# Centroidal momentum matrix, COM-state evaluation, inertia cross-check,
# live OpenSim (incorporated after the PR #54 review, cf. PR #53)
# ---------------------------------------------------------------------------


def test_centroidal_momentum_matrix_and_com_jacobian(model):
    rng = np.random.default_rng(67)
    for _ in range(4):
        q, qd = random_state(model, rng)
        s = model.state(q, qd)
        qdv = np.array([qd[c] for c in model.coordinates])
        A, J = s.centroidal_momentum_matrix, s.com_jacobian
        assert A.shape == J.shape == (3, 16)
        assert np.allclose(A @ qdv, s.angular_momentum_kg_m2_s, atol=1e-12)
        assert np.allclose(J @ qdv, s.quantities.com_velocity_m_s, atol=1e-13)
        j = model.coordinates.index("pelvis_tilt")
        assert np.allclose(A[:, j], s.quantities.composite_inertia_kg_m2 @ E_Z, atol=1e-12)
        shape = qdv.copy()
        shape[j] = 0.0
        assert np.allclose(A @ shape, s.quantities.shape_momentum_kg_m2_s, atol=1e-12)
        for c in ("pelvis_tx", "pelvis_ty"):  # translation rates carry no momentum about the COM
            assert np.abs(A[:, model.coordinates.index(c)]).max() < 1e-13
            assert np.allclose(J[:, model.coordinates.index(c)], np.eye(3)[[0, 1][c == "pelvis_ty"]], atol=1e-14)


def test_zero_internal_rates_give_zero_shape_momentum(model):
    q, _ = random_state(model, np.random.default_rng(71))
    qd = {c: 0.0 for c in model.coordinates}
    qd.update(pelvis_tilt=2.3, pelvis_tx=4.0, pelvis_ty=-0.5)
    s = model.state(q, qd)
    assert np.abs(s.quantities.shape_momentum_kg_m2_s).max() < 1e-13
    assert np.allclose(s.angular_momentum_kg_m2_s, s.quantities.composite_inertia_kg_m2 @ E_Z * 2.3, atol=1e-12)


def test_state_from_com_recovers_root_translation(model):
    rng = np.random.default_rng(73)
    q, qd = random_state(model, rng)
    ref = model.state(q, qd)
    names = [c for c in model.coordinates if c not in ("pelvis_tilt", "pelvis_tx", "pelvis_ty")]
    th, thd = {c: q[c] for c in names}, {c: qd[c] for c in names}
    s = model.state_from_com(th, thd, q["pelvis_tilt"], qd["pelvis_tilt"], ref.quantities.com_m[:2],
                             ref.quantities.com_velocity_m_s[:2])
    for c in ("pelvis_tx", "pelvis_ty"):
        i = model.coordinates.index(c)
        assert s.kinematics.q[i] == pytest.approx(q[c], abs=1e-14)
        assert s.kinematics.qdot[i] == pytest.approx(qd[c], abs=1e-13)
    other = model.state_from_com(th, thd, q["pelvis_tilt"], qd["pelvis_tilt"], [12.0, 0.95], [3.5, 0.1])
    assert np.allclose(other.quantities.com_m[:2], [12.0, 0.95], atol=1e-14)
    assert np.allclose(other.quantities.com_velocity_m_s[:2], [3.5, 0.1], atol=1e-13)
    assert np.allclose(other.quantities.rho_m, ref.quantities.rho_m, atol=1e-13)
    assert other.effective_inertia_kg_m2 == pytest.approx(ref.effective_inertia_kg_m2, rel=1e-13)
    assert other.shape_momentum_z == pytest.approx(ref.shape_momentum_z, abs=1e-12)
    with pytest.raises(sk.SegmentKinematicsError, match="theta must give exactly"):
        model.state_from_com({**th, "pelvis_tx": 0.0}, thd, 0.0, 0.0, [0, 1], [0, 0])


def test_scaled_model_typed_segments_must_match_its_osim(scaled):
    import dataclasses

    b = "femur_r"
    seg = dataclasses.replace(scaled.segments[b], mass_kg=scaled.segments[b].mass_kg * (1 + 1e-9))
    tampered = dataclasses.replace(scaled, segments={**scaled.segments, b: seg})
    with pytest.raises(sk.SegmentKinematicsError, match="differ from its .osim"):
        sk.SegmentKinematicModel(tampered)


def _vec3(v) -> np.ndarray:
    """Copy a SimTK Vec3 element-wise (``to_numpy`` of a temporary can read freed memory)."""
    return np.array([v.get(i) for i in range(3)], dtype=float)


@pytest.mark.skipif(importlib.util.find_spec("opensim") is None, reason="opensim not installed")
def test_scaled_model_matches_live_opensim(scaled, model, tmp_path):
    """The non-uniformly scaled (affine-inertia) model evaluated directly by OpenSim 4.6."""
    import opensim as osim

    om = osim.Model(str(scaled.write_osim(tmp_path / "scaled.osim")))
    state = om.initSystem()
    cs = om.getCoordinateSet()
    matter = om.getMatterSubsystem()
    rng = np.random.default_rng(79)
    for _ in range(3):
        q, qd = random_state(model, rng)
        full = {**sk.APPROVED_FIXED_COORDINATES, **q}
        for i in range(cs.getSize()):
            cs.get(i).setLocked(state, False)
        for name, val in full.items():
            cs.get(name).setValue(state, val, False)
            cs.get(name).setSpeedValue(state, qd.get(name, 0.0))
        for side in ("r", "l"):  # the coupler: beta = knee angle (LinearFunction 1, 0)
            cs.get(f"knee_angle_{side}_beta").setValue(state, full[f"knee_angle_{side}"], False)
            cs.get(f"knee_angle_{side}_beta").setSpeedValue(state, qd[f"knee_angle_{side}"])
        om.realizeVelocity(state)
        s = model.state(q, qd)
        assert np.allclose(s.quantities.com_m, _vec3(om.calcMassCenterPosition(state)), atol=ROUND_OFF_POSE)
        assert np.allclose(s.quantities.com_velocity_m_s, _vec3(om.calcMassCenterVelocity(state)),
                           atol=ROUND_OFF_RATE)
        mom = matter.calcSystemCentralMomentum(state)  # keep the SWIG object alive while copying
        H = _vec3(mom.get(0))
        assert np.allclose(s.angular_momentum_kg_m2_s, H, atol=ROUND_OFF_H)
        assert om.getTotalMass(state) == pytest.approx(s.quantities.total_mass_kg, rel=1e-14)
        for i in range(om.getBodySet().getSize()):
            b = om.getBodySet().get(i)
            k = s.kinematics.index(b.getName())
            assert np.allclose(s.kinematics.omega_rad_s[k], _vec3(b.getAngularVelocityInGround(state)),
                               atol=ROUND_OFF_RATE)
            assert np.allclose(s.kinematics.p_LB_m[k], _vec3(b.getTransformInGround(state).p()),
                               atol=ROUND_OFF_POSE)


def test_planar_two_segment_closed_form_ieff_and_h():
    """Base + link on a sagittal pin: I_eff = I1 + I2 + mu d^2, h_z = (I2 + mu d.s) theta_dot."""
    m1, m2 = 4.0, 1.5
    i1, i2 = np.diag([0.02, 0.03, 0.05]), np.diag([0.01, 0.015, 0.02])
    c1, c2 = np.array([0.05, -0.02, 0.0]), np.array([0.0, -0.25, 0.0])
    joint = np.array([0.1, -0.3, 0.0])  # in the base frame; the link frame origin sits at the joint
    xml = fx.model_xml([fx.body_xml("base", m1, c1, i1), fx.body_xml("link", m2, c2, i2)],
                       [fx.root_joint("base"), fx.pin_joint("pin", "base", "link", "q", joint, (0, 0, 0))])
    m = sk.SegmentKinematicModel(xml, fixed_coordinates={"root_list": 0.0, "root_rot": 0.0, "root_tz": 0.0},
                                 root_rotation="root_tilt")
    mu = m1 * m2 / (m1 + m2)
    for phi, th, phid, thd in ((0.0, 0.0, 0.0, 1.0), (0.4, -0.7, 1.3, 2.5), (-1.1, 1.9, -0.6, -3.0)):
        q = {"root_tilt": phi, "root_tx": 0.3, "root_ty": 1.0, "q": th}
        qd = {"root_tilt": phid, "root_tx": 0.7, "root_ty": -0.2, "q": thd}
        s = m.state(q, qd)
        rz = Rotation.from_rotvec(E_Z * phi).as_matrix()
        r1 = rz @ c1
        sl = rz @ Rotation.from_rotvec(E_Z * th).as_matrix() @ c2  # link COM relative to the joint
        d = rz @ joint + sl - r1  # COM2 - COM1
        assert s.effective_inertia_kg_m2 == pytest.approx(i1[2, 2] + i2[2, 2] + mu * d @ d, rel=1e-14)
        assert s.shape_momentum_z == pytest.approx((i2[2, 2] + mu * d @ sl) * thd, abs=1e-13)
        assert s.quantities.angular_momentum_z == pytest.approx(
            s.effective_inertia_kg_m2 * phid + (i2[2, 2] + mu * d @ sl) * thd, abs=1e-13)
        x, v, jac = s.station_relative_to_com("link", [0.0, -0.4, 0.0])
        x_abs, v_abs, _ = s.kinematics.station("link", [0.0, -0.4, 0.0])
        assert np.allclose(x, x_abs - s.quantities.com_m) and np.allclose(v, v_abs - s.quantities.com_velocity_m_s)
        assert np.allclose(jac[:, [1, 2]], 0.0, atol=1e-15)  # root translations do not move COM-relative points
