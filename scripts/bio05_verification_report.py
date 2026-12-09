"""BIO-05 verification report: segment kinematics, human-only COM, I_eff and h.

Writes ``data/models/rajagopal2016/bio05_verification_report.json`` with the
largest discrepancies of the production evaluator
(:mod:`running_contact_validation.biomechanics.segment_kinematics`) against
its independent oracles, on synthetic data only:

1. OpenSim 4.6 reference states (committed JSON; OpenSim is not run here);
2. the BIO-00 complex-step evaluator (``scripts/bio00_osim_tools.py``) on a
   BIO-02-scaled template with synthetic non-uniform factors;
3. the residual angular-momentum oracle (finite-differenced poses);
4. finite differences of the position-level kinematics;
5. invariance under a common rigid translation and rotation about ``z``;
6. ``I_eff``, inertia admissibility and ``sum_i m_i rho_dot_i`` over
   representative configurations.

Usage: ``uv run python scripts/bio05_verification_report.py [--out PATH]``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import bio00_osim_tools as tools
import bio05_fixtures as fx

from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics import segment_kinematics as sk
from running_contact_validation.biomechanics.mocap import SubjectAnthropometry

REF = ROOT / "data" / "models" / "rajagopal2016" / "opensim_reference_states.json"
OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio05_verification_report.json"
E_Z = np.array([0.0, 0.0, 1.0])
ENVELOPE = {
    "pelvis_tilt": (-0.35, 0.2), "pelvis_tx": (-0.5, 0.5), "pelvis_ty": (0.85, 1.05),
    "lumbar_extension": (-0.3, 0.2), "hip_flexion": (-0.45, 1.0), "knee_angle": (0.05, 1.9),
    "ankle_angle": (-0.6, 0.35), "mtp_angle": (-0.4, 0.4), "arm_flex": (-0.8, 0.6), "elbow_flex": (0.3, 1.9),
}


def _rng(c):
    return ENVELOPE.get(c, ENVELOPE.get(c[:-2], (-0.2, 0.2)))


def _state(m, rng, rate=3.0):
    return ({c: float(rng.uniform(*_rng(c))) for c in m.coordinates},
            {c: float(rng.uniform(-rate, rate)) for c in m.coordinates})


def _scaled():
    rng = np.random.default_rng(5)
    per: dict[str, tuple[float, float, float]] = {}
    for b in sc.template_body_names():
        key = b[:-2] if b.endswith(("_r", "_l")) else b
        per.setdefault(key, tuple(float(x) for x in rng.uniform(0.9, 1.15, 3)))
    factors = {b: per[b[:-2] if b.endswith(("_r", "_l")) else b] for b in sc.template_body_names()}
    subject = SubjectAnthropometry("SYN05", 68.2, 1.74, "synthetic", "synthetic")
    return sc.scale_model(subject, sc.ScaleFactorSet.from_mapping(factors, "synthetic", "BIO-05 report"))


def opensim_agreement() -> dict:
    ref = json.loads(REF.read_text())
    cfg = sk.SegmentKinematicModel(sc.TEMPLATE_PATH)
    free = sk.SegmentKinematicModel(sc.TEMPLATE_PATH, fixed_coordinates={})
    err = {"pose_R": 0.0, "pose_p_m": 0.0, "omega_rad_s": 0.0, "com_m": 0.0, "com_velocity_m_s": 0.0,
           "H_C_kg_m2_s": 0.0, "I_eff_rel": 0.0, "station_velocity_m_s": 0.0, "decomposition_residual_z": 0.0}
    for s in ref["states"]:
        m = cfg if "stingel" in s["label"] else free
        st = m.state({c: s["q"][c] for c in m.coordinates}, {c: s["qdot"][c] for c in m.coordinates})
        k = st.kinematics
        for b, r in s["bodies"].items():
            i = k.index(b)
            err["pose_R"] = max(err["pose_R"], float(np.abs(k.R_LB[i] - r["R_OB"]).max()))
            err["pose_p_m"] = max(err["pose_p_m"], float(np.abs(k.p_LB_m[i] - r["p_OB_m"]).max()))
            err["omega_rad_s"] = max(err["omega_rad_s"], float(np.abs(k.omega_rad_s[i] - r["omega_O_rad_s"]).max()))
        err["com_m"] = max(err["com_m"], float(np.abs(st.quantities.com_m - s["com_O_m"]).max()))
        err["com_velocity_m_s"] = max(err["com_velocity_m_s"],
                                      float(np.abs(st.quantities.com_velocity_m_s - s["com_velocity_O_m_s"]).max()))
        err["H_C_kg_m2_s"] = max(err["H_C_kg_m2_s"], float(np.abs(
            st.angular_momentum_kg_m2_s - s["central_angular_momentum_O_kg_m2_s"]).max()))
        err["I_eff_rel"] = max(err["I_eff_rel"], abs(st.effective_inertia_kg_m2 / s["I_eff_pelvis_tilt_kg_m2"] - 1))
        err["decomposition_residual_z"] = max(err["decomposition_residual_z"], abs(st.decomposition_residual_z))
        for stn in s["stations"].values():
            _, v, _ = k.station(stn["body"], stn["location_m"])
            err["station_velocity_m_s"] = max(err["station_velocity_m_s"],
                                              float(np.abs(v - stn["velocity_O_m_s"]).max()))
    return {"n_states": len(ref["states"]), "opensim_version": ref["opensim_version"], "max_abs_error": err}


def bio00_agreement(scaled, model) -> dict:
    with tempfile.TemporaryDirectory() as d:
        path = scaled.write_osim(pathlib.Path(d) / "scaled.osim")
        ref_model = tools.load_osim(path).with_fixed(dict(sk.APPROVED_FIXED_COORDINATES))
    rng = np.random.default_rng(11)
    err = {"H_C_kg_m2_s": 0.0, "I_eff_rel": 0.0, "h_z_kg_m2_s": 0.0, "J_v": 0.0, "J_omega": 0.0}
    for _ in range(10):
        q, qd = _state(model, rng)
        s = model.state(q, qd)
        ks = tools.kinematic_state(ref_model, q)
        qdv = tools.ordered_qdot(ks, qd)
        ms = tools.mass_state(ref_model, ks, qdv)
        i_eff, h = tools.sagittal_inertia_terms(ref_model, ks, qdv, "pelvis_tilt")
        perm = [ks.coords.index(c) for c in model.coordinates]
        err["H_C_kg_m2_s"] = max(err["H_C_kg_m2_s"], float(np.abs(s.angular_momentum_kg_m2_s - ms.h_com).max()))
        err["I_eff_rel"] = max(err["I_eff_rel"], abs(s.effective_inertia_kg_m2 / i_eff - 1))
        err["h_z_kg_m2_s"] = max(err["h_z_kg_m2_s"], abs(s.shape_momentum_z - h))
        for i, b in enumerate(model.bodies):
            _, jac = tools.station_jacobian(ks, b, scaled.segments[b].com_m)
            err["J_v"] = max(err["J_v"], float(np.abs(s.kinematics.J_v[i] - jac[:, perm]).max()))
            err["J_omega"] = max(err["J_omega"], float(np.abs(
                s.kinematics.J_omega[i] - tools.angular_velocity_jacobian(ks, b)[:, perm]).max()))
    return {"n_states": 10, "max_abs_error": err}


def residual_oracle(model) -> dict:
    rng = np.random.default_rng(13)
    rows = []
    for _ in range(5):
        base = {c: 0.5 * sum(_rng(c)) for c in model.coordinates}
        q_of_t, qd_of_t = fx.sinusoid_trajectory(model.coordinates, rng, base, 0.35)
        for t in np.linspace(0.0, 0.7, 8):
            s = model.state(q_of_t(t), qd_of_t(t))
            o = sk.residual_angular_momentum_oracle(model, q_of_t, float(t), dt=1e-4)
            rows.append((float(np.abs(o["angular_momentum_kg_m2_s"] - s.angular_momentum_kg_m2_s).max()),
                         abs(o["residual_shape_momentum_z"] - s.shape_momentum_z),
                         float(np.abs(o["residual_shape_momentum_kg_m2_s"]
                                      - s.quantities.shape_momentum_kg_m2_s).max()),
                         float(np.abs(s.angular_momentum_kg_m2_s).max()), abs(s.shape_momentum_z)))
    a = np.array(rows)
    return {"n_samples": len(rows), "dt_s": 1e-4, "scheme": "4th-order central differences of poses",
            "max_abs_H_C_difference_kg_m2_s": float(a[:, 0].max()),
            "max_abs_h_z_difference_kg_m2_s": float(a[:, 1].max()),
            "max_abs_h_vector_difference_kg_m2_s": float(a[:, 2].max()),
            "max_abs_H_C_kg_m2_s": float(a[:, 3].max()), "max_abs_h_z_kg_m2_s": float(a[:, 4].max())}


def invariance(model) -> dict:
    rng = np.random.default_rng(19)
    out = {"translation_I_eff_rel": 0.0, "translation_h_kg_m2_s": 0.0, "rotation_H_kg_m2_s": 0.0,
           "rotation_I_C_kg_m2": 0.0, "root_translation_rate_h_kg_m2_s": 0.0}
    for _ in range(5):
        q, qd = _state(model, rng)
        qd.update(pelvis_tx=0.0, pelvis_ty=0.0)
        s0 = model.state(q, qd)
        s1 = model.state({**q, "pelvis_tx": q["pelvis_tx"] + 0.7, "pelvis_ty": q["pelvis_ty"] - 0.1}, qd)
        out["translation_I_eff_rel"] = max(out["translation_I_eff_rel"],
                                           abs(s1.effective_inertia_kg_m2 / s0.effective_inertia_kg_m2 - 1))
        out["translation_h_kg_m2_s"] = max(out["translation_h_kg_m2_s"], float(np.abs(
            s1.quantities.shape_momentum_kg_m2_s - s0.quantities.shape_momentum_kg_m2_s).max()))
        Q = Rotation.from_rotvec(E_Z * 0.37).as_matrix()
        s2 = model.state({**q, "pelvis_tilt": q["pelvis_tilt"] + 0.37}, qd)
        out["rotation_H_kg_m2_s"] = max(out["rotation_H_kg_m2_s"], float(np.abs(
            s2.angular_momentum_kg_m2_s - Q @ s0.angular_momentum_kg_m2_s).max()))
        out["rotation_I_C_kg_m2"] = max(out["rotation_I_C_kg_m2"], float(np.abs(
            s2.quantities.composite_inertia_kg_m2 - Q @ s0.quantities.composite_inertia_kg_m2 @ Q.T).max()))
        s3 = model.state(q, {**qd, "pelvis_tx": 3.0, "pelvis_ty": -1.0})
        out["root_translation_rate_h_kg_m2_s"] = max(out["root_translation_rate_h_kg_m2_s"], float(np.abs(
            s3.quantities.shape_momentum_kg_m2_s - s0.quantities.shape_momentum_kg_m2_s).max()))
    return out


def coupling_api(model) -> dict:
    """Centroidal momentum matrix and COM-state evaluation (root translations recovered)."""
    rng = np.random.default_rng(67)
    out = {"A_qdot_minus_H_kg_m2_s": 0.0, "A_phi_minus_I_C_e_z_kg_m2": 0.0,
           "com_state_root_translation_m": 0.0, "com_state_root_rate_m_s": 0.0}
    j = model.coordinates.index("pelvis_tilt")
    names = [c for c in model.coordinates if c not in ("pelvis_tilt", "pelvis_tx", "pelvis_ty")]
    for _ in range(10):
        q, qd = _state(model, rng)
        s = model.state(q, qd)
        qdv = np.array([qd[c] for c in model.coordinates])
        a = s.centroidal_momentum_matrix
        out["A_qdot_minus_H_kg_m2_s"] = max(out["A_qdot_minus_H_kg_m2_s"],
                                           float(np.abs(a @ qdv - s.angular_momentum_kg_m2_s).max()))
        out["A_phi_minus_I_C_e_z_kg_m2"] = max(out["A_phi_minus_I_C_e_z_kg_m2"], float(np.abs(
            a[:, j] - s.quantities.composite_inertia_kg_m2 @ E_Z).max()))
        r = model.state_from_com({c: q[c] for c in names}, {c: qd[c] for c in names}, q["pelvis_tilt"],
                                 qd["pelvis_tilt"], s.quantities.com_m[:2], s.quantities.com_velocity_m_s[:2])
        for c in ("pelvis_tx", "pelvis_ty"):
            i = model.coordinates.index(c)
            out["com_state_root_translation_m"] = max(out["com_state_root_translation_m"],
                                                      abs(r.kinematics.q[i] - q[c]))
            out["com_state_root_rate_m_s"] = max(out["com_state_root_rate_m_s"], abs(r.kinematics.qdot[i] - qd[c]))
    return out


def admissibility(model) -> dict:
    rng = np.random.default_rng(37)
    i_eff, rel_mom, tri, pd = [], 0.0, -np.inf, np.inf
    for _ in range(200):
        q, qd = _state(model, rng)
        s = model.state(q, qd).quantities
        i_eff.append(s.effective_inertia_kg_m2)
        rel_mom = max(rel_mom, float(np.abs((model.masses[:, None] * s.rho_dot_m_s).sum(axis=0)).max()))
        ev = np.linalg.eigvalsh(s.composite_inertia_kg_m2)
        pd = min(pd, float(ev[0] / ev[-1]))
        tri = max(tri, max(float(ev[k] - ev[(k + 1) % 3] - ev[(k + 2) % 3]) for k in range(3)) / float(ev[-1]))
    return {"n_configurations": 200, "I_eff_min_kg_m2": float(min(i_eff)), "I_eff_max_kg_m2": float(max(i_eff)),
            "I_C_min_over_max_principal": pd, "I_C_max_triangle_excess_rel": tri,
            "max_abs_sum_m_rho_dot_kg_m_s": rel_mom,
            "segment_inertia_checks_passed": all(c.passed for c in model.inertia.checks())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()
    scaled = _scaled()
    model = sk.SegmentKinematicModel(scaled)
    template = sk.SegmentKinematicModel(sc.TEMPLATE_PATH)
    q0 = {c: template.kinematics.defaults[c] for c in template.coordinates}
    report = {
        "schema": "rcv-bio05-verification/1",
        "generator": "scripts/bio05_verification_report.py",
        "data": "synthetic only; no force, moment, COP or force-derived data",
        "frame": sk.LAB_FRAME,
        "model": {"template": str(sc.TEMPLATE_PATH.relative_to(ROOT)), "template_sha256": sc.TEMPLATE_SHA256,
                  "n_bodies": len(model.bodies), "bodies": list(model.bodies),
                  "input_coordinates": list(model.coordinates),
                  "fixed_coordinates": dict(model.fixed_coordinates),
                  "dependent_coordinates": {d: ind for d, (ind, _) in model.kinematics.couplers.items()},
                  "scaled_subject_mass_kg": scaled.anthropometry.body_mass_kg,
                  "summed_segment_mass_kg": model.total_mass_kg,
                  "template_default_pose_I_eff_kg_m2": template.state(q0).effective_inertia_kg_m2},
        "opensim_reference": opensim_agreement(),
        "bio00_complex_step": bio00_agreement(scaled, model),
        "residual_oracle": residual_oracle(model),
        "invariance": invariance(model),
        "admissibility": admissibility(model),
        "coupling_api": coupling_api(model),
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
