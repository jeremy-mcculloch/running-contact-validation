"""BIO-00: how planar is the candidate model under sagittal-only coordinates?

Usage, from the repository root::

    uv run python scripts/bio00_planarity_study.py

Writes ``data/models/stingel2026/planarity_study.json`` and prints Markdown
tables for the model-selection report. All motions are **synthetic**: (a)
single-coordinate sweeps over each sagittal coordinate's full range from the
default pose, and (b) a smooth periodic running-like trajectory whose
amplitudes are illustrative round numbers (not fitted to any data). The four
out-of-plane coordinates are held at zero throughout. All quantities are
human-body only (no shoe mass) and expressed in the OpenSim ground frame
(x forward, y up, z right), SI units.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools

MODEL = ROOT / "data" / "models" / "stingel2026" / "strong_mk15_rv1_dgf_kneedampremoved.osim"
OUT = ROOT / "data" / "models" / "stingel2026" / "planarity_study.json"

SAGITTAL_INTERNAL = [
    "lumbar_extension", "hip_flexion_r", "knee_angle_r", "ankle_angle_r", "mtp_angle_r",
    "arm_flex_r", "elbow_flex_r",
]
DISTAL = {  # body whose out-of-plane motion is reported for each sweep
    "lumbar_extension": "torso", "hip_flexion_r": "tibia_r", "knee_angle_r": "tibia_r",
    "ankle_angle_r": "calcn_r", "mtp_angle_r": "toes_r", "arm_flex_r": "humerus_r", "elbow_flex_r": "hand_r",
}

# Synthetic periodic trajectory: q(t) = mean + amp * sin(2 pi t / T + phase).
STRIDE_PERIOD_S = 0.70
TRAJ = {  # name: (mean [rad], amplitude [rad], phase [rad]); left side shifted by pi
    "pelvis_tilt": (0.0, 0.03, 0.0),
    "lumbar_extension": (-0.15, 0.04, 0.5),
    "hip_flexion": (0.30, 0.55, 0.0),
    "knee_angle": (0.90, 0.75, -1.2),
    "ankle_angle": (0.00, 0.30, -2.0),
    "mtp_angle": (-0.15, 0.15, -2.5),
    "arm_flex": (0.00, 0.45, math.pi),
    "elbow_flex": (1.30, 0.25, math.pi),
}


def trajectory(t: float) -> tuple[dict, dict]:
    q, qd = {}, {}
    w = 2.0 * math.pi / STRIDE_PERIOD_S
    for base, (mean, amp, ph) in TRAJ.items():
        sides = [("", 0.0)] if base in ("pelvis_tilt", "lumbar_extension") else [("_r", 0.0), ("_l", math.pi)]
        for suffix, shift in sides:
            arg = w * t + ph + shift
            q[base + suffix] = mean + amp * math.sin(arg)
            qd[base + suffix] = amp * w * math.cos(arg)
    q["pelvis_tx"], qd["pelvis_tx"] = 4.0 * t, 4.0
    q["pelvis_ty"], qd["pelvis_ty"] = 0.95 + 0.03 * math.sin(2 * w * t), 0.06 * w * math.cos(2 * w * t)
    return q, qd


def _tilt_deg(r: np.ndarray, r0: np.ndarray) -> float:
    """Angle by which the rotation from the default pose moves ground ``z``."""
    rel = r @ r0.T
    return math.degrees(math.acos(min(1.0, abs(rel[2, 2]))))


def coordinate_sweeps(model: tools.OsimModel) -> list[dict]:
    rows = []
    for name in SAGITTAL_INTERNAL:
        c = model.coordinates[name]
        body = DISTAL[name]
        b = model.bodies[body]
        q0 = {k: model.coordinates[k].default_value for k in model.independent_coordinates}
        ks0 = tools.kinematic_state(model, q0)
        com0, _ = tools.station_jacobian(ks0, body, b.mass_center)
        dz, tilt, wratio = [], [], []
        for v in np.linspace(c.range[0], c.range[1], 41):
            q = dict(q0)
            q[name] = float(v)
            ks = tools.kinematic_state(model, q)
            com, _ = tools.station_jacobian(ks, body, b.mass_center)
            dz.append(abs(com[2] - com0[2]))
            tilt.append(_tilt_deg(ks.R[body], ks0.R[body]))
            w = tools.angular_velocity_jacobian(ks, body)[:, ks.coords.index(name)]
            wratio.append(float(np.hypot(w[0], w[1]) / np.linalg.norm(w)))
        rows.append({
            "coordinate": name, "range_rad": list(c.range), "reported_body": body,
            "max_abs_com_z_change_m": max(dz),
            "max_out_of_plane_rotation_from_default_pose_deg": max(tilt),
            "max_out_of_plane_fraction_of_angular_velocity": max(wratio),
        })
    return rows


def running_trajectory(model: tools.OsimModel, n: int = 70) -> dict:
    ts = np.linspace(0.0, STRIDE_PERIOD_S, n, endpoint=False)
    foot_points = {cg["name"]: (cg["frame"], np.array(cg["location_m"]))
                   for cg in model.contact_geometry if cg["type"] == "ContactSphere"}
    com_z, hxy, hz, ieff, hshape, foot_z = [], [], [], [], [], {k: [] for k in foot_points}
    hxy_offset, calcn_w = [], []
    vcom_err = []
    for t in ts:
        q, qd = trajectory(float(t))
        ks = tools.kinematic_state(model, q)
        u = tools.ordered_qdot(ks, qd)
        ms = tools.mass_state(model, ks, u)
        i_eff, h = tools.sagittal_inertia_terms(model, ks, u, "pelvis_tilt")
        com_z.append(ms.com[2])
        # part of H_xy explained by lateral (z) COM offsets of segments moving in x-y
        hl = np.zeros(3)
        for name, b in model.bodies.items():
            x, jac = tools.station_jacobian(ks, name, b.mass_center)
            d = x - ms.com
            v = jac @ u - ms.com_velocity
            hl += b.mass * np.cross(np.array([0.0, 0.0, d[2]]), np.array([v[0], v[1], 0.0]))
        hxy_offset.append(float(np.hypot(*(ms.h_com[:2] - hl[:2]))))
        w = tools.body_angular_velocity(ks, "calcn_r", u)
        calcn_w.append((float(np.hypot(w[0], w[1])), float(np.linalg.norm(w))))
        hxy.append(float(np.hypot(ms.h_com[0], ms.h_com[1])))
        hz.append(float(ms.h_com[2]))
        ieff.append(i_eff)
        hshape.append(h)
        for k, (body, s) in foot_points.items():
            x, _ = tools.station_jacobian(ks, body, s)
            foot_z[k].append(x[2])
        # independent check: COM velocity vs central difference of COM position
        dt = 1e-6
        qp, _ = trajectory(float(t) + dt)
        qm, _ = trajectory(float(t) - dt)
        cp = tools.mass_state(model, tools.kinematic_state(model, qp), u).com
        cm = tools.mass_state(model, tools.kinematic_state(model, qm), u).com
        vcom_err.append(float(np.abs((cp - cm) / (2 * dt) - ms.com_velocity).max()))
    hz_a = np.array(hz)
    return {
        "stride_period_s": STRIDE_PERIOD_S,
        "samples": n,
        "trajectory_definition": {k: {"mean_rad": v[0], "amplitude_rad": v[1], "phase_rad": v[2]} for k, v in TRAJ.items()},
        "human_com_z_range_m": [float(min(com_z)), float(max(com_z))],
        "max_abs_H_xy_kg_m2_s": max(hxy),
        "max_abs_H_z_kg_m2_s": float(np.abs(hz_a).max()),
        "rms_H_xy_over_rms_H_z": float(np.sqrt(np.mean(np.square(hxy))) / np.sqrt(np.mean(hz_a ** 2))),
        "max_abs_H_xy_not_from_lateral_offsets_kg_m2_s": max(hxy_offset),
        "rms_out_of_plane_over_rms_total_calcn_r_angular_velocity": float(
            np.sqrt(np.mean([a * a for a, _ in calcn_w])) / np.sqrt(np.mean([b * b for _, b in calcn_w]))),
        "I_eff_range_kg_m2": [min(ieff), max(ieff)],
        "h_shape_range_kg_m2_s": [min(hshape), max(hshape)],
        "foot_contact_sphere_z_range_m": {k: [float(min(v)), float(max(v))] for k, v in foot_z.items()},
        "foot_contact_sphere_z_variation_m": {k: float(max(v) - min(v)) for k, v in foot_z.items()},
        "max_com_velocity_vs_finite_difference_m_s": max(vcom_err),
    }


def toes_l_mirror_sensitivity(model: tools.OsimModel, n: int = 70) -> dict:
    """Effect of mirroring the ``toes_l`` COM z (a hypothetical correction).

    The distributed file is not modified: an in-memory copy with
    ``toes_l.mass_center.z`` negated is compared with the file as distributed
    along the synthetic trajectory.
    """
    toes = model.bodies["toes_l"]
    mirrored = dataclasses.replace(model, bodies=dict(model.bodies))
    mirrored.bodies["toes_l"] = dataclasses.replace(toes, mass_center=toes.mass_center * np.array([1.0, 1.0, -1.0]))
    dcom, dieff, dh, hmax = np.zeros(3), 0.0, 0.0, 0.0
    for t in np.linspace(0.0, STRIDE_PERIOD_S, n, endpoint=False):
        q, qd = trajectory(float(t))
        ks = tools.kinematic_state(model, q)
        u = tools.ordered_qdot(ks, qd)
        a, b = tools.mass_state(model, ks, u), tools.mass_state(mirrored, ks, u)
        i1, h1 = tools.sagittal_inertia_terms(model, ks, u, "pelvis_tilt")
        i2, h2 = tools.sagittal_inertia_terms(mirrored, ks, u, "pelvis_tilt")
        dcom = np.maximum(dcom, np.abs(a.com - b.com))
        dieff = max(dieff, abs(i1 - i2) / i1)
        dh = max(dh, abs(h1 - h2))
        hmax = max(hmax, abs(h1))
    q0 = {c: model.coordinates[c].default_value for c in model.independent_coordinates}
    ks0 = tools.kinematic_state(model, q0)
    lateral = {}
    for side in ("r", "l"):
        x, _ = tools.station_jacobian(ks0, f"toes_{side}", model.bodies[f"toes_{side}"].mass_center)
        lateral[side] = float(x[2] - ks0.p[f"toes_{side}"][2])
    return {
        "toes_mass_kg": toes.mass,
        "default_pose_toes_com_minus_mtp_origin_z_m": lateral,
        "max_abs_human_com_change_xyz_m": dcom.tolist(),
        "max_relative_I_eff_change": dieff,
        "max_abs_h_change_kg_m2_s": dh,
        "max_abs_h_kg_m2_s": hmax,
    }


def main() -> None:
    model = tools.load_osim(MODEL)
    sweeps = coordinate_sweeps(model)
    traj = running_trajectory(model)
    toes = toes_l_mirror_sensitivity(model)
    OUT.write_text(json.dumps({"generator": "scripts/bio00_planarity_study.py", "model_sha256": model.sha256,
                               "frame": "OpenSim ground O (x forward, y up, z right); SI",
                               "out_of_plane_coordinates_held_at": 0.0,
                               "coordinate_sweeps": sweeps, "synthetic_running_trajectory": traj,
                               "toes_l_com_mirror_sensitivity": toes}, indent=1) + "\n")
    print("| Coordinate (right side) | Range [deg] | Reported body | max |dz_COM| [mm] | max out-of-plane rotation vs default pose [deg] | max out-of-plane share of omega |")
    print("|---|---|---|---|---|---|")
    for r in sweeps:
        lo, hi = (tools.deg(x) for x in r["range_rad"])
        print(f"| `{r['coordinate']}` | {lo:.0f} to {hi:.0f} | {r['reported_body']} | {1e3 * r['max_abs_com_z_change_m']:.1f} | "
              f"{r['max_out_of_plane_rotation_from_default_pose_deg']:.1f} | {r['max_out_of_plane_fraction_of_angular_velocity']:.3f} |")
    print()
    for k, v in traj.items():
        if k != "trajectory_definition":
            print(f"- {k}: {v}")
    print()
    for k, v in toes.items():
        print(f"- toes_l mirror sensitivity, {k}: {v}")


if __name__ == "__main__":
    main()
