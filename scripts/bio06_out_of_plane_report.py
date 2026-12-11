"""BIO-06: quantify out-of-plane foot motion and compare candidate 3D-to-2D reductions.

Assessment for the D12 approval gate (docs/bio06_foot_kinematics.md §7). It
evaluates the unscaled Rajagopal 2016 template in the approved configuration
over a **synthetic** sagittal running-like stride (sinusoidal hip, knee, ankle
and MTP angles; no participant or force data). It reports, for each foot body:

* the out-of-plane motion: largest z excursion of illustrative body points,
  out-of-plane tilt, out-of-plane angular velocity and point velocity;
* the spread between the candidate planar reductions (axis projection,
  z-first Euler angle, planar Procrustes) in angle and position;
* the planar angular rate of each candidate against the lab ``omega_z``.

Writes ``data/models/rajagopal2016/bio06_out_of_plane_report.json``.
Run: ``uv run python scripts/bio06_out_of_plane_report.py``.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from running_contact_validation.biomechanics import foot_kinematics as fk
from running_contact_validation.biomechanics import foot_projection as fp
from running_contact_validation.biomechanics import segment_kinematics as sk

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data" / "models" / "rajagopal2016" / "Rajagopal2016.osim"
OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio06_out_of_plane_report.json"

T_STRIDE = 0.7  # s (synthetic)
N = 141
#: Synthetic joint motion (mean, amplitude, phase) in rad; right side, left shifted by half a stride.
MOTION = {"hip_flexion": (0.25, 0.45, 0.0), "knee_angle": (0.8, 0.6, -1.5), "ankle_angle": (-0.05, 0.3, 0.8)}
#: Illustrative body-fixed points (m). Proximal: the template's calcn markers RCAL, RTOE, RMT5
#: (their locations; mirrored z on the left). Distal: toes origin and two forefoot-width points.
POINTS = {
    "proximal": np.array([[-0.025, 0.02, -0.005], [0.205, 0.0297308, -0.03], [0.145, 0.02491, 0.059]]),
    "distal": np.array([[0.0, 0.0, 0.0], [0.05, -0.005, -0.03], [0.04, -0.005, 0.03]]),
}


def run(mtp_amplitude: float) -> dict:
    model = sk.SegmentKinematicModel(TEMPLATE)
    top = fk.foot_topology(model)
    t = np.linspace(0.0, T_STRIDE, N)
    w = 2 * np.pi / T_STRIDE
    feet = []
    for tt in t:
        q = {c: 0.0 for c in model.coordinates}
        qd = {c: 0.0 for c in model.coordinates}
        q["pelvis_ty"] = 0.95
        for s, ph in (("r", 0.0), ("l", np.pi)):
            for c, (a, b, p0) in {**MOTION, "mtp_angle": (0.0, mtp_amplitude, 0.4)}.items():
                q[f"{c}_{s}"] = a + b * np.sin(w * tt + ph + p0)
                qd[f"{c}_{s}"] = b * w * np.cos(w * tt + ph + p0)
        feet.append(fk.bilateral_foot_kinematics(model.evaluate(q, qd), top, {"r": "estimated", "l": "estimated"}))
    out = {}
    for s in fk.SIDES:
        mirror = np.array([1.0, 1.0, 1.0 if s == "r" else -1.0])
        for role in ("proximal", "distal"):
            b = [getattr(f[s], role) for f in feet]
            R = np.array([x.R_LB for x in b])
            p = np.array([x.p_LB_m for x in b])
            om = np.array([x.omega_rad_s for x in b])
            v = np.array([x.v_origin_m_s for x in b])
            pts = POINTS[role] * mirror
            rep = fk.out_of_plane_report(R, p, om, v, pts)
            cand = fk.planar_projection_candidates(R, p, pts)
            spread = fk.projection_spread(cand)
            rate = {}
            for name, c in cand.items():
                d = np.gradient(c["angle_rad"], t, edge_order=2)
                rate[name] = float(np.max(np.abs(d - om[:, 2])[2:-2]))
            out[f"{role}_{s}"] = {**rep, **spread, "max_abs_candidate_rate_minus_omega_z_rad_s": rate,
                                  "max_abs_omega_z_rad_s": float(np.max(np.abs(om[:, 2]))),
                                  "procrustes": procrustes(b, pts, t)}
    return out


def procrustes(bodies: list, pts: np.ndarray, t: np.ndarray) -> dict:
    """Approved D12 map (planar Procrustes) over the stride with an illustrative, uniformly weighted set.

    The reference is the first sample (a synthetic stand-in for the registered shoe-frame coordinates).
    """
    ref = np.array([bodies[0].point(x)[0] for x in pts])
    lm = fp.LandmarkSet(bodies[0].body, tuple(f"P{i}" for i in range(len(pts))), pts, ref, np.ones(len(pts)),
                        "illustrative report set (not approved)", "synthetic report reference (first sample)")
    origin = ref[:, :2].mean(axis=0)
    poses = [fp.project_attachment(b, lm, origin) for b in bodies]
    rms = np.array([p.rms_residual_m for p in poses])
    loo, wts = 0.0, 0.0
    for b in bodies[::10]:
        sens = fp.projection_sensitivity(b, lm, origin, 0.2)
        loo = max([loo] + [v["angle_rad"] for v in sens["leave_one_out"].values()])
        wts = max([wts] + [v["angle_rad"] for v in sens["weight_perturbation"].values()])
    rate = np.array([p.angular_velocity_rad_s for p in poses])
    omz = np.array([b.omega_rad_s[2] for b in bodies])
    return {
        "per_sample_rms_residual_m": rms.tolist(),
        "max_rms_residual_m": float(rms.max()),
        "min_conditioning": float(min(p.conditioning for p in poses)),
        "max_landmark_residual_m": float(max(p.max_residual_m for p in poses)),
        "max_abs_out_of_plane_z_m": float(max(np.abs(p.out_of_plane_z_m).max() for p in poses)),
        "max_abs_phi_dot_minus_omega_z_rad_s": float(np.max(np.abs(rate - omz))),
        "max_leave_one_out_angle_change_rad": loo,
        "max_weight_20pct_angle_change_rad": wts,
        "times_s": t.tolist(),
    }


def main() -> None:
    report = {
        "schema": "bio06-out-of-plane/1",
        "model": "data/models/rajagopal2016/Rajagopal2016.osim (unscaled template, approved configuration)",
        "data": "synthetic sinusoidal stride; no participant or force data",
        "stride_s": T_STRIDE,
        "samples": N,
        "motion_rad": {k: {"mean": a, "amplitude": b, "phase": p0} for k, (a, b, p0) in MOTION.items()},
        "mtp_motion_rad": {"mean": 0.0, "phase": 0.4, "amplitudes": [0.0, 0.3]},
        "points_B_m": {k: v.tolist() for k, v in POINTS.items()},
        "note": ("Angles relative to the first sample. Rate differences use second-order finite differences "
                 "of the candidate angles (assessment only)."),
        "cases": {"mtp_amplitude_0.0_rad": run(0.0), "mtp_amplitude_0.3_rad": run(0.3)},
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    for case, vals in report["cases"].items():
        print(case)
        for k, r in vals.items():
            print(f"  {k:12s} z {1e3 * r['max_abs_z_excursion_m']:6.1f} mm  tilt {np.degrees(r['max_tilt_rad']):5.2f} deg"
                  f"  |w_xy| {r['max_out_of_plane_omega_rad_s']:5.2f} rad/s  |vz| {r['max_abs_point_vz_m_s']:5.3f} m/s"
                  f"  spread {np.degrees(r['max_angle_difference_rad']):5.2f} deg / "
                  f"{1e3 * r['max_position_difference_m']:5.2f} mm")
            pr = r["procrustes"]
            print(f"      procrustes: rms resid max {1e3 * pr['max_rms_residual_m']:5.2f} mm, "
                  f"|phi_dot-w_z| {pr['max_abs_phi_dot_minus_omega_z_rad_s']:5.3f} rad/s, "
                  f"LOO {np.degrees(pr['max_leave_one_out_angle_change_rad']):5.2f} deg, "
                  f"w+-20% {np.degrees(pr['max_weight_20pct_angle_change_rad']):5.3f} deg, "
                  f"min cond {pr['min_conditioning']:5.3f}")


if __name__ == "__main__":
    main()
