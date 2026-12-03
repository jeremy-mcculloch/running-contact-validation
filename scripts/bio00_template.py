"""BIO-00: Rajagopal 2016 generic template in the approved Stingel configuration.

Approved in the PR #44 reviews (spec Section 33.1): the generic template for
subject scaling is Rajagopal 2016 (S1(b)), configured to the approved Stingel
sagittal coordinate set. The file is committed verbatim
(``data/models/rajagopal2016/Rajagopal2016.osim``; MIT per the researcher) and
pinned by commit and SHA-256. This module defines the coordinate configuration
and checks it joint by joint against the Stingel model. It does not scale, fit
or modify either model.

Usage, from the repository root::

    uv run python scripts/bio00_template.py fetch     # verify SHA-256 (re-download only if missing)
    uv run python scripts/bio00_template.py compare   # write template_equivalence.json

All derived quantities are in the OpenSim ground frame (x forward, y up, z
right), SI units, human-body only.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools

RAJAGOPAL_COMMIT = "d9b05d470b1a481c222372c85b75772faf8f7792"
RAJAGOPAL_PATH = "Models/Rajagopal/Rajagopal2016.osim"
RAJAGOPAL_URL = f"https://raw.githubusercontent.com/opensim-org/opensim-models/{RAJAGOPAL_COMMIT}/{RAJAGOPAL_PATH}"
RAJAGOPAL_SHA256 = "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"
RAJAGOPAL_LOCAL = ROOT / "data" / "models" / "rajagopal2016" / "Rajagopal2016.osim"
RAJAGOPAL_LICENSE = (
    "MIT, as stated by the researcher (PR #44 review 6162194960); the opensim-models "
    "repository itself contains no LICENSE file. Committed verbatim with its SHA-256."
)
STINGEL_MODEL = ROOT / "data" / "models" / "stingel2026" / "strong_mk15_rv1_dgf_kneedampremoved.osim"
OUT = ROOT / "data" / "models" / "rajagopal2016" / "template_equivalence.json"

# Stingel's welded forearm: 85 deg about the ulna y axis (child orientation
# (0, -1.48353, 0)). Rajagopal's pro/sup pin axis is slightly oblique, so the
# weld is reproduced only approximately; the residual is reported.
PRO_SUP_STINGEL_WELD_RAD = 1.48353

OUT_OF_PLANE_HELD_AT_ZERO = {"pelvis_list": 0.0, "pelvis_rotation": 0.0, "lumbar_bending": 0.0, "lumbar_rotation": 0.0}
TEMPLATE_ONLY_FIXED = {
    "pelvis_tz": 0.0,
    "hip_adduction_r": 0.0, "hip_rotation_r": 0.0, "hip_adduction_l": 0.0, "hip_rotation_l": 0.0,
    "subtalar_angle_r": 0.0, "subtalar_angle_l": 0.0,
    "arm_add_r": 0.0, "arm_rot_r": 0.0, "arm_add_l": 0.0, "arm_rot_l": 0.0,
    "pro_sup_r": PRO_SUP_STINGEL_WELD_RAD, "pro_sup_l": PRO_SUP_STINGEL_WELD_RAD,
    "wrist_flex_r": 0.0, "wrist_dev_r": 0.0, "wrist_flex_l": 0.0, "wrist_dev_l": 0.0,
}
STINGEL_CONFIGURATION = {**TEMPLATE_ONLY_FIXED, **OUT_OF_PLANE_HELD_AT_ZERO}
"""Fixed coordinates of the template; the 16 approved sagittal coordinates stay free."""

FOREARM_BODIES = ("radius_r", "hand_r", "radius_l", "hand_l")


def fetch(dest: pathlib.Path = RAJAGOPAL_LOCAL) -> pathlib.Path:
    """Verify the committed Rajagopal 2016 file (re-download the pinned revision if missing)."""
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == RAJAGOPAL_SHA256:
        return dest
    with urllib.request.urlopen(RAJAGOPAL_URL, timeout=60) as resp:
        raw = resp.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != RAJAGOPAL_SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {RAJAGOPAL_URL}: {digest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return dest


def load_template(path: pathlib.Path = RAJAGOPAL_LOCAL) -> tools.OsimModel:
    model = tools.load_osim(path)
    if model.sha256 != RAJAGOPAL_SHA256:
        raise RuntimeError(f"{path} is not the pinned Rajagopal 2016 file")
    return model


def configured_template(path: pathlib.Path = RAJAGOPAL_LOCAL) -> tools.OsimModel:
    """Rajagopal 2016 with the approved Stingel sagittal configuration fixed."""
    return load_template(path).with_fixed(STINGEL_CONFIGURATION)


def _rotation_angle_deg(a: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(a)) - 1.0) / 2.0))))


def _joint_relative_rotation(j: tools.Joint, q: dict) -> np.ndarray:
    r_fm, _ = j.mobilizer(q)
    return np.real(j.parent_frame.rotation @ r_fm @ j.child_frame.rotation.T)


def _ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return [float(x / y) if abs(y) > 1e-12 else None for x, y in zip(a, b)]


def synthetic_sagittal_poses(model: tools.OsimModel, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    poses = []
    for _ in range(n):
        q = {}
        for c in model.independent_coordinates:
            lo, hi = model.coordinates[c].range
            if c == "pelvis_tx":
                lo, hi = -1.0, 1.0
            elif c == "pelvis_ty":
                lo, hi = 0.8, 1.1
            q[c] = float(0.5 * (lo + hi) + 0.4 * (hi - lo) * rng.uniform(-1, 1))
        poses.append(q)
    return poses


def compare(stingel: tools.OsimModel, template: tools.OsimModel) -> dict:
    """Joint-by-joint comparison of the configured template with the Stingel model."""
    sj = {j.name: j for j in stingel.joints}
    tj = {("groundPelvis" if j.name == "ground_pelvis" else j.name): j for j in template.joints}
    s_sagittal = sorted(c for c in stingel.independent_coordinates if c not in OUT_OF_PLANE_HELD_AT_ZERO)

    q_s = stingel.complete_coordinates({})
    q_t = template.complete_coordinates({})
    joints = []
    for name, js in sj.items():
        jt = tj[name]
        rel = _rotation_angle_deg(_joint_relative_rotation(js, q_s).T @ _joint_relative_rotation(jt, q_t))
        funcs = []
        for ta_s, ta_t in zip(js.transform_axes, jt.transform_axes if js.kind == "CustomJoint" else ()):
            fs, ft = ta_s.function, ta_t.function
            entry = {"axis": ta_s.name, "same_axis": bool(np.allclose(ta_s.axis, ta_t.axis, atol=0)),
                     "same_coordinates": ta_s.coordinates == ta_t.coordinates or not ta_s.coordinates}
            inner_s = fs.params["function"] if fs is not None and fs.kind == "MultiplierFunction" else fs
            if inner_s is not None and inner_s.kind == "SimmSpline" and ft is not None and ft.kind == "SimmSpline":
                xs, ys, xt, yt = inner_s.params["x"], inner_s.params["y"], ft.params["x"], ft.params["y"]
                n = min(len(xs), len(xt))
                scale = fs.params["scale"] if fs.kind == "MultiplierFunction" else 1.0
                entry["stingel_multiplier_scale"] = scale
                entry["knots_stingel_template"] = [len(xs), len(xt)]
                entry["common_knots_identical"] = bool(np.array_equal(xs[:n], xt[:n]) and np.array_equal(ys[:n], yt[:n]))
                entry["stingel_extra_knots_x"] = xs[n:].tolist()
                inside = np.linspace(xt[0], xt[-1], 241)
                beyond = np.linspace(xt[-1], xs[-1], 61) if xs[-1] > xt[-1] else np.array([])
                entry["max_abs_unscaled_diff_within_template_knots"] = float(max(abs(inner_s(x) - ft(x)) for x in inside))
                entry["max_abs_unscaled_diff_beyond_template_knots"] = (
                    float(max(abs(inner_s(x) - ft(x)) for x in beyond)) if beyond.size else 0.0)
            funcs.append(entry)
        joints.append({
            "joint": name,
            "stingel_type": js.kind,
            "template_type": jt.kind,
            "same_parent_child": (js.parent_body, js.child_body) == (jt.parent_body, jt.child_body),
            "parent_offset_orientation_max_abs_diff_rad": float(np.abs(js.parent_frame.orientation - jt.parent_frame.orientation).max()),
            "child_offset_orientation_max_abs_diff_rad": float(np.abs(js.child_frame.orientation - jt.child_frame.orientation).max()),
            "relative_rotation_diff_at_default_deg": rel,
            "parent_offset_translation_ratio_stingel_over_template": _ratio(js.parent_frame.translation, jt.parent_frame.translation),
            "transform_axes": funcs,
        })

    # Whole-chain rotation equivalence over synthetic sagittal poses.
    worst: dict[str, float] = {}
    for q in synthetic_sagittal_poses(template, 8, seed=27):
        fs = tools.forward_kinematics(stingel, stingel.complete_coordinates(q))
        ft = tools.forward_kinematics(template, template.complete_coordinates(q))
        for b in fs:
            worst[b] = max(worst.get(b, 0.0), _rotation_angle_deg(np.real(fs[b][0]).T @ np.real(ft[b][0])))

    mass_ratio = {b: stingel.bodies[b].mass / template.bodies[b].mass for b in stingel.bodies}
    total_ratio = stingel.total_mass / template.total_mass
    mirror = np.diag([1.0, 1.0, -1.0])
    template_mirror = {
        name[:-2]: float(np.abs(mirror @ template.bodies[name].mass_center - template.bodies[name[:-2] + "_l"].mass_center).max())
        for name in template.bodies if name.endswith("_r")
    }
    ks0 = tools.kinematic_state(template, {c: template.coordinates[c].default_value for c in template.independent_coordinates})
    ms0 = tools.mass_state(template, ks0, np.zeros(len(ks0.coords)))

    return {
        "generator": "scripts/bio00_template.py compare",
        "template": {"source": "https://github.com/opensim-org/opensim-models", "commit": RAJAGOPAL_COMMIT,
                     "path": RAJAGOPAL_PATH, "sha256": RAJAGOPAL_SHA256, "model_name": template.name,
                     "opensim_document_version": template.opensim_document_version,
                     "license": RAJAGOPAL_LICENSE},
        "stingel_sha256": stingel.sha256,
        "frame": "OpenSim ground O (x forward, y up, z right); SI",
        "configuration_fixed_coordinates_rad_or_m": STINGEL_CONFIGURATION,
        "independent_coordinates_match_stingel_sagittal_set": sorted(template.independent_coordinates) == s_sagittal,
        "sagittal_independent_coordinates": s_sagittal,
        "same_bodies": sorted(template.bodies) == sorted(stingel.bodies),
        "coordinate_range_differences": {
            c: {"stingel": list(stingel.coordinates[c].range), "template": list(template.coordinates[c].range)}
            for c in stingel.coordinates
            if c in template.coordinates and stingel.coordinates[c].range != template.coordinates[c].range
        },
        "coordinate_default_differences": {
            c: {"stingel": stingel.coordinates[c].default_value, "template": template.coordinates[c].default_value}
            for c in stingel.coordinates
            if c in template.coordinates and stingel.coordinates[c].default_value != template.coordinates[c].default_value
        },
        "joints": joints,
        "max_body_rotation_diff_over_synthetic_poses_deg": worst,
        "max_rotation_diff_excluding_forearm_deg": max(v for b, v in worst.items() if b not in FOREARM_BODIES),
        "forearm_rotation_residual_deg": max(worst[b] for b in FOREARM_BODIES),
        "mass": {
            "template_total_kg": template.total_mass,
            "stingel_total_kg": stingel.total_mass,
            "stingel_over_template_total": total_ratio,
            "stingel_over_template_per_body": mass_ratio,
            "max_abs_deviation_from_uniform_ratio": max(abs(r - total_ratio) for r in mass_ratio.values()),
            "interpretation": "Uniform ratio: the Stingel file was mass-scaled preserving the Rajagopal mass distribution (S3(i)).",
        },
        "template_checks": {
            "all_inertias_spd": all(np.linalg.eigvalsh(b.inertia).min() > 0 for b in template.bodies.values()),
            "bilateral_com_mirror_max_abs_diff_m": template_mirror,
            "torso_com_z_m": float(template.bodies["torso"].mass_center[2]),
            "default_pose_human_com_m": ms0.com.tolist(),
            "default_pose_I_eff_kg_m2": tools.sagittal_inertia_closed_form(template, ks0),
        },
    }


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "compare"
    if cmd == "fetch":
        print(f"verified {fetch().relative_to(ROOT)}")
        return 0
    if cmd == "compare":
        fetch()
        result = compare(tools.load_osim(STINGEL_MODEL), configured_template())
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {OUT.relative_to(ROOT)}")
        print("max rotation diff excluding forearm [deg]:", result["max_rotation_diff_excluding_forearm_deg"])
        print("forearm residual [deg]:", result["forearm_rotation_residual_deg"])
        print("mass ratio deviation from uniform:", result["mass"]["max_abs_deviation_from_uniform_ratio"])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
