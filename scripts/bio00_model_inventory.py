"""BIO-00: machine-readable inventory of the candidate OpenSim model (read-only).

Usage, from the repository root::

    uv run python scripts/bio00_model_inventory.py          # (re)write both inventories
    uv run python scripts/bio00_model_inventory.py --check  # fail if either is stale

Writes ``data/models/stingel2026/inventory.json`` (the Stingel model) and
``data/models/rajagopal2016/inventory.json`` (the approved Rajagopal 2016
template, held in the approved Stingel configuration): provenance, bodies (mass,
COM, inertia about the COM in the body frame), joints and offset frames,
coordinates, constraints, markers, contact geometry, actuators/forces, and
independent mass/inertia bookkeeping checks. Default-pose quantities are
labelled as such. Nothing in the model is modified or rescaled.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools

MODEL_DIR = ROOT / "data" / "models" / "stingel2026"
MODEL = MODEL_DIR / "strong_mk15_rv1_dgf_kneedampremoved.osim"
OUT = MODEL_DIR / "inventory.json"

PROVENANCE = {
    "source_repository": "https://github.com/stingjp/ExotendonPredictions",
    "source_commit": "ca92116055a572396110d0a129ab7948421b3f3b",
    "source_commit_date": "2026-06-01T14:38:53-07:00",
    "source_path": "strong_mk15_rv1_dgf_kneedampremoved.osim",
    "selected_because": (
        "Model loaded by the authors' natural-running 4 m/s script py_overground_4ActMet_CMA.py "
        "(TreadmillModel = 'strong_mk15_rv1_dgf_kneedampremoved.osim'); the 31 '_exo*' variants "
        "differ only by an added PathSpring 'HOBL' (exotendon)."
    ),
    "license": "CC0 1.0 Universal (repository LICENSE; copied as LICENSE_CC0.txt)",
    "opensim_document_version": None,  # filled from the file
    "authors_opensim_build": "OpenSim 4.5.1, opensim-core commit cf3ef35 (repository README)",
    "model_status": (
        "Subject-scaled ('-scaled' model name; README: 'They are all scaled to the same subject'). "
        "No unscaled generic model is distributed in the repository; the SimTK projects "
        "exotendon_pred / nmbl_running could not be reached from this environment."
    ),
    "associated_paper": "Stingel et al. (2026), Simulation-guided design of exotendons to reduce the energetic cost of running",
}

SEGMENT_GROUPS = {
    "pelvis": ["pelvis"],
    "trunk_head_neck": ["torso"],
    "leg_r": ["femur_r", "patella_r", "tibia_r", "talus_r", "calcn_r", "toes_r"],
    "leg_l": ["femur_l", "patella_l", "tibia_l", "talus_l", "calcn_l", "toes_l"],
    "arm_r": ["humerus_r", "ulna_r", "radius_r", "hand_r"],
    "arm_l": ["humerus_l", "ulna_l", "radius_l", "hand_l"],
}

OUT_OF_PLANE = ("pelvis_list", "pelvis_rotation", "lumbar_bending", "lumbar_rotation")
GLOBAL = ("pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty")


def _r(x, nd: int = 12):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, nd) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(round(float(x), nd))
    return x


def build_inventory(model: tools.OsimModel, provenance: dict | None = None) -> dict:
    parent_joint = {j.child_body: j for j in model.joints}
    children: dict[str, list[str]] = {}
    for j in model.joints:
        children.setdefault(j.parent_body, []).append(j.child_body)

    bodies = []
    for name, b in model.bodies.items():
        eig = np.linalg.eigvalsh(b.inertia)
        a, bb, c = eig
        jt = parent_joint[name]
        bodies.append({
            "name": name,
            "mass_kg": _r(b.mass),
            "mass_center_m": _r(b.mass_center),
            "mass_center_frame": f"body frame '{name}'",
            "inertia_kg_m2": _r(b.inertia),
            "inertia_reference": f"about the body COM, components in body frame '{name}'",
            "inertia_Ixx_Iyy_Izz_Ixy_Ixz_Iyz_kg_m2": _r(b.inertia_moments_products),
            "principal_moments_kg_m2": _r(eig),
            "inertia_symmetric": bool(np.allclose(b.inertia, b.inertia.T, rtol=0, atol=0)),
            "inertia_positive_definite": bool(eig.min() > 0),
            "inertia_triangle_inequality": bool(a + bb >= c),
            "parent_joint": jt.name,
            "parent_joint_type": jt.kind,
            "parent_body": jt.parent_body,
            "child_bodies": children.get(name, []),
        })

    joints = []
    for j in model.joints:
        def frame(fr: tools.OffsetFrame):
            return {"name": fr.name, "attached_to": fr.parent, "translation_m": _r(fr.translation),
                    "orientation_body_fixed_xyz_rad": _r(fr.orientation)}

        entry = {"name": j.name, "type": j.kind, "parent_body": j.parent_body, "child_body": j.child_body,
                 "parent_offset_frame": frame(j.parent_frame), "child_offset_frame": frame(j.child_frame),
                 "coordinates": list(j.coordinates)}
        if j.transform_axes:
            entry["spatial_transform"] = [
                {"name": ta.name, "axis_in_parent_offset_frame": _r(ta.axis), "coordinates": list(ta.coordinates),
                 "function": ta.function.to_json() if ta.function is not None else None}
                for ta in j.transform_axes
            ]
        joints.append(entry)

    # Default-pose sagittal alignment of each coordinate (labelled diagnostic).
    q0 = {c: model.coordinates[c].default_value for c in model.independent_coordinates}
    ks0 = tools.kinematic_state(model, q0)
    dep = model.dependent_coordinates
    coords = []
    for name, c in model.coordinates.items():
        jt = next(j for j in model.joints if j.name == c.joint)
        entry = {
            "name": name, "joint": c.joint, "joint_type": jt.kind, "parent_body": jt.parent_body,
            "child_body": jt.child_body, "motion_type": c.motion_type,
            "unit": "m" if c.motion_type == "translational" else "rad",
            "axis_in_parent_offset_frame": c.axis_in_parent_offset,
            "range": _r(list(c.range)), "default_value": _r(c.default_value),
            "clamped": c.clamped, "locked": c.locked, "prescribed_flag_in_file": c.prescribed,
            "role": ("global (pelvis/root)" if name in GLOBAL else "internal shape"),
            "sagittal": name not in OUT_OF_PLANE,
            "dependent": name in dep,
        }
        if name in model.fixed:
            entry["fixed_in_approved_configuration"] = _r(model.fixed[name])
            entry["role"] = "fixed by the approved coordinate configuration"
        elif name in dep:
            entry["coupled_to"] = dep[name].independent
            entry["coupler_function"] = dep[name].function.to_json()
            entry["role"] = "internal (dependent; evaluated from constraint)"
        else:
            jidx = ks0.coords.index(name)
            if c.motion_type != "translational":
                w = tools.angular_velocity_jacobian(ks0, jt.child_body)[:, jidx]
                entry["default_pose_child_angular_velocity_per_unit_rate_ground"] = _r(w, 9)
                entry["default_pose_sagittal_sign"] = int(np.sign(w[2])) if abs(w[2]) > 1e-9 else 0
                entry["default_pose_axis_tilt_from_ground_z_deg"] = _r(
                    math.degrees(math.acos(min(1.0, abs(w[2]) / np.linalg.norm(w)))), 6)
            else:
                _, jac = tools.station_jacobian(ks0, jt.child_body, np.zeros(3))
                entry["default_pose_translation_direction_ground"] = _r(jac[:, jidx], 9)
        coords.append(entry)

    frames = []
    for j in model.joints:
        for fr in (j.parent_frame, j.child_frame):
            frames.append({"joint": j.name, "name": fr.name, "attached_to": fr.parent,
                           "translation_m": _r(fr.translation), "orientation_body_fixed_xyz_rad": _r(fr.orientation)})

    # Mass bookkeeping (independent of OpenSim's getTotalMass).
    names = [n for g in SEGMENT_GROUPS.values() for n in g]
    group_mass = {g: _r(sum(model.bodies[n].mass for n in ns)) for g, ns in SEGMENT_GROUPS.items()}
    sym = {}
    for name in model.bodies:
        if name.endswith("_r"):
            left = model.bodies[name[:-2] + "_l"]
            right = model.bodies[name]
            mirror = np.diag([1.0, 1.0, -1.0])
            sym[name[:-2]] = {
                "mass_equal": bool(left.mass == right.mass),
                "mass_center_mirror_max_abs_diff_m": _r(np.abs(mirror @ right.mass_center - left.mass_center).max()),
                "inertia_mirror_max_abs_diff_kg_m2": _r(np.abs(mirror @ right.inertia @ mirror - left.inertia).max()),
            }
    ms0 = tools.mass_state(model, ks0, np.zeros(len(ks0.coords)))
    checks = {
        "total_mass_kg": _r(model.total_mass),
        "segment_groups": SEGMENT_GROUPS,
        "segment_group_mass_kg": group_mass,
        "each_body_in_exactly_one_group": sorted(names) == sorted(model.bodies) and len(names) == len(set(names)),
        "massless_bodies": [n for n, b in model.bodies.items() if b.mass <= 0],
        "bodies_on_weld_joints": [j.child_body for j in model.joints if j.kind == "WeldJoint"],
        "all_inertias_symmetric_positive_definite": all(b["inertia_positive_definite"] and b["inertia_symmetric"] for b in bodies),
        "all_inertias_satisfy_triangle_inequality": all(b["inertia_triangle_inequality"] for b in bodies),
        "bilateral_mirror_symmetry": sym,
        "default_pose_human_com_ground_m": _r(ms0.com),
        "default_pose_I_eff_about_human_com_z_kg_m2": _r(tools.sagittal_inertia_closed_form(model, ks0), 9),
        "note": "Human-body-only quantities; no shoe mass is included (spec Sections 3 and 5).",
    }

    n_coords = len(model.coordinates)
    counts = {
        "bodies_excluding_ground": len(model.bodies),
        "joints": len(model.joints),
        "joint_types": {k: sum(1 for j in model.joints if j.kind == k) for k in sorted({j.kind for j in model.joints})},
        "coordinates_total": n_coords,
        "coordinates_dependent": len(model.dependent_coordinates),
        "independent_degrees_of_freedom": len(model.independent_coordinates),
        "sagittal_independent_dofs": sum(1 for c in model.independent_coordinates if c not in OUT_OF_PLANE),
        "out_of_plane_independent_dofs": [c for c in model.independent_coordinates if c in OUT_OF_PLANE],
        "markers": len(model.markers),
        "contact_geometry": len(model.contact_geometry),
        "muscles": sum(1 for f in model.forces if f["type"].endswith("Muscle")),
        "coordinate_actuators": sum(1 for c in model.components if c["type"] == "ActivationCoordinateActuator"),
    }
    if model.fixed:
        counts["coordinates_fixed_by_configuration"] = len(model.fixed)
        counts["independent_degrees_of_freedom_in_file"] = len(model.coordinates) - len(model.dependent_coordinates)

    prov = dict(PROVENANCE if provenance is None else provenance)
    prov["opensim_document_version"] = model.opensim_document_version
    return {
        "schema": "bio00-model-inventory/1",
        "generator": "scripts/bio00_model_inventory.py",
        "model_file": str(model.path.relative_to(ROOT)),
        "model_sha256": model.sha256,
        "model_name": model.name,
        "credits": model.credits,
        "provenance": prov,
        "frame": "OpenSim ground frame O: x forward, y up, z to the runner's right (right-handed). SI units.",
        "gravity_m_s2": _r(model.gravity),
        "units": {"length": model.length_units, "force": model.force_units, "angle": "rad", "mass": "kg",
                  "inertia": "kg m^2"},
        "counts": counts,
        "bodies": bodies,
        "joints": joints,
        "coordinates": coords,
        "offset_frames": frames,
        "constraints": [{"name": c.name, "type": "CoordinateCouplerConstraint", "independent": c.independent,
                         "dependent": c.dependent, "function": c.function.to_json(), "enforced": c.enforced}
                        for c in model.constraints],
        "markers": [{**mk, "location_m": _r(mk["location_m"])} for mk in model.markers],
        "contact_geometry": model.contact_geometry,
        "forces": model.forces,
        "components": model.components,
        "mass_checks": checks,
        **({"configuration_fixed_coordinates": model.fixed} if model.fixed else {}),
    }


def template_inventory() -> dict:
    import bio00_template as template

    prov = {
        "source_repository": "https://github.com/opensim-org/opensim-models",
        "source_commit": template.RAJAGOPAL_COMMIT,
        "source_path": template.RAJAGOPAL_PATH,
        "license": template.RAJAGOPAL_LICENSE,
        "opensim_document_version": None,
        "model_status": "Generic (unscaled) Rajagopal 2016 model; approved generic scaling template (spec Section 33.1).",
        "configuration": "Approved Stingel sagittal configuration (scripts/bio00_template.py STINGEL_CONFIGURATION).",
        "associated_paper": "Rajagopal et al. (2016), Full-body musculoskeletal model for muscle-driven simulation of human gait, IEEE TBME",
    }
    return build_inventory(template.configured_template(), prov)


TARGETS = {
    MODEL_DIR / "inventory.json": lambda: build_inventory(tools.load_osim(MODEL)),
    ROOT / "data" / "models" / "rajagopal2016" / "inventory.json": template_inventory,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if inventory.json is out of date")
    args = ap.parse_args()
    status = 0
    for out, build in TARGETS.items():
        text = json.dumps(build(), indent=1) + "\n"
        rel = out.relative_to(ROOT)
        if args.check:
            ok = out.exists() and out.read_text() == text
            print(f"{rel} up to date" if ok else f"{rel} is STALE")
            status |= 0 if ok else 1
        else:
            out.write_text(text)
            print(f"wrote {rel}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
