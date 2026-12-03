"""BIO-02: example scaling report and inertia-rule sensitivity (synthetic subject).

Writes ``data/models/rajagopal2016/bio02_synthetic_scaling_report.json``:

* ``report``: the :meth:`ScaledModel.report` of the synthetic
  ``nonuniform_mirrored`` reference case (measured inputs, literature
  assumptions, derived quantities, residuals, S5 checks);
* ``default_pose``: human-only COM and ``I_eff`` at the default pose (BIO-00
  evaluator), also normalized as ``I_eff / (m H^2)``. No anthropometric norm
  is asserted (see ``docs/bio02_scaling.md`` section 7);
* ``inertia_rule_sensitivity``: the jump of OpenSim's rule at equal factors
  and, for every reference case, the approved affine-stretch rule (used, spec
  Section 36) against OpenSim's cylinder rule (cross-check): per-body relative
  tensor difference and the ``I_eff`` difference over the reference poses.

Usage::

    uv run python scripts/bio02_scaling_report.py [--check]

All inputs are synthetic; no force data are used.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools

from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics.mocap import SubjectAnthropometry

REF = ROOT / "data" / "models" / "rajagopal2016" / "bio02_opensim_scaling_reference.json"
OUT = ROOT / "data" / "models" / "rajagopal2016" / "bio02_synthetic_scaling_report.json"
HEIGHT_M = 1.75
EXAMPLE = "nonuniform_mirrored"


def _model(case: dict, inertia_rule: str = "affine") -> sc.ScaledModel:
    a = SubjectAnthropometry("SYN01", case["mass_kg"], HEIGHT_M, "synthetic", "synthetic")
    ss = sc.ScaleFactorSet.from_mapping(case["factors"], "synthetic", f"reference case {case['label']}",
                                        [tuple(x) for x in case["declared_asymmetries"]])
    return sc.scale_model(a, ss, inertia_rule=inertia_rule)


def _with_inertias(model: tools.OsimModel, other: sc.ScaledModel) -> tools.OsimModel:
    bodies = {name: tools.Body(name, b.mass, b.mass_center, np.array(other.segments[name].inertia_kg_m2))
              for name, b in model.bodies.items()}
    return tools.OsimModel(**{**model.__dict__, "bodies": bodies})


def build() -> dict:
    ref = json.loads(REF.read_text())
    poses = [p["q"] for p in ref["cases"][0]["evaluation"]["poses"]]
    sens = {}
    example = None
    with tempfile.TemporaryDirectory() as tmp:
        for case in ref["cases"]:
            scaled = _model(case)
            om = tools.load_osim(scaled.write_osim(pathlib.Path(tmp) / f"{case['label']}.osim"))
            alt = _with_inertias(om, _model(case, "opensim"))
            per_body = {}
            for name, seg in scaled.segments.items():
                ia = alt.bodies[name].inertia
                per_body[name] = float(np.linalg.norm(ia - seg.inertia_kg_m2) / np.linalg.norm(seg.inertia_kg_m2))
            ieff = []
            for q in poses:
                qi = {k: v for k, v in q.items() if k not in om.dependent_coordinates}
                ks = tools.kinematic_state(om, qi)
                a = tools.sagittal_inertia_closed_form(om, ks)
                b = tools.sagittal_inertia_closed_form(alt, ks)
                ieff.append({"affine_rule_kg_m2": a, "opensim_rule_kg_m2": b, "relative_difference": (b - a) / a})
            sens[case["label"]] = {
                "max_relative_body_inertia_difference": max(per_body.values()),
                "per_body_relative_inertia_difference": per_body,
                "I_eff_over_reference_poses": ieff,
            }
            if case["label"] == EXAMPLE:
                ks0 = tools.kinematic_state(om, {})
                ms = tools.mass_state(om, ks0, np.zeros(len(ks0.coords)))
                i_eff = tools.sagittal_inertia_closed_form(om, ks0)
                m = scaled.total_mass_kg
                example = {
                    "report": scaled.report(),
                    "default_pose": {
                        "com_O_m": ms.com.tolist(),
                        "I_eff_kg_m2": i_eff,
                        "I_eff_over_m_H2": i_eff / (m * HEIGHT_M**2),
                        "radius_of_gyration_over_H": float(np.sqrt(i_eff / m) / HEIGHT_M),
                        "note": "default (OpenSim default-coordinate) pose, not a standing posture; human-only",
                    },
                }
    assert example is not None
    template = tools.load_osim(sc.TEMPLATE_PATH)
    jump = {}
    for name, b in template.bodies.items():
        worst = 0.0
        for axis in range(3):
            f = [1.0, 1.0, 1.0]
            f[axis] += 1e-6
            got, _ = sc.opensim_scale_inertia(b.inertia, b.mass, f)
            worst = max(worst, float(np.max(np.abs(np.diag(got) - np.diag(b.inertia)) / np.diag(b.inertia))))
        jump[name] = worst
    return {
        "generator": "scripts/bio02_scaling_report.py",
        "example_case": EXAMPLE,
        "height_m": HEIGHT_M,
        **example,
        "inertia_rule_sensitivity": {
            "note": "Affine-stretch rule (used, spec Section 36) vs OpenSim cylinder rule (cross-check only); "
                    "relative differences are (OpenSim - affine) / affine. Identical for equal factors.",
            "cases": sens,
            "opensim_rule_jump_at_identity": {
                "note": "max relative change of a diagonal moment when one factor moves from 1 to 1 + 1e-6 "
                        "(mass unchanged); a continuous rule would give <= 2e-6",
                "per_body": jump,
            },
        },
    }


def main(argv: list[str]) -> int:
    text = json.dumps(build(), indent=1) + "\n"
    if "--check" in argv:
        if OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is stale; rerun without --check")
            return 1
        print("up to date")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
