"""BIO-02 verification of subject scaling of the approved template (spec Section 33.1).

* OpenSim agreement: the in-project reimplementation reproduces OpenSim 4.6
  ``Model::scale(..., preserveMassDist=true, finalMass)`` for five synthetic
  factor sets (committed reference, generated offline by
  ``scripts/bio02_opensim_scaling_reference.py``), including marker positions
  and ``I_eff`` of the scaled model evaluated by the independent BIO-00
  evaluator.
* Analytic synthetic anthropometry: known factors give known geometry,
  masses, COMs, inertias and kinematics.
* S5 acceptance checks: mass sum, inertia symmetry / positive definiteness /
  triangle inequality, left/right mirror symmetry, the report.

All anthropometry and factors are synthetic. No force data are used.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

from running_contact_validation.biomechanics import scaling as sc
from running_contact_validation.biomechanics.mocap import SubjectAnthropometry

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools  # independent .osim evaluator from BIO-00

REFERENCE = json.loads((ROOT / "data" / "models" / "rajagopal2016" / "bio02_opensim_scaling_reference.json").read_text())
CASES = {c["label"]: c for c in REFERENCE["cases"]}
BODIES = sc.template_body_names()
TEMPLATE = tools.load_osim(sc.TEMPLATE_PATH)
M_TEMPLATE = TEMPLATE.total_mass
ROOT_TRANSLATIONS = ("pelvis_tx", "pelvis_ty", "pelvis_tz")


def subject(mass: float = 70.0, height: float = 1.75) -> SubjectAnthropometry:
    return SubjectAnthropometry("SYN01", mass, height, "synthetic", "synthetic")


def case_model(label: str, inertia_rule: str = "affine") -> sc.ScaledModel:
    c = CASES[label]
    ss = sc.ScaleFactorSet.from_mapping(c["factors"], "synthetic", f"reference case {label}",
                                        [tuple(x) for x in c["declared_asymmetries"]])
    return sc.scale_model(subject(c["mass_kg"]), ss, inertia_rule=inertia_rule)


def load_scaled(model: sc.ScaledModel, tmp_path: pathlib.Path) -> tools.OsimModel:
    return tools.load_osim(model.write_osim(tmp_path / "scaled.osim"))


def inertia6(i: np.ndarray) -> np.ndarray:
    return np.array([i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]])


def poses() -> list[dict]:
    return [p["q"] for p in CASES["identity_template_mass"]["evaluation"]["poses"]]


def independent(model: tools.OsimModel, q: dict) -> dict:
    return {k: v for k, v in q.items() if k not in model.dependent_coordinates}


# ---------------------------------------------------------------------------
# Reference provenance
# ---------------------------------------------------------------------------


def test_reference_provenance():
    assert REFERENCE["template_sha256"] == sc.TEMPLATE_SHA256
    assert REFERENCE["opensim_version"].startswith("version 4.6")
    assert "preserveMassDist=true" in REFERENCE["call"]
    assert sorted(CASES) == sorted([
        "identity_template_mass", "uniform_global_1p07", "uniform_per_segment_mirrored",
        "nonuniform_mirrored", "nonuniform_asymmetric"])
    assert len(BODIES) == 22


# ---------------------------------------------------------------------------
# OpenSim agreement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", sorted(CASES))
def test_scaled_properties_match_opensim(label):
    """With the cross-check rule ``inertia_rule="opensim"`` everything matches OpenSim."""
    model = case_model(label, "opensim")
    ref = CASES[label]["opensim"]
    assert set(ref["bodies"]) == set(model.segments)
    for name, b in ref["bodies"].items():
        s = model.segments[name]
        assert s.mass_kg == pytest.approx(b["mass_kg"], rel=1e-14, abs=0)
        np.testing.assert_allclose(s.com_m, b["com_m"], rtol=0, atol=1e-15)
        ref_i = np.array(b["inertia_kg_m2"])
        np.testing.assert_allclose(inertia6(s.inertia_kg_m2), ref_i, rtol=0, atol=1e-14 * np.max(np.abs(ref_i)))
    for joint, frames in ref["joint_frames"].items():
        assert set(frames) == set(model.joint_frame_translations_m[joint])
        for frame, t in frames.items():
            np.testing.assert_allclose(model.joint_frame_translations_m[joint][frame][1], t, rtol=0, atol=1e-15)
    assert set(ref["markers"]) == set(model.marker_locations_m)
    for name, loc in ref["markers"].items():
        np.testing.assert_allclose(model.marker_locations_m[name][1], loc, rtol=0, atol=1e-15)
    ours = {(j, a): v for j, d in model.translation_multipliers.items() for a, v in d.items()}
    theirs = {(j, a): v for j, d in ref["translation_multipliers"].items() for a, v in d.items()}
    assert set(ours) == set(theirs)
    for key, v in theirs.items():
        assert ours[key] == pytest.approx(v, rel=1e-15)


@pytest.mark.parametrize("label", sorted(CASES))
def test_scaled_osim_kinematics_match_opensim(label, tmp_path):
    """The written .osim, read by the independent BIO-00 evaluator, reproduces OpenSim."""
    model = case_model(label, "opensim")
    scaled = load_scaled(model, tmp_path)
    ev = CASES[label]["evaluation"]
    assert scaled.total_mass == pytest.approx(ev["total_mass_kg"], rel=1e-14)
    for pose in ev["poses"]:
        ks = tools.kinematic_state(scaled, independent(scaled, pose["q"]))
        for mk in scaled.markers:
            x = ks.p[mk["body"]] + ks.R[mk["body"]] @ np.array(mk["location_m"])
            np.testing.assert_allclose(x, pose["markers_O_m"][mk["name"]], rtol=0, atol=1e-13)
        for name, b in pose["bodies"].items():
            np.testing.assert_allclose(ks.p[name], b["p_OB_m"], rtol=0, atol=1e-13)
            np.testing.assert_allclose(ks.R[name], b["R_OB"], rtol=0, atol=1e-12)
        ms = tools.mass_state(scaled, ks, np.zeros(len(ks.coords)))
        np.testing.assert_allclose(ms.com, pose["com_O_m"], rtol=0, atol=1e-13)
        i_eff = tools.sagittal_inertia_closed_form(scaled, ks)
        assert i_eff == pytest.approx(pose["I_eff_pelvis_tilt_kg_m2"], rel=1e-12)


# ---------------------------------------------------------------------------
# Analytic synthetic anthropometry
# ---------------------------------------------------------------------------


def test_identity_factors_at_template_mass_reproduce_template_exactly():
    model = sc.scale_model(subject(M_TEMPLATE), sc.ScaleFactorSet.uniform(BODIES, 1.0, "synthetic", "identity"))
    for name, b in TEMPLATE.bodies.items():
        s = model.segments[name]
        assert s.mass_kg == pytest.approx(b.mass, rel=1e-15)
        np.testing.assert_array_equal(s.com_m, b.mass_center)
        np.testing.assert_allclose(s.inertia_kg_m2, b.inertia, rtol=1e-15, atol=0)


@pytest.mark.parametrize("s,mass", [(1.07, 70.0), (0.9, 55.5), (1.15, 98.0)])
def test_uniform_global_factor_is_an_exact_similarity(s, mass, tmp_path):
    """With one factor ``s`` for every body: lengths x s, masses x m/m_t, inertias x (m/m_t) s^2."""
    model = sc.scale_model(subject(mass), sc.ScaleFactorSet.uniform(BODIES, s, "synthetic", "global similarity"))
    k = mass / M_TEMPLATE
    for name, b in TEMPLATE.bodies.items():
        seg = model.segments[name]
        assert seg.inertia_rule == "uniform"
        assert seg.mass_kg == pytest.approx(k * b.mass, rel=1e-14)
        assert seg.mass_kg / model.total_mass_kg == pytest.approx(b.mass / M_TEMPLATE, rel=1e-14)
        np.testing.assert_allclose(seg.com_m, s * b.mass_center, rtol=1e-15, atol=0)
        np.testing.assert_allclose(seg.inertia_kg_m2, k * s * s * b.inertia, rtol=1e-14, atol=0)
    for jt in TEMPLATE.joints:
        frames = model.joint_frame_translations_m[jt.name]
        for fr in (jt.parent_frame, jt.child_frame):
            expected = fr.translation if fr.parent == "ground" else s * fr.translation
            np.testing.assert_allclose(frames[fr.name][1], expected, rtol=1e-15, atol=0)
        if jt.parent_body == "ground":
            assert jt.name not in model.translation_multipliers
    assert all(v == pytest.approx(s, rel=1e-15) for d in model.translation_multipliers.values() for v in d.values())

    # Kinematics: with the root at the origin, every marker and COM position scales by s,
    # every body rotation is unchanged, and I_eff scales by (m/m_t) s^2.
    scaled = load_scaled(model, tmp_path)
    for q in poses():
        qi = independent(TEMPLATE, q) | {c: 0.0 for c in ROOT_TRANSLATIONS}
        k0 = tools.kinematic_state(TEMPLATE, qi)
        k1 = tools.kinematic_state(scaled, qi)
        for name in TEMPLATE.bodies:
            np.testing.assert_allclose(k1.R[name], k0.R[name], rtol=0, atol=1e-14)
            np.testing.assert_allclose(k1.p[name], s * k0.p[name], rtol=0, atol=1e-14)
        for mk0, mk1 in zip(TEMPLATE.markers, scaled.markers, strict=True):
            x0 = k0.p[mk0["body"]] + k0.R[mk0["body"]] @ np.array(mk0["location_m"])
            x1 = k1.p[mk1["body"]] + k1.R[mk1["body"]] @ np.array(mk1["location_m"])
            np.testing.assert_allclose(x1, s * x0, rtol=0, atol=1e-14)
        c0 = tools.mass_state(TEMPLATE, k0, np.zeros(len(k0.coords))).com
        c1 = tools.mass_state(scaled, k1, np.zeros(len(k1.coords))).com
        np.testing.assert_allclose(c1, s * c0, rtol=0, atol=1e-14)
        assert tools.sagittal_inertia_closed_form(scaled, k1) == pytest.approx(
            k * s * s * tools.sagittal_inertia_closed_form(TEMPLATE, k0), rel=1e-12)


def test_per_segment_nonuniform_factors_scale_each_quantity_by_its_own_body():
    rng = np.random.default_rng(7)
    stems = sorted({b[:-2] for b in BODIES if b.endswith(("_r", "_l"))})
    factors = {b: tuple(rng.uniform(0.8, 1.25, 3)) for b in BODIES if not b.endswith(("_r", "_l"))}
    for st in stems:
        factors[f"{st}_r"] = factors[f"{st}_l"] = tuple(rng.uniform(0.8, 1.25, 3))
    model = sc.scale_model(subject(77.0), sc.ScaleFactorSet.from_mapping(factors, "synthetic", "per segment"))
    for name, b in TEMPLATE.bodies.items():
        np.testing.assert_allclose(model.segments[name].com_m, np.array(factors[name]) * b.mass_center, rtol=1e-15)
        assert model.segments[name].mass_kg == pytest.approx(77.0 * b.mass / M_TEMPLATE, rel=1e-14)
        assert model.segments[name].inertia_rule == "affine"
        expected = (77.0 / M_TEMPLATE) * sc.affine_stretch_inertia(b.inertia, factors[name])
        np.testing.assert_allclose(model.segments[name].inertia_kg_m2, expected, rtol=1e-14)
    for jt in TEMPLATE.joints:
        for fr in (jt.parent_frame, jt.child_frame):
            s = np.ones(3) if fr.parent == "ground" else np.array(factors[fr.parent])
            np.testing.assert_allclose(model.joint_frame_translations_m[jt.name][fr.name][1], s * fr.translation,
                                       rtol=1e-15)
        if jt.parent_body != "ground" and jt.kind == "CustomJoint":
            for ta in jt.transform_axes[3:]:
                expected = float(ta.axis @ np.array(factors[jt.parent_body]))
                assert model.translation_multipliers[jt.name][ta.name] == pytest.approx(expected, rel=1e-15)
    for name, (body, loc) in model.marker_locations_m.items():
        tm = next(m for m in TEMPLATE.markers if m["name"] == name)
        assert tm["body"] == body
        np.testing.assert_allclose(loc, np.array(factors[body]) * np.array(tm["location_m"]), rtol=1e-15)


def test_cylinder_rule_is_exact_for_a_solid_cylinder():
    """OpenSim's unequal-factor rule maps a solid cylinder to the exactly scaled cylinder."""
    m, r, length = 3.0, 0.05, 0.4

    def cyl(rx, rz, L):  # elliptic cylinder along y, semi-axes rx (x), rz (z)
        return m * np.diag([L * L / 12 + rz * rz / 4, (rx * rx + rz * rz) / 4, L * L / 12 + rx * rx / 4])

    s = (1.1, 0.9, 1.1)  # equal radial factors keep the section circular
    got, rule = sc.opensim_scale_inertia(cyl(r, r, length), m, s)
    assert rule == "opensim_cylinder"
    np.testing.assert_allclose(got, cyl(1.1 * r, 1.1 * r, 0.9 * length), rtol=1e-14)
    np.testing.assert_allclose(sc.affine_stretch_inertia(cyl(r, r, length), s), got, rtol=1e-14)


def test_affine_alternative_equals_opensim_rule_for_equal_factors():
    for b in TEMPLATE.bodies.values():
        got, rule = sc.opensim_scale_inertia(b.inertia, b.mass, (1.13, 1.13, 1.13))
        assert rule == "uniform"
        np.testing.assert_allclose(sc.affine_stretch_inertia(b.inertia, (1.13,) * 3), got, rtol=1e-14)


# ---------------------------------------------------------------------------
# S5 acceptance checks and reporting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", sorted(CASES))
def test_mass_sum_and_inertia_checks(label):
    model = case_model(label)
    assert model.all_checks_passed
    m = CASES[label]["mass_kg"]
    assert abs(model.total_mass_kg - m) <= sc.MASS_SUM_RTOL * m
    assert model.mass_residual_kg == model.total_mass_kg - m
    for seg in model.segments.values():
        i = seg.inertia_kg_m2
        assert not i.flags.writeable
        np.testing.assert_array_equal(i, i.T)
        ev = np.linalg.eigvalsh(i)
        assert ev[0] > 0
        for k in range(3):
            assert ev[k] <= (ev[(k + 1) % 3] + ev[(k + 2) % 3]) * (1 + sc.TRIANGLE_RTOL)
        assert seg.frame.startswith(f"B_{seg.body}")
    names = {c.name for c in model.checks}
    assert {f"inertia_positive_definite[{b}]" for b in BODIES} <= names
    assert {f"inertia_triangle[{b}]" for b in BODIES} <= names


def test_inertia_checks_reject_invalid_tensors():
    bad_pd = np.diag([1.0, 1.0, -1e-3])
    assert not all(c.passed for c in sc.inertia_checks("x", bad_pd))
    bad_triangle = np.diag([1.0, 0.2, 0.3])
    tri = next(c for c in sc.inertia_checks("x", bad_triangle) if c.name.startswith("inertia_triangle"))
    assert not tri.passed
    asym = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert not next(c for c in sc.inertia_checks("x", asym) if c.name.startswith("inertia_symmetric")).passed


def test_left_right_mirror_symmetry_of_mirrored_factors():
    model = case_model("nonuniform_mirrored")
    mirror = [c for c in model.checks if c.name.startswith("mirror_")]
    stems = {b[:-2] for b in BODIES if b.endswith("_r")}
    assert {f"mirror_segment[{s}]" for s in stems} <= {c.name for c in mirror}
    assert any(c.name == "mirror_joint_frames[walker_knee]" for c in mirror)
    assert all(c.passed for c in mirror)
    for st in stems:
        r, l = model.segments[f"{st}_r"], model.segments[f"{st}_l"]
        assert (r.side, l.side) == ("r", "l")
        np.testing.assert_allclose(l.com_m, r.com_m * [1, 1, -1], rtol=0, atol=1e-15)
        d = np.diag([1.0, 1.0, -1.0])
        np.testing.assert_allclose(l.inertia_kg_m2, d @ r.inertia_kg_m2 @ d, rtol=0, atol=1e-15)


def test_undeclared_left_right_asymmetry_is_rejected_and_declared_one_recorded():
    factors = {b: (1.0, 1.0, 1.0) for b in BODIES}
    factors["femur_l"] = (1.0, 1.02, 1.0)
    with pytest.raises(sc.AsymmetryError, match="femur_r"):
        sc.scale_model(subject(), sc.ScaleFactorSet.from_mapping(factors, "synthetic", "asym"))
    model = sc.scale_model(subject(), sc.ScaleFactorSet.from_mapping(
        factors, "synthetic", "asym", [("femur", "synthetic leg-length difference")]))
    names = {c.name for c in model.checks}
    assert "mirror_segment[femur]" not in names
    assert "mirror_joint_frames[walker_knee]" not in names  # its parent frame is on the femur
    assert "mirror_segment[tibia]" in names
    assert model.segments["femur_l"].com_m[1] == pytest.approx(1.02 * model.segments["femur_r"].com_m[1])
    assert model.report()["geometric_scale_factors"]["declared_asymmetries"] == [
        ["femur", "synthetic leg-length difference"]]
    with pytest.raises(sc.ScalingError, match="unknown pairs"):
        sc.scale_model(subject(), sc.ScaleFactorSet.from_mapping(factors, "synthetic", "x", [("wing", "no such pair")]))


def test_input_validation():
    ones = {b: (1.0, 1.0, 1.0) for b in BODIES}
    with pytest.raises(sc.ScalingError, match="missing"):
        sc.scale_model(subject(), sc.ScaleFactorSet.from_mapping(
            {k: v for k, v in ones.items() if k != "torso"}, "synthetic", "x"))
    with pytest.raises(sc.ScalingError, match="unknown bodies"):
        sc.scale_model(subject(), sc.ScaleFactorSet.from_mapping({**ones, "head": (1, 1, 1)}, "synthetic", "x"))
    for bad in [(1.0, 0.0, 1.0), (1.0, -1.0, 1.0), (1.0, math.nan, 1.0), (1.0, math.inf, 1.0)]:
        with pytest.raises(sc.ScalingError, match="finite and positive"):
            sc.SegmentScaleFactors("torso", bad, "synthetic", "x")
    with pytest.raises(sc.ScalingError, match="source"):
        sc.SegmentScaleFactors("torso", (1, 1, 1), "force_plate_static", "x")
    with pytest.raises(sc.ScalingError, match="description"):
        sc.SegmentScaleFactors("torso", (1, 1, 1), "synthetic", " ")
    with pytest.raises(sc.ScalingError, match="duplicate"):
        sc.ScaleFactorSet((sc.SegmentScaleFactors("torso", (1, 1, 1), "synthetic", "x"),) * 2)
    no_height = SubjectAnthropometry("SYN01", 70.0, None, "synthetic")
    with pytest.raises(sc.ScalingError, match="stature"):
        sc.scale_model(no_height, sc.ScaleFactorSet.from_mapping(ones, "synthetic", "x"))
    with pytest.raises(sc.ScalingError, match="SHA-256"):
        sc.scale_model(subject(), sc.ScaleFactorSet.from_mapping(ones, "synthetic", "x"), expected_sha256="0" * 64)


def test_report_records_inputs_assumptions_derived_quantities_and_residuals():
    model = case_model("nonuniform_mirrored")
    rep = json.loads(model.report_json())
    assert rep["schema"] == sc.REPORT_SCHEMA
    assert rep["units"] == {"length": "m", "mass": "kg", "inertia": "kg m^2", "scale_factor": "1"}
    mi = rep["measured_inputs"]
    assert (mi["body_mass_kg"], mi["height_m"], mi["force_data_used"]) == (64.2, 1.75, False)
    assert mi["body_mass_source"] == "synthetic"
    lit = rep["literature_assumptions"]
    assert lit["template_sha256"] == sc.TEMPLATE_SHA256
    assert lit["template_total_mass_kg"] == pytest.approx(M_TEMPLATE, rel=1e-15)
    assert "S3(i)" in lit["mass_rule"]
    assert rep["geometric_scale_factors"]["status"].startswith("APPROVED S2(i)")
    segs = {s["body"]: s for s in rep["derived"]["segments"]}
    assert set(segs) == set(BODIES)
    assert math.fsum(s["template_mass_fraction"] for s in segs.values()) == pytest.approx(1.0, rel=1e-15)
    assert segs["torso"]["segment_id"] == "trunk"
    assert segs["femur_r"]["segment_id"] == "thigh_r"
    assert segs["femur_r"]["factor_source"] == "synthetic"
    assert rep["residuals"]["mass_residual_kg"] == model.mass_residual_kg
    assert rep["all_checks_passed"] is True
    assert len(rep["checks"]) == len(model.checks)


def test_full_body_segments_are_preserved():
    model = case_model("uniform_global_1p07")
    assert set(model.segments) == set(BODIES)
    for required in ("torso", "humerus_r", "ulna_l", "radius_r", "hand_l", "pelvis", "toes_r"):
        assert model.segments[required].mass_kg > 0
    arms = sum(model.segments[b].mass_kg for b in BODIES if b.startswith(("humerus", "ulna", "radius", "hand")))
    assert arms / model.total_mass_kg == pytest.approx(
        sum(TEMPLATE.bodies[b].mass for b in BODIES if b.startswith(("humerus", "ulna", "radius", "hand")))
        / M_TEMPLATE, rel=1e-14)


def test_opensim_rule_is_discontinuous_at_equal_factors():
    """Characterization (flagged for review, docs/bio02_scaling.md section 5).

    OpenSim's unequal-factor rule rebuilds the diagonal from a cylinder, so an
    infinitesimal departure from equal factors changes the torso's sagittal
    moment ``I_zz`` by ~3 % and the pelvis ``I_yy`` by ~18 %. The affine
    alternative (proposal only) is continuous there.
    """
    eps = (1.0, 1.0, 1.0 + 1e-6)
    for name, axis, jump in (("torso", 2, 0.030), ("pelvis", 1, 0.180)):
        b = TEMPLATE.bodies[name]
        got, rule = sc.opensim_scale_inertia(b.inertia, b.mass, eps)
        assert rule == "opensim_cylinder"
        assert (got[axis, axis] - b.inertia[axis, axis]) / b.inertia[axis, axis] == pytest.approx(jump, abs=0.001)
        affine = sc.affine_stretch_inertia(b.inertia, eps)
        np.testing.assert_allclose(affine, b.inertia, rtol=3e-6)


@pytest.mark.parametrize("label", sorted(CASES))
def test_approved_affine_rule_equals_opensim_for_equal_factors_and_differs_otherwise(label, tmp_path):
    """Default rule (spec Section 36): geometry and masses identical to OpenSim in every case;
    inertias identical wherever a body's factors are equal, affine elsewhere."""
    model = case_model(label)
    assert model.inertia_rule == "affine"
    assert model.report()["literature_assumptions"]["inertia_rule"].startswith("affine stretch")
    ref = CASES[label]["opensim"]
    for name, b in ref["bodies"].items():
        seg = model.segments[name]
        assert seg.mass_kg == pytest.approx(b["mass_kg"], rel=1e-14)
        np.testing.assert_allclose(seg.com_m, b["com_m"], rtol=0, atol=1e-15)
        ref_i = np.array(b["inertia_kg_m2"])
        if seg.inertia_rule == "uniform":
            np.testing.assert_allclose(inertia6(seg.inertia_kg_m2), ref_i, rtol=0, atol=1e-14 * np.max(np.abs(ref_i)))
        else:
            assert seg.inertia_rule == "affine"
            k = seg.mass_kg / seg.template_mass_kg
            np.testing.assert_allclose(
                seg.inertia_kg_m2, k * sc.affine_stretch_inertia(seg.template_inertia_kg_m2, seg.geometry_factors),
                rtol=1e-14)
    assert model.all_checks_passed
    scaled = load_scaled(model, tmp_path)
    for pose in CASES[label]["evaluation"]["poses"]:
        ks = tools.kinematic_state(scaled, independent(scaled, pose["q"]))
        for mk in scaled.markers:
            x = ks.p[mk["body"]] + ks.R[mk["body"]] @ np.array(mk["location_m"])
            np.testing.assert_allclose(x, pose["markers_O_m"][mk["name"]], rtol=0, atol=1e-13)


def test_affine_rule_is_continuous_at_equal_factors():
    for b in TEMPLATE.bodies.values():
        near = sc.scale_model(subject(M_TEMPLATE), sc.ScaleFactorSet.from_mapping(
            {n: ((1.0, 1.0, 1.0 + 1e-9) if n == b.name else (1.0, 1.0, 1.0)) for n in BODIES}
            | ({} if not b.name.endswith(("_r", "_l")) else
               {b.name[:-2] + ("_l" if b.name.endswith("_r") else "_r"): (1.0, 1.0, 1.0 + 1e-9)}),
            "synthetic", "continuity"))
        np.testing.assert_allclose(near.segments[b.name].inertia_kg_m2, b.inertia, rtol=1e-8)


def test_invalid_inertia_rule_rejected():
    with pytest.raises(sc.ScalingError, match="inertia_rule"):
        sc.scale_model(subject(), sc.ScaleFactorSet.uniform(BODIES, 1.0, "synthetic", "x"), inertia_rule="cylinder")
