"""BIO-00 verification of the approved generic template (spec Section 33.1, S1(b)).

Rajagopal 2016, configured to the approved Stingel sagittal coordinate set,
is checked joint by joint against the Stingel model and against OpenSim 4.6
(``data/models/rajagopal2016/opensim_reference_states.json``). The template
``.osim`` is committed verbatim (MIT per the researcher) and pinned by SHA-256.
All states are synthetic; all quantities are human-only.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import bio00_osim_tools as tools
import bio00_template as template

REF_DIR = ROOT / "data" / "models" / "rajagopal2016"
EQUIV = json.loads((REF_DIR / "template_equivalence.json").read_text())
REFERENCE = json.loads((REF_DIR / "opensim_reference_states.json").read_text())


@pytest.fixture(scope="module")
def stingel() -> tools.OsimModel:
    return tools.load_osim(template.STINGEL_MODEL)


@pytest.fixture(scope="module")
def full_template() -> tools.OsimModel:
    return template.load_template()


# --------------------------------------------------------------------------
# Coordinate-configuration mechanics (no template file needed)
# --------------------------------------------------------------------------


def test_fixed_coordinates_are_removed_and_enforced(stingel):
    m = stingel.with_fixed(template.OUT_OF_PLANE_HELD_AT_ZERO)
    assert len(m.independent_coordinates) == 16
    assert not set(template.OUT_OF_PLANE_HELD_AT_ZERO) & set(m.independent_coordinates)
    q = m.complete_coordinates({"hip_flexion_r": 0.3})
    assert all(q[c] == 0.0 for c in template.OUT_OF_PLANE_HELD_AT_ZERO)
    assert m.complete_coordinates({"pelvis_list": 0.0})["pelvis_list"] == 0.0
    with pytest.raises(ValueError, match="fixed"):
        m.complete_coordinates({"pelvis_list": 0.1})
    with pytest.raises(ValueError, match="dependent"):
        stingel.with_fixed({"knee_angle_r_beta": 0.0})
    with pytest.raises(KeyError):
        stingel.with_fixed({"no_such_coordinate": 0.0})
    assert stingel.fixed == {}  # original untouched


def test_configured_stingel_matches_unconfigured_at_zero_out_of_plane(stingel):
    m = stingel.with_fixed(template.OUT_OF_PLANE_HELD_AT_ZERO)
    q = {c: 0.1 * (i + 1) / 16 for i, c in enumerate(m.independent_coordinates)}
    a = tools.kinematic_state(m, q)
    b = tools.kinematic_state(stingel, {**q, **template.OUT_OF_PLANE_HELD_AT_ZERO})
    for body in stingel.bodies:
        np.testing.assert_array_equal(a.R[body], b.R[body])
        np.testing.assert_array_equal(a.p[body], b.p[body])


# --------------------------------------------------------------------------
# Committed equivalence summary (no template file needed)
# --------------------------------------------------------------------------


def test_committed_summary_pins_the_template_and_configuration(stingel):
    assert hashlib.sha256(template.RAJAGOPAL_LOCAL.read_bytes()).hexdigest() == template.RAJAGOPAL_SHA256
    assert EQUIV["template"]["sha256"] == template.RAJAGOPAL_SHA256 == REFERENCE["model_sha256"]
    assert EQUIV["template"]["commit"] == template.RAJAGOPAL_COMMIT
    assert EQUIV["stingel_sha256"] == stingel.sha256
    assert EQUIV["configuration_fixed_coordinates_rad_or_m"] == template.STINGEL_CONFIGURATION
    assert REFERENCE["fixed_coordinates_in_configured_states"] == template.STINGEL_CONFIGURATION
    assert EQUIV["independent_coordinates_match_stingel_sagittal_set"] is True
    assert EQUIV["same_bodies"] is True
    assert len(EQUIV["sagittal_independent_coordinates"]) == 16


def test_summary_records_equivalence_and_known_differences():
    # Same rotations for every body except the welded forearm approximation.
    assert EQUIV["max_rotation_diff_excluding_forearm_deg"] < 1e-4
    assert EQUIV["forearm_rotation_residual_deg"] == pytest.approx(4.3708, abs=1e-3)
    # Stingel masses are exactly a uniform rescaling of the template's (S3(i)).
    assert EQUIV["mass"]["max_abs_deviation_from_uniform_ratio"] < 1e-12
    assert EQUIV["mass"]["stingel_over_template_total"] == pytest.approx(73.48 / 75.337, rel=1e-12)
    # Template is mirror symmetric with a midline torso COM (resolves the toes_l/torso anomalies).
    assert all(v == 0.0 for v in EQUIV["template_checks"]["bilateral_com_mirror_max_abs_diff_m"].values())
    assert EQUIV["template_checks"]["torso_com_z_m"] == 0.0
    # Knee/patella: Stingel adds two knots (to 140 deg); identical within the template's knots.
    knee = [a for j in EQUIV["joints"] if j["joint"].startswith(("walker_knee", "patellofemoral"))
            for a in j["transform_axes"] if "knots_stingel_template" in a]
    assert knee and all(a["common_knots_identical"] and a["stingel_extra_knots_x"] == [2.27, 2.443] for a in knee)
    assert max(a["max_abs_unscaled_diff_within_template_knots"] for a in knee) < 1e-5
    assert EQUIV["coordinate_range_differences"]["knee_angle_r"] == {"stingel": [0.0, 2.443], "template": [0.0, 2.0944]}


# --------------------------------------------------------------------------
# Template file (committed, pinned by SHA-256)
# --------------------------------------------------------------------------


def test_summary_regenerates_exactly(stingel, full_template):
    result = template.compare(stingel, full_template.with_fixed(template.STINGEL_CONFIGURATION))
    assert json.loads(json.dumps(result)) == EQUIV


def test_template_kinematics_match_opensim(full_template):
    configured = full_template.with_fixed(template.STINGEL_CONFIGURATION)
    assert full_template.total_mass == pytest.approx(REFERENCE["total_mass_kg"], rel=1e-14)
    assert len(full_template.coordinates) == REFERENCE["num_coordinates"] == 39
    seen = set()
    for rec in REFERENCE["states"]:
        model = configured if "stingel_configuration" in rec["label"] else full_template
        seen.add(model is configured)
        ks = tools.kinematic_state(model, {c: rec["q"][c] for c in model.independent_coordinates})
        if model is configured:  # the reference state really holds the approved configuration
            assert all(rec["q"][c] == v and rec["qdot"][c] == 0.0 for c, v in template.STINGEL_CONFIGURATION.items())
        u = tools.ordered_qdot(ks, rec["qdot"])
        for name, ref in rec["bodies"].items():
            np.testing.assert_allclose(ks.R[name], ref["R_OB"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(ks.p[name], ref["p_OB_m"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(tools.body_angular_velocity(ks, name, u), ref["omega_O_rad_s"], rtol=0, atol=1e-11)
        ms = tools.mass_state(model, ks, u)
        np.testing.assert_allclose(ms.com, rec["com_O_m"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(ms.com_velocity, rec["com_velocity_O_m_s"], rtol=0, atol=1e-11)
        np.testing.assert_allclose(ms.h_com, rec["central_angular_momentum_O_kg_m2_s"], rtol=0, atol=1e-10)
        i_eff, h = tools.sagittal_inertia_terms(model, ks, u, "pelvis_tilt")
        assert i_eff == pytest.approx(rec["I_eff_pelvis_tilt_kg_m2"], rel=1e-12)
        assert ms.h_com[2] == pytest.approx(i_eff * rec["qdot"]["pelvis_tilt"] + h, rel=1e-12, abs=1e-12)
        for st in rec["stations"].values():
            x, jac = tools.station_jacobian(ks, st["body"], st["location_m"])
            np.testing.assert_allclose(x, st["position_O_m"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(jac @ u, st["velocity_O_m_s"], rtol=0, atol=1e-11)
    assert seen == {True, False}  # both configured and full-model states were checked


def test_template_inventory_is_current():
    import bio00_model_inventory as inventory

    out = ROOT / "data" / "models" / "rajagopal2016" / "inventory.json"
    inv = inventory.template_inventory()
    assert out.read_text() == json.dumps(inv, indent=1) + "\n"
    assert inv["counts"]["independent_degrees_of_freedom"] == 16
    assert inv["counts"]["independent_degrees_of_freedom_in_file"] == 37
    assert inv["counts"]["coordinates_fixed_by_configuration"] == 21
    assert inv["mass_checks"]["total_mass_kg"] == pytest.approx(75.337, abs=1e-9)


def test_template_mass_bookkeeping(full_template):
    total = sum(b.mass for b in full_template.bodies.values())
    assert total == pytest.approx(75.337, abs=1e-9)
    for b in full_template.bodies.values():
        assert b.mass > 0
        assert np.linalg.eigvalsh(b.inertia).min() > 0
    mirror = np.diag([1.0, 1.0, -1.0])
    for name in [n for n in full_template.bodies if n.endswith("_r")]:
        r, left = full_template.bodies[name], full_template.bodies[name[:-2] + "_l"]
        assert r.mass == left.mass
        np.testing.assert_array_equal(mirror @ r.mass_center, left.mass_center)
