# Subject anthropometry and full-body model scaling (BIO-02)

**Status:** implementation of issue #29 under spec Section 33.1 (S1(b), S3(i), S4(ii), S5) and Section 36. Two decisions were approved in PR #50 and recorded in spec §36: S2(i), marker-pair scale factors (review 6179401077), implemented in §6; and the affine-stretch inertia rule for unequal factors (review 6179447034), described in §5.

Code: `src/running_contact_validation/biomechanics/scaling.py`, `marker_scaling.py` (S2(i)) and `osim_kinematics.py` (template marker positions).
Tests: `tests/unit/test_bio02_scaling.py` and `tests/unit/test_bio02_marker_scaling.py`.
Scripts: `scripts/bio02_opensim_scaling_reference.py` and `scripts/bio02_opensim_marker_scaling_reference.py` (both offline, need OpenSim), and `scripts/bio02_scaling_report.py`.

## 1. Scope

| In scope | Not in scope |
|---|---|
| Scaling the approved template (Rajagopal 2016, SHA-256 pinned) from per-body, per-axis factors and a measured body mass | The D11 marker set and its marker-pair table (an input) |
| S2(i) factors from a static marker trial and a marker-pair table (§6) | |
| S3(i) mass distribution; OpenSim inertia, COM, joint-frame, marker and `MultiplierFunction` scaling | Static-trial marker residuals (these need marker placement and IK, BIO-03) |
| Typed segment masses, COMs and inertias; a scaled `.osim`; a provenance report; the S5 checks | Wrap objects, muscles and display meshes (not part of the Phase 1B model, spec §33) |

## 2. Inputs (required subject measurements)

| Input | Type | Unit | Rule |
|---|---|---|---|
| Body mass `m_subject` | `SubjectAnthropometry.body_mass_kg` (BIO-01 schema) | kg | Required. It comes from an independent measurement with a recorded source: a scale, or a static standing force-plate weighing (spec §34). |
| Stature `H` | `SubjectAnthropometry.height_m` | m | Required. It is recorded and used to normalize the reported `I_eff`. It does not set any factor. |
| Static trial | `MarkerTrial` (BIO-01), SI units, plus a time window | m, s | Input to S2(i) (§6). Markers only. |
| Marker-pair table | `MeasurementSet` of `MarkerPairMeasurement` | — | Input to S2(i). It depends on the dataset's marker set (D11) and records its provenance. |
| Geometric factors `s_b = (s_x, s_y, s_z)` | `ScaleFactorSet` of `SegmentScaleFactors` | 1 | Required for **every** one of the 22 template bodies, in that body's frame. Normally produced by S2(i). Each factor must be finite and > 0 and carry a `source` (`marker_pairs`, `explicit`, `mixed` or `synthetic`) and a description. A missing body is an error; nothing defaults to 1. |
| Declared asymmetries | `ScaleFactorSet.declared_asymmetries` | — | `(pair stem, reason)`. Left/right factors may differ only for a declared pair. |

No force, moment, COP or event data is an input.

## 3. Operations (OpenSim 4.6 `Model::scale`, `preserveMassDist = true`)

For body `b` with template mass `m_b,t`, COM `c_b,t` and inertia `I_b,t` (about the COM, in `B_b`), and `S_b = diag(s_b)`:

- **Mass (S3(i)):** `m_b = m_subject · m_b,t / m_t`, with `m_t = Σ m_b,t` = 75.337 kg. Hence `Σ m_b = m_subject` exactly in real arithmetic. The residual `Σ m_b − m_subject` is computed and reported. It is never renormalized away.
- **COM:** `c_b = S_b c_b,t` (in `B_b`).
- **Inertia:** `I_b = (m_b / m_b,t) · G(I_b,t, m_b,t, s_b)`, where `G` is `Body::scaleInertialProperties(s_b, scaleMass=false)`:
  - **Equal factors** (SimTK `isNumericallyEqual`): `G = s² I_b,t`, so `I_b = (m_b/m_b,t) s² I_b,t`.
  - **Unequal factors:** the approved affine stretch, `G = tr(J')1 − J'` with `J' = S J S` and `J = tr(I)/2·1 − I` (§5). OpenSim's cylinder rule is available as `inertia_rule="opensim"`, for cross-checks only.
- **Joint frames:** each `PhysicalOffsetFrame` translation `t` on body `p` becomes `S_p t`. Frames on ground are not scaled.
- **CustomJoint translation functions:** each translation-axis function `f` becomes the `MultiplierFunction` `(a · s_p) f`, where `a` is the unit axis and `p` is the joint's parent body. An existing multiplier is multiplied instead. Joints whose parent is ground (`ground_pelvis`) are not scaled. This also scales the knee and patella splines.
- **Markers:** location `S_p x` on parent body `p`.

## 4. Outputs, frames and units

`scale_model(anthropometry, scale_set) -> ScaledModel` returns the following.

- `segments[body]` (`ScaledSegment`):
  - `mass_kg` in kg, `com_m` in m (in `B_body`), and `inertia_kg_m2` in kg m² (about the COM, components in `B_body`). The arrays are read-only.
  - The template values, the factors and their provenance, the inertia rule used (`uniform` or `opensim_cylinder`), `side` (`r`, `l` or none), and the approved standardized `segment_id` (`name_mapping.json`).
- The joint-frame translations (each with its parent body), marker locations, translation multipliers, and the scaled `.osim` bytes (`write_osim`).
- `checks`, and `report()` / `report_json()` (schema `rcv-bio02-scaling-report/1`), which record:
  - the measured inputs and their sources (`force_data_used: false`);
  - the literature assumptions (template, SHA-256, mass fractions, rules);
  - the derived quantities;
  - the residuals.

`B_body` is the template's OpenSim body frame, unchanged. The model ground frame is OpenSim's, which is the lab frame `L` (x forward, y up, z right). All quantities are human-body only (spec §33). `scale_model` raises `ScalingError` if any acceptance check fails.

**Acceptance checks (S5) and declared tolerances.** These are the "numerical thresholds set in BIO-02" (spec §33.1). They are proposed values and are subject to the researcher's review.

| Check | Tolerance | Rationale |
|---|---|---|
| Mass sum, `|Σm − m_subject| / m_subject` | `MASS_SUM_RTOL` = 1e-12 | Exact in real arithmetic. The tolerance admits round-off only (observed ≤ 1e-16). |
| Inertia symmetry, `max|I − Iᵀ| / max|I|` | 1e-12 | Built symmetric. |
| Positive definiteness, min/max principal moment | > 1e-9 | |
| Triangle inequality, `I_a ≤ I_b + I_c` | relative 1e-12 | |
| Left/right mirror (mass, COM, inertia, joint frames under z → −z) | 1e-12 (absolute, SI) | The template is exactly mirror-symmetric. Checked for every pair not declared asymmetric. |

## 5. The inertia rule for unequal factors: affine stretch (approved, spec §36)

**Decision:** option (b), approved in review 6179447034, is the default of `scale_model`. Option (a), OpenSim's rule, is kept as `inertia_rule="opensim"`, used only to cross-check against OpenSim-scaled models. With it, the whole scaled model matches OpenSim 4.6 to round-off. The analysis that led to the decision follows.

Spec §33.1 says: "Inertias scale with the mass factor and the squared segment dimension factors, as in OpenSim." For equal factors, both readings give `(m_b/m_b,t) s² I_b,t`. For unequal factors, OpenSim 4.6 does something else, and this implementation reproduces it exactly (it is verified against OpenSim to ≤ 4e-16 relative):

1. Take the body axis `k` with the smallest diagonal moment as a cylinder axis.
2. Recover the radius from `I_kk = m r²/2`. Recover the length from one other diagonal moment, `I_oo = m(L²/12 + r²/4)`.
3. Scale `L` by `s_k`, and `r²` by the product of the two other factors.
4. Rebuild all three diagonal moments from the cylinder formulas. Multiply the products of inertia by `((s_a + s_b)/2)²`.

Consequences (`bio02_synthetic_scaling_report.json`, test `test_opensim_rule_is_discontinuous_at_equal_factors`):

- **The template's third diagonal moment is discarded.** The two transverse moments become equal.
- **The rule is discontinuous at equal factors.** Moving one factor from 1 to 1 + 1e-6 changes:
  - the torso's sagittal moment `I_zz` by +3.0%;
  - the femur `I_zz` by −5.2%;
  - the pelvis `I_yy` by +18%;
  - the hand moments by up to 33%.
- **Effect on `I_eff`.** On the synthetic non-uniform reference cases, whole-body `I_eff` differs from the affine alternative below by −0.26% to +0.75%. Per-body tensors differ by up to 30% (hand) and 10% (pelvis, calcaneus).

**Options:**

- **(a) OpenSim's rule exactly** (cross-check only). It is the literal "as in OpenSim" and matches OpenSim-scaled models bit for bit. It is discontinuous and discards template anisotropy whenever a segment's factors are unequal.
- **(b) Affine stretch.** `J = tr(I)/2 · 1 − I`, `J' = S J S`, `I' = (m_b/m_b,t)(tr(J') 1 − J')`.
  - This is exact for the template's mass distribution stretched by `S`, and it is continuous.
  - It equals (a) for equal factors.
  - It is exact for a stretched solid cylinder (tested).
  - It preserves positive definiteness and the triangle inequality.
  - Scaled models would then differ from OpenSim's for unequal factors.
  - **Chosen.** It is the default in `scale_model` (`affine_stretch_inertia`).
- **(c) Equal per-segment factors only.** The rule question disappears, but the medio-lateral rule and the non-uniform segment geometry are lost.

**Reason for the choice:** the modelled quantities (`I_eff`, `h` and the momentum balance of spec §5) should not jump when a factor crosses equality.

## 6. S2(i): marker-pair scale factors (approved, spec §36)

`marker_pair_scale_factors(trial, measurement_set, time_window_s, explicit_axes, declared_asymmetries)` returns a complete `ScaleFactorSet` and a `MarkerScalingResult`. It reproduces OpenSim 4.6's ScaleTool (`ModelScaler::processModel`, `scaling_order = measurements`):

1. **Model distance** `d_model`: the distance between the two markers on the **unscaled** template in its default pose. The default coordinate values are used and the couplers evaluated, with `osim_kinematics.OsimKinematics`.
2. **Experimental distance** `d_exp`: the mean, over the frames of `[t0, t1]` in which both markers are present, of the per-frame distance. This is what `processModel` does. Averaging marker positions first, as `computeMeasurementScaleFactor` on averaged data would, differs by about 1e-5 relative with 0.5 mm jitter. Missing samples are skipped and counted.
3. **Measurement factor:** the mean over the measurement's pairs of `d_exp / d_model`. It is assigned to each listed `(body, axis)`.

Rules that go beyond OpenSim:
- **Every body axis must be covered.** If no measurement covers it, a factor must be given explicitly with a reason. `hand_r`/`hand_l` need this with the template marker set, which has no hand markers.
- **Each axis is set once.** An axis that is both measured and given explicitly is an error.
- **Left/right asymmetry must be declared.** Per-side measurements need a declared asymmetry before `scale_model` accepts them; bilateral measurements avoid this.
- **Static window.** An optional `max_marker_deviation_m` rejects a window in which markers move.
- **SI units.** The trial must be in SI (`require_si`). The factors do not depend on the lab frame.

`MarkerScalingResult.report()` records, per pair, the model and experimental distances and ratios, the frames used and the distance spread. It also records the per-marker window statistics, the explicit axes with their reasons, and the static trial's content SHA-256.

**Verification (`tests/unit/test_bio02_marker_scaling.py`, 20 tests):**
- **OpenSim agreement.** On a synthetic static trial (`bio02_opensim_marker_scaling_reference.json`) the factors match OpenSim 4.6 `processModel` to ≤ 1e-14 relative, and the 6-digit scale file to its print precision.
- **Template kinematics.** These reproduce OpenSim marker positions (≤ 1e-13 m) for all five scaled reference models, and the BIO-00 evaluator's body poses.
- **Analytic cases:**
  - Same-body pairs recover uniform segment factors exactly.
  - A global factor is recovered by cross-body pairs.
  - The factors do not depend on the lab frame.
- **Rules:** missing-sample handling, no implicit default, single assignment, declared asymmetry, and the window checks.

The fixture shows a property of the method: with oblique or cross-body pairs, the known non-uniform pelvis and torso factors are **not** recovered, because each pair mixes axes. The D11 pair table should be designed with this in mind.

## 7. Other open items

- **Marker-pair table (D11).** S2(i) needs the dataset's marker set and a pair table. The table in the tests is a verification fixture only.
- **Anthropometric norm for the default-pose `I_eff` (S5).** The report gives `I_eff`, `I_eff/(m H²)` and the radius of gyration `/H`. For the synthetic subject (affine rule) these are 0.0563 and 0.237. No literature norm or pass band is asserted: the source to compare against (for example a de Leva-based whole-body sum, with posture differences) needs to be chosen.
- **Tolerances in §4** are proposed values.

## 8. Verification and reproduction

```bash
uv run pytest tests/unit/test_bio02_scaling.py tests/unit/test_bio02_marker_scaling.py -v   # 57 tests, no OpenSim needed
uv run python scripts/bio02_scaling_report.py --check    # report file is current
# Offline OpenSim reference (scratch env, not in the lock file):
uv venv -p 3.13 /tmp/osimenv && uv pip install -p /tmp/osimenv/bin/python opensim==4.6 numpy
/tmp/osimenv/bin/python scripts/bio02_opensim_scaling_reference.py
/tmp/osimenv/bin/python scripts/bio02_opensim_marker_scaling_reference.py
```

**OpenSim 4.6 agreement.** The reference covers five synthetic cases: identity at the template mass, a global factor of 1.07, uniform per-segment mirrored, non-uniform mirrored, and non-uniform asymmetric.

- **Scaled properties:**
  - Masses agree to ≤ 1e-14 relative.
  - COMs, joint frames and markers agree to ≤ 1e-15 m (observed: 0).
  - Inertias agree to ≤ 1e-14 relative (observed ≤ 4e-16) with `inertia_rule="opensim"`. With the default affine rule they are identical to OpenSim's wherever a body's factors are equal, and equal to the affine formula elsewhere.
  - The set of translation multipliers is identical, with values ≤ 1e-15 apart.
- **Kinematics.** The written `.osim` is read by the independent BIO-00 evaluator and evaluated at 5 synthetic poses. It reproduces OpenSim's marker and body positions (≤ 1e-13 m), rotations, COM and `I_eff` (≤ 1e-12 relative).

**Analytic cases:**

- **Identity at the template mass** reproduces the template.
- **A global factor `s`** is an exact similarity:
  - lengths, COMs and marker positions scale by `s`;
  - rotations are unchanged;
  - mass fractions are preserved;
  - inertias and `I_eff` scale by `(m/m_t) s²`.
- **Per-segment non-uniform factors.** Each COM, frame, marker and multiplier scales with its own body's factors, as specified in §3.

**Left/right checks:**

- Mirrored factors give mirrored segments and joint frames.
- An undeclared asymmetry raises `AsymmetryError`.
- A declared asymmetry is recorded, and only the affected mirror checks are skipped.

## 9. Limitations

- Only the features the template uses are supported: bodies, joint `PhysicalOffsetFrame`s on bodies or ground, CustomJoint translation functions and markers. Anything else raises.
- Wrap objects, muscle geometry and parameters, and display-mesh scale factors are left unscaled in the written `.osim`. The file is therefore not valid for muscle analysis.
- OpenSim's ScaleTool marker-placement step (moving markers to the static pose, and the static-trial IK residuals of S5) is not reimplemented; that belongs to BIO-03.
- Coordinate ranges and the default values of translational coordinates are not scaled, as in OpenSim.
