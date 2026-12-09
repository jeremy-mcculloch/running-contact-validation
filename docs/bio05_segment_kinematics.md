# BIO-05: segment kinematics, human-only COM and shape angular momentum

Issue #32 (parent #26, Phase 1B). Implementation: `src/running_contact_validation/biomechanics/segment_kinematics.py`.
Tests: `tests/unit/test_bio05_segment_kinematics.py`, with synthetic models in `tests/unit/bio05_fixtures.py`.
Report: `scripts/bio05_verification_report.py`, which writes `data/models/rajagopal2016/bio05_verification_report.json`.

This work introduces no new physical model, equation, approximation or parameter. It implements the Section 4 quantities `I_eff(θ)` and `h(θ, θ̇)` for the model approved in spec Section 33 / 33.1 (Stingel sagittal configuration, Rajagopal 2016 template scaled by BIO-02). It follows the decisions written into issue #32. Those decisions agree with Section 33: no planarization, `H_COM,z = I_eff φ̇ + h` from the exact chain, and human-only mass accounting. The scientific specification is unchanged, as the issue asks.

## 1. Frames, units and conventions

| Item | Convention |
| --- | --- |
| Lab frame `L` | Identical to OpenSim ground `O`: `x` forward, `y` up, `z` to the runner's right (spec Section 3; `name_mapping.json`). CCW-positive sagittal rotation is about `+z`. |
| Units | m, rad, kg, kg m², s. Velocities are in m/s and rad/s; momenta in kg m/s and kg m²/s. |
| Body frame `B_i` | The OpenSim body frame of body `i`. `R_LB` maps `B_i` components to `L`; `p_LB` is the origin of `B_i` in `L`. |
| COM `c_i^B` | Body `i`'s COM in `B_i` (BIO-02 `ScaledSegment.com_m`). |
| Inertia `I_i^B` | About body `i`'s own COM, components in `B_i` (BIO-02 `ScaledSegment.inertia_kg_m2`). Transformed as `I_i^L = R_LB I_i^B R_LBᵀ`. |
| Mass accounting | **Human body only.** The inertial set must contain every model body exactly once and nothing else; any extra body (for example a shoe) is rejected. |

## 2. Body and coordinate mapping

All 22 bodies of the configured template, in tree order. The masses are those of the unscaled template (75.337 kg). In production every value comes unchanged from the BIO-02 `ScaledModel`.

| OpenSim body | Project id | Joint (type) | Parent | Template mass (kg) | Coordinates (status) |
| --- | --- | --- | --- | --- | --- |
| `pelvis` | `pelvis` | `ground_pelvis` (CustomJoint) | `ground` | 11.7770 | pelvis_tilt input; pelvis_list fixed = 0; pelvis_rotation fixed = 0; pelvis_tx input; pelvis_ty input; pelvis_tz fixed = 0 |
| `femur_r` | `thigh_r` | `hip_r` (CustomJoint) | `pelvis` | 9.3014 | hip_flexion_r input; hip_adduction_r fixed = 0; hip_rotation_r fixed = 0 |
| `femur_l` | `thigh_l` | `hip_l` (CustomJoint) | `pelvis` | 9.3014 | hip_flexion_l input; hip_adduction_l fixed = 0; hip_rotation_l fixed = 0 |
| `torso` | `trunk` | `back` (CustomJoint) | `pelvis` | 26.8266 | lumbar_extension input; lumbar_bending fixed = 0; lumbar_rotation fixed = 0 |
| `tibia_r` | `shank_r` | `walker_knee_r` (CustomJoint, oblique, SimmSpline) | `femur_r` | 3.7075 | knee_angle_r input |
| `patella_r` | `patella_r` | `patellofemoral_r` (CustomJoint, SimmSpline) | `femur_r` | 0.0862 | knee_angle_r_beta **dependent** (coupler on knee_angle_r) |
| `tibia_l` | `shank_l` | `walker_knee_l` | `femur_l` | 3.7075 | knee_angle_l input |
| `patella_l` | `patella_l` | `patellofemoral_l` | `femur_l` | 0.0862 | knee_angle_l_beta **dependent** (coupler on knee_angle_l) |
| `humerus_r` | `upper_arm_r` | `acromial_r` (CustomJoint) | `torso` | 2.0325 | arm_flex_r input; arm_add_r fixed = 0; arm_rot_r fixed = 0 |
| `humerus_l` | `upper_arm_l` | `acromial_l` | `torso` | 2.0325 | arm_flex_l input; arm_add_l, arm_rot_l fixed = 0 |
| `talus_r` | `talus_r` | `ankle_r` (PinJoint, oblique) | `tibia_r` | 0.1000 | ankle_angle_r input |
| `talus_l` | `talus_l` | `ankle_l` | `tibia_l` | 0.1000 | ankle_angle_l input |
| `ulna_r` | `forearm_ulna_r` | `elbow_r` (PinJoint, oblique) | `humerus_r` | 0.6075 | elbow_flex_r input |
| `ulna_l` | `forearm_ulna_l` | `elbow_l` | `humerus_l` | 0.6075 | elbow_flex_l input |
| `calcn_r` | `rearfoot_r` | `subtalar_r` (PinJoint) | `talus_r` | 1.2500 | subtalar_angle_r fixed = 0 (held, so welded in effect) |
| `calcn_l` | `rearfoot_l` | `subtalar_l` | `talus_l` | 1.2500 | subtalar_angle_l fixed = 0 |
| `radius_r` | `forearm_radius_r` | `radioulnar_r` (PinJoint) | `ulna_r` | 0.6075 | pro_sup_r fixed = 1.48353 rad (the Stingel forearm weld) |
| `radius_l` | `forearm_radius_l` | `radioulnar_l` | `ulna_l` | 0.6075 | pro_sup_l fixed = 1.48353 rad |
| `toes_r` | `toes_r` | `mtp_r` (PinJoint, oblique) | `calcn_r` | 0.2166 | mtp_angle_r input (see §6) |
| `toes_l` | `toes_l` | `mtp_l` | `calcn_l` | 0.2166 | mtp_angle_l input |
| `hand_r` | `hand_r` | `radius_hand_r` (UniversalJoint) | `radius_r` | 0.4575 | wrist_flex_r, wrist_dev_r fixed = 0 (held, so welded in effect) |
| `hand_l` | `hand_l` | `radius_hand_l` | `radius_l` | 0.4575 | wrist_flex_l, wrist_dev_l fixed = 0 |

**Input coordinates.** These are the 16 sagittal coordinates of Section 33, with their project ids from `name_mapping.json`:

| Model coordinate | Project id |
| --- | --- |
| `pelvis_tilt` | `root.phi` |
| `pelvis_tx` | `root.pelvis_x` |
| `pelvis_ty` | `root.pelvis_y` |
| `lumbar_extension` | `theta.lumbar_extension` |
| `hip_flexion_r/l` | `theta.hip_flexion_r/l` |
| `knee_angle_r/l` | `theta.knee_flexion_r/l` |
| `ankle_angle_r/l` | `theta.ankle_dorsiflexion_r/l` |
| `mtp_angle_r/l` | `theta.mtp_r/l` |
| `arm_flex_r/l` | `theta.shoulder_flexion_r/l` |
| `elbow_flex_r/l` | `theta.elbow_flexion_r/l` |

**Fixed coordinates.** `APPROVED_FIXED_COORDINATES` is `SECTION_33_CONFIGURATION` (Section 33.1). Fixed coordinates are not inputs, and passing one is an error. Their bodies (calcaneus, radius, hand) are still evaluated at the configuration pose and counted once. The Stingel file's WeldJoints and the template's held joints are both supported.

**Dependent coordinates.** `knee_angle_*_beta` is evaluated from the model's `CoordinateCouplerConstraint` and never prescribed; passing it is an error. Its slope enters the Jacobians through the chain rule.

## 3. Kinematics and Jacobians

`SegmentKinematicModel.evaluate(q, qdot)` evaluates the tree with the actual 3D joint transforms. These are OpenSim's conventions as already implemented by `osim_kinematics.OsimKinematics`, which this module reuses:
- offset frames use the body-fixed X-Y-Z orientation;
- a PinJoint rotates about `z` of `F`;
- a UniversalJoint is `Rx Ry`;
- a CustomJoint is three body-fixed rotations, then a translation in `F`.

The Jacobians are analytic and are propagated down the tree:

- Parent offset `F`: `J_ω,F = J_ω,P` and `J_p,F = J_p,P + J_ω,P × (R_P t_F)`.
- Mobilizer: `J_ω,M = J_ω,F + R_F W_FM` and `J_p,M = J_p,F + J_ω,F × (R_F p_FM) + R_F P_FM`, where:
  - `W_FM = Σ_k (Π_{j<k} R_j) â_k f_k'(q) ∂q/∂q_in`;
  - `P_FM = Σ_k â_k f_k'(q) ∂q/∂q_in`.
- Child body: `J_p,B = J_p,M − J_ω,M × (R_B t_C)`.
- COM: `J_v = J_p,B + J_ω × (R_B c^B)`.

The function derivatives `f'` are analytic for `LinearFunction`, `Constant`, `SimmSpline` (including linear extrapolation) and `MultiplierFunction`. They were added to `osim_kinematics.py` as `_function_derivative`, `_Axis.derivative` and `coupler_derivatives`. Production code uses no finite differences.

The returned `SegmentKinematicState` holds, for each body:
- `R_LB` and `p_LB_m`;
- the COM position `com_m` and velocity `com_velocity_m_s`;
- `omega_rad_s`;
- the Jacobians `J_v` (COM), `J_omega` and `J_origin`, each `(n_bodies, 3, n_q)`.

`station(body, x_B)` gives the position, velocity and Jacobian of any body-fixed point.

## 4. Inertial quantities (human body only)

`SegmentKinematicModel.state(q, qdot)` returns a `HumanBodyState`. Its `quantities` are computed by the model-independent function `human_inertial_quantities`:

- `r_C = Σ m_i r_i / M` and `v_C = Σ m_i v_i / M`, with `ρ_i = r_i − r_C` and `ρ̇_i = v_i − v_C`.
- `H_C = Σ [ρ_i × m_i ρ̇_i + I_i^L ω_i]`, the full 3D vector.
- `I_C = Σ [I_i^L + m_i((ρ_i·ρ_i) 1 − ρ_i ρ_iᵀ)]`, symmetrized against round-off.
- `I_eff = e_zᵀ I_C e_z`.
- **Shape-only velocities.** `q̇_shape` is `q̇` with the global pelvis rotation rate `φ̇` (`pelvis_tilt`) set to 0.
  - All internal rates are retained.
  - The fixed out-of-plane coordinates keep their approved values, with zero rate.
  - The root translation rates (`pelvis_tx`, `pelvis_ty`) are also retained. They move every body uniformly and cancel identically in `ρ̇^shape`, which is tested.
  - `h = Σ [ρ_i × m_i ρ̇_i^shape + I_i^L ω_i^shape]` with `ρ̇_i^shape = J_v,i q̇_shape − v_C^shape` and `ω_i^shape = J_ω,i q̇_shape`.
- **Treatment of the global pelvis coordinate.** In the approved model, `pelvis_tilt` is the first rotation of `ground_pelvis`, about ground `z`. The ground offset frame is the identity, and the slope is 1. This is checked when the model loads, and any other structure is rejected. A unit `φ̇` is therefore a rigid rotation of the whole body about an axis parallel to `e_z`, and contributes exactly `I_C e_z φ̇`. Two decompositions follow exactly:
  - `H_C = I_C e_z φ̇ + h` as vectors;
  - `H_C,z = I_eff φ̇ + h_z` (spec Section 4).

  `HumanBodyState.decomposition_residual_z` and `root_momentum_per_rate` (which should equal `I_C e_z`) are exposed as diagnostics.
- `H_C,x` and `H_C,y` are not assumed to vanish. They are exposed as diagnostics, but they are outside the 2D global dynamics (D01).

Segment-level bookkeeping comes from `InertialQuantities.segment_*` and `HumanBodyState.segment_table()`. It gives each body's:
- mass, COM and inertia in `B`;
- COM, velocity, `ω` and inertia in `L`;
- orbital, spin and shape momentum;
- contribution to `I_eff`.

Phase 3 coupling can add shoe contributions from this table without double counting.

**Coupling-level outputs.** `HumanBodyState` also carries:
- `com_jacobian`, `J_C = Σ m_i J_v,i / M`, so that `v_C = J_C q̇`;
- `centroidal_momentum_matrix`, `A = Σ [I_i^L J_ω,i + m_i [ρ_i]_× (J_v,i − J_C)]`, so that:
  - `H_C = A q̇`,
  - `h = A q̇_shape`,
  - `A[:, φ] = I_C e_z`,
  - the root-translation columns are zero;
- `station_relative_to_com(body, x_B)`, the COM-relative position, velocity and Jacobian of a body-fixed point. These are the COM-relative foot transforms of spec §4.

**Evaluation from the global state.** `state_from_com(θ, θ̇, φ, φ̇, c_xy, v_xy)` evaluates the model from the §4 global state.
- `pelvis_tx/ty` and their rates are **recovered** from the COM-relative pelvis transform, as §33 requires.
- The method checks that the root translations are unit-slope translations along `x_L` and `y_L`.
- It then uses the exact relation `c(q) = c_0(θ, φ) + t`.
- It imposes no COM correction: the returned COM equals the given one to round-off.

**Residual oracle.** `residual_angular_momentum_oracle` is for verification only and is never used for `h`. It uses:
- only the position-level evaluator;
- 4th-order central differences of the body poses along a smooth synthetic trajectory;
- an independently written segment sum.

It returns `H_C`, `I_C` and the residual `H_C − I_C e_z φ̇`.

**Trajectories.** Two entry points evaluate trajectories:
- `trajectory(times, q, qdot, names)` takes `(n_t, n_q)` arrays.
- `trajectory_from_fit(fit, times)` takes a BIO-04 `TrajectoryFit` and uses its analytic `q` and `q̇`.

Both return a `HumanBodyTrajectory` with stacked quantities and a `range_report`. The report counts and times the frames outside each template coordinate range, for example knee flexion above 120°. Values are **never clamped**, as Section 33.1 S6(a) requires.

## 5. Verification

The report values come from `uv run python scripts/bio05_verification_report.py` and are committed as JSON. All data are synthetic. The scaled model has a 68.2 kg synthetic subject with bilateral non-uniform factors from 0.9 to 1.15.

| Check | Oracle | Largest discrepancy |
| --- | --- | --- |
| Poses (`R`, `p`) | OpenSim 4.6 states, 7 of them, configured and all-39-coordinate models | 6.7e-16 and 4.4e-16 m |
| Angular velocity | OpenSim 4.6 | 3.6e-15 rad/s |
| COM and COM velocity | OpenSim 4.6 | 6.7e-16 m and 2.7e-15 m/s |
| Central angular momentum `H_C` (3D) | OpenSim 4.6 | 2.4e-13 kg m²/s |
| `I_eff` | OpenSim 4.6 | 6.7e-16 relative |
| Foot-marker station velocities | OpenSim 4.6 | 3.6e-15 m/s |
| `H_C`, `I_eff`, `h_z` | BIO-00 complex-step evaluator, scaled model, 10 states | 1.4e-14, 3.3e-16 relative, 7.1e-15 |
| `J_v` and `J_ω` (every body) | BIO-00 complex step | 2.8e-16 and 8.9e-16 |
| Direct `h` vs residual oracle | FD of poses (`dt` = 1e-4 s, 4th order), 40 samples | 8.1e-10 kg m²/s, against `|h_z|` up to 81 |
| Direct `H_C` vs FD | same | 9.6e-10 kg m²/s, against `|H_C|` up to 148 |
| `H_C,z − (I_eff φ̇ + h_z)` | identity | ≤ 1.4e-14 |
| Common translation: change in `I_eff` and `h` | invariance | 5.6e-16 relative and 1.8e-15 |
| Rotation about `z` by 0.37 rad: `H` and `I_C` | `Q H`, `Q I_C Qᵀ` | 7.1e-15 and 5.3e-15 |
| Root translation rates: change in `h` | invariance | 2.4e-15 |
| `|Σ m_i ρ̇_i|`, 200 configurations | identity | 1.0e-13 kg m/s |
| `I_eff` over 200 running-envelope configurations | positivity | 8.92 to 12.23 kg m² |
| `I_C` principal moments | positive definite and triangle inequality | min/max ≥ 0.119, triangle excess ≤ −0.096 |
| Default-pose `I_eff`, unscaled template | — | 13.755 kg m² |
| `A q̇ − H_C` and `A[:, φ] − I_C e_z`, 10 states | identity | 7.1e-15 and 3.6e-15 |
| `state_from_com`: recovered `pelvis_tx/ty` and their rates | round trip | 3.3e-16 m and 8.9e-16 m/s |

The unit tests (`tests/unit/test_bio05_segment_kinematics.py`, 33 tests) cover every acceptance criterion of issue #32:

- **Single rigid body.** COM, `I_L`, `H = I_L ω` (including off-diagonal terms), `I_eff` and `h` match closed forms written with SciPy rotations.
- **Articulated chains.** A five-body synthetic chain has two oblique pins, a weld, and a spline/coupler body driven by a dependent coordinate. Its poses and angular velocities match an independent SciPy forward model. Its COM, `v_C` and `H_C` match independent mass-weighted sums.
- **Oblique axis.** A single oblique pin with a full off-diagonal inertia gives the analytic `H = I_L ω`, with non-zero `H_x` and `H_y`.
- **OpenSim agreement.** The full model matches the 7 OpenSim 4.6 states, and the scaled model matches the BIO-00 complex-step evaluator, Jacobians included.
- **Residual oracle and finite differences.** Direct `h` agrees with the residual oracle, as a full vector and in its `z` component. Jacobian velocities agree with finite differences, for COMs, angular velocities and a foot station.
- **Function derivatives.** The analytic derivatives of every template spline, linear and multiplier function are checked, including the C¹ end knots.
- **Invariance.** Tests cover common translation, root translation rates, rotation about `z`, and an out-of-plane rigid rotation (the full `H` and `I_C` rotate, and `I_eff = (Q I_C Qᵀ)_zz`). The model-independent core is checked for covariance under a random rotation.
- **Admissibility.** `I_eff > 0`. Each `I_i^L` and `I_C` is symmetric, positive definite and satisfies the triangle inequality. `Σ m ρ̇ = 0` and `Σ m ρ = 0`, and the segment contributions sum to the totals.
- **Bookkeeping.** All 22 bodies are counted exactly once. BIO-02 values are consumed bit-identically. Missing, extra (shoe) and duplicate bodies are rejected. Dependent and fixed coordinates are rejected as inputs. The patella follows the knee, and `pro_sup` is held at 1.48353 rad.
- **Out-of-range frames.** These are counted with their times and never clamped.
- **Two-segment closed form.** A planar base and link give `I_eff = I₁ + I₂ + μ d²` and `h_z = (I₂ + μ d·s) θ̇`.
- **Live OpenSim 4.6.** The non-uniformly scaled model, with affine inertias, is compared directly with OpenSim (COM, `v_C`, `H_C`, total mass, every body's `ω` and origin). The test is skipped if `opensim` is not importable. It runs in CI, since `opensim` is a project dependency.
- **Coupling API.** `A` and `J_C` identities hold. Zero internal rates give `h = 0`. `state_from_com` recovers the root translation. A ScaledModel whose typed segments differ from its own `.osim` is rejected.
- **Trajectories and data isolation.** The trajectory API matches single-state evaluation and works with a BIO-04 fit. The module imports nothing from `running_contact_validation.validation`.

### Test commands and results

```bash
uv run pytest tests/unit/test_bio05_segment_kinematics.py -q   # 33 passed
uv run pytest -q                                              # full suite (see PR for the count)
uv run ruff check .                                           # All checks passed!
uv run python scripts/bio05_verification_report.py            # writes the JSON report
```

Agreement is checked against the committed OpenSim 4.6 reference states, which `scripts/bio00_opensim_reference.py` generated in BIO-00. When `opensim` is importable, it is also checked against OpenSim 4.6 directly.

### Acceptance-criteria traceability (issue #32)

| Criterion | Test(s) |
| --- | --- |
| Single rigid body: COM, inertia, angular momentum, `I_eff` | `test_single_rigid_body_recovers_com_inertia_momentum_and_ieff` |
| Two- and multi-segment models vs independent mass-weighted sums | `test_planar_two_segment_closed_form_ieff_and_h`, `test_two_and_multi_segment_chain_matches_independent_mass_weighted_sums` |
| Direct vs residual oracle | `test_direct_shape_momentum_agrees_with_residual_oracle` |
| 3D oblique axis with off-diagonal inertia | `test_oblique_axis_case_recovers_analytic_momentum_with_off_diagonal_inertia` |
| Full vector under rigid rotation; sagittal projection is the `z` component | `test_common_rigid_rotation_about_z_transforms_vectors_and_tensors`, `test_common_rigid_rotation_out_of_plane_full_vector`, `test_model_independent_core_is_rotation_covariant` |
| Common translation | `test_common_rigid_translation`, `test_state_from_com_recovers_root_translation` |
| Jacobian / OpenSim velocities vs FD | `test_jacobian_velocities_agree_with_finite_differences`, `test_spline_and_coupler_derivatives_are_analytic`, `test_full_model_matches_opensim_reference`, `test_scaled_model_matches_live_opensim`, `test_scaled_model_matches_bio00_complex_step_evaluator` |
| `I_eff > 0`; inertia tensors admissible | `test_ieff_positive_inertias_admissible_and_relative_momentum_zero` |
| `Σ m_i ρ̇_i = 0` | same test |
| Every body counted exactly once | `test_every_body_counted_exactly_once_and_bio02_values_consumed_unchanged`, `test_inertial_set_rejects_missing_extra_shoe_and_duplicate_bodies`, `test_scaled_model_typed_segments_must_match_its_osim` |
| No shoe mass | `test_inertial_set_rejects_missing_extra_shoe_and_duplicate_bodies` (shoe body rejected); total mass equals subject mass |
| Out-of-range frames counted and timed, never clamped | `test_out_of_range_frames_are_counted_and_timed_never_clamped` |
| No validation force data | `test_prediction_side_module_does_not_import_validation_force_data` |

### Relation to PR #53

PR #53 was a closed parallel implementation of the same issue. After the review of PR #54 (review 6269246798), these parts of it were incorporated, re-implemented in this module's conventions:
- the COM-state evaluation that recovers the root translation;
- the centroidal momentum matrix and COM Jacobian;
- the check that a ScaledModel's typed segments match its `.osim`;
- a live-OpenSim comparison test;
- a two-segment closed-form case;
- a zero-shape-momentum case;
- COM-relative station kinematics.

One check was not adopted: PR #53 refuses a model in which any other root coordinate (for example `pelvis_list`) is free. The `I_C e_z φ̇ + h` decomposition stays exact as long as `φ` is the outermost root rotation, and this module checks that condition. Rejecting other free root coordinates would also block the out-of-plane rigid-rotation verification test. The approved configuration fixes those coordinates anyway (`APPROVED_FIXED_COORDINATES`).

## 6. Limitations and open items

- **MTP (Section 33.1 gate 3, still open).** `mtp_angle_r/l` are inputs by default, following the 16 coordinates of Section 33. If they are locked, as Section 37 P2 requires when no toe markers exist, the caller passes `fixed_coordinates={**APPROVED_FIXED_COORDINATES, "mtp_angle_r": 0.0, "mtp_angle_l": 0.0}`. Nothing is defaulted silently.
- **Out-of-plane coordinates.** These are fixed at the approved values, so the 3D foot motion comes only from the oblique axes. How that motion is projected onto the 2D shoe belongs to BIO-06/D12 and is not implemented here.
- **Out-of-plane momentum.** `H_x` and `H_y` are reported as diagnostics only. Full 3D global dynamics is a later phase.
- **Synthetic data only.** No real trial has been processed. The default-pose `I_eff` norm comparison (Section 36 gate 3) still needs a chosen literature source.
- **Speed.** One state evaluation takes about 4 ms in pure NumPy, which is adequate for verification and trajectory preprocessing. No vectorized batch evaluator exists yet.
