# BIO-05: Segment kinematics, human-body COM and shape angular momentum

Issue #32 (parent #26). Code: `src/running_contact_validation/biomechanics/body_kinematics.py`, plus analytic function derivatives in `osim_kinematics.py`. Tests: `tests/unit/test_bio05_body_kinematics.py`. Governing spec sections: §3–5 (frames, state, global dynamics), §33 and §33.1 (body model and configuration), §36 (scaled inertias), §38 (prescribed θ, θ̇).

This task makes **no new scientific decision**. It implements the relation that spec §4 already approves, `H_COM = I_eff(θ) φ̇ + h(θ, θ̇)`, for the approved model. It also checks that the model's joint structure makes this relation exact (§3 below). If the structure did not, the code would refuse to decompose rather than approximate.

## 1. Inputs, outputs, frames and units

| Item | Definition |
| --- | --- |
| Model | An `.osim` file. For production this is the approved configured Rajagopal 2016 template scaled by BIO-02: `BodyKinematicsModel.from_scaled_model(scaled)`, or `approved_sagittal(xml, source)`. |
| Free coordinates `q` | The 16 sagittal coordinates of §33, in `SAGITTAL_COORDINATES` order. Every other independent coordinate is fixed at its §33.1 value (`SECTION_33_CONFIGURATION`), with zero rate. Dependent coordinates (`knee_angle_*_beta`) are evaluated through their couplers, never prescribed. |
| `φ` | `pelvis_tilt` (§33). |
| `θ` | The free coordinates other than `φ`, `pelvis_tx` and `pelvis_ty`: 13 coordinates. They include `mtp_angle_*`, whose prescription is still open (§33.1 gate 3); passing 0 with zero rate locks them. |
| Frame `L` | Lab frame = OpenSim ground: x forward, y up, z to the runner's right. CCW sagittal rotation is about +z (§3, §27, `name_mapping.json`). All returned vectors and tensors have `L` components. |
| Units | m, rad, kg, s; kg m², kg m/s, kg m²/s. Jacobian columns are per unit coordinate rate (rad/s or m/s). |
| Mass accounting | **Human body only** (§33). Every name carries `human_`. No shoe mass or shoe momentum is included. The total human-plus-shoe quantities of §3 and §5 (D07) are **not** these. |

`evaluate(q, qdot)` returns a `BodyKinematicsState` with the following content:

- Per segment (`SegmentState`):
  - `R_LB`, the body-origin position, and the COM position and velocity;
  - the COM-relative position `c_b − c` and velocity `v_b − v_c`;
  - the angular velocity, and the inertia about the segment COM in `L`;
  - the linear momentum, the angular momentum about the segment's own COM, and its contribution to `H` about the human COM;
  - analytic Jacobians of the origin, the COM and the angular velocity.
- Whole body:
  - the human mass, COM, COM velocity and COM Jacobian;
  - the linear momentum;
  - `H` about the human COM (3-vector);
  - the centroidal momentum matrix `A` (`H = A q̇`);
  - the locked inertia `I_c` about the COM;
  - `φ`, `φ̇`, `I_eff` and `h`.
- `station(body, s_B)`: the position, velocity and Jacobian of any body-fixed point, for example a foot point (§4).

`evaluate_com_state(θ, θ̇, φ, φ̇, c_xy, v_xy)` evaluates from the global state of §4. It recovers `pelvis_tx` and `pelvis_ty`, and their rates, from the COM-relative pelvis transform. Because `c(q) = c₀(θ, φ) + (t_x, t_y, 0)` holds exactly, `t = c − c₀` and `ṫ = v − J_c₀ q̇`. No COM correction is imposed (§4).

`TrajectoryKinematics.from_fit(model, fit, t)` evaluates a BIO-04 `TrajectoryFit` using its analytic `q` and `q̇`, with no finite differences of angles. `range_diagnostics()` reports samples outside the template ranges (count and times) and never clamps them (§33.1 S6(a)).

## 2. Governing equations

Kinematics. The joint tree is evaluated parent before child. For a joint with parent body `P`, parent and child joint frames `F` and `M`, and child body `B`, the analytic Jacobians are:

```
J_w,B = J_w,P + R_LF W_FM
J_o,F = J_o,P − [p_F − p_P]× J_w,P
J_o,M = J_o,F − [R_LF p_FM]× J_w,P + R_LF V_FM
J_o,B = J_o,M − [p_B − p_M]× J_w,B
J_c,b = J_o,B − [c_b − p_B]× J_w,B
```

`W_FM` and `V_FM` are the mobilizer's angular and linear velocity maps, expressed in `F`:

| Joint | `W_FM` / `V_FM` |
| --- | --- |
| `PinJoint` | `ω = e_z q̇`. |
| `UniversalJoint` | `ω = e_x q̇₁ + R_x(q₁) e_y q̇₂`. |
| `CustomJoint` | Rotations `R_FM = R(a₁,f₁) R(a₂,f₂) R(a₃,f₃)`, so `ω = a₁ ḟ₁ + R₁ a₂ ḟ₂ + R₁R₂ a₃ ḟ₃`. Translations `p_FM = Σ f_k a_k`, so `V = Σ a_k ḟ_k`. |

In every case `ḟ_k = f_k′(q_c) ∂q_c/∂q` (the same holds for `UniversalJoint` and `PinJoint` with `f(q) = q`).

The function derivatives `f′` are exact:
- `LinearFunction`: `a`.
- `Constant`: 0.
- `MultiplierFunction`: `k g′`.
- `SimmSpline`: `b_k + 2c_k dx + 3d_k dx²` inside the knots and the end slope outside them, matching OpenSim's linear extrapolation.

A coupled coordinate's column is `f′(q_ind)` times the independent coordinate's column.

Mass properties:
- `M = Σ m_b`.
- `c = Σ m_b c_b / M` and `J_c = Σ m_b J_c,b / M`.
- `P = M v_c`.
- `I_b,L = R_LB I_b,B R_LBᵀ`.
- `A = Σ [I_b,L J_w,b + m_b [d_b]× (J_c,b − J_c)]`, with `d_b = c_b − c`.
- `H = A q̇`.
- `I_c = Σ [I_b,L + m_b(|d_b|² 1 − d_b d_bᵀ)]`.

Sagittal decomposition. A `φ` rate is a rigid rotation of the whole body about `z_L` (§3 below). Translation rates carry no momentum about `c`. Hence `A[:, φ] = I_c e_z` and `A[:, t_x] = A[:, t_y] = 0`, and exactly:

```
H_z = I_eff φ̇ + h,   I_eff = e_z·I_c e_z = A[z, φ],   h = Σ_{j∈θ} A[z, j] θ̇_j.
```

`I_eff` and `h` are independent of `φ` and of the root translations: a rotation about `z` leaves z-components and `I_zz` unchanged. `H_x` and `H_y` are returned as diagnostics only. The 2D dynamics use `H_z` (§33, D01).

## 3. How OpenSim's inertial and joint conventions map to project conventions

| OpenSim convention | Project mapping |
| --- | --- |
| Ground frame (x forward, y up, z right) | Lab frame `L`, unchanged. Sagittal CCW = +z. |
| `Body.mass_center`: COM in the body frame | `SegmentInertia.com_B_m`, unchanged; `c_b = p_B + R_LB com_B`. |
| `Body.inertia` = `Ixx Iyy Izz Ixy Ixz Iyz`, about the body COM, in body-frame components; tensor `[[Ixx, Ixy, Ixz], …]` with the products entering with a + sign (Simbody `Inertia(moments, products)`) | `SegmentInertia.inertia_B_kg_m2`. It is rotated to `L` as `R I Rᵀ` and never shifted, because it is already central. The locked inertia adds the parallel-axis term once. |
| Masses after BIO-02 S3(i) and affine inertias (§36) | Read from the scaled `.osim` and cross-checked bit-for-bit against `ScaledModel.segments` (`from_scaled_model`). |
| `PhysicalOffsetFrame` orientation `(a,b,c)` = body-fixed X-Y-Z | Same (`osim_kinematics._xyz`). |
| `CustomJoint`: body-fixed rotation sequence about its 3 axes, then translations `Σ f_k a_k` expressed in the parent offset frame `F` | Same. In `ground_pelvis` the translations are therefore along **ground** axes and are not rotated by `φ`. |
| Coordinate speeds `u` | For these joints Simbody uses `u = q̇`. All rates and Jacobians here are with respect to `q̇`, and match OpenSim's `getSpeedValue`. |
| `calcSystemCentralMomentum` (angular part about the system COM, in ground) | `human_angular_momentum_about_human_com_L_kg_m2_s`. |
| `calcMassCenterPosition` / `Velocity` | `human_com_L_m` / `human_com_velocity_L_m_s`. |
| OpenSim `I_eff` probe: central momentum z at unit `pelvis_tilt` rate, all other rates 0 | `A[z, φ]` = `I_c[z,z]`. |

The structure of the root joint was checked for ambiguity, as the issue's approval gate requires. In the template's `ground_pelvis`:
- `pelvis_tilt` is `rotation1`, the outermost rotation.
- Its axis is `(0, 0, 1)` in `ground_offset`, whose orientation and translation are both zero.
- It enters through `LinearFunction(1, 0)`.
- `pelvis_tx` and `pelvis_ty` are slope-1 translations along `x_L` and `y_L`.
- `pelvis_list`, `pelvis_rotation` and `pelvis_tz` are fixed (§33).

A `φ` change therefore rotates the entire tree rigidly about a `z_L` axis. This holds even with `pelvis_list` and `pelvis_rotation` non-zero, because tilt is outermost. The decomposition is therefore exact and unambiguous. `BodyKinematicsModel` re-verifies all of these properties at construction and raises `AmbiguousDecompositionError` if any fails: a tilted root parent frame, `φ` not outermost, a free out-of-plane root coordinate, or non-unit translations. The test suite exercises these failures. The oblique knee, ankle, MTP and elbow axes are kept as distributed (§33: no planarization). They affect `h`, `I_eff` and the out-of-plane `H_x` and `H_y`, but not the exactness of the identity.

## 4. Verification

Command: `uv run pytest tests/unit/test_bio05_body_kinematics.py -v` gives **25 passed**. That includes the live-OpenSim test, because `opensim` 4.6 is installed in this environment. The full suite (`uv run pytest -q`) gives 1241 passed, and `uv run ruff check .` is clean.

| Acceptance criterion (issue #32) | Test(s) | Observed |
| --- | --- | --- |
| Single rigid body: known COM, inertia, angular momentum | `test_single_rigid_body_recovers_com_inertia_and_angular_momentum`, `test_single_rigid_body_sagittal_decomposition` | Closed form (Rz·Rx·Ry, `ω` by hand) matches to 1e-12 relative. `I_eff = I_zz`, `h = 0`. |
| Two- and multi-segment models vs independent mass-weighted and angular-momentum calculations | `test_planar_two_segment_closed_form` (`I_eff = I₁+I₂+μ|r|²`, `h = (I₂ + μ r·(c₂−J)) θ̇`); `test_multisegment_chain_matches_independent_bio00_evaluator` (4-body chain with an oblique pin, a coupler and `SimmSpline` translations, all 8 coordinates free); `test_multisegment_mass_weighted_and_momentum_sums`; `test_template_matches_opensim_reference_states` (39 coordinates, 7 committed OpenSim 4.6 states); `test_scaled_sagittal_model_matches_bio00_evaluator`; `test_scaled_model_matches_live_opensim` (non-uniform factors, affine inertias) | ≤ 1e-12 relative. Against OpenSim the observed maxima are: COM 7e-16 m, COM velocity 4e-15 m/s, central `H` 2.3e-13 kg m²/s, `ω` 4e-15 rad/s, station velocity 5e-15 m/s, `I_eff` 9e-15 kg m². |
| Common rigid translation changes the COM only | `test_common_translation_moves_com_only`, `test_com_state_recovers_root_translation` | COM-relative transforms, `H`, `I_c`, `I_eff` and `h` are unchanged to round-off. Translation columns of `A` are 0. The root translation is recovered to 1e-14 m. |
| Common rigid rotation transforms vectors and tensors consistently | `test_phi_rotation_rotates_vectors_and_tensors_and_keeps_ieff_h` (rotation about z by `φ`); `test_general_3d_rigid_rotation_transforms_consistently` (arbitrary 3D `Q` applied to the root parent frame) | `v → Qv`, `I → Q I Qᵀ`, `R → Q R`, `A → Q A`, Jacobians `→ Q J`. `I_eff` and `h` are invariant under `φ`. A tilted root makes the decomposition refuse. |
| Velocities and Jacobians agree with finite differences on smooth synthetic trajectories | `test_velocities_and_jacobians_match_finite_differences` (scaled sagittal model and 3D chain); `test_trajectory_fit_velocities_are_analytic` (BIO-04 approved spline fit → BIO-05); `test_simm_spline_derivative_matches_finite_differences` | Within 1e-7 relative (central differences, h = 1e-5 s or 1e-6 per coordinate), for the COM, every segment's COM velocity and `ω`, `H`, and every COM and origin Jacobian column. |
| `I_eff > 0` and mass and momentum identities across representative configurations | `test_ieff_positive_and_momentum_identities` (25 pseudo-random poses at 80 % of the template ranges); `test_default_pose_has_zero_shape_momentum` | `I_eff > 0` and `I_c` is SPD in every pose. `A[:,φ] = I_c e_z`. `H_z = I_eff φ̇ + h`. `h` equals `H_z` with `φ̇` and the translation rates set to 0. The transfer theorem, `Σ m d = 0`, `Σ m (v_b − v_c) = 0` and `P = M v_c` all hold. |
| Masses exactly once | `test_masses_counted_exactly_once`, `test_duplicate_or_untreed_bodies_are_rejected`, `test_scaled_model_inertia_cross_check`, `test_coordinate_coverage_is_explicit` | 22 bodies, each once. `M = Σ m_b` equals the scaled-model sum and the measured 68 kg (synthetic). Duplicated or orphan bodies, tampered scaled inertias, and unassigned, duplicated or dependent coordinates are all rejected. |
| OpenSim conventions reported | §3 above | — |
| Out-of-range frames flagged, never clamped (§33.1 S6(a)) | `test_out_of_range_samples_are_flagged_not_clamped` | The count and times are reported, the values are unchanged, and the `SimmSpline` is extrapolated linearly as in OpenSim. |

Data provenance: the template is `data/models/rajagopal2016/Rajagopal2016.osim` (SHA-256 pinned). OpenSim reference states come from `data/models/rajagopal2016/opensim_reference_states.json`, generated by `scripts/bio00_opensim_reference.py` and unchanged. The live OpenSim test generates its states in-process. All coordinates, rates, factors and subjects are synthetic, from fixed seeds. No GRF, moment, COP or force-derived event is an input anywhere.

## 5. Known limitations

- **Human body only.** No shoe mass, shoe inertia or shoe deformation momentum is included. Total-system COM and momentum for the coupled solver (D07, §5) are later work: BIO-07 and the coupling issues.
- **Out-of-plane momentum.** `H_x`, `H_y` and the products `I_c[x,z]` and `I_c[y,z]` are non-zero because of the oblique joint axes. They are reported but not used: the 2D model has no out-of-plane balance (D01).
- **MTP.** `mtp_angle_r/l` are free coordinates. Whether they are prescribed, fixed or tied to the shoe is open (§33.1 gate 3). The foot–shoe attachment body and its projection (D12) are BIO-06.
- **No second derivatives.** Accelerations and `dA/dt` are not provided. The global equations need none (§4), and `Ḣ` comes from ground moments.
- **Performance.** The evaluation is pure NumPy: about 2.7 ms per state for the 22-body model (measured in this environment), with no caching across calls. A stable solver-facing API (BIO-07) may vectorize it.
- **Supported `.osim` subset.** The same subset as `osim_kinematics`: Pin, Weld, Universal and Custom joints; Linear, Constant, `SimmSpline` and Multiplier functions; single-coordinate linear couplers. Anything else raises `UnsupportedModelFeature`.
- **Template-range plausibility only.** The `I_eff` test bound of 8–20 kg m² is a coarse sanity check. The S5 comparison with anthropometric norms still needs a literature source (§36 gate 3).
