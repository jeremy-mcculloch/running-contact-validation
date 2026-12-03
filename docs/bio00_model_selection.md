# BIO-00 — Evaluation of the Stingel et al. (2026) running model as the Phase 1B body model

**Issue:** #27 (parent #26). **Status:** The researcher has approved, in the reviews of PR #44 (recorded in spec Section 33):

- the Stingel model in its sagittal configuration (review 6159980065);
- the generic scaling template and the mass/inertia scaling rules: S1(b), S3(i), S4(ii), S5, and `toes_l`/torso option (d) (review 6160118386).

Review 6161244208 then chose S6 option (a): the template's knee and coordinate ranges are used unchanged, and out-of-range frames are flagged (§9.3).

Review 6162194960 approved the standardized identifiers (`name_mapping.json`) and stated that the Rajagopal 2016 model is MIT-licensed, so it is now committed.

Still open, all owned by later issues: S2 geometric scale factors (BIO-02), the marker set (BIO-03), the MTP coordinate (BIO-03/04), out-of-range counts (BIO-04/05), and foot–shoe registration (D12, BIO-06).

**Scope boundary.** Nothing here is a production OpenSim adapter, scaling pipeline, inverse kinematics, filtering step or specification change. The scripts are read-only evaluation tools. They do not modify, rescale or fit the model. No GRF, moment, COP, force-derived event, inverse-dynamics or muscle data was used. Every motion used for verification is synthetic.

## 1. Summary and recommendation

**Recommendation: adopt with specific modifications.** The model choice and its sagittal configuration have since been approved (spec Section 33); the remaining conditions below are still open. Use the Stingel skeleton and its inertial parameters as the Phase 1B baseline body model, under these conditions:

1. Evaluate the model's **3D kinematic chain exactly as distributed**, including the oblique knee, ankle, MTP and elbow axes and the spline-coupled knee/patella. Take the sagittal components (x, y, rotation about z) for the 2D global dynamics. Don't replace the joints with idealized planar pins without a separate, approved decision.
2. Hold the four out-of-plane coordinates (`pelvis_list`, `pelvis_rotation`, `lumbar_bending`, `lumbar_rotation`) fixed at zero in the 2D phase.
3. Before subject-specific use, resolve the **generic-model problem**. The distributed file is scaled to one subject (73.48 kg, "-scaled"), and no unscaled generic version is in the repository. BIO-02 needs either the authors' unscaled generic file from SimTK (not reachable here) or Rajagopal 2016, the generic parent with identical joint definitions, as the scaling template.
4. Decide what to do about the **non-mirrored `toes_l` COM**, a file discrepancy described in Section 4.

Why the Stingel model is the right starting point:

- It is the Rajagopal 2016 skeleton reduced to the coordinates sagittal running needs: full body, bilateral, with arms, trunk and MTP/toes.
- It adds none of the out-of-plane hip, subtalar or wrist DOFs that a 2D model would have to lock.
- It is CC0-licensed.
- It loads in OpenSim 4.6, and its kinematics are reproduced to round-off by an independent NumPy evaluator.

All the Section 3–5 quantities can be computed from generalized coordinates and rates alone: segment poses and velocities, human-only COM, `I_eff(theta)`, `h(theta, theta_dot)`, and bilateral foot attachment pose, velocity and Jacobian. Section 5 demonstrates this.

The alternatives (Section 8) offer no advantage for Phase 1B. They carry more out-of-plane DOFs to lock and share the same oblique-axis and head-in-torso characteristics.

## 2. Model assets and provenance

| Item | Value |
|---|---|
| Repository | https://github.com/stingjp/ExotendonPredictions |
| Commit inspected | `ca92116055a572396110d0a129ab7948421b3f3b` (2026-06-01) |
| File | `strong_mk15_rv1_dgf_kneedampremoved.osim`, copied verbatim to `data/models/stingel2026/` |
| SHA-256 | `efa4a7b4df7e92f69c988db1e54db5b57d56ea420b7b4e5038247007e1b99f4f` |
| Why this file | The authors' natural-running 4 m/s script `py_overground_4ActMet_CMA.py` loads it (`TreadmillModel = ...`). The 31 `*_exo*` variants differ from it only by an added `PathSpring` named `HOBL` (the exotendon). Bodies, joints and masses are identical. |
| Model name in file | `HOBLingApoorva-scaled`. Credits: Arnold, Hamner, Ward, Lieber, Delp (Rajagopal/Arnold lineage). |
| File format | `OpenSimDocument Version="40500"` (OpenSim 4.5). The authors' README names OpenSim 4.5.1, opensim-core commit `cf3ef35`. |
| Verified with | OpenSim 4.6 Python bindings (`opensim==4.6`, PyPI wheel, build 2026-06-22 `85aaf64`). The file loads, is upgraded in memory to the latest format, and reports nq = nu = 22. |
| License | CC0 1.0 Universal (repository `LICENSE`, copied as `LICENSE_CC0.txt`). Redistribution is permitted. |
| Generic or scaled | **Subject-scaled.** README: "They are all scaled to the same subject". The name ends in `-scaled`, and the inertias, offsets and spline multipliers carry non-unit scale factors. No unscaled generic model is in the repository. |
| Not inspected | The SimTK projects `exotendon_pred`, `nmbl_running` and `full_body` return HTTP 403 from this environment's network policy, so their files and data-use terms were not read. |

## 3. Structure: paper text vs file

| Paper / issue statement | File (verified) | Note |
|---|---|---|
| 20 DOF sagittal-plane model | 22 coordinates, 2 of which are dependent (`knee_angle_{r,l}_beta`, `CoordinateCouplerConstraint`, identity function), so **20 independent DOFs** | Confirmed, but **4 of the 20 are out-of-plane**: `pelvis_list`, `pelvis_rotation`, `lumbar_bending`, `lumbar_rotation`. Only 16 are sagittal. There is no `pelvis_tz`. |
| Pelvis, bilateral legs and feet, trunk/lumbar, head, upper limbs | 22 bodies: pelvis, torso, and per side femur, patella, tibia, talus, calcn, toes, humerus, ulna, radius, hand | **No separate head body**: head and neck are lumped into `torso`. |
| 18 lower-limb Hill-type muscles | 18 `DeGrooteFregly2016Muscle` | Confirmed. Not used by Phase 1B. |
| Idealized torque actuation for upper body/lumbar | 7 `ActivationCoordinateActuator`: lumbar extension, bending and rotation; shoulder flexion and elbow flexion per side | Confirmed. Not used. |
| — | 5 `ExpressionBasedCoordinateForce` (passive lumbar and toe damping), 2 `SpringGeneralizedForce` (MTP springs), 8 `SmoothSphereHalfSpaceForce` with 8 contact spheres and 1 half-space | Present in the file. Phase 1B must ignore all of these (forces, not kinematics). |
| — | 22 joints: 6 `CustomJoint`, 10 `PinJoint`, 6 `WeldJoint` (subtalar, radioulnar and wrist, each side) | Subtalar, forearm rotation and wrist are welded. |
| — | 123 markers, 0 on `toes` | Section 7. |

## 4. Inertial properties

All values are taken from the file. COMs are in the body's own frame. Inertias are about the body COM, with components in the body frame. Units are kg, m and kg m². The full 3×3 tensors and principal moments are in `data/models/stingel2026/inventory.json`.

| Body | Mass [kg] | COM in body frame [m] | Ixx, Iyy, Izz [kg m^2] | Ixy, Ixz, Iyz [kg m^2] | Parent joint (type) | Parent body |
|---|---|---|---|---|---|---|
| `pelvis` | 11.4867 | (-0.079, 0, 0) | 0.1159, 0.1159, 0.05412 | 0, 0, 0 | `groundPelvis` (CustomJoint) | ground |
| `femur_r` | 9.0721 | (0, -0.1711, 0) | 0.1203, 0.02895, 0.1203 | 0, 0, 0 | `hip_r` (PinJoint) | pelvis |
| `tibia_r` | 3.6161 | (0, -0.1871, 0) | 0.04502, 0.00372, 0.04502 | 0, 0, 0 | `walker_knee_r` (CustomJoint) | femur_r |
| `patella_r` | 0.0841 | (0.001725, 0.0253, 0) | 2.367e-06, 1.081e-05, 1.081e-05 | 0, 0, 0 | `patellofemoral_r` (CustomJoint) | femur_r |
| `talus_r` | 0.0975 | (0, 0, 0) | 0.001931, 0.001098, 0.001931 | 0, 0, 0 | `ankle_r` (PinJoint) | tibia_r |
| `calcn_r` | 1.2192 | (0.09436, 0.04982, 0) | 0.002442, 0.00378, 0.00378 | 0, 0, 0 | `subtalar_r` (WeldJoint) | talus_r |
| `toes_r` | 0.2113 | (0.03265, 0.009965, -0.02047) | 0.0001744, 0.0002072, 0.0002072 | 0, 0, 0 | `mtp_r` (PinJoint) | calcn_r |
| `femur_l` | 9.0721 | (0, -0.1711, 0) | 0.1203, 0.02895, 0.1203 | 0, 0, 0 | `hip_l` (PinJoint) | pelvis |
| `tibia_l` | 3.6161 | (0, -0.1871, 0) | 0.04502, 0.00372, 0.04502 | 0, 0, 0 | `walker_knee_l` (CustomJoint) | femur_l |
| `patella_l` | 0.0841 | (0.001725, 0.0253, 0) | 2.367e-06, 1.081e-05, 1.081e-05 | 0, 0, 0 | `patellofemoral_l` (CustomJoint) | femur_l |
| `talus_l` | 0.0975 | (0, 0, 0) | 0.001931, 0.001098, 0.001931 | 0, 0, 0 | `ankle_l` (PinJoint) | tibia_l |
| `calcn_l` | 1.2192 | (0.09436, 0.04982, 0) | 0.002442, 0.00378, 0.00378 | 0, 0, 0 | `subtalar_l` (WeldJoint) | talus_l |
| `toes_l` | 0.2113 | (0.03265, 0.009965, -0.02047) | 0.0001744, 0.0002072, 0.0002072 | 0, 0, 0 | `mtp_l` (PinJoint) | calcn_l |
| `torso` | 26.1653 | (-0.0145, 0.328, -0.002306) | 1.524, 0.9796, 1.524 | 0, 0, 0 | `back` (CustomJoint) | pelvis |
| `humerus_r` | 1.9824 | (0, -0.1804, 0) | 0.01402, 0.004836, 0.01574 | 0, 0, 0 | `acromial_r` (PinJoint) | torso |
| `ulna_r` | 0.5925 | (0, -0.1222, 0) | 0.002972, 0.00062, 0.003224 | 0, 0, 0 | `elbow_r` (PinJoint) | humerus_r |
| `radius_r` | 0.5925 | (0, -0.1222, 0) | 0.002972, 0.00062, 0.003224 | 0, 0, 0 | `radioulnar_r` (WeldJoint) | ulna_r |
| `hand_r` | 0.4462 | (0, -0.0681, 0) | 0.00087, 0.0005335, 0.001307 | 0, 0, 0 | `radius_hand_r` (WeldJoint) | radius_r |
| `humerus_l` | 1.9824 | (0, -0.1804, 0) | 0.01402, 0.004836, 0.01574 | 0, 0, 0 | `acromial_l` (PinJoint) | torso |
| `ulna_l` | 0.5925 | (0, -0.1222, 0) | 0.002972, 0.00062, 0.003224 | 0, 0, 0 | `elbow_l` (PinJoint) | humerus_l |
| `radius_l` | 0.5925 | (0, -0.1222, 0) | 0.002972, 0.00062, 0.003224 | 0, 0, 0 | `radioulnar_l` (WeldJoint) | ulna_l |
| `hand_l` | 0.4462 | (0, -0.0681, 0) | 0.00087, 0.0005335, 0.001307 | 0, 0, 0 | `radius_hand_l` (WeldJoint) | radius_l |

**Bookkeeping checks** (`tests/unit/test_bio00_opensim_model.py`):

- **Total mass.** 73.48 kg, which equals the sum of the 22 body masses to round-off and OpenSim's `Model.getTotalMass`.
- **Every body counted exactly once.** pelvis 11.487 kg; trunk (head, neck and torso) 26.165 kg; each leg 14.300 kg (femur, patella, tibia, talus, calcn, toes); each arm 3.614 kg (humerus, ulna, radius, hand). No body is massless.
- **Inertia tensors.** All are symmetric and positive definite and satisfy the triangle inequality. All products of inertia are zero in the body frames.
- **Welded bodies.** `calcn` (to talus), `radius` (to ulna) and `hand` (to radius) are welded. Their masses stay separate bodies, so they are not double counted.
- **Small bodies.** Patella (0.084 kg) and talus (0.098 kg) are tiny, real bodies.
- **Mirror symmetry.** Masses and inertias of left/right pairs mirror exactly.
- **Discrepancy 1, `toes_l` COM.** `toes_l` has `mass_center` z = −0.02047 m, the **same sign** as `toes_r`. A mirrored left side requires +0.02047 m, and Rajagopal 2016 has ±0.0175. The effect is a 4.1 cm lateral offset of a 0.211 kg body: out-of-plane, and negligible for sagittal COM. It is recorded and not corrected.
- **Discrepancy 2, `torso` COM.** `torso` COM z is −2.3 mm, where Rajagopal 2016 has 0. This also lies out of the plane.
- **Provenance of the values.** They are scaled values for one subject, not generic. The generic parent is Rajagopal 2016 (75.337 kg). Its masses differ in ways consistent with mass scaling: for example the torso is 26.83 kg there and 26.17 kg here. The per-segment scale factors are not documented in the repository.
- **Omitted anatomy.** There is no separate head or neck, no scapula or clavicle bodies (they are in the torso), no fingers, and no distinct foot bones beyond talus, calcn and toes. There are no wobbling or soft-tissue masses, consistent with the approved rigid-segment assumption.

**Human-only vs total system.** Every COM, momentum and inertia here is **human-body-only**. In the default pose, the human-only COM is at (−0.0900, 0.9222, −0.0009) m in O, and `I_eff` about it is 13.48 kg m². These are not the total human-plus-deformable-shoe quantities of Sections 3 and 5, and must not be labelled so. Shoe mass and deformation momentum must be added exactly once by the later coupling (D07). The segment-level properties this needs are exposed per body.

## 5. Coordinates and kinematic suitability

**Frame.** OpenSim ground O has x forward, y up, and z toward the runner's right (right-handed). A rotation about +z is counterclockwise in a sagittal view from the runner's right, which matches the project's CCW-positive convention (Section 3).

| Coordinate | Joint (type) | Parent → child | Motion | Unit | Range | Default | Role | Sagittal-view sign / axis tilt at default pose |
|---|---|---|---|---|---|---|---|---|
| `pelvis_tilt` | `groundPelvis` (CustomJoint) | ground → pelvis | rotational | rad | -90° to 90° | 0 | global (pelvis/root) | + (CCW is +), tilt 0.0° |
| `pelvis_list` | `groundPelvis` (CustomJoint) | ground → pelvis | rotational | rad | -90° to 90° | 0 | global (pelvis/root) | out of plane (axis ⟂ z) |
| `pelvis_rotation` | `groundPelvis` (CustomJoint) | ground → pelvis | rotational | rad | -90° to 90° | 0 | global (pelvis/root) | out of plane (axis ⟂ z) |
| `pelvis_tx` | `groundPelvis` (CustomJoint) | ground → pelvis | translational | m | -5 to 5 m | 0 | global (pelvis/root) | along ground x |
| `pelvis_ty` | `groundPelvis` (CustomJoint) | ground → pelvis | translational | m | -1 to 2 m | 0.93 | global (pelvis/root) | along ground y |
| `lumbar_extension` | `back` (CustomJoint) | pelvis → torso | rotational | rad | -90° to 90° | 0 | internal shape | + (CCW is +), tilt 0.0° |
| `lumbar_bending` | `back` (CustomJoint) | pelvis → torso | rotational | rad | -90° to 90° | 0 | internal shape | out of plane (axis ⟂ z) |
| `lumbar_rotation` | `back` (CustomJoint) | pelvis → torso | rotational | rad | -90° to 90° | 0 | internal shape | out of plane (axis ⟂ z) |
| `hip_flexion_r` | `hip_r` (PinJoint) | pelvis → femur_r | rotational | rad | -60° to 120° | 0 | internal shape | + (CCW is +), tilt 0.0° |
| `knee_angle_r` | `walker_knee_r` (CustomJoint) | femur_r → tibia_r | coupled | rad | 0° to 140° | 0 | internal shape | − (CCW is +), tilt 16.7° |
| `knee_angle_r_beta` | `patellofemoral_r` (CustomJoint) | femur_r → patella_r | coupled | rad | (unbounded; = knee_angle_r) | 0 | internal (dependent; evaluated from constraint) | — |
| `ankle_angle_r` | `ankle_r` (PinJoint) | tibia_r → talus_r | rotational | rad | -40° to 30° | 0 | internal shape | + (CCW is +), tilt 11.7° |
| `mtp_angle_r` | `mtp_r` (PinJoint) | calcn_r → toes_r | rotational | rad | -60° to 30° | 0 | internal shape | − (CCW is +), tilt 35.5° |
| `hip_flexion_l` | `hip_l` (PinJoint) | pelvis → femur_l | rotational | rad | -60° to 120° | 0 | internal shape | + (CCW is +), tilt 0.0° |
| `knee_angle_l` | `walker_knee_l` (CustomJoint) | femur_l → tibia_l | coupled | rad | 0° to 140° | 0 | internal shape | − (CCW is +), tilt 16.7° |
| `knee_angle_l_beta` | `patellofemoral_l` (CustomJoint) | femur_l → patella_l | coupled | rad | (unbounded; = knee_angle_l) | 0 | internal (dependent; evaluated from constraint) | — |
| `ankle_angle_l` | `ankle_l` (PinJoint) | tibia_l → talus_l | rotational | rad | -40° to 30° | 0 | internal shape | + (CCW is +), tilt 11.7° |
| `mtp_angle_l` | `mtp_l` (PinJoint) | calcn_l → toes_l | rotational | rad | -60° to 30° | 0 | internal shape | − (CCW is +), tilt 35.5° |
| `arm_flex_r` | `acromial_r` (PinJoint) | torso → humerus_r | rotational | rad | -90° to 90° | 0 | internal shape | + (CCW is +), tilt 0.0° |
| `elbow_flex_r` | `elbow_r` (PinJoint) | humerus_r → ulna_r | rotational | rad | 0° to 160° | 0 | internal shape | + (CCW is +), tilt 13.1° |
| `arm_flex_l` | `acromial_l` (PinJoint) | torso → humerus_l | rotational | rad | -90° to 90° | 0 | internal shape | + (CCW is +), tilt 0.0° |
| `elbow_flex_l` | `elbow_l` (PinJoint) | humerus_l → ulna_l | rotational | rad | 0° to 160° | 0 | internal shape | + (CCW is +), tilt 13.1° |

"Tilt" is the angle between the child's angular velocity per unit coordinate rate and ground z, in the default pose.

**Global and internal coordinates.** The five pelvis/root coordinates are `pelvis_tilt`, `pelvis_list`, `pelvis_rotation`, `pelvis_tx` and `pelvis_ty`. The sagittal ones are `pelvis_tilt`, which maps to the Section 4 orientation φ, and `pelvis_tx`/`pelvis_ty`. The Section 4 state uses (x_COM, y_COM, φ), and pelvis_tx/ty follow from the COM-relative pelvis transform. `pelvis_list` and `pelvis_rotation` cannot be represented in 2D. The remaining 15 independent coordinates are internal shape coordinates θ:

- lumbar ×3 (one sagittal);
- hip, knee, ankle and MTP ×2 each;
- shoulder flexion and elbow ×2 each.

**Coupled coordinates and functions that must be evaluated when θ is prescribed:**

- `knee_angle_beta = knee_angle` (coupler constraint). It drives the patella's spline rotation and translations.
- The `walker_knee` CustomJoint. A single `knee_angle` drives a flexion rotation plus `SimmSpline` ab/adduction and axial rotation, and two scaled-spline translations of the tibia.

Both are handled by evaluating the file's functions; nothing is assumed. The reader implements OpenSim's Forsythe–Malcolm–Moler `SimmSpline` and agrees with OpenSim to round-off.

**Demonstrated computability.** Everything is computed from (q, q̇) only, with no inverse dynamics, muscles or forces. The evaluator is `scripts/bio00_osim_tools.py`. It is independent of OpenSim and was checked against OpenSim 4.6 at 7 synthetic states, 3 of them with out-of-plane coordinates active:

| Quantity (Sections 3–5) | Agreement with OpenSim 4.6 |
|---|---|
| Body poses `R_OB`, `p_OB` | ≤ 1e-12 |
| Body angular velocities | ≤ 1e-11 rad/s |
| Human-only COM and COM velocity; linear momentum | ≤ 1e-12 m, ≤ 1e-11 m/s |
| Angular momentum about the human-only COM (3D) | ≤ 1e-10 kg m²/s (observed ~7e-14) |
| `I_eff(θ)`: z-momentum per unit `pelvis_tilt` rate | relative ≤ 1e-12 |
| Foot station positions and velocities (8 contact-sphere centres) | ≤ 1e-12 m, ≤ 1e-11 m/s |

Additional analytic and finite-difference checks:

- **Momentum split.** `H_z = I_eff φ̇ + h` holds exactly.
- **I_eff.** Equals the parallel-axis sum Σ(z·R I Rᵀ·z + m(dx² + dy²)) to 1e-12.
- **Invariance.** COM-relative quantities, `I_eff` and `h` are invariant under root translation and under rotation about ground z.
- **Pure root rotation.** This is rigid-body motion: every body's ω equals φ̇ ẑ.
- **Finite differences.** Velocities and angular velocities from the Jacobians agree with central finite differences.
- **Planar-only path.** Along a synthetic running trajectory, the COM velocity agrees with the finite-differenced COM to 6.5e-10 m/s.

**Planarity of the "sagittal" model.** This is the key modelling finding. With the four out-of-plane coordinates at zero, the hip, shoulder, lumbar-extension and pelvis-tilt axes are exactly parallel to ground z. The knee, ankle, MTP and elbow are not. Their axes and coupling functions are inherited unchanged from Rajagopal 2016. Results from `scripts/bio00_planarity_study.py`, which uses synthetic sweeps from the default pose:

| Coordinate (right side) | Range | Reported body | max lateral COM change [mm] | max out-of-plane rotation vs default pose [deg] | max out-of-plane share of ω |
|---|---|---|---|---|---|
| `lumbar_extension` | -90° to 90° | torso | 0.0 | 0.0 | 0.000 |
| `hip_flexion_r` | -60° to 120° | tibia_r | 0.0 | 0.0 | 0.000 |
| `knee_angle_r` | 0° to 140° | tibia_r | 21.1 | 13.6 | 0.287 |
| `ankle_angle_r` | -40° to 30° | calcn_r | 7.2 | 8.0 | 0.203 |
| `mtp_angle_r` | -60° to 30° | toes_r | 9.3 | 33.8 | 0.581 |
| `arm_flex_r` | -90° to 90° | humerus_r | 0.0 | 0.0 | 0.000 |
| `elbow_flex_r` | 0° to 160° | hand_r | 78.5 | 25.8 | 0.227 |

Results along a synthetic periodic running-like trajectory (0.70 s stride, illustrative amplitudes, not fitted to data):

- **Human COM.** Lateral range −1.8 to −0.06 mm.
- **`I_eff`.** 12.22–12.68 kg m².
- **`h`.** −0.90 to 7.50 kg m²/s.
- **Out-of-plane momentum.** max |H_xy| = 1.95 kg m²/s against max |H_z| = 10.4. Most of this comes from the lateral offsets of bilateral segments moving in x–y, which a 2D model omits by construction (spec D01). The remainder, attributable to the oblique axes, is ≤ 0.41 kg m²/s.
- **Foot rotation.** The out-of-plane part of the right `calcn` angular velocity is 16% (RMS ratio).
- **Foot lateral excursion.** Foot contact-sphere centres move laterally by 21–40 mm over the stride.

What this means:

- `H_z`, `I_eff` and `h` are exact for the model as distributed.
- The foot does **not** stay in a sagittal plane: it toes in/out and tilts with knee and ankle angle.
- A 2D shoe attached rigidly to `calcn` therefore needs an explicit projection rule (D12). This is the main modification that needs approval.

## 6. Foot and shoe registration (candidate frames only)

Per side, the distal chain is `tibia → talus` (ankle pin, oblique axis) `→ calcn` (welded subtalar) `→ toes` (MTP pin, oblique axis). Ground positions of candidate frames and landmarks in the default pose (right side, O frame, m):

| Candidate / landmark | Body | Ground position (x, y, z) |
|---|---|---|
| Ankle joint centre (talus origin, marker `R_AJC`) | talus_r | (−0.072, 0.049, 0.088) |
| `calcn_r` body origin (posterior heel) | calcn_r | (−0.118, −0.021, 0.097) |
| MTP joint centre (`toes_r` origin) | toes_r | (0.050, −0.024, 0.099) |
| Calcaneus markers `RCAL` / `r_calc` | calcn_r | (−0.132, 0.015, 0.077) / (−0.148, −0.009, 0.087) |
| 5th metatarsal `RMT5` / `r_5meta` | calcn_r | (0.062, −0.011, 0.177) / (0.018, −0.016, 0.162) |
| Toe `RTOE` / `r_toe` (marked on calcn, not toes) | calcn_r | (0.080, 0.036, 0.080) / (0.067, −0.003, 0.102) |
| Malleoli `RLMAL` / `RMMAL` | tibia_r | (−0.073, 0.013, 0.137) / (−0.050, 0.033, 0.051) |
| Contact-sphere centres (r = 0.035 m) heel / lateral midfoot / medial midfoot / medial toe | calcn_r, toes_r | (−0.104, −0.046, 0.085) / (0.035, −0.031, 0.157) / (0.085, −0.031, 0.058) / (0.125, −0.034, 0.073) |

- **Candidate attachment frames.** The candidates are:
  - (a) the `calcn` body frame (rigid rearfoot and midfoot, which carries the heel and metatarsal landmarks);
  - (b) the talus/ankle-centre frame;
  - (c) a two-body option, with the shoe rearfoot on `calcn` and the forefoot following `toes` about the MTP axis.

  Option (c) matters because the carbon plate spans the MTP joint. A rigid single-body attachment either ignores the MTP motion or must lock `mtp_angle`. **No production attachment transform is chosen here (D12).**
- **Section 27 consistency.** L = O for the x and y components (x forward, y up, CCW = +z_O), provided the experimental data are expressed with +x as the running direction. For treadmill trials the belt then moves along −x_O, as Section 27 requires. The contact spheres and half-space in the file belong to the authors' Moco contact model. Phase 1B must not use them as a ground model; their centres are only convenient foot landmarks.
- **Attachment kinematics.** For any body-fixed station or frame on `calcn` or `toes`, the lab-frame pose, velocity v = J q̇ and point Jacobian J (3 × 20) come from `station_jacobian`. They are verified against OpenSim station velocities and finite differences. The velocity includes the root translation rates, `pelvis_tilt` (φ̇) and all θ̇, as Section 4 requires. Expressing it through (v_COM, φ̇, θ̇) is a change of variables that BIO-05/06 will implement.

## 7. Marker compatibility

The file contains **123 markers in two naming families on the same bodies**:

- **Rajagopal-style capitals.** RASI, RTH1–3, RTB1–3, RLFC/RMFC, RLMAL/RMMAL, RCAL, RTOE, RMT5, the upper-limb set, and so on. 56 of these names are shared with the Rajagopal 2016 marker set (66).
- **Lower-case/dotted laboratory markers.** `r.ASIS`, `r_thigh1–5`, `r_sh2–4`, `r_calc`, `r_toe`, `r_5meta`, `*_proj`, and others. These presumably belong to the exotendon data collection (Stingel et al. 2023, subject `welk005`); unverified, because the SimTK data were unreachable.

Other findings:

- **Hamner data.** Only 19 names (mostly upper-limb and joint-centre) overlap with the Hamner 2010 model's marker set (`R.Heel`, `R.Toe.Tip`, `R.Midfoot.Lat`, …). That set presumably matches the `nmbl_running` data (Hamner & Delp 2013), so using that dataset would need a marker mapping or the Hamner marker set.
- **Virtual markers.** Joint-centre markers (`*_HJC`, `*_KJC`, `*_AJC`) and `*_proj` markers are virtual or derived. They are not physical experimental markers.
- **No markers on the toes body**, in this or either alternative model. `mtp_angle` is therefore not observable from these marker sets. It would have to be prescribed (e.g. fixed), or derived from added toe markers or shoe markers (D11/D13).
- **Van Hooren collaborator data.** No marker definitions are available in this repository or issue thread, so compatibility **could not be assessed**. No collaborator data was downloaded or used.
- **Force data.** No marker fitting was performed. No GRF, COP or force events were used.

## 8. Alternatives (brief)

| Criterion (Phase 1B) | **Stingel 2026** (candidate) | Rajagopal 2016 (`opensim-models` `d9b05d4`) | Hamner 2010 v2.0 (`opensim-models`); Haralabidis sprint variant |
|---|---|---|---|
| Bodies; segment completeness | 22; full body, bilateral; head in torso | 22; same bodies | 20 (no patella); head in torso |
| Coordinates (independent) | 22 (20); 16 sagittal | 39 (37); adds hip add/rot, subtalar, pelvis_tz, arm add/rot, pro/sup, wrist | 37; similar 3D set, simpler knee (no patella body) |
| Inertia | Subject-scaled, 73.48 kg; toes_l COM not mirrored | Generic 75.337 kg; mirrored | Generic 75.165 kg |
| Foot/toe | talus, calcn, toes; oblique ankle and MTP; subtalar welded | Same frames; subtalar free | Same lineage; subtalar free |
| Markers | 123 (Rajagopal set + lab set); none on toes | 66; none on toes | 83 (Hamner/nmbl_running names); none on toes |
| Scaling/licensing | CC0; no generic file in repo | No license file in the repository; MIT per the researcher (review 6162194960) | As Rajagopal |
| COM/H effort | Same evaluator; fewest coordinates to lock | Same evaluator; 21 extra coordinates to lock or prescribe | Same evaluator; similar locking |
| Path to 3D | Needs the locked 3D coordinates restored (hip, subtalar, pelvis_tz) | Best (native 3D) | Good (native 3D) |

The Haralabidis et al. sprinting model is distributed on SimTK and **could not be inspected** (HTTP 403). Its row reflects only its Hamner lineage, so its suitability is unverified. Conclusion: Stingel is preferred for the 2D phase. Rajagopal 2016 is its generic parent, the natural scaling template, and the 3D upgrade path. Because the joint definitions are identical, switching between them later changes only which coordinates are locked and the scale factors.

## 9. Decisions: approved and still open

**Approved in the PR #44 reviews (spec Section 33):**

- **Model choice.** The Stingel model, with skeleton and inertia only.
- **Sagittal configuration.** 16 sagittal independent coordinates; `pelvis_list`, `pelvis_rotation`, `lumbar_bending` and `lumbar_rotation` held at 0.
- **Joint definitions used as distributed.** No planarization was approved.
- **S1(b), template.** Rajagopal 2016 as the generic template, held in the Stingel configuration (§9.3).
- **S3(i), mass and inertia.** Preserve the template's mass fractions; inertia scales as m·s².
- **S4(ii), tool.** An in-project scaling implementation, verified offline against OpenSim.
- **S5, acceptance checks.** As listed in §9.1.
- **`toes_l`/torso, option (d).** Resolved by the mirror-symmetric template.
- **S6, option (a).** Rajagopal 2016 knee and coordinate ranges used unchanged; frames outside them are flagged, never clamped (review 6161244208).
- **Standardized identifiers.** `data/models/stingel2026/name_mapping.json` (review 6162194960).
- **Template license.** MIT per the researcher; the template is committed (review 6162194960).

**Still open:**

1. **S2, geometric scale factors (BIO-02).** See §9.1.
2. **MTP coordinate (D11/D13).** Prescribe from data (no toe markers exist), fix at a constant, or tie to the shoe forefoot.
3. **Marker set and mapping (D11).** The Van Hooren definitions are needed, and `nmbl_running` needs a mapping.
4. **Foot–shoe registration (D12).** Choose the attachment body or bodies (`calcn` alone, or `calcn` + `toes`), the transform, and the rule for projecting the foot's out-of-plane motion onto the 2D shoe.

### 9.1 Subject-specific scaling: the decisions BIO-02 needs

**Why scaling matters here.** For a given pose, the Section 4–5 quantities depend on the subject's body as follows:

- the total mass m enters `v̇ = F/m − g`;
- `I_eff(θ)` and `h(θ, θ̇)` scale roughly as m·L², with L a segment length;
- segment lengths set where the feet are, and therefore the shoe attachment trajectory and contact timing.

A 5% error in leg length moves the foot by about 4–5 cm at mid-stance and changes `I_eff` by about 10%. Scaling is therefore a first-order input to the predicted GRF, not a cosmetic step.

**What the file gives us.** The distributed model is already scaled to one subject: 73.48 kg, named `-scaled`, with no stature recorded. The repository README says only "They are all scaled to the same subject". The scale factors used are not documented, and the file contains no unscaled version.

Three signs of the earlier scaling are visible in the file:

- the knee and patella spline translations carry `MultiplierFunction` scales of 0.958–1.006;
- the lumbar translation scales are 0.93–1.16;
- the masses differ from the generic Rajagopal 2016 values (total 75.337 kg there).

**Decision S1, generic template.** What is scaled to each new subject?

- **(a) The authors' unscaled generic Stingel model.** It is presumably on SimTK (`exotendon_pred`), which was unreachable from this environment. It keeps any Stingel-specific edits, but whether a generic file exists, what it contains, and its terms of use all need checking.
- **(b) Rajagopal 2016 generic** (`opensim-models` `d9b05d4`), with its 17 coordinates that the Stingel model lacks locked at 0 (hip adduction and rotation, subtalar, `pelvis_tz`, arm adduction and rotation, pro/sup, wrist flexion and deviation), and the 4 approved out-of-plane coordinates also held at 0. It is generic, documented and mirror-symmetric. The ankle, MTP and elbow frames are identical to Stingel's; the rest of the chain should be checked joint by joint before relying on that. Choosing (b) makes the `toes_l` question moot.
- **(c) Re-scale the already-scaled Stingel file.** OpenSim applies scale factors relative to the current dimensions. The result would therefore inherit the unknown original subject's proportions, including mass distribution, `toes_l` and torso COM. Not recommended except for synthetic development.
- **(d) Use the distributed file unscaled.** Suitable for synthetic verification only. It would assign another person's body to real subjects.

I recommend **(b)**, with (a) as a cross-check if SimTK access becomes available.

**Decision S2, geometric scale factors.**

- **(i) Marker-based.** OpenSim ScaleTool-style factors from distances between marker pairs in a static calibration trial, per segment and per axis. This needs a static trial and an approved marker-pair table (it couples to the D11 marker set).
- **(ii) Anthropometric.** Uniform or per-segment factors from measured stature and segment lengths. This needs no mocap, but is less subject-specific.

Either way, no force data may be used (Section 1).

The approved model is 2D, but its foot and knee chain is 3D. Medio-lateral (z) factors therefore still move the foot landmarks and the out-of-plane projection, and they need a rule too. The options are scaling them from marker widths or leaving them at 1.

**Decision S3, mass and inertia scaling.** The total mass is the measured subject mass. The open question is how it is distributed:

- **(i) Preserve the template's mass fractions.** OpenSim's `preserve_mass_distribution`: m_i = m_subject · m_i,template / m_template. Inertias then scale as I_i ∝ m_i · s_i² (OpenSim scales inertia with the mass factor and the squared dimension factors).
- **(ii) Regression-based segment parameters** (for example de Leva 1996 tables from stature and mass). These replace the template values, so the provenance becomes the regression.
- **(iii) Subject-measured or imaging-based segment parameters,** if the collaborators provide any.

I recommend (i) as the baseline, with (ii) as a sensitivity analysis, because it keeps the model's internal consistency. Every option must keep each segment's COM and inertia with its own body, and must keep the total exactly equal to the measured mass. Option (i) also leaves the tiny patella and talus masses tied to the template.

**Decision S4, scaling tool and dependency.**

- **(i) Run OpenSim's ScaleTool.** The `opensim==4.6` PyPI wheel exists only for CPython 3.13, while the project is on 3.11. It would be a substantial new dependency, and it needs approval under CLAUDE.md §3.
- **(ii) Reimplement scaling in the project.** Scale the offsets, marker locations, `MultiplierFunction` scales, COMs, masses and inertias as OpenSim does, then verify against OpenSim outputs that are generated offline and committed (the pattern this PR uses).

I recommend (ii) for the runtime path, with OpenSim used only offline for verification.

**Decision S5, acceptance checks for a scaled model.** Proposed checks:

- the summed mass equals the measured mass;
- every inertia is symmetric positive definite and satisfies the triangle inequality;
- left/right mirror symmetry holds, unless an asymmetry is deliberately allowed;
- static-trial marker residuals are reported;
- the default-pose `I_eff` is compared with anthropometric norms.

None of these uses GRFs.

### 9.2 The `toes_l` centre-of-mass discrepancy

**What the file says.**

- `toes_r.mass_center` = (0.03265, 0.009965, −0.02047) m in the `toes_r` frame.
- `toes_l.mass_center` = (0.03265, 0.009965, **−0.02047**) m in the `toes_l` frame.
- Every other left/right pair, including all inertias and markers, is an exact z-mirror. The `toes` pair should have z = **+**0.02047 on the left.
- Rajagopal 2016, the parent model, has −0.0175 on the right and +0.0175 on the left, correctly mirrored.

In ground at the default pose, the right toe COM lies 2.05 cm **medial** to the MTP-joint origin, and the left toe COM lies 2.05 cm **lateral** to it. The left toe segment's mass is effectively shifted 4.1 cm sideways relative to the mirror image of the right. Nothing else in the file explains this, so it is most likely an edit or scaling artefact. It is not a deliberate asymmetry that we know of.

**How much it matters** (`scripts/bio00_planarity_study.py`, `toes_l_com_mirror_sensitivity` in `planarity_study.json`). Mirroring the value in memory, without changing the file, along the synthetic running stride changes:

- the human COM by ≤ 0.026 mm in x, ≤ 0.015 mm in y and ≤ 0.12 mm in z;
- `I_eff` by ≤ 0.012%;
- `h` by ≤ 0.010 kg m²/s, against |h| up to 7.5 kg m²/s.

The effect on the approved sagittal dynamics is therefore negligible, three to four orders of magnitude below the scaling effects in §9.1. It is not negligible for:

- left/right symmetry checks;
- any future bilateral-symmetry assumption in periodic fitting (Section 7);
- out-of-plane momentum diagnostics;
- the later 3D extension.

**Options.**

- **(a) Keep the file as distributed.** Faithful to the source and to its approved SHA-256. Reported as a known asymmetry, and every symmetry test must allow for it.
- **(b) Correct it by mirroring** (z → +0.02047). This is a deliberate, documented modification, so the "verbatim" provenance would need a patched-file record (patched SHA plus diff). It is still a change to an inertial parameter, which the issue forbade without approval.
- **(c) Ask the authors** whether it is intentional, and keep it per (a) until they answer.
- **(d) Make it moot through S1(b).** Scaling from Rajagopal 2016 gives correctly mirrored toes automatically.

I recommend **(d)** if S1(b) is chosen, and otherwise **(b)** together with (c). The `torso` COM z offset of −2.3 mm (0 in Rajagopal 2016) has the same character: it is also out of plane and would also be resolved by S1(b). It needs the same choice.

### 9.3 The approved template: Rajagopal 2016 in the Stingel configuration

**File.** `opensim-models@d9b05d4`, `Models/Rajagopal/Rajagopal2016.osim`, SHA-256 `3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4`. It has 22 bodies, 39 coordinates (37 independent) and a total mass of 75.337 kg. It is committed verbatim as `data/models/rajagopal2016/Rajagopal2016.osim` (MIT, as stated by the researcher in review 6162194960; the source repository itself has no LICENSE file). `uv run python scripts/bio00_template.py fetch` verifies its SHA-256. Its full inventory, in the approved configuration, is `data/models/rajagopal2016/inventory.json`.

**Configuration.** `STINGEL_CONFIGURATION` in `scripts/bio00_template.py` fixes these coordinates, so that exactly the approved 16 sagittal coordinates remain free:

| Fixed coordinate(s) | Value | Stingel counterpart |
|---|---|---|
| `pelvis_tz` | 0 m | absent |
| `hip_adduction_{r,l}`, `hip_rotation_{r,l}` | 0 | hips are pins about the same z axis |
| `subtalar_angle_{r,l}` | 0 | welded with the same frames |
| `arm_add_{r,l}`, `arm_rot_{r,l}` | 0 | shoulders are pins about the same z axis |
| `pro_sup_{r,l}` | 1.48353 rad | forearm welded at 85° about the ulna y axis |
| `wrist_flex_{r,l}`, `wrist_dev_{r,l}` | 0 | welded with equivalent frames |
| `pelvis_list`, `pelvis_rotation`, `lumbar_bending`, `lumbar_rotation` | 0 | approved out-of-plane hold |

This fixes coordinate values only. The template file is not edited.

**Joint-by-joint equivalence** (`data/models/rajagopal2016/template_equivalence.json`, regenerated and asserted by `tests/unit/test_bio00_template.py`):

- **Tree and coordinates.** The same 22 bodies, the same parent/child tree, and the same 16 independent coordinates as the approved Stingel configuration.
- **Offset frames.** All joint offset-frame orientations are identical, except radioulnar and wrist, where the frames differ by π/2 but compose to equivalent rotations.
- **Body rotations.** Over synthetic sagittal poses, every body's ground rotation matches Stingel to ≤ 2.1e-05°.
- **Forearm exception.** Radius and hand differ by a **4.37° residual**. Stingel's weld rotates 85° about the ulna's y axis, whereas Rajagopal's pro/sup axis is oblique to it. No `pro_sup` value removes the residual (the best fit is 1.48194 rad, with the same residual). This is an orientation difference of the 1.04 kg per side radius + hand, whose COMs lie near the forearm long axis.
- **Translations.** Offsets differ by per-segment, per-axis scale factors, which is the Stingel subject's earlier scaling. Examples: pelvis 1.117/0.931/1.158 (x/y/z), foot 0.944/1.661/1.169.
- **Masses.** Every Stingel mass equals template mass × 0.975351 (= 73.48/75.337) to 1e-16. The Stingel file was itself produced by exactly the approved S3(i) mass scaling.
- **Template quality.** Exactly mirror-symmetric, with torso COM z = 0, which resolves the §9.2 anomalies. All inertias are SPD. In the default pose, the human-only COM is at (−0.0865, 0.9323, 0) m, and `I_eff` = 13.756 kg m².
- **OpenSim agreement.** The evaluator matches OpenSim 4.6 to round-off for the configured template and for the full 39-coordinate model: poses ≤ 1e-12, ω ≤ 1e-11 rad/s, central momentum ≤ 1e-10 kg m²/s, `I_eff`, and foot-marker station kinematics. The full-model check covers the 3-DOF hips and shoulders, pro/sup pins and universal-joint wrists.

**S6, decided: option (a), the template's knee and coordinate ranges unchanged** (review 6161244208). Stingel's knee and patella `SimmSpline`s are Rajagopal 2016's 13 knots plus two more, at 2.27 and 2.443 rad, and its knee range is 0–140° where Rajagopal's is 0–120°.

- **Within 0–120°:** the functions agree to ≤ 5e-6.
- **Beyond 120°:** the template extrapolates linearly. It differs from Stingel by up to 0.0134 rad in knee rotation (rotation2) and 5.3 mm in patella translation.

The Stingel ranges are also wider for hip extension (−60° vs −30°), MTP (−60° vs −30°) and elbow (160° vs 150°).

The options considered were:
- **(a)** Use Rajagopal 2016 unchanged, and flag out-of-range frames. **Chosen.**
- **(b)** Transplant Stingel's two extra knots and ranges into the template. Rejected: an unvalidated merge of two models.
- **(c)** Switch to RajagopalLaiUhlrich2023, which has a native 0–140° polynomial knee. Not adopted. It remains a possible future alternative if the BIO-04/05 out-of-range counts show that frames above 120° are common or influential.

Consequence: prescribed frames outside a template coordinate range are flagged and counted, never clamped or regularized.

## 10. Reproduction and verification

From the repository root (no OpenSim needed):

```bash
uv run pytest tests/unit/test_bio00_opensim_model.py -v     # 20 tests (Stingel)
uv run python scripts/bio00_template.py fetch               # verify the committed template's SHA-256
uv run pytest tests/unit/test_bio00_template.py -v          # 7 tests (template)
uv run python scripts/bio00_template.py compare             # regenerates template_equivalence.json
uv run python scripts/bio00_model_inventory.py --check     # inventory.json is current
uv run python scripts/bio00_planarity_study.py             # Section 5 tables
```

The OpenSim reference is regenerated in a scratch environment that is not in the project lock file:

```bash
uv venv -p 3.13 /tmp/osimenv && uv pip install -p /tmp/osimenv/bin/python opensim==4.6 numpy
/tmp/osimenv/bin/python scripts/bio00_opensim_reference.py            # Stingel
/tmp/osimenv/bin/python scripts/bio00_opensim_reference.py rajagopal  # template
```

Files:

- `data/models/stingel2026/`: the model (verbatim), the CC0 license, `inventory.json`, `name_mapping.json` (approved), `opensim_reference_states.json` and `planarity_study.json`.
- `scripts/bio00_osim_tools.py`: the reader and evaluator.
- `scripts/bio00_model_inventory.py`, `scripts/bio00_planarity_study.py` and `scripts/bio00_opensim_reference.py`.

## 11. Limitations

- The SimTK projects, their data, the data-use terms and the Haralabidis model could not be accessed. Van Hooren marker definitions are unavailable.
- The evaluator supports only the OpenSim features this file uses (`Pin`, `Weld` and `Custom` joints; `Linear`, `Constant`, `SimmSpline` and `Multiplier` functions; linear couplers). It raises on anything else.
- The planarity numbers depend on the synthetic trajectory, which is illustrative and not fitted. They indicate magnitudes and are not validation results.
- The OpenSim cross-check used OpenSim 4.6, not the authors' 4.5.1 build. The file format is 4.5 and was upgraded in memory on load.
- Default-pose values are diagnostics, not a standing posture of the subject.
