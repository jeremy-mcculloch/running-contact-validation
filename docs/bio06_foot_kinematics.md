# BIO-06: bilateral two-rigid-body foot kinematics and the two-region sole interface

Issue #33 (parent #26, Phase 1B).

| Part | Location |
| --- | --- |
| Foot kinematics, MTP status, out-of-plane assessment | `src/running_contact_validation/biomechanics/foot_kinematics.py` |
| Three-region sole-boundary interface, reaction transfer | `src/running_contact_validation/dynamics/foot_sole_attachment.py` |
| Proposed registration fit | `src/running_contact_validation/biomechanics/foot_registration.py` |
| Approved D12 Procrustes projection (method) | `src/running_contact_validation/biomechanics/foot_projection.py` |
| Tests | `tests/unit/test_bio06_foot_kinematics.py`, `tests/unit/test_bio06_foot_sole_attachment.py`, `tests/unit/test_bio06_foot_projection.py` |
| Out-of-plane report | `scripts/bio06_out_of_plane_report.py`, which writes `data/models/rajagopal2016/bio06_out_of_plane_report.json` |

**Status.** This work defines interfaces and verifies kinematics. It adds no FE physics, no dynamic-backend extension, no passive MTP law and no numerical registration transform. The 3D-to-2D projection **method** (planar Procrustes) was approved on PR #55 and is implemented (§7.1, spec Section 40), but no landmark coordinates or weights are approved. The design choices it implements are the ones listed in issue #33. The issue says the researcher approved them in the BIO-06 design discussion. Under `CLAUDE.md` §4, issue text alone is not a recorded approval, and no approving comment exists on the issue. So the spec gets a **proposed** Section 39 (§9 below). It becomes part of the model only after the researcher confirms it on the PR.

Units are SI throughout. Every quantity is in the lab frame `L` (= OpenSim ground: `x` forward, `y` up, `z` to the runner's right) unless a frame is named. The planar shoe frame `S` (`X_1` heel-to-toe, `X_2` outsole-to-upper) and the attachment frames follow spec Section 30.

## 1. Body-frame and MTP joint mapping (deliverable 1)

The mapping is read from `data/models/stingel2026/name_mapping.json` (approved, Section 33.1) by `approved_foot_mappings()`. `foot_topology()` checks it against the loaded model.

| Side | Role | Project id | OpenSim body | Parent joint (type) | Coordinate |
| --- | --- | --- | --- | --- | --- |
| r / l | proximal foot | `rearfoot_{r,l}` | `calcn_{r,l}` | `subtalar_{r,l}` (PinJoint, held at 0 by the approved configuration) | `subtalar_angle_{r,l}` fixed |
| r / l | distal foot | `toes_{r,l}` | `toes_{r,l}` | `mtp_{r,l}` (PinJoint, oblique) | `mtp_angle_{r,l}` = `theta.mtp_{r,l}` |

Model-to-project sign: +1. Positive `mtp_angle` moves the toe tip downward relative to the foot, which is clockwise in the sagittal view at the default pose. This is tested on both sides.

The MTP geometry of the Rajagopal 2016 template, as found in the file:

| | right | left |
| --- | --- | --- |
| MTP centre in the `calcn` frame (m) | (0.1788, −0.002, 0.00108) | (0.1788, −0.002, −0.00108) |
| MTP axis in the `calcn` frame | (0.58095, 2.16e-6, −0.81394) | (−0.58095, 2.16e-6, −0.81394) |
| Axis angle from lab `z` at the default pose | 35.52° | 35.52° |

The template is mirror-symmetric to round-off with one exception. The MTP parent-offset X orientation is −3.14159 (π to 5 digits) on **both** sides, so the mirrored axes differ by 2 × 2.65e-6 rad. This is a property of the file. The tests declare a separate 1e-5 tolerance for it and assert that the asymmetry exists, so that it cannot be lost silently.

## 2. Two-rigid-body foot approximation (deliverable 3)

- `calcn` represents the calcaneus, midfoot **and metatarsals** as one rigid body. `toes` represents the phalanges as one rigid body. They are joined by the single existing MTP pin.
- **No independent metatarsal articulation or deformation exists.** This work adds no metatarsal bodies and no extra foot degrees of freedom. `foot_topology()` rejects a model in which `calcn` carries any body other than `toes`, in which `toes` has children, or in which `mtp` is not a one-coordinate PinJoint.
- The `toes` body is not relabelled as a metatarsal segment.

## 3. Kinematics API (deliverable 2)

`bilateral_foot_kinematics(state, topology, mtp_status)` takes a BIO-05 `SegmentKinematicState`. That state is already evaluated with the actual 3D transforms, including the oblique ankle and MTP axes and the global pelvis translation and rotation; nothing is planarized. The function returns `BilateralFootKinematics` with, per side:

- `proximal` and `distal` (`FootBodyKinematics`): `R_LB`, origin `p_LB_m`, `omega_rad_s`, origin velocity `v_origin_m_s`, `J_omega` and `J_origin` (each `(3, n_q)` in the BIO-05 coordinate order), and `point(x_B)`, which gives a body-fixed point's lab position, velocity and point Jacobian `J = J_origin + J_omega × (R x_B)`.
- `mtp` (`MTPChannel`): the angle, rate, status and provenance (§4).
- Relative quantities: `relative_rotation` `R_PD = R_LPᵀ R_LD`, `relative_angular_velocity_P` `R_LPᵀ(ω_D − ω_P)`, `mtp_axis_L` and `mtp_center_L_m`.

The records are model-independent: they hold arrays and coordinate names, not OpenSim objects. Trajectories are evaluated sample by sample from a BIO-04 fit through `SegmentKinematicModel.trajectory_from_fit` and the evaluator, exactly as in BIO-05.

## 4. MTP observability and status (deliverable 4)

- **Status values.** `"estimated"` means the MTP coordinate is free in the approved marker IK, because toe-segment markers exist; its angle and rate then come from the BIO-04 fit. `"unobserved"` means IK held it at 0 as a numerical convention (`fixed_for_IK`, spec Section 37 P2).
- **The status has no default.** `mtp_status_from_ik_settings(IKSettings)` derives it from the IK lock. `bilateral_foot_kinematics` checks consistency: an `"estimated"` MTP must be an input coordinate, and an `"unobserved"` MTP must have zero angle and rate.
- **Downstream guard.** `MTPChannel.prescribed_trajectory()` raises `UnobservedMTPError` when the status is `"unobserved"`. The fixed-for-IK zero therefore cannot be consumed as a physical prescribed toe trajectory, and `is_physical_trajectory` is `False`.
- **Assessment.** `mtp_observability(kin, model_markers, free_coordinates, q)` reports:
  - the mapped markers on `toes`. Since `toes` is a leaf body, these are the only markers the MTP moves;
  - `‖∂x/∂θ_mtp‖`;
  - the fraction of that column that is independent of the other free coordinates' columns.

  The 0.1 threshold for `observable` is a reporting threshold, not an acceptance criterion.
- **Current finding.** The Rajagopal 2016 template marker set has **no marker on `toes_r` or `toes_l`**. `RTOE`/`LTOE` and `RMT5`/`LMT5` are attached to `calcn`. The MTP column is therefore exactly zero and the MTP is unobservable with that marker set (tested). Adding one synthetic marker on `toes_r` makes it observable, with independence > 0.5 (tested).
- **Open decision.** Observability for the intended dataset (Van Hooren) is deferred until its marker definitions are available (Section 37 gate 1). Nothing here uses GRFs, moments, COP or force-derived events to infer MTP motion.

## 5. Static registration protocol (deliverable 5, PROPOSAL)

No numerical transform, attachment coordinate or partition location is stored anywhere in the repository.

1. **Shoe reference frame `S`.** It comes from the measured sole geometry, the same measurement as the FE reference mesh (Section 17.2):
   - `X_1` is the heel-to-toe axis of the measured midsole, with its origin at the heel end of the outsole contour;
   - `X_2` is perpendicular to `X_1` in the sagittal plane, pointing from the outsole to the upper;
   - the medio-lateral `X_3` follows the right-handed convention.
2. **Calibration pose.** A static standing trial on a level plate with the shoe on, with the foot fully loaded and relaxed. The static weighing may provide only body mass (Section 34). No dynamic trial is used.
3. **Landmarks for `calcn` (≥ 4, non-collinear):**
   - posterior calcaneus (`CAL`);
   - first and fifth metatarsal heads (`MT1`, `MT5`);
   - navicular tuberosity;
   - the lateral and medial malleoli, as a check on the ankle axis.

   Their model coordinates come from the scaled model's markers. Their shoe-frame coordinates come from markers on the shoe surface over each landmark (palpated through the upper, or through windows), plus the measured shoe-surface-to-bone offset where it can be measured independently (e.g. by ultrasound or an imaging scan).
4. **Landmarks for `toes` (≥ 3):**
   - the hallux distal phalanx (`HLX`);
   - the second toe tip;
   - the MTP joint centre estimated from the `MT1`/`MT5` heads.

   The calibration MTP angle is measured, or recorded as unknown with an uncertainty. It is never assumed.
5. **Fitting.** For each body, `fit_rigid_registration` fits the weighted rigid transform `T_SB` (Horn/Kabsch closed form with the determinant correction). It reports per-landmark residuals, the RMS residual, the condition number and the first-order covariance `σ² (Jᵀ W J)⁻¹` of `(δrotation, δt)`. That covariance is propagated to any body point with `point_sd_m`. The tests check the covariance against Monte Carlo to 15 %.
6. **Uncertainty.** Report:
   - the marker or digitizer noise `σ`, estimated from repeated static frames;
   - repeatability over ≥ 3 donning and doffing repetitions;
   - the soft-tissue and upper thickness offsets.

   Propagate all three to the partition endpoints `s_a`, `s_b` and to the attachment origins. A registration source that mentions dynamic or force-derived data is refused.
7. **Partition.** The projected MTP location (step 4) together with its uncertainty gives a candidate transition centre on `Γ_u`. The width needs an independent anatomical or shoe-geometry argument (for example, the extent of the metatarsal heads and the shoe flex region). It must not be tuned against GRFs.

## 6. Three-region sole boundary interface (deliverable 6)

### 6.1 Partition

`AttachmentPartition.from_mesh(mesh, upper_nodes, TransitionSpec(s_a, s_b, provenance), X_O,p, X_O,d)`. Here `s = X_1`, the heel-to-toe shoe-frame coordinate of the **registered reference geometry**. The nodes are assigned as follows:

| Region | Rule | Weight `w` |
| --- | --- | --- |
| proximal rigid | `s ≤ s_a` | 0 |
| transition | `s_a < s < s_b` | `w(ξ)`, `ξ = (s − s_a)/(s_b − s_a)` |
| distal rigid | `s ≥ s_b` | 1 |

The checks:
- Every declared upper node lies on the mesh boundary.
- The upper set equals the mesh's `attachment_nodes`, which is the complete upper-facing boundary.
- No upper node is a ground-contact node.
- Each upper node is assigned exactly once.
- Both rigid regions are non-empty.
- The transition has finite width and a provenance; there is **no default** interval.
- A provenance that mentions GRF, COP, force, moment or events is refused.

Only upper nodes are prescribed. Interior foam, plate and outsole nodes stay free, so the sole deforms internally and the outsole contacts the ground independently.

The longitudinal coordinate is `s = X_1`, not arc length along `Γ_u`. This makes `w` a C² function on the whole reference plane, so the blended field is C² in every spatial direction. It is an interface choice, listed in §9 for confirmation.

### 6.2 Displacement blend relative to the common reference geometry

For each body `k ∈ {p, d}`, the planar attachment motion `(r_k, φ_k)` of the attachment frame (origin `X_O,k`; `r_k = X_O,k` and `φ_k = 0` at the registered reference) gives the rigid displacement field at **the same** reference point `X`:

```
u_k(X, t) = r_k(t) + R(φ_k(t)) (X − X_O,k) − X
u(X, t)   = [1 − w(ξ(X_1))] u_p(X, t) + w(ξ(X_1)) u_d(X, t),     x = X + u
w(ξ)      = 6ξ⁵ − 15ξ⁴ + 10ξ³   (candidate quintic smoothstep)
v = (1 − w) v_p + w v_d,     a = (1 − w) a_p + w a_d
```

`v_k` and `a_k` are the FE-09 rigid point kinematics of the same point. The weights do not depend on time.

Properties, each tested:
- At the reference pose `u = 0` (to round-off), so the reference geometry is unchanged.
- Identical rigid motions of the two bodies give exactly that rigid motion.
- Outside the transition, and at its endpoints, `u`, `∇u` and `∇∇u` equal the rigid values exactly.
- The field equals `(1 − w) x_p + w x_d` of the same point. It differs (by > 0.1 mm in the test) from an interpolation of the pose parameters (angle, position, origin), which is **not** used.

### 6.3 Continuity

Analytic derivatives:

```
∇u   = (1 − w) G_p + w G_d + (u_d − u_p) ⊗ w' e_1,        G_k = R(φ_k) − 1
∇∇u  = (G_d − G_p) ⊗ w' e_1 (symmetrized) + (u_d − u_p) ⊗ w'' e_1 ⊗ e_1
```

`w`, `w'` and `w''` are continuous, and `w' = w'' = 0` at `ξ = 0, 1`. So `u`, `∇u` and `∇∇u` join the rigid fields continuously at both endpoints. `w'''` jumps from 0 to ±60/h³, so the blend is C² and not C³. The tests verify:
- the endpoint limits analytically (exact equality at `s_a` and `s_b`);
- numerically, that the differences across each endpoint vanish linearly as ε → 0;
- the gradient and Hessian against finite differences;
- the symmetry of the Hessian.

### 6.4 Phase 3 reaction transfer (virtual work)

With body twists `ξ_k = (v_k, ω_k)`, taken about the current origin `r_k`, the constraint map is `v_j = Σ_k G_jk ξ_k`, where:
- `G_jk = c_jk [1, k × (x_jk − r_k)]`;
- `c_jp = 1 − w_j` and `c_jd = w_j`;
- `x_jk = r_k + R(φ_k)(X_j − X_O,k)`.

This is `constraint_map`. For constraint forces `f_j` (foot-on-shoe), equating virtual power, `Σ_j f_j·v_j = Σ_k Q_k·ξ_k`, gives:

```
Q_k = Σ_j G_jkᵀ f_j :   F_k = Σ_j c_jk f_j,    M_k = Σ_j c_jk (x_jk − r_k) × f_j   (about r_k)
```

The reactions on the foot bodies are `−F_k` and `−M_k`. Because `c_jp + c_jd = 1` and `x_j = c_jp x_jp + c_jd x_jd`, two balances hold exactly:
- `F_p + F_d = Σ f_j`;
- `M_p + r_p × F_p + M_d + r_d × F_d = Σ x_j × f_j`.

These are global action–reaction and moment balance. A transition node's force is split `(1 − w_j) : w_j` and is never assigned entirely to one body. The tests verify the power identity to 1e-13 relative, the two balances to 1e-11, and the split.

The lift of `Q_k` from the planar attachment frames to the 3D anatomical bodies is the transpose of the chosen 3D-to-2D map (§7). It is therefore part of that approval gate.

### 6.5 Minimum extension of the FE-09 contract (not implemented in any backend)

`TwoRegionAttachmentMotion(proximal, distal, partition)` holds two FE-09 `AttachmentMotion` histories on one time grid, with both or neither supplying accelerations. Its `nodal_motion(i)` gives the prescribed upper-node `x`, `v` and `a`.

The backend change needed later:
1. Replace the single rigid attachment Dirichlet data with `nodal_motion(i)` on `Γ_u`. The upper nodes are still prescribed dofs, so the solver structure is unchanged.
2. Report the attachment constraint forces `f_j` per node, as FE-10 already does for the single attachment.
3. Return `generalized_reactions` per body. In the ledger, the attachment work becomes `W_attach = Σ_k ∫ Q_k·ξ_k dt`, which equals the nodal `∫ Σ_j f_j·v_j dt`.
4. Keep ground contact, the ground-wrench reporting and the mass accounting unchanged.

The single-rigid case is recovered with identical motions, or with `w ≡ 0`. This needs separate authorization (FE-10/FE-12 follow-up).

## 7. 3D-to-2D projection (deliverable 7) — option (c) APPROVED (method only)

The OpenSim foot moves out of the sagittal plane under purely sagittal coordinate motion, because the ankle, MTP and (held) subtalar axes are oblique. `uv run python scripts/bio06_out_of_plane_report.py` runs the unscaled template over a synthetic stride (hip 0.25 ± 0.45, knee 0.8 ± 0.6, ankle −0.05 ± 0.3 rad, with phase offsets; the MTP amplitude is 0 or 0.3 rad). It gives:

| Body (right) | max \|Δz\| of points | max tilt | max \|ω_xy\| | max \|v_z\| | candidate spread: angle / position |
| --- | --- | --- | --- | --- | --- |
| calcn | 48.2 mm | 12.9° | 1.26 rad/s | 0.26 m/s | 0.49° / 1.26 mm |
| toes, MTP 0 | 53.9 mm | 12.9° | 1.26 rad/s | 0.29 m/s | 0.67° / 0.92 mm |
| toes, MTP ±0.3 rad | 53.3 mm | 16.1° | 1.63 rad/s | 0.29 m/s | 3.44° / 0.95 mm |

The left side is mirror-equivalent, with spreads of 0.26–1.87°. The JSON report also gives each candidate's planar rate against `ω_z`; with the MTP moving, the toes' rates differ by up to 0.5 rad/s. The magnitudes depend on the motion: BIO-00 reported 21–40 mm for its synthetic motion. The tilt is measured from the first sample, and Δz is for the illustrative points (the calcn markers RCAL/RTOE/RMT5, and three toes points).

Candidate reductions (all implemented in `planar_projection_candidates` for assessment only; none is used in production):

- **(a) Axis projection.** The planar angle is that of the x–y projection of the body-fixed axis that is lab `x` at the reference. The position is the x–y projection of a declared body point. It is simple and exact for planar motion, but the angle depends on which axis is chosen, and the rate is not `ω_z`.
- **(b) z-first Euler angle.** `R_rel = Rz(φ) Rx Ry`, which fixes an angle decomposition. It differs from (a) by the choice of convention, by up to the spreads above.
- **(c) Planar Procrustes.** The least-squares planar rigid motion of the projected attachment-region landmarks. It uses the region geometry and is sensitive to the landmark choice.
- **(d) Constrained sagittal foot (not implemented).** Planarize the ankle, MTP and subtalar axes into the sagittal plane. This **changes the approved model** (Section 33 approved no planarization) and is listed only for completeness.
- **(e) Out-of-plane-aware shoe (later).** A 2.5D or 3D sole that accepts the full attachment motion. It removes the projection, but it is a fidelity extension.

**Decision (approved).** Option (c), planar Procrustes of the attachment-region landmarks, was approved on PR #55 in comments 7611634013 and 7611635742 (spec Section 40). The approval covers the projection **method only**. These remain unapproved:
- the landmark coordinates and weights, until registration measurements justify them;
- the foot-to-shoe transforms;
- the transition width and location;
- the registration protocol as a whole;
- the passive MTP law.

### 7.1 Implementation of the approved projection

The implementation is `biomechanics/foot_projection.py`, verified by `tests/unit/test_bio06_foot_projection.py`.

- **Mapping.** For body `k`, the inputs are:
  - landmarks `x_B,i`, with registered shoe-frame references `A_i = (X_1, X_2)_i` and `X_3,i`;
  - weights `w_i`;
  - the sagittal projections `b_i = P(p + R_LB x_B,i)` of the full 3D OpenSim positions.

  The pose is `φ = atan2(S, C)` and `r = b̄ + R(φ)(X_O − Ā)`, where `C = Σ w d·(b − b̄)`, `S = Σ w d × (b − b̄)` and `d = A − Ā`. The anatomical model is not planarized: the full 3D kinematics, with the oblique axes, feed `b_i`.
- **Rates and Jacobians.** These are analytic and come from the same map:
  - `φ̇ = Σ w_i g_i · ḃ_i`, with `g_i = [C (k × d_i) − S d_i]/(C² + S²)`;
  - `ṙ = b̄̇ + φ̇ k × R(φ)(X_O − Ā)`;
  - `J_φ = Σ w g_iᵀ P J_i` and `J_r = Σ (w/W) P J_i + (k × R(φ)(X_O − Ā)) J_φ`.

  `ω_z` is never substituted for `φ̇`. On the synthetic stride the two differ by up to 0.5 rad/s for `toes`.
- **Per-sample residuals** (`PlanarAttachmentPose`):
  - the in-plane misfit per landmark, its weighted RMS and its maximum;
  - the out-of-plane `z − X_3` per landmark;
  - the dropped `ω_x` and `ω_y`;
  - a conditioning number `√(C² + S²) / Σ w |d|²`, which is 1 with no misfit and near 0 when the rotation is ill-determined.
- **No default landmark set.** A `LandmarkSet` requires a body, names, body and shoe-frame coordinates, positive weights, an anatomical justification and a provenance. A provenance that mentions dynamic, force, COP, moment, event or validation data is refused. `landmark_set_from_registration` builds the reference from a static registration fit.
- **Sensitivity.** `projection_sensitivity` reports the change in angle and position for:
  - each leave-one-out subset;
  - each weight scaled by `1 ± p`.

  The report script computes this along the stride.
- **FE-09 output.** `attachment_motion(times, poses)` gives an FE-09 `AttachmentMotion` (sampled policy, no accelerations). The projected history passes `check_kinematic_consistency`.

### 7.2 Landmark set and weights (proposal; coordinates deferred)

| Body | Proposed landmarks (anatomical justification) |
| --- | --- |
| `calcn` (rearfoot + metatarsals) | Posterior calcaneus, first and fifth metatarsal heads, navicular tuberosity. These span the full length of the rigid body from heel to the metatarsal heads, so the longitudinal (`X_1`) spread is about 0.2 m. |
| `toes` (phalanges) | Hallux distal tip, second toe tip, fifth toe tip, and the base of the proximal phalanx of the hallux. The last gives longitudinal spread from the MTP region. |

- **Weights.** Uniform, initially. This is consistent with the project's IK and fit precedent (Sections 37 P1 and 38 Q4). Weights may later be inverse landmark-noise variances, taken from the registration repeatability (§5). Weights must not be tuned against GRFs or validation outcomes.
- **Geometric criterion** (proposed reporting threshold, not approved): the landmark set needs sagittal-plane spread that survives the out-of-plane tilt. The report makes the reason concrete. With the illustrative `toes` set (two points about 6 cm apart medio-laterally but only 1 cm apart longitudinally, plus one more point), the full-set conditioning stays ≥ 0.91. Leaving out the third point, however, changes the angle by 168–216°: the remaining pair's projected order flips under about 12–16° of tilt. The `calcn` set's leave-one-out change is at most 6.5°, and a ±20 % weight change moves the angle by ≤ 0.09° (`calcn`) and ≤ 0.99° (`toes`). The proposed rule is that every leave-one-out subset keeps conditioning ≥ 0.5 over the whole trial. In practice that means at least three landmarks with longitudinal spread much larger than their medio-laterally induced projected displacement.

## 8. Phase 3 passive MTP handoff (deliverable 8)

The future coupled solver needs, per side:

- **Prescribed or observable case** (`status = "estimated"`): `θ_MTP(t)` and `θ̇_MTP(t)` from the BIO-04 fit, through `MTPChannel.prescribed_trajectory()`.
- **Unobserved case** (`status = "unobserved"`): `θ_MTP` and `θ̇_MTP` become dynamic unknowns, i.e. extra generalized coordinates of the coupled system. The fixed-for-IK zero is only an IK convention and cannot be prescribed (the guard of §4).
- **Torque pair.** A generalized MTP torque `M_MTP` acts as `+M_MTP â` on `toes` and `−M_MTP â` on `calcn`, about the MTP axis `â` (`mtp_axis_L`). The pair is equal and opposite, so it has no net effect on the body's total linear or angular momentum about any point, apart from the internal work.
- **Candidate passive form (not selected):** `M_MTP = −dU_MTP/dθ − c_MTP θ̇`, with recoverable energy `U_MTP(θ)` and dissipated power `c_MTP θ̇² ≥ 0` (requires `c_MTP ≥ 0`). The potential, stiffness, damping and parameter values are Phase 3 decisions, to be informed by independent evidence.
- **Separation.** Shoe bending resistance comes only from the FE sole (foam plus plate). The anatomical MTP stiffness and damping must not include it; in particular, no shoe flex stiffness may be identified into `U_MTP`. The energy ledger reports `U_MTP` and the MTP dissipation separately from the FE stored energy and the viscous dissipation.

No MTP torque law, parameter or energy term is implemented here.

## 9. Decisions requiring researcher approval

1. **Record the issue #33 design choices as approved (proposed spec Section 39).** These are:
   - the two-rigid-body foot;
   - the two-region rigid attachment with a smooth transition, which **replaces** the single rigid foot–shoe attachment of Sections 6 and 30 once the backend implements it;
   - the reference-geometry displacement blend with the quintic smoothstep;
   - the virtual-work reaction transfer;
   - the MTP fallback (`fixed_for_IK`, then a dynamic coordinate in Phase 3).

   Also confirm `s = X_1` as the longitudinal coordinate (§6.1).
2. **3D-to-2D projection (D12):** option (c) approved (spec Section 40). Still open: the landmark coordinates and weights (§7.2 proposes a set and a geometric criterion).
3. **Registration protocol (§5):** adopt it, or amend the landmark list and uncertainty method.
4. **Still deferred:**
   - the numerical transforms and `s_a`, `s_b` (measurements);
   - MTP observability (the dataset markers);
   - the passive MTP law (Phase 3).

## 10. Verification

All data are synthetic. Declared tolerances: round-off 1e-12, finite differences 1e-7 relative, mirror symmetry 1e-12, and the documented MTP file asymmetry 1e-5.

| Acceptance criterion (issue #33) | Test |
| --- | --- |
| Synthetic articulated poses and velocities | `test_synthetic_poses_match_independent_forward_model`, `test_synthetic_velocities_match_finite_differences_of_independent_model` |
| MTP changes the distal pose; zero angle/rate gives the rigid limit | `test_mtp_rotation_moves_distal_relative_to_proximal_and_zero_recovers_rigid_limit` |
| Left/right symmetry, signs, frames | `test_left_right_mirror_symmetry_and_mtp_sign_convention`, `test_template_topology_two_rigid_bodies_oblique_mtp_and_mirror_symmetry`, `test_approved_mapping_is_calcn_proximal_and_toes_distal` |
| Point Jacobians vs finite differences | `test_point_jacobian_velocities_agree_with_finite_differences[synthetic,template]` |
| Rigid global translation and rotation | `test_rigid_global_translation_and_rotation_transform_outputs_consistently` |
| Unobserved MTP flagged and not consumable | `test_mtp_status_from_ik_settings_and_unobserved_cannot_be_prescribed` |
| MTP observability from markers only | `test_template_marker_set_leaves_mtp_unobservable_and_toe_marker_makes_it_observable` |
| No force data | `test_prediction_side_modules_do_not_import_validation_force_data`; provenance and registration-source refusal tests |
| Exact single coverage; no contact overlap | `test_upper_boundary_covered_exactly_once_and_disjoint_from_contact`, `test_partition_rejects_invalid_assignments` |
| Reference-geometry blend, not pose interpolation | `test_blend_is_of_displacements_at_the_same_reference_point_not_of_pose_parameters` |
| C² continuity at both endpoints | `test_quintic_smoothstep_values_derivatives_and_endpoint_conditions`, `test_displacement_and_first_two_derivatives_are_continuous_at_both_endpoints` |
| Endpoint reduction; reference geometry unchanged | `test_blend_reduces_to_rigid_prescriptions_outside_and_at_endpoints`, `test_reference_pose_leaves_geometry_unchanged_and_common_motion_is_rigid` |
| Sole deformable; outsole free | `test_upper_boundary_covered_exactly_once_and_disjoint_from_contact` (only upper nodes constrained) |
| Virtual-work reactions and balance | `test_constraint_map_virtual_work_and_global_force_moment_balance` |
| Contract extension | `test_two_region_motion_contract_extension` |
| Rates and accelerations | `test_nodal_velocity_and_acceleration_match_time_derivatives` |
| Registration fit and uncertainty | `test_registration_fit_recovers_known_transform_and_reports_uncertainty` |
| Projection quantified | `test_out_of_plane_motion_is_quantified_and_projection_candidates_agree_only_when_planar`, plus the report in §7 |
| D12 Procrustes: exact for planar motion, independent of landmarks and weights | `test_reference_pose_maps_to_attachment_origin`, `test_planar_motion_is_exact_and_independent_of_landmark_selection_and_weights` |
| D12: least-squares optimality | `test_projection_minimizes_the_weighted_procrustes_objective` (independent bounded scalar minimization) |
| D12: analytic rates and Jacobians from the same map | `test_analytic_rates_and_jacobians_match_finite_differences_of_the_projection` (both sides, both bodies, three samples; Jacobian columns for hip, ankle, MTP and pelvis tilt) |
| D12: `ω_z` not substituted; per-sample residuals | `test_projected_rate_is_not_the_3d_sagittal_angular_velocity`, `test_projected_history_is_a_consistent_fe09_attachment_motion` |
| D12: landmark and weight sensitivity | `test_sensitivity_to_landmark_selection_and_weighting_is_reported_and_continuous` (linear response, invariance to weight scale and order) |
| D12: no default landmarks; no force-derived sources | `test_landmark_set_requires_justification_provenance_and_rejects_force_sources`, `test_projection_module_reads_no_validation_force_data` |

```bash
uv run pytest tests/unit/test_bio06_foot_kinematics.py tests/unit/test_bio06_foot_sole_attachment.py tests/unit/test_bio06_foot_projection.py -q   # 38 passed
uv run python scripts/bio06_out_of_plane_report.py
uv run ruff check .
```

## 11. Limitations

- The model does not resolve plantar pressure, plantar soft-tissue compression, upper or insole deformation, foot-in-shoe slip or separation, attachment compliance, or independent metatarsal bending. The attachment is an idealized kinematic boundary condition.
- The interface is planar. The 3D anatomical poses are reduced by the approved Procrustes map (§7.1), but no approved landmark set exists yet. Projected accelerations are not provided; the sampled policy does not need them.
- No backend consumes the two-region motion yet (§6.5).
- Everything is verified on synthetic models, the unscaled template and synthetic motion only; no real trial has been used.
