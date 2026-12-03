# Marker-to-model mapping and inverse kinematics (BIO-03)

**Status:** implementation of issue #30, for review. The solver, mapping interface and diagnostics are implemented and verified on synthetic data. The scientific IK settings (marker set and anatomical mapping, marker weights, coordinate locking, coordinate bounds) are **not approved**. They have no defaults and must be supplied explicitly; the approval requests are in §7. No real data is used.

Code: `src/running_contact_validation/biomechanics/inverse_kinematics.py`, plus the marker Jacobian and coordinate metadata in `osim_kinematics.py`.
Tests: `tests/unit/test_bio03_inverse_kinematics.py`, with the verification fixture `tests/unit/ik_fixtures.py`.
Reference: `scripts/bio03_opensim_ik_reference.py` (offline, needs OpenSim 4.6) writes `data/models/rajagopal2016/bio03_opensim_ik_reference.json`.

## 1. Scope

| In scope | Not in scope (gated or later issues) |
|---|---|
| A mapping from experimental marker labels to model markers, with each marker's anatomical landmark, weight and provenance (`MarkerMapping`) | The D11 marker set and weights for the intended datasets (§7, P1) |
| Per-frame marker-only IK on the template or a BIO-02 scaled model (`ScaledModel.osim_xml`), over the whole trial or a frame window (for example a static window) | ScaleTool-style marker placement (moving model markers to the static pose): not requested; it would be a separate decision |
| Generalized coordinates, per-marker per-frame residuals, solver status, Jacobian rank and condition, and coordinate-range diagnostics | Smoothing, differentiation and periodic fitting (BIO-04); out-of-range counts over full gait trials (BIO-04/05) |
| Bit-for-bit independence from force channels in the source file | Coordinate tasks (OpenSim `IKCoordinateTask`): not implemented, because no prior coordinate data is approved |

## 2. Problem solved

At every frame `k`, independently:

```
q_k = argmin_q  Σ_{i present at k}  w_i ‖ x_i(q) − y_ik ‖²
      subject to  q_j = c_j  for each locked coordinate j
                  lo_j ≤ q_j ≤ hi_j  only if coordinate_bounds = "template_ranges"
```

- `y_ik`: the experimental marker position in the project lab frame `L` (x forward, y up, z right; spec §3 and §27), in metres. `L` is the model ground frame `O` (`name_mapping.json`). The trial is re-expressed from its declared source frame with `MarkerTrial.in_project_frame()`, which is an exact signed permutation. The trial must already be in SI units: `require_si()` raises otherwise, and nothing is converted silently.
- `x_i(q)`: the mapped model marker in ground. Coupled coordinates (`knee_angle_*_beta`) are evaluated from the file's couplers and never prescribed.
- `w_i > 0`: the marker weight. This is the marker objective of OpenSim's `InverseKinematicsSolver` (the solver behind the IK tool), with locked coordinates. With `"template_ranges"` the bounds are what OpenSim applies to `clamped` coordinates (all Rajagopal coordinates are clamped).
- **Units:** rotational coordinates are in rad and translational ones in m. `IKResult.coordinate_units` gives each unit, and `project_ids` gives the approved identifiers (for example `pelvis_tilt` → `root.phi`, model-to-project sign +1).

**Inputs are marker positions only.** The input type is `MarkerTrial` (BIO-01), which has no field for GRF, moment, COP or events. Force channels in a C3D or `LabExport` never reach it. No setting, weight or initial guess is derived from force data.

### Numerical method (routine engineering; listed for review)

- **Minimizer:** SciPy trust-region-reflective least squares (`method="trf"`), with `ftol = xtol = gtol = 1e-12` and `max_nfev = 200`.
- **Jacobian:** exact chain rule over the joint tree (`OsimKinematics.marker_jacobian`). Only each joint's own mobilizer transform, which includes the `SimmSpline` knee translations and couplers, is differenced centrally, with step 1e-6. The Jacobian agrees with a full finite difference to 2e-9.
- **Warm start:** each frame starts from the previous converged frame. A cold-started frame (the first frame, or one after a failed frame) starts from `initial_coordinates`, or else from the model defaults. It first fits the free translations alone, so that a distant lab origin does not push the rotations into a 2π-equivalent minimum. This changes only the starting point, never the objective.
- **Frame status:**
  - `converged`: solver success and a full-rank weighted Jacobian.
  - `underdetermined`: rank < number of free coordinates, using singular values below `1e-9·s_max`. This is typically segment dropout.
  - `not_converged`
  - `no_markers`: the free coordinates are NaN.

  Only `converged` frames are `valid`. **Failed frames are flagged, never regularized, filled or interpolated.** Their results stay in the arrays for inspection.

## 3. Outputs (`IKResult`)

| Field | Content |
|---|---|
| `coordinates` `(n_frames, 37)` | Every independent coordinate, free and locked, in joint-tree order (rad or m) |
| `residuals_m` `(n_frames, n_markers, 3)` | Model minus experimental position in `L` (m), in mapping order. NaN where a sample is missing. |
| `status`, `iterations`, `jacobian_rank`, `jacobian_condition`, `weighted_cost_m2` | Per frame |
| `coordinate_diagnostics` | For each free coordinate, over the valid frames: range, `clamped` flag in the file, frames below or above the range, frames at a bound (within 1e-9), min and max |
| `absent_markers`, `unused_trial_markers` | Mapped markers missing from the trial, and trial markers not in the mapping (left untouched) |
| `report()` | JSON-ready. Includes the trial and model SHA-256, the mapping and settings with their approval references, `scientific_settings_approved`, `force_data_used: false`, and per-marker and per-frame RMS and max errors. |

The raw input is preserved. The trial is frozen and its content hash is recorded and unchanged, and the result arrays are read-only.

## 4. Verification (all data synthetic)

Exact command: `uv run pytest tests/unit/test_bio03_inverse_kinematics.py -v`. It runs 27 tests in about 20 s.

Declared tolerance for **recovery of a known configuration** (noise-free markers): `|Δq| ≤ 1e-9` (rad or m) and marker residual `≤ 1e-10 m`.

| Check | Result |
|---|---|
| Jacobian vs. full central difference, on the template and on a scaled model | ≤ 2e-9 |
| Noise-free recovery: 8 running-like poses on the template, 6 on a BIO-02 non-uniformly scaled model (bounded), and a static frame window | ≤ 1e-9; observed ~3e-13 rad |
| **OpenSim 4.6** `InverseKinematicsSolver` (accuracy 1e-10, clamped ranges): template with 1 mm noise and 6 dropout samples (30 frames); scaled model with 1 mm noise (15 frames); both bound modes | Coordinates ≤ 5e-7 (observed 1.2e-7 rad); marker errors ≤ 5e-8 m (observed 1.5e-8 m); our weighted cost never exceeds OpenSim's |
| Knee beyond its range (2.15–2.25 rad > 2.0944) | `"none"`: recovered exactly and flagged above range in every frame. `"template_ranges"`: at the bound in every frame and flagged, with residuals > 1 mm reported. Matches OpenSim (accuracy 1e-7) to 2e-4 rad, with a cost ≤ OpenSim's. |
| Rigid transformations | A lab translation (12.3 m, −0.4 m) shifts only `pelvis_tx/ty`. A rotation of 0.3 rad about lab z, about an arbitrary point, adds exactly 0.3 to `pelvis_tilt`, transforms the pelvis origin, and leaves all joint angles unchanged. Three source-frame declarations (Z-up, runner towards −X, …) give **bit-identical** results. |
| Sign conventions (sagittal view from the right, CCW positive) | `+root.phi` raises the ASIS. `+hip_flexion` moves the knee forward. `+knee_angle` moves the heel back. `+ankle_angle` raises the toe. |
| Units | A trial in mm is rejected. The explicit `in_units("m")` conversion is recovered to 1e-9. |
| **Force channels** | A `LabExport` with force and COP points plus analog channels, and a C3D file (ezc3d) with a `FORCES` point and analog data, each give bit-identical coordinates and residuals to the same markers without force channels |

### Dropout and noise behaviour (documented)

| Case | Behaviour |
|---|---|
| A single marker missing | The marker is skipped in that frame and the frame still converges (exact recovery). Its residual is NaN and the missing frames are counted per marker. |
| Every marker of a segment missing (RCAL, RMT5, RTOE) | `ankle_angle_r` is not determined, so the rank drops by 1. The frame is `underdetermined` and invalid, its values are not filled, and the next frame is cold-started and recovers exactly. |
| No markers | `no_markers`: the free coordinates are NaN. |
| A mapped marker absent from the trial / extra trial markers | Listed in `absent_markers` / `unused_trial_markers` |
| A 2π-equivalent start | Converges to the same marker positions and is flagged outside the range, not wrapped silently |
| iid isotropic noise σ, uniform weights | `Σ‖r‖² / (σ²(3n − p)) = 1` within 4 standard errors. At σ = 0.2 mm the coordinate error is linear in σ. |

Sensitivity with the fixture settings, from 1 mm iid noise over 40 frames (RMS coordinate error): pelvis translation 0.5 mm; `pelvis_tilt` 0.0045 rad; `lumbar_extension`, `hip_flexion` and `ankle_angle` 0.005–0.0065 rad; `knee_angle` 0.003 rad; `arm_flex` 0.002 rad; `elbow_flex` 0.004 rad. Pelvis tilt, lumbar extension and hip flexion are correlated. This informs P1–P2 and BIO-04 filtering. It is not a tuning target.

Lightweight suite: `uv run pytest tests/unit -q` passes (1167 tests), and `uv run ruff check .` reports no errors. OpenSim is not needed for these tests.

## 5. Reproducing the OpenSim reference

```bash
uv venv -p 3.13 /tmp/osimenv
uv pip install -p /tmp/osimenv/bin/python opensim==4.6 numpy scipy
/tmp/osimenv/bin/python scripts/bio03_opensim_ik_reference.py
```

The output is deterministic (seed 20261230), and the JSON regenerates byte-identically. OpenSim reports an error of 0.0 for a missing marker, where this implementation reports NaN; the test checks this explicitly. With a coordinate held at its bound, OpenSim's assembler cannot reach accuracy 1e-10, so that case uses 1e-7, which is recorded per case.

## 6. Known limitations

- The fixture (`ik_fixtures.py`) uses the template's surface markers with the template's own names, weight 10 on the pelvis and 1 elsewhere, and `mtp_angle` locked at 0. It is a verification fixture, not a proposal.
- The template has no toe-segment marker, so `mtp_angle` is unobservable from the template marker set. If it is left free, every frame is `underdetermined` (Section 33.1 gate 3).
- The solver is local. Each frame is solved from the previous solution, so a poor first-frame start can reach another local minimum. Such frames show up in the residuals and range diagnostics, but nothing detects them automatically beyond that.
- About 15 ms per Jacobian evaluation and about 40 ms per frame with 14 free coordinates and 54 markers. This is adequate for trials of hundreds of frames, not for very long recordings.
- No real or participant data has been processed. A small real marker-only example needs approval of the source and data handling (issue #30).
- Soft-tissue artefact is not modelled (spec §11 assumption).

## 7. Approval requests (not implemented as defaults)

Recommendations only. Nothing below is treated as approved until the researcher approves it explicitly (CLAUDE.md §3–4).

- **P1 — Marker set, mapping and weights (D11; Section 36 gate 1).** These need the intended dataset's marker protocol.
  - *Options:* (a) the dataset's own protocol, mapped to Rajagopal markers by anatomical landmark, adding model markers where the template lacks one; (b) restrict to template markers with a direct anatomical counterpart.
  - *Weights:* (i) uniform, (ii) higher on pelvis and bony landmarks, (iii) inverse marker-noise variance from static trials.
  - *Recommendation:* (a) with (i) uniform weights initially, revisiting (iii) only from static-trial noise. Never tune against GRF or validation outcomes. Deferred until the dataset is available, as the researcher already decided for the pair table (review 6179582349).
- **P2 — Coordinate locking.**
  - *Recommendation:* free exactly the 16 approved sagittal coordinates of spec §33, and lock all others at the §33.1 configuration values. `mtp_angle_r/l` is locked at 0 unless the marker set includes a toe-segment marker. This is tied to the open MTP gate (§33.1 gate 3).
  - *Alternative:* solve all 3D coordinates and then project, which contradicts the approved sagittal configuration.
- **P3 — Coordinate bounds.**
  - *Options:* `"none"` (flag out-of-range frames) or `"template_ranges"` (OpenSim's behaviour for clamped coordinates).
  - *Recommendation:* `"none"`, because spec §33.1 S6(a) says frames outside the template ranges are "flagged and counted, never clamped". Bounding would hide such frames and replace them with a marker misfit (verified above). `"template_ranges"` is kept for OpenSim cross-checks.
- **P4 — Solver method.**
  - *Recommendation:* confirm the in-project least-squares reimplementation, verified against OpenSim 4.6, as the IK tool. This follows the S4(ii) pattern: OpenSim offline only, and not a runtime dependency.
  - *Alternative:* run OpenSim's IK tool at runtime, which needs approval of an `opensim` dependency (a CPython 3.13 wheel only; the project is on 3.11).
