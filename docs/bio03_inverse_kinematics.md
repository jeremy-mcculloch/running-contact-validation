# Marker-to-model mapping and inverse kinematics (BIO-03)

**Status:** implementation of issue #30, for review. The researcher approved P1–P3 and the `opensim` dependency (P4) in PR #51, review 6180393804; these are recorded in spec §37. The researcher asked for a runtime comparison of the two IK backends, which is in §8. In review 6206609597 the researcher then adopted least squares as the production (default) backend, also recorded in §37. Still open: the concrete P1 marker table for the dataset, deferred until the data is available. No real data is used.

Code: `src/running_contact_validation/biomechanics/inverse_kinematics.py`; the marker Jacobian and coordinate metadata in `osim_kinematics.py`; the OpenSim backend in `opensim_ik.py`, the only module that imports OpenSim.
Tests: `tests/unit/test_bio03_inverse_kinematics.py`, with the verification fixture `tests/unit/ik_fixtures.py`.
Reference: `scripts/bio03_opensim_ik_reference.py` writes `data/models/rajagopal2016/bio03_opensim_ik_reference.json`; it was generated with OpenSim 4.6 on CPython 3.13 and now also runs in the project environment. Runtime comparison: `scripts/bio03_ik_runtime.py` writes `bio03_ik_runtime.json`.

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

Exact command: `uv run pytest tests/unit/test_bio03_inverse_kinematics.py -v`. It runs 33 tests in about 30 s; the 3 OpenSim-backend tests skip if `opensim` is not installed.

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

Lightweight suite: `uv run pytest tests/unit -q` passes (1173 tests), and `uv run ruff check .` reports no errors.

OpenSim backend (`backend="opensim"`):
- It matches the least-squares backend and the committed reference to ≤ 5e-7 rad, and its weighted cost is never lower.
- Unclamped, it recovers and flags the out-of-range knee.
- Clamped at accuracy 1e-10, OpenSim's assembler fails at the bound. Those frames are reported as `not_converged` and are not retried; at accuracy 1e-7 they converge.
- `inverse_kinematics` itself does not import OpenSim, which is checked in a subprocess.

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

## 7. Approved decisions (spec §37, PR #51 review 6180393804)

- **P1 — Marker set, mapping and weights.**
  - The dataset's own marker protocol, mapped to template model markers by anatomical landmark. Model markers are added where the template lacks one.
  - Weights are **uniform** initially. They may be revisited only with inverse static-trial noise variances, never against GRFs or validation outcomes.
  - The concrete table is deferred until the dataset is available. The fixture used in the tests is not that table.
- **P2 — Coordinate locking.**
  - The 16 sagittal coordinates are free. All others are locked at their §33.1 values.
  - `mtp_angle_r/l` is locked at 0 unless the marker set includes toe-segment markers.
  - Provided as `approved_sagittal_settings(description, toe_segment_markers=False)`, which carries the approval reference.
- **P3 — Bounds.** `coordinate_bounds = "none"`. Out-of-range frames are flagged, never clamped. `"template_ranges"` is for cross-checks only.
- **P4 — OpenSim.**
  - `opensim>=4.6` is a project dependency, and `backend="opensim"` is available.
  - The researcher asked for a runtime comparison (§8).
- **Production backend (review 6206609597).** **Least squares** is the default. OpenSim at accuracy 1e-10 is the cross-check backend.

## 8. Runtime: OpenSim vs least squares

`uv run python scripts/bio03_ik_runtime.py` uses synthetic running-like trials on the template (1 mm iid noise), with 54 fixture markers and 14 free coordinates. Times are wall-clock medians of 3 runs on one process. The machine was a Linux x86_64 cloud container with 4 cores; OpenSim was 4.6 (`4.6-2026-06-22-85aaf64`) on CPython 3.11.18. The raw numbers are in `data/models/rajagopal2016/bio03_ik_runtime.json`, and timings depend on the machine.

| Frames | Bounds | OpenSim accuracy | Core ms/frame, least squares | Core ms/frame, OpenSim | End-to-end s, LS / OpenSim | max \|Δq\| between backends (rad) |
|---|---|---|---|---|---|---|
| 30 | none | 1e-5 (OpenSim default) | 48.6 | 23.4 | 1.73 / 0.98 | 1.4e-2 |
| 30 | none | 1e-10 | 45.4 | 37.9 | 1.73 / 1.50 | 2.3e-7 |
| 200 | none | 1e-5 | 47.5 | 19.6 | 10.79 / 5.20 | 1.5e-2 |
| 200 | none | 1e-10 | 48.8 | 33.8 | 11.43 / 8.41 | 2.3e-7 |
| 30 | template_ranges | 1e-10 | 52.3 | 40.6 | 1.59 / 1.23 | 1.1e-7 |

How the columns are measured:
- **"Core" for OpenSim** is `opensim_ik.solve_frames` alone: model load, `initSystem`, `MarkersReference`, then assemble and track.
- **"Core" for least squares** is its end-to-end time minus the shared post-processing (residuals, Jacobian rank and diagnostics; about 6–8 ms per frame). The post-processing time is estimated as OpenSim end-to-end minus OpenSim core.

Findings:
- **Matched accuracy (1e-10):** OpenSim is about **1.2–1.4× faster** per frame (34–41 ms vs 45–52 ms), and the results are identical to 2e-7 rad.
- **OpenSim's default accuracy (1e-5):** it is about 2.4× faster, but its coordinates differ by up to 0.015 rad. The RMS error against the truth is 0.0045 vs 0.0043 rad (200 frames), and its weighted cost is never lower than the least-squares cost. The default is therefore not adequate for this model and noise level.
- **Scaling:** both backends scale linearly with the number of frames. A 1,000-frame trial takes about 35–50 s with either backend, at 1e-10.
- **Least-squares cost:** this is dominated by Python-level kinematics, about 0.7 ms per marker-position evaluation. It has not been optimized; vectorizing `OsimKinematics` could plausibly reverse the ranking, but that has not been tested.
- **Robustness:** with clamped coordinates at a bound, OpenSim fails at accuracy 1e-10. The least-squares backend has no such failure, and its cold start pre-fits the translations, which OpenSim's does not.

**Recommendation (adopted in review 6206609597):**
- Keep **least squares as the default backend**, with **OpenSim at accuracy 1e-10 as the cross-check** in tests.
- Reason: the speed difference is modest at matched accuracy, the least-squares backend keeps the core tests free of a large binary dependency, and it has no assembly failures at bounds.
- *Alternative:* OpenSim at 1e-10 as the default, if runtime on long trials matters more.
