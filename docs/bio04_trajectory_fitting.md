# Joint-trajectory smoothing, differentiation and periodic stride fitting (BIO-04)

Issue #31 (parent #26). Code: `src/running_contact_validation/biomechanics/trajectory_fitting.py`. Tests: `tests/unit/test_bio04_trajectory_fitting.py`. Benchmark: `scripts/bio04_trajectory_fit_study.py`. Approved decisions: spec §38.

**Status: D13 Q1–Q6 approved; Q7 open.** The researcher approved the recommendations Q1–Q6 of §7 in PR #52, review 6208631807. They are recorded in spec §38 and implemented as the approved configuration (§7.1). Q7 (which strides are prescribed) remains open (§7, Q7).

Every scientific choice is still an explicit input with a provenance description and an optional approval reference. Reports state `scientific_settings_approved: true` only when both the stride and the settings carry an approval reference, which is the case for `approved_strides` and `fit_strides_approved`. The general candidate API stays available for sensitivity studies.

## 1. Scope

The module converts the per-frame BIO-03 IK coordinate histories (`IKResult`) into smooth periodic joint-angle histories θ(t) and analytically consistent velocities θ̇(t). These are the prescribed kinematics of spec §4. Spec §7 also requires the trajectory to be periodic and sufficiently differentiable, with smoothing distortion reported.

- **Inputs.** Coordinate histories only (rad or m, lab frame `L` of §3/§27, from BIO-03), a stride window and fit settings. No function takes a GRF, moment, COP or force-event input (spec §1).
- **Excluded.** Segment kinematics, COM, `I_eff` and `h` (BIO-05), and foot–shoe registration (BIO-06/D12).

## 2. Mathematical model

### Stride and phase

- A stride is the closed window `[t0, t0 + T]` between consecutive occurrences of one kinematic event on a reference side (`StrideWindow`). The phase is `τ = (t − t0)/T`.
- `event_source` must be one of `coordinate_extremum`, `marker_kinematic`, `manual_kinematic` or `synthetic`.
- An event source or definition whose label looks force-, COP-, plate- or threshold-derived raises `ProhibitedEventSourceError`.
- `contralateral_phase` records where the same event occurs on the other side. It is used only for reporting; it is never imposed.
- `coordinate_extremum_events` is one **candidate** detector. An event is a local extremum of a raw IK coordinate that dominates every valid sample within ±`min_separation_s`. Samples closer than `min_separation_s` to either end of the record are never events, because their dominance cannot be verified. The time is refined by the parabola through three possibly irregular samples or, with `refine_half_width_s`, by the vertex of the least-squares quadratic over all valid samples within that half-width. `strides_from_events` builds consecutive strides and contralateral phases from those events.

### Representation

```
q(t) = p(τ mod 1) + b · (t − t0 − T/2)
```

- `p` is periodic in τ with period 1.
- `b` (unit/s) is a secular rate. It is non-zero only for coordinates declared `linear_drift_coordinates`, e.g. overground `pelvis_tx`, for which `x(T) − x(0) = V T` (§7).
- `b` is fitted and reported. It is never imposed from a measured speed.

Candidate periodic families:

| family | basis | continuity everywhere, incl. stride boundary |
|---|---|---|
| `fourier` | `1, cos 2πkτ, sin 2πkτ`, k = 1..N | C^∞ |
| `periodic_spline` | uniform periodic B-splines of degree d on n intervals | C^(d−1); the d-th derivative jumps |

### Estimator

Penalized weighted least squares over the valid samples in the window:

```
J(c) = Σ_i w_i (q(t_i) − y_i)² / Σ_i w_i  +  λ ∫_0^1 (d^m p/dτ^m)² dτ
```

- λ ≥ 0 is dimensionless. With λ = 0 the truncation (N or n) is the only smoothing.
- The penalty Gram matrix is exact: diagonal `(2πk)^(2m)/2` for Fourier, and Gauss–Legendre with d+1 points per interval for splines.
- The problem is solved as an augmented least-squares system with a rank check.

### How each stride is made periodic (and what is not guaranteed)

Periodicity is a property of the **fitted representation**, by construction. It is not a property of the data, and it is not obtained by post-processing.

1. **The basis is periodic.** Each fitted coordinate is `q(t) = p(τ mod 1) + b (t − t0 − T/2)` with `τ = (t − t0)/T`.
   - Every basis function of `p` has period 1 in τ: the Fourier terms `cos 2πkτ` and `sin 2πkτ`, or the periodic B-splines.
   - The B-splines are wrapped: basis j is the cardinal B-spline evaluated at `(τ n − j) mod n` (`_spline_basis`). The splines that straddle τ = 0 continue on the other side of τ = 1.
   - Any coefficient vector therefore gives `p(τ + 1) = p(τ)` exactly, with all derivatives. No constraint, endpoint matching or tapering is needed.
2. **Smoothness at the join is part of the function.** The wrapped quintic B-splines make `p` C⁴ everywhere, including at τ = 0 ≡ 1. The stride boundary is an ordinary interior point of a closed loop. Angle, velocity, acceleration and the 3rd and 4th derivatives match at `t0` and `t0 + T`.
3. **Drift is the only allowed non-periodicity.** For `pelvis_tx` (approved Q5), `q(t0 + T) − q(t0) = b T` exactly, while its velocity and higher derivatives are periodic. Every other coordinate has no drift term.
4. **It is verified, not assumed.**
   - `boundary_continuity` evaluates exact one-sided limits at both ends. The end side uses the polynomial piece that ends at τ = 1, not a finite offset.
   - The tests require jumps ≤ 1e-9 · T^(−r) for derivative orders r = 0..4, and a measurably non-zero jump at r = 5, so the declared order is exact.
   - The test of the periodic extension checks `q(t + T) − q(t)` = drift across the boundary.
   - These jumps are in every report (`boundary_jumps`).
5. **One complete stride needs no left/right mapping.** Over one complete stride, each leg goes through exactly one full cycle, so every coordinate, left and right alike, is T-periodic on its own. The foot-exchange mapping (`q_r(t + T/2) ↔ q_l(t)`) would be needed only for half-stride (single-step) fits, which are not used. That mapping is reported by `bilateral_asymmetry`, not imposed.

**What is not guaranteed, and how it is handled:**
- **The measured stride is never exactly periodic.** The ends differ (stride-to-stride variability, drift in the pose, a slightly wrong T). The least-squares fit absorbs the difference as residuals, concentrated at the stride ends. Nothing is forced to agree.
- **This distortion is reported.** Per coordinate: residual RMS and maximum, `end_mismatch` (the residual at the first and last samples), and the Q6 flags `end_mismatch` (> 3× RMS) and `rms_residual`. Per trial: the stride-duration scatter (> 3 % from the median). §5 quantifies the distortion caused by a wrong T. §7 Q6 shows that the end-mismatch flag catches only gross T errors, so the duration flag is the sensitive check.
- **This is joint-coordinate periodicity only.** Periodicity of the global dynamic state (COM position and velocity, φ, H, and the shoe states) is a separate requirement. It is handled by the least-squares periodic shooting of spec §7 (D06), whose residuals are reported. It is not imposed by BIO-04. A periodic θ(t) is the precondition for that problem to be posed.

### Derivatives

```
d^r q/dt^r = T^(−r) d^r p/dτ^r   (+ b for r = 1)
```

Angles, velocities and accelerations are evaluated from the same coefficients, so no separate filter or finite difference is applied. Outside the stride, `p` repeats and the drift continues.

### Time base and missing samples

- The recorded timestamps are used exactly. They must be strictly increasing and finite, and nothing is resampled.
- NaN samples, and samples from frames that BIO-03 did not mark `converged`, are excluded and counted. They are never filled.
- The largest phase gap between used samples (including the wrap-around gap) is reported. It is flagged above `max_gap_phase`.
- Under-supported bases give status `underdetermined`. Fewer samples than coefficients gives `insufficient_samples`, with NaN output.

## 3. Outputs and diagnostics (`TrajectoryFit`)

- **Unsmoothed data.** `history` (`CoordinateHistory`) holds the IK values bit-identically, as read-only arrays.
- **Per coordinate (`CoordinateFit`):**
  - status;
  - samples used and missing;
  - residuals at every window sample (fitted − raw, the BIO-03 sign; NaN where missing), with RMS and maximum;
  - drift rate;
  - effective DOF (the trace of the hat matrix);
  - GCV score, `RSS_w/(1 − edf/n)²`, reported only and never used to select anything;
  - condition number;
  - the largest gap and its flag;
  - a possible-angle-wrap flag (consecutive samples that differ by more than π).
- **`boundary_continuity(r_max)`.** Exact one-sided jumps of `d^r q/dt^r` at the stride boundary for r = 0..r_max. The end-side spline limits come from the polynomial piece that ends at τ = 1.
- **`derivative_diagnostics()`:**
  - analytic-vs-finite-difference consistency;
  - RMS difference from the raw three-point non-uniform finite-difference velocity, which quantifies velocity smoothing;
  - peak velocity and acceleration;
  - roughness.
- **`range_diagnostics(ranges)`.** Fitted values outside the template coordinate ranges, as counts and times. This serves spec §33.1 S6(a) and its gate 2. Values are never clamped. `ranges_from_ik_result` takes the ranges from BIO-03.
- **`smoothing_sensitivity`.** Sweeps λ, N or n. It reports the residual, effective DOF, GCV, and the largest change of angle and velocity relative to a reference fit.
- **`bilateral_asymmetry`.** The foot-exchange difference `q_ref(τ) − q_other(τ + φ)` for angles and velocities. It is reported and not imposed: left and right are fitted independently, with no symmetrization. There is no implicit φ = 0.5.
- **`stride_variability`.** The between-stride SD on a common phase grid, from independent per-stride fits. Drift coordinates are compared after their secular term and stride-mean position are removed.
- **`report()`.** JSON (`rcv-bio04-trajectory-fit/1`) containing `force_data_used: false` and the approval status of the settings and the stride.

## 4. Verification (all data synthetic)

Command: `uv run pytest tests/unit/test_bio04_trajectory_fitting.py -v` (42 tests).

Declared tolerances:

- **Fourier, band-limited truth (harmonics ≤ N):**
  - Angle ≤ 1e-11 rad (or m) and velocity ≤ 1e-9 rad/s, on regular, irregular (±30 % jitter), dropout (15 %) and gap (5 % of the stride) time bases.
  - The `pelvis_tx` drift (3.5 m/s) is recovered to 1e-12.
- **Periodic spline, smooth non-band-limited truth:**
  - The observed convergence order is ≥ d + 1 − 0.3 for angles and ≥ d − 0.3 for velocities, for d = 3 and d = 5.
  - For d = 5 and n = 32: angle ≤ 2e-7 rad and velocity ≤ 2e-5 rad/s.
- **Stride-boundary continuity:**
  - Jumps of derivative orders 0..d−1 are ≤ 1e-9·T^(−r) for splines (d = 3 and 5) and for orders 0..4 for Fourier.
  - The d-th spline derivative jump is measurably non-zero, so the declared order is exact.
  - The periodic extension plus drift matches across `t0 + T`.

Bias/variance trade-off (Monte Carlo, 150 realizations, σ = 1°):

- **Spline.** As λ increases, the effective DOF and the angle and velocity variances fall monotonically, and the squared bias rises. The angle MSE has an interior minimum.
- **Residuals.** At the optimum the RMS residual is `σ√(1 − edf/n)` (within 5 %). Over-smoothing raises it above 1.2σ, so the distortion is visible.
- **Fourier.** The mean pointwise variance is `σ²(2N+1)/n` (within 20 %), and N ≥ 4 is unbiased.
- **Velocity.** The fitted velocity error is more than 5× smaller than the raw finite-difference velocity error.

Further checks:

- **Analytic consistency.** The velocity and acceleration equal finite differences of the fitted angle and velocity.
- **Missing and irregular samples:**
  - non-increasing or non-finite time bases are rejected;
  - strides outside the record are rejected;
  - a 31 % gap is flagged, and gives `underdetermined` with λ = 0 or `ok` (still flagged) with λ > 0;
  - too few samples give no fit;
  - zero explicit weights are equivalent to missing samples.
- **No force data:**
  - force-like event sources, event definitions and coordinate names are rejected;
  - no public signature has a force-like parameter;
  - **end-to-end**, IK of the same synthetic markers with and without GRF/COP/analog channels in the file gives bit-identical fit coefficients and kinematic events, and the fit reproduces the known poses to 1e-8.
- **Strides from kinematic events:**
  - On a noise-free 4-stride record, maxima of `hip_flexion_r` give strides of duration T to 1e-6 s, and the between-stride SD is about 0. A peak within `min_separation_s` of the record start is not reported.
  - With σ = 2° noise (50 realizations), there are no spurious or missed events. The least-squares refinement (±0.1 s) cuts the RMS stride-duration error below 0.4× that of the 3-point vertex and below 10 ms.
  - No event is reported at a missing sample.
- **Raw data and IK input.** `from_ik_result` keeps only the free coordinates, excludes `underdetermined`, `not_converged` and `no_markers` frames, preserves the values bit-identically and read-only, and does not mutate the IK result.
- **Settings.** There are no implicit defaults, settings are validated, and `approved` is false without a reference.
- **Approved configuration (spec §38):**
  - the constants match §38;
  - `approved_fit_settings` gives a quintic spline with m = 3, `n = ceil(T / 10 ms)`, uniform weights and `pelvis_tx` drift;
  - `approved_strides` gives refined right-hip maxima with a contralateral phase ≈ 0.5;
  - `fit_stride_gcv` selects λ per coordinate at the GCV minimum, records the GCV curves, and gives an angle error below half the noise and within 1.5× the best grid value;
  - `fit_strides_approved` reports `scientific_settings_approved: true` and recovers the drift rate;
  - each Q6 flag triggers on its condition (out of range, duration +80 ms, end mismatch, over-smoothing, gap, continuity order) and stays silent on clean noisy strides.

## 5. Candidate benchmark (`scripts/bio04_trajectory_fit_study.py`)

Command: `uv run python scripts/bio04_trajectory_fit_study.py --reps 100` (about 5 min on 4 cores, deterministic seeds).

**Setup:**
- One 0.7 s stride sampled at 200 Hz.
- Truths: `smooth`, a band-limited knee-like angle with harmonics ≤ 4; and `sharp`, the same plus an 18 ms, 0.08 rad Gaussian bump standing in for an impact transient.
- Sampling: `regular`, or `irregular` (±30 % jitter, 10 % dropout and a 25 ms gap).
- Noise: σ = 0.5° or 2°.
- Candidates:
  - Fourier, N ∈ {4, 6, 8, 10, 12, 15, 20, 25};
  - cubic spline, n = 70, m = 2, λ ∈ [1e-12, 1e-5];
  - quintic spline, n = 70, m = 3, λ ∈ [1e-16, 1e-8].

**Selection columns:**
- "oracle" is the best mean angle error, which is not available in practice.
- "GCV" is the per-realization minimum-GCV setting.

Errors are RMS over the stride: angle in degrees, velocity in °/s.

| case | raw FD vel. RMSE | family | oracle | oracle angle / vel. | GCV angle / vel. | GCV peak-vel. error | GCV resid. RMS |
|---|---|---|---|---|---|---|---|
| smooth / regular / 0.5° | 71.0 | fourier | N=4 | 0.129 / 2.84 | 0.147 / 5.28 | 3.28 | 0.483 |
| | | spline3 m2 | 1e-7 | 0.187 / 8.23 | 0.191 / 9.55 | 6.40 | 0.458 |
| | | spline5 m3 | 1e-10 | 0.164 / 5.91 | 0.170 / 7.30 | 4.67 | 0.469 |
| smooth / irregular / 2° | 367.3 | fourier | N=4 | 0.571 / 12.53 | 0.643 / 21.02 | 13.91 | 1.917 |
| | | spline3 m2 | 3.2e-7 | 0.680 / 23.17 | 0.711 / 28.92 | 19.50 | 1.843 |
| | | spline5 m3 | 3.2e-10 | 0.639 / 18.95 | 0.686 / 26.40 | 17.96 | 1.869 |
| sharp / regular / 0.5° | 71.0 | fourier | N=12 | 0.228 / 16.44 | 0.244 / 19.14 | 20.56 | 0.461 |
| | | spline3 m2 | 3.2e-8 | 0.221 / 15.50 | 0.226 / 17.05 | 25.93 | 0.442 |
| | | spline5 m3 | 3.2e-12 | 0.218 / 15.13 | 0.224 / 16.28 | 23.93 | 0.450 |
| sharp / regular / 2° | 283.9 | fourier | N=6 | 0.731 / 35.95 | 0.798 / 45.52 | 35.02 | 1.921 |
| | | spline3 m2 | 3.2e-7 | 0.696 / 31.72 | 0.726 / 38.04 | 36.14 | 1.858 |
| | | spline5 m3 | 1e-10 | 0.678 / 31.66 | 0.713 / 36.96 | 36.83 | 1.887 |
| sharp / irregular / 0.5° | 91.8 | fourier | N=12 | 0.255 / 18.04 | 0.268 / 20.75 | 16.92 | 0.448 |
| | | spline3 m2 | 3.2e-8 | 0.231 / 15.35 | 0.240 / 17.76 | 24.42 | 0.430 |
| | | spline5 m3 | 1e-11 | 0.231 / 15.10 | 0.239 / 16.36 | 21.70 | 0.439 |
| sharp / irregular / 2° | 367.3 | fourier | N=4 | 0.788 / 37.09 | 0.850 / 44.05 | 33.85 | 1.910 |
| | | spline3 m2 | 3.2e-7 | 0.739 / 32.05 | 0.780 / 38.91 | 34.30 | 1.830 |
| | | spline5 m3 | 3.2e-10 | 0.725 / 32.40 | 0.766 / 37.08 | 36.00 | 1.870 |

The remaining two cases (smooth/regular/2° and smooth/irregular/0.5°) follow the same pattern; the script prints all 8.

λ sweep of the quintic spline, sharp / regular / 0.5° (mean of 100 realizations), showing the bias/variance trade-off and the smoothing distortion of the peak velocity:

| λ | edf | angle RMSE (°) | vel. RMSE (°/s) | peak-vel. error (°/s) | resid. RMS (°) |
|---|---|---|---|---|---|
| 1e-16 | 69.9 | 0.361 | 65.8 | 82.2 | 0.353 |
| 1e-14 | 62.2 | 0.327 | 50.7 | 51.3 | 0.361 |
| 1e-13 | 47.4 | 0.277 | 31.3 | 19.6 | 0.393 |
| 1e-12 | 33.1 | 0.231 | 18.2 | 13.3 | 0.429 |
| 3.2e-12 | 27.4 | **0.218** | **15.1** | 20.6 | 0.446 |
| 1e-11 | 22.7 | 0.220 | 15.3 | 32.7 | 0.466 |
| 1e-10 | 15.5 | 0.304 | 22.7 | 38.3 | 0.535 |
| 1e-9 | 10.5 | 0.614 | 34.0 | 47.3 | 0.767 |
| 1e-8 | 7.2 | 1.627 | 64.2 | 63.2 | 1.690 |

### Stride events and stride-duration error (Q1)

Same script (`--events-only` runs only this part). Five strides of the band-limited test truths at 200 Hz, with 300 realizations. Errors are in the stride duration (consecutive-event differences). A constant offset of the event within the stride cancels in the duration.

| event | refinement half-width | σ = 0.5°: T RMS / max error (ms) | σ = 2°: T RMS / max error (ms) |
|---|---|---|---|
| max of `hip_flexion_r` | none (3-point) | 14.5 / 46.0 | 29.2 / 83.4 |
| | 0.06 s | 2.4 / 11.6 | 14.6 / 69.3 |
| | 0.10 s | 1.3 / 5.2 | 5.1 / 17.5 |
| min of `knee_angle_r` | none (3-point) | 8.3 / 25.8 | 16.2 / 59.2 |
| | 0.06 s | 1.2 / 3.9 | 4.1 / 32.7 |
| | 0.10 s | 2.4 / 6.5 | 4.2 / 14.3 |

No configuration produced a spurious or missed event. Before the dominance and edge rules were added in this revision, the detector accepted noise ripples in the troughs: with σ = 0.5°, 199 of 200 records had the wrong event count.

How much a wrong stride duration distorts the fit (noise-free smooth truth, quintic spline, n = 70, λ = 0, with the fit forced to period T + ΔT):

| ΔT (ms) | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| angle RMSE (°) | 0.007 | 0.012 | 0.026 | 0.045 | 0.064 |
| velocity RMSE (°/s) | 2.0 | 3.8 | 7.7 | 12.6 | 18.7 |
| RMS residual (°) | 0.010 | 0.019 | 0.051 | 0.091 | 0.133 |

A 5 ms duration error already adds about 8 °/s of velocity error, comparable to the smoothing error at 0.5° noise. The error is concentrated near the stride boundary, where the forced periodicity meets mismatched ends. The event therefore needs to be timed to a few milliseconds. The unrefined 3-point vertex does not achieve that; a least-squares refinement over a window of about ±0.1 s does.

Findings:
1. **Smoothing is essential for velocities.** Raw finite differences have velocity errors of 71–367 °/s at these noise levels, against 5–45 °/s for fitted velocities.
2. **The best family depends on the truth.** Fourier is best only when the truth is exactly band-limited (and N = 4 is the lower end of its sweep). With a localized transient, the penalized splines are as good or better (velocity 15–32 °/s against 16–37 °/s at the oracle). The coarse, global Fourier truncation also makes its GCV choice less reliable: GCV velocity errors are 1.2–1.9× the oracle.
3. **GCV comes close to the oracle.** It lands within 2–14 % of the oracle angle error for every family and case, so it is a usable data-driven rule for λ. It tends to under-smooth velocities slightly.
4. **Peak velocity is a sensitive distortion metric.** Near the angle-optimal λ, a 159 °/s transient peak is under-estimated by 13–37 °/s. The angle-optimal and velocity-peak-optimal λ differ. This distortion is what the issue asks to quantify rather than hide. The acceptable size of it is a D13/D15 decision.
5. **Irregular timing and dropout cost little.** They increase errors by at most about 12 % when handled exactly, without resampling or filling.

## 6. Known limitations

- **Single strides.** Each fit covers one complete stride. Ensemble fits over several strides (a common periodic shape) are not implemented. Variability is reported from independent per-stride fits.
- **Unequal stride ends.** In real data, `q(t0)` and `q(t0+T)` differ. The periodic fit absorbs the difference into the residuals at both ends, with no separate end-mismatch metric beyond those residuals and the sensitivity sweep.
- **No half-stride fits.** Single-step fits with imposed bilateral symmetry are not implemented. §7 of the spec prefers complete strides.
- **Angle wraps** are flagged, not unwrapped. BIO-03 coordinates are continuous in practice.
- **Event detector.** `coordinate_extremum_events` detects extrema of one coordinate only. Timing precision depends on how sharp the chosen extremum is, and the synthetic truths do not reproduce real peak shapes. No marker-based foot-strike detector is included, and the stride period is not estimated jointly with the fit (Q1 option (d)).
- **Penalty choice.** The roughness penalty acts on τ-derivatives of the periodic part only; the drift term is unpenalized.
- **Out of scope.** The MTP coordinate (locked by default; §33.1 gate 3) is fitted like any other coordinate if it is supplied.
- **Synthetic data only.** All verification uses synthetic data. Real-data behaviour (soft-tissue artefact, non-Gaussian errors) is untested.

## 7. D13 decisions (Q1–Q6 approved in review 6208631807; Q7 open)

Each decision below gives what it controls, why it matters for the prediction, the options and their trade-offs, the evidence and the recommendation. **The Q1–Q6 recommendations are approved** (review 6208631807, spec §38). Q7 is still a proposal.

### 7.1 Approved configuration (code)

| Decision | API | Content |
|---|---|---|
| Q1 | `approved_strides(history, min_separation_s)` | Refined maxima of `hip_flexion_r`, using `refine_half_width_s = APPROVED_EVENT_REFINE_HALF_WIDTH_S = 0.1`. The contralateral phase comes from `hip_flexion_l`. `min_separation_s ≈ 0.5 T` is given explicitly by the caller. |
| Q2, Q4, Q5, Q3 knots | `approved_fit_settings(T, coordinates, description)` | Periodic quintic spline, m = 3, `n = ceil(T / 10 ms)`, uniform weights, `pelvis_tx` drift when present, gap flag at 10 %. |
| Q3 | `fit_stride_gcv(..., APPROVED_LAMBDA_GRID)` | Minimum-GCV λ per coordinate over 10^−16 … 10^−6 in half-decade steps. The selected λ is in `CoordinateFit.smoothing`, and the GCV curve and grid-edge flag are in `TrajectoryFit.smoothing_selection`. |
| Q2–Q5 | `fit_strides_approved(history, strides)` | All of the above, applied to every stride. |
| Q6 | `quality_flags(fits, ranges)` with `APPROVED_FLAG_THRESHOLDS` | The flags of Q6 plus `gcv_at_grid_edge`. Strides are flagged, never failed or dropped. `CoordinateFit.end_mismatch` gives the end-residual metric. |

Each of these carries `APPROVAL_D13_Q1_Q6`.

Some background applies to every item:

- **What is prescribed.** Per spec §4, only the joint angles θ and their velocities θ̇ are prescribed: `lumbar_extension`, and per side `hip_flexion`, `knee_angle`, `ankle_angle`, `arm_flex`, `elbow_flex`, and `mtp_angle` if it is not locked. The root coordinates `pelvis_tilt` (= φ), `pelvis_tx` and `pelvis_ty` are dynamic states solved by the simulation. Their fits serve only as diagnostics, as validation comparisons of predicted global motion (spec §10), and as possible initial guesses for the short-horizon mode B (spec §1).
- **Why accuracy matters.** The prediction depends on θ̇ through `h(θ, θ̇)` in `φ̇ = (H − h)/I_eff` and through the foot contact-point velocities (spec §4). Velocity errors propagate directly into contact velocities and therefore into the GRF.

### Q1. Stride event, phase convention and event source — approved

**What it controls.** Where each stride starts and ends (`t0`, `T`), which side is the reference, and how phase 0 is defined. `T` sets the period of the prescribed motion, and `t0` sets which samples form "one stride".

**Why it matters.**
- The fit is forced to be exactly `T`-periodic. A wrong `T` produces a mismatch at the boundary that the fit spreads into the nearby velocities: 5 ms of duration error costs about 8 °/s of velocity RMSE (§5).
- Phase 0 is also where the periodic shooting starts (spec §7), so the stride boundary is where the simulated global state must return to itself.
- Spec §1 forbids force-derived events, so touchdown from a force plate is not an option.

**Options.**

| | Event | Pros | Cons |
|---|---|---|---|
| (a) | Maximum of reference-side `hip_flexion` (late swing) | Uses only IK coordinates and is implemented. The boundary falls in swing, away from impact transients, so boundary mismatch does not land on the sharpest part of the motion. A hip maximum exists in essentially every running stride. | It is a broad peak. With σ = 2°, the 3-point vertex gives 29 ms RMS duration error, so it needs the ±0.1 s least-squares refinement (5 ms). Precision on real data is unverified. |
| (b) | Minimum of reference-side `knee_angle` (peak knee extension, late swing just before contact) | A sharper extremum (1.2–4 ms with ±0.06 s refinement), and close to the conventional "foot strike" phase origin. | The boundary sits close to touchdown, where impact-related trajectory features are sharp. The peak shape depends on the runner and the speed. |
| (c) | Marker-based foot-strike proxy (e.g. heel- or toe-marker vertical velocity or height) | Conventional phase origin (initial contact), so results are comparable with the literature. | Needs the D11 marker table and a separately validated threshold rule. A kinematic touchdown proxy must not be confused with force-plate contact (it must never be checked against plate events on validation trials). Not implemented. |
| (d) | Estimate `T` jointly with the fit (least-squares period that minimizes the periodic-fit residual over all coordinates), with any event used only for `t0` | Uses all coordinates and makes `T` insensitive to a single noisy peak. | A one-dimensional nonlinear search, not implemented. `t0` still needs a convention. |
| (e) | Manual kinematic selection | Flexible. | Not reproducible, and invites subjective choices. |

**Evidence (§5, synthetic).** With the dominance and edge rules there are no spurious or missed events at σ = 0.5–2°. Duration error with refinement: 1.2–2.4 ms at σ = 0.5° and 4–15 ms RMS at σ = 2°, depending on the window. Without refinement: 8–29 ms. Note that the synthetic peak shapes are not anatomical, so the hip-versus-knee comparison is indicative only.

**Recommendation.**
- **(a)** with the **right** side as reference: refined vertex with `refine_half_width_s = 0.1` and `min_separation_s = 0.5 T`, about 0.35 s for running.
- The left-side hip maximum gives the reported `contralateral_phase`.
- Keep (d) as a follow-up if the refined event proves imprecise on real data. The per-stride duration scatter (from `strides_from_events`) and the boundary residuals are the checks.

**Approved** (review 6208631807) and implemented as `approved_strides` (§7.1).

### Q2. Smoothing family — approved

**What it controls.** The functional form of θ(t), and therefore its smoothness (continuity order), how it handles localized features, and how many derivatives exist for the solver.

**Why it matters.**
- The simulation right-hand side contains θ̇ (through `h` and the foot velocities), so the RHS is only as smooth as θ̇.
- The generalized-alpha integrator (spec §29) and any adaptive step control assume a smooth RHS. A kink in θ̇ (cubic spline: θ̇ is C¹ and θ̈ has corners) costs nominal accuracy order and step-size control at every knot.
- The family also decides whether an impact-related transient in the kinematics is kept locally or smeared over the whole stride.

**Options.**

| | Family | Continuity | Pros | Cons |
|---|---|---|---|---|
| (a) | Periodic quintic B-spline, penalty m = 3 | C⁴ (θ̇ is C³) | Local basis: a transient affects only nearby coefficients. One continuous smoothing parameter λ. Accelerations are smooth if BIO-05 needs them. Best or equal in the transient benchmark. | A few more parameters than Fourier. Two choices (n and λ), although n stops mattering once it is fine enough. |
| (b) | Periodic cubic B-spline, penalty m = 2 (the classical smoothing spline) | C² (θ̇ is C¹) | Standard and well understood. Accuracy similar to (a) in angle. | θ̈ has corners at every knot. Oracle velocity error 22–39 % above (a) in the smooth cases. |
| (c) | Truncated Fourier series | C^∞ | Simplest, and the natural "harmonics" description of gait. Best when the motion is truly band-limited. | Global basis: a localized transient rings over the whole stride. The smoothing is a discrete integer N, which GCV picks poorly (GCV velocity error 1.2–1.9× the oracle). |
| (d) | Low-pass filter (Butterworth) plus finite differences | — | The most common practice in biomechanics. | Needs uniform, gap-free sampling. Angle and velocity are not one representation, it is not periodic, and its edges are distorted. Not implemented. |

**Evidence (§5).**
- **Smooth band-limited truth.** Fourier is best (oracle angle 0.13°, velocity 2.8 °/s at σ = 0.5°), then the quintic spline (0.16°, 5.9 °/s), then the cubic (0.19°, 8.2 °/s).
- **With an 18 ms transient.** The quintic spline is best or equal (0.22°, 15.1 °/s), then the cubic (0.22°, 15.5 °/s), then Fourier (0.23°, 16.4 °/s). Under GCV selection the spline advantage grows (16.3 against 19.1 °/s).
- **Expectation for real data.** Real running kinematics contain impact-related features, so the transient case is the more realistic one.

**Recommendation.** **(a)**, the periodic quintic spline with a third-derivative penalty.

### Q3. Smoothing parameter and knots — approved

**What it controls.** How much smoothing is applied: λ (and n, the number of spline intervals).

**Why it matters.** This is the bias/variance trade-off itself. With too little smoothing, noise enters θ̇: raw finite differences give 71–367 °/s errors. With too much, real features are removed and peak velocities are under-estimated: by 13–37 °/s near the angle-optimal λ on a 159 °/s transient, and more beyond it (§5 sweep). The best λ differs between coordinates (different noise and bandwidth) and between angle and velocity criteria.

**Options.**

| | Rule | Pros | Cons |
|---|---|---|---|
| (a) | GCV per coordinate per stride, over a pre-registered λ grid | Data-driven, with no noise estimate needed. Within 2–14 % of the oracle angle error in every benchmark case. Reproducible. | λ varies between strides, so part of the between-stride variability is smoothing variability. It slightly under-smooths velocities. It can fail on strongly correlated (non-white) errors such as soft-tissue artefact. |
| (b) | GCV per coordinate pooled over all strides of a trial (one λ per coordinate) | Stable across strides, so variability reflects the gait. | Needs several strides, and pooled GCV is not implemented (a small extension). |
| (c) | A fixed λ per coordinate, pre-registered | Fully reproducible and simple. | Arbitrary, and not adapted to the trial's noise. |
| (d) | Discrepancy principle (choose λ so the RMS residual ≈ σ, with σ from static-trial IK noise) | Physically interpretable. | Needs a static-trial noise estimate per coordinate (σ via the IK Jacobian), which is not yet available. |

**Knots.** n is chosen so the knot spacing is ≤ 10 ms (n = 70 at T = 0.7 s, or `ceil(T / 0.01)`). Above that resolution, results depend on λ, not n, since the penalty controls smoothness. The benchmark used n = 70.

**Recommendation.**
- **(a)** now, over the grid λ ∈ 10^[−16, −6] in half-decade steps (dimensionless; the oracle optimum of the quintic spline was 3e-12 to 3e-10 in the benchmark).
- Report the `smoothing_sensitivity` sweep for every prescribed coordinate.
- Run the GRF sensitivity to λ at one decade either side (spec §10 requires sensitivity to kinematic smoothing).
- Move to (b) or (d) once real trials (and static-trial noise) are available.

### Q4. Sample weighting — approved

**What it controls.** The relative influence of each IK frame on the fit.

**Why it matters.** Frames with larger IK errors (marker dropout, poor marker fit) could be down-weighted. Weighting can also bias the fit if the weights correlate with gait phase, for example markers occluded only during stance.

**Options.**

| | Weighting | Pros | Cons |
|---|---|---|---|
| (a) | Uniform over valid (converged) frames | Simple and neutral. Consistent with BIO-03 P1 (uniform marker weights). Failed frames are already excluded. | Ignores the frame-to-frame IK quality. |
| (b) | Inverse IK weighted cost per frame | Down-weights poorly fitted frames. | Ad hoc. Cost is not variance, and it can systematically down-weight specific gait phases. |
| (c) | Inverse per-coordinate IK variance from the marker-noise covariance `σ_m² (Jᵀ W J)⁻¹` | Statistically principled. | Needs a marker-noise estimate from static trials, which is not yet available. |

**Recommendation.** **(a)**. Revisit with (c) once static-trial marker noise is estimated, as for the BIO-03 marker weights. Weights must never be tuned against GRFs.

### Q5. Secular (drift) terms for root coordinates — approved

**What it controls.** Whether a coordinate is fitted as strictly periodic or as periodic plus a linear trend.

**Why it matters.**
- Overground, `pelvis_tx` advances by about `V T` per stride, and forcing it to be periodic would be wrong.
- On a treadmill, the lab-frame pelvis is nominally periodic (spec §7), but runners wander slowly. Forcing strict periodicity would hide that wander in the residuals; fitting it would report it.
- Joint angles and `pelvis_tilt` (with zero net rotation, spec §7) should be periodic.
- These are fits of non-prescribed root coordinates (see the background above), so the choice affects diagnostics and initial guesses, not the prescribed θ.

**Options.**
- (a) **Overground:** `pelvis_tx` with drift; everything else strictly periodic. **Treadmill:** everything strictly periodic.
- (b) As (a), but `pelvis_tx` also gets a drift term on the treadmill, with the fitted rate reported as a periodicity diagnostic (expected ≈ 0).
- (c) Drift on all three root coordinates.

**Recommendation.** **(b)**. This revises the earlier recommendation, which was (a). It reports treadmill wander instead of hiding it in residuals. Also:
- the fitted overground drift rate is compared with the independently measured speed V and reported, never imposed (spec §7);
- `pelvis_ty` stays strictly periodic (level ground);
- all joint angles and `pelvis_tilt` stay strictly periodic.

### Q6. Acceptable fit error and quality flags — approved

**What it controls.** When a fitted stride is reported as questionable.

**Why it matters.** The periodic fit always returns something. Spec §7 requires smoothing and periodic-fit distortion to be reported, and nonzero residuals must not be hidden. Thresholds decide which strides are flagged for attention. Strides are flagged, never silently dropped or corrected.

**Proposed flags (flag, never fail), each with its rationale:**

| Flag | Threshold | Rationale |
|---|---|---|
| RMS residual, angles | > 2° | Above typical marker-based IK noise (about 1–2°). It indicates over-smoothing, a non-periodic stride or a wrong `T`. |
| RMS residual, translations | > 5 mm | The same reasoning for the pelvis translations. |
| Largest gap | > 10 % of the stride (about 70 ms) | Longer than the knot spacing by a large factor, so the fit there is penalty-driven, not data-driven. |
| Boundary end mismatch | Residual at the two stride ends > 3× the RMS residual | Detects a wrong `T` or a non-stationary stride. Computed from the reported residuals; a dedicated metric would be added. |
| Stride-duration scatter | Duration differs from the trial median by > 3 % | Detects detector errors or genuine gait changes. |
| Fitted value outside the template range | Any frame (§33.1 S6(a)) | Counted and reported, never clamped. |
| Continuity order of the family | ≥ 2 | Velocity is C¹ or smoother; met by every candidate, and C⁴ for the recommendation. |

**Recommendation (approved).** Adopt these as provisional reporting flags now. The final acceptance thresholds belong to D13 (fit) and D17 (numerical acceptance) after the first real trials.

**Sensitivity of the end-mismatch flag (synthetic, σ = 1°, GCV λ).** End-residual / RMS ratios:
- correct T: 0.4–1.5;
- +10 ms: 0.4–1.5;
- +30 ms: up to 3.1;
- +80 ms: 4.1–6.0 for the angles.

The flag therefore catches only gross duration errors. GCV partly absorbs a wrong T by lowering λ. The stride-duration flag is the more sensitive check against event errors.

### Q7. Which strides are prescribed — open (expanded after review 6208631807)

**What it controls.** Which fitted strides become prescribed kinematics for the prediction, and how results from several strides are combined in validation.

**Why it matters.** The spec assumes that a complete stride can be approximated as periodic, with stride variability and bilateral asymmetry reported rather than silently removed (spec §11, assumptions to verify). Spec §10 requires a pre-registered choice of what is compared before validation outcomes are inspected. The choice shapes every stage after BIO-04, as traced below.

#### How preserving every stride fits the broader project

**1. BIO-03 → BIO-04 (implemented).** IK gives coordinate histories for a whole trial. `approved_strides` splits the trial into K complete strides k = 1..K by kinematic events, and `fit_strides_approved` fits each one independently. Each stride keeps its own:
- duration `T_k` and start `t0,k`;
- spline coefficients and per-coordinate λ;
- `pelvis_tx` drift rate;
- residuals and Q6 flags.

`stride_variability` reports the between-stride spread of θ and θ̇. Preserving every stride costs nothing at this stage: the fits are small (about 70 coefficients per coordinate) and already per stride.

**2. BIO-05/BIO-06 (segment kinematics, `I_eff(θ)`, `h(θ, θ̇)`, foot attachment kinematics).** These consume θ(t) and θ̇(t) for one stride, and can be evaluated at any t. No change is needed: each is called once per stride, with that stride's fit.

**3. BIO-07 (solver-facing API).** The API's "time grid / fit residuals" metadata would gain a stride identifier: trial, stride index k, `t0,k`, `T_k`, approval references and Q6 flags. One API object would describe one stride. This is a small addition to the BIO-07 contract, and the BIO-07 work could take it as an input requirement.

**4. Periodic prediction, mode A (spec §7).** Each stride defines its own periodic-orbit problem:
- period `T_k`;
- speed V, from the independent speed measurement;
- the five rigid-body unknowns (y0, vx0, vy0, φ0, H0) plus the shoe states;
- prescribed θ that is exactly `T_k`-periodic by construction, as the shooting formulation requires.

The physical reading of the result is "the GRF this runner would produce if stride k were repeated indefinitely". Each stride gives its own predicted GRF_k(t) and its own periodicity residuals, both reported. The approved drift term on `pelvis_tx` is not used here: root coordinates are dynamic states, and their fits are only comparisons and initial guesses.

**5. Short-horizon forward prediction, mode B (spec §1).** Within one stride, mode B can use that stride's fit directly. Across several consecutive strides, the per-stride periodic fits do not join smoothly: each is periodic on its own `T_k`, so position and velocity jump slightly at the stride joins. Mode B over multiple strides would need a non-periodic fit over the horizon or a blending rule. That is outside Q7 and would be a separate decision when mode B is built.

**6. Validation (spec §10).** Predictions are made for every selected stride **without any force data**. Only at evaluation are predicted strides paired with measured ones:
- **Overground.** The force plates usually capture one, or a few, foot contacts per trial. At evaluation, the measured contact is assigned to the kinematic stride whose window contains it. Per-stride preservation makes this a like-for-like comparison: the kinematics of that very stride against the forces of that stride. With a representative or averaged stride, the measured contact would be compared with kinematics from other strides.
- **Treadmill (instrumented).** Every stride has measured forces. Per-stride predictions allow paired errors for each stride, and also a distribution test: does the model reproduce the measured stride-to-stride variability of peak force, loading rate, impulse and contact time? An averaged stride cannot answer that.
- **Safeguard.** Force-plate timing may be used only to pair strides after prediction. It must never choose which strides are predicted, or force data would leak into the prediction set (spec §1). Hence the stride selection rule must be kinematic and pre-registered.

**7. Uncertainty and sensitivity.** The spread of predicted metrics across strides is an empirical uncertainty band due to natural gait variability. It is reported separately from the smoothing sensitivity (Q3, λ ± 1 decade) and from shoe-parameter sensitivity.

**8. Why an averaged stride is not equivalent.** The shoe–ground contact is strongly nonlinear: unilateral contact, foam hyperelasticity, friction. The GRF from mean kinematics is therefore not the mean of the per-stride GRFs. An averaged stride also smooths phase-varying features (for example the impact transient, whose timing varies between strides), which biases predicted loading rates downward. Averaging is still useful as a reported comparison, not as the prescribed input.

**9. Cost.** Each stride is a separate FE-coupled periodic shooting problem, which is the expensive step. The total is K strides × trials × the Q3 λ-sensitivity runs. Mitigations:
- develop and debug on one representative stride;
- warm-start stride k+1 from the converged solution of stride k (this uses only predicted states, not force data);
- cap K per trial by a pre-registered rule;
- run the strides in parallel, since they are independent.

**10. Flagged strides.** Strides with Q6 flags are still fitted, predicted and reported. Whether aggregate validation metrics include them must be pre-registered. The proposal is to report both all strides and unflagged strides only.

#### Options

| | Option | Pros | Cons |
|---|---|---|---|
| (a) | **Every complete stride**, predicted individually and blind to forces; strides paired with measured forces only at evaluation | Like-for-like overground pairing; treadmill variability can be validated; no artificial stride; consistent with "variability reported, not removed" | Cost scales with K; needs a pre-registered selection and aggregation rule |
| (b) | **One representative stride** per trial, chosen by a kinematic criterion (e.g. the median duration, unflagged) | Cheapest; good for development | Overground, it may not be the stride containing the plate contact; no variability validation; the "representative" choice is somewhat arbitrary |
| (c) | **Ensemble (phase-averaged) stride** | Least noise | A stride that never happened; nonlinear contact means GRF(mean θ) ≠ mean GRF; transients smeared; not implemented |
| (d) | **Hybrid:** (b) for development and debugging; (a) for every reported validation result | Fast iteration, full rigour for results | Two configurations to keep consistent (both use the same approved fits) |

#### Recommendation

**(d).** All reported validation results use every selected complete stride (a). Development uses one representative stride (b), chosen as the unflagged stride with the median duration.

The following would be pre-registered before any validation outcome is inspected:
1. **Selection.** Overground: every complete stride in the capture volume. Treadmill: the first N complete strides after a settling period, with N and the settling time set per protocol (e.g. N = 10 after 30 s). These values are placeholders for the researcher to set.
2. **Flags.** Report all strides and unflagged strides separately.
3. **Aggregation.** Per-stride paired errors; their mean and SD across strides; for the treadmill, a comparison of the predicted and measured between-stride SD of each primary endpoint (the endpoints themselves are D15).
4. **Pairing.** Measured contacts are paired with predicted strides at evaluation only, by time window.

**What approval would change.**
- **BIO-04:** nothing. It is already per stride (`approved_strides`, `fit_strides_approved`, `stride_variability`).
- **BIO-07:** the API would carry the stride identifier and metadata described in step 3.
- **Later solver and validation work:** a loop over strides with warm starts, the pairing step, and the pre-registered aggregation.
