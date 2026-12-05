# Joint-trajectory smoothing, differentiation and periodic stride fitting (BIO-04)

Issue #31 (parent #26). Code: `src/running_contact_validation/biomechanics/trajectory_fitting.py`. Tests: `tests/unit/test_bio04_trajectory_fitting.py`. Candidate benchmark: `scripts/bio04_trajectory_fit_study.py`.

**Status: candidate implementation, no approved defaults.** D13 (spec §11) is unresolved. It covers the stride-phase convention, the event source, the smoothing family, the weighting and the acceptable fit error. Every scientific choice is therefore an explicit input with a provenance description and an optional approval reference. Every report states `scientific_settings_approved: false` until a reference is attached. §7 lists the decisions requested.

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
- `coordinate_extremum_events` is one **candidate** detector. It finds local extrema of a raw IK coordinate, refined by the parabola through three possibly irregular samples. `strides_from_events` builds consecutive strides and contralateral phases from those events.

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

Command: `uv run pytest tests/unit/test_bio04_trajectory_fitting.py -v` (34 tests).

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
- **Strides from kinematic events.** On a 3-stride synthetic record, maxima of `hip_flexion_r` give strides of duration T to 1e-6 s, and the between-stride SD is about 0.
- **Raw data and IK input.** `from_ik_result` keeps only the free coordinates, excludes `underdetermined`, `not_converged` and `no_markers` frames, preserves the values bit-identically and read-only, and does not mutate the IK result.
- **Settings.** There are no implicit defaults, settings are validated, and `approved` is false without a reference.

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
- **Event detector.** `coordinate_extremum_events` is a simple candidate. Its robustness to noise (spurious extrema) is controlled only by `min_separation_s`. No marker-based foot-strike detector is included.
- **Penalty choice.** The roughness penalty acts on τ-derivatives of the periodic part only; the drift term is unpenalized.
- **Out of scope.** The MTP coordinate (locked by default; §33.1 gate 3) is fitted like any other coordinate if it is supplied.
- **Synthetic data only.** All verification uses synthetic data. Real-data behaviour (soft-tissue artefact, non-Gaussian errors) is untested.

## 7. Decisions requested (D13; not approved, no default selected)

The recommendations are proposals for the researcher, based on §5. Nothing below is applied as a default.

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| Q1 | Stride event and phase convention | (a) a maximum of the reference-side `hip_flexion` (late swing; coordinate-only); (b) a marker-based foot-strike proxy (e.g. heel-marker vertical velocity), which needs the D11 marker set; (c) manual kinematic selection | **(a)**, with the right side as reference. It needs only IK coordinates, places the stride boundary in swing away from impact transients, and is already implemented and tested. Report the contralateral phase. |
| Q2 | Smoothing family | (a) periodic quintic spline, penalty m = 3; (b) periodic cubic spline, m = 2; (c) truncated Fourier | **(a)**. It is as good as or better than the others on transient-containing truths, is C⁴ (smooth accelerations, should BIO-05 need them), is local (no global ringing), and its single continuous λ suits data-driven selection. |
| Q3 | Smoothing parameter and knots | (a) per-coordinate, per-stride GCV over a pre-registered λ grid, with the sensitivity sweep reported; (b) a fixed pre-registered λ per coordinate; (c) a discrepancy rule with the noise σ from static trials | **(a)**, with n chosen so the knot spacing is ≤ 10 ms (n = 70 at T = 0.7 s), and the sensitivity of the downstream GRF to λ reported (spec §10). |
| Q4 | Sample weighting | (a) uniform; (b) inverse IK cost per frame | **(a)**, consistent with BIO-03 P1 (uniform marker weights). Revisit only with static-trial noise estimates. |
| Q5 | Drift coordinates | `pelvis_tx` linear drift for overground; all coordinates strictly periodic for treadmill | **As stated.** The drift rate is reported and compared with the independently measured speed, never imposed. |
| Q6 | Acceptable fit error and flags | thresholds on RMS residual, the largest gap and the boundary continuity order | Flag, never fail: RMS residual > 2° (angles) or > 5 mm (translations); a gap > 10 % of the stride; continuity order ≥ 2 (velocity C¹). The final thresholds belong to D13/D17. |
