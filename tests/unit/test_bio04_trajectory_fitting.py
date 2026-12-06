"""BIO-04 verification: joint-trajectory smoothing, differentiation and periodic stride fitting (issue #31).

All data are synthetic. Fit settings and stride conventions used here are
verification fixtures, **not** approved D13 choices.

Declared tolerances (noise-free data, double precision):

* Fourier family, band-limited truth with harmonics <= N: angle <= 1e-11 rad
  (or m), velocity <= 1e-9 rad/s, on regular, irregular and gappy time bases.
* Periodic spline family, smooth non-band-limited truth: error decreases at
  the theoretical rate O(h^(d+1)) for angles and O(h^d) for velocities
  (observed order >= d + 1 - 0.3 and d - 0.3), and with d = 5, n = 32:
  angle <= 2e-7 rad, velocity <= 2e-5 rad/s.
* Stride-boundary continuity to the family's declared order: jump of the r-th
  derivative <= 1e-9 * T^-r (relative to unit 1), i.e. round-off.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import types

import numpy as np
import pytest

from running_contact_validation.biomechanics import trajectory_fitting as tf

T = 0.7  # s, synthetic stride duration
ANGLE_TOL = 1e-11
VEL_TOL = 1e-9


def truth(t, t0=0.0, period=T):
    """Band-limited running-like hip/knee/pelvis histories (harmonics <= 4) and velocities."""
    w = 2 * np.pi / period
    p = w * (np.asarray(t) - t0)
    q = {
        "hip_flexion_r": 0.35 + 0.55 * np.sin(p) + 0.08 * np.cos(2 * p) - 0.03 * np.sin(3 * p),
        "knee_angle_r": 0.9 + 0.75 * np.sin(p + 1.2) + 0.2 * np.cos(2 * p + 0.3) + 0.05 * np.sin(4 * p),
        "pelvis_ty": 0.95 + 0.04 * np.sin(2 * p),
        "pelvis_tx": 0.4 + 3.5 * (np.asarray(t) - t0) + 0.01 * np.sin(2 * p),
    }
    v = {
        "hip_flexion_r": w * (0.55 * np.cos(p) - 0.16 * np.sin(2 * p) - 0.09 * np.cos(3 * p)),
        "knee_angle_r": w * (0.75 * np.cos(p + 1.2) - 0.4 * np.sin(2 * p + 0.3) + 0.2 * np.cos(4 * p)),
        "pelvis_ty": w * 0.08 * np.cos(2 * p),
        "pelvis_tx": 3.5 + w * 0.02 * np.cos(2 * p),
    }
    return q, v


NAMES = ("hip_flexion_r", "knee_angle_r", "pelvis_ty", "pelvis_tx")
UNITS = ("rad", "rad", "m", "m")


def history(t, values=None, valid=None, names=NAMES, units=UNITS) -> tf.CoordinateHistory:
    if values is None:
        q, _ = truth(t)
        values = np.column_stack([q[n] for n in names])
    if valid is None:
        valid = np.ones(values.shape, bool)
    return tf.CoordinateHistory("SYN04", "synthetic", t, names, units, values, valid, "BIO-04 synthetic fixture")


def stride(t0=0.0, t1=T, phi=None) -> tf.StrideWindow:
    return tf.StrideWindow(t0, t1, "right", "synthetic", "known synthetic period", phi)


def fourier(n=6, lam=0.0, m=2, gap=0.25, drift=("pelvis_tx",)) -> tf.FitSettings:
    return tf.FitSettings("fourier", lam, m, drift, "uniform", gap, "BIO-04 test fixture (not approved)",
                          n_harmonics=n)


def spline(n=32, d=5, lam=0.0, m=3, gap=0.25, drift=("pelvis_tx",)) -> tf.FitSettings:
    return tf.FitSettings("periodic_spline", lam, m, drift, "uniform", gap,
                          "BIO-04 test fixture (not approved)", spline_degree=d, n_intervals=n)


GRID = np.linspace(0.0, T, 1001)


def max_errors(fit, names=NAMES, grid=GRID):
    q, v = truth(grid)
    qa, va = fit.evaluate(grid, 0, names), fit.evaluate(grid, 1, names)
    return (max(np.max(np.abs(qa[:, j] - q[n])) for j, n in enumerate(names)),
            max(np.max(np.abs(va[:, j] - v[n])) for j, n in enumerate(names)))


# ---------------------------------------------------------------------------
# Recovery of known periodic trajectories
# ---------------------------------------------------------------------------


def test_fourier_recovers_band_limited_angles_and_velocities():
    t = np.arange(0.0, 1.5, 0.01)
    fit = tf.fit_stride(history(t), stride(0.2, 0.2 + T), fourier())
    assert fit.ok
    ea, ev = max_errors(fit, grid=0.2 + GRID)
    assert ea <= ANGLE_TOL and ev <= VEL_TOL
    assert fit.fit("pelvis_tx").drift_rate == pytest.approx(3.5, abs=1e-12)
    assert fit.fit("hip_flexion_r").drift_rate is None
    assert max(fit.fit(n).max_abs_residual for n in NAMES) <= ANGLE_TOL


def test_fourier_recovery_is_exact_on_irregular_and_gappy_time_base():
    rng = np.random.default_rng(4)
    t = np.arange(0.0, T + 1e-9, 0.005)
    t[1:-1] += rng.uniform(-0.3, 0.3, t.size - 2) * 0.005  # irregular spacing, still increasing
    h = history(t)
    valid = rng.random(h.values.shape) > 0.15
    valid[(t > 0.30) & (t < 0.335)] = False  # a 5 % stride gap in every coordinate
    values = np.where(valid, h.values, np.nan)  # invalid samples carry NaN; never filled
    fit = tf.fit_stride(history(t, values, valid), stride(), fourier())
    assert fit.ok
    ea, ev = max_errors(fit)
    assert ea <= ANGLE_TOL and ev <= VEL_TOL
    for j, n in enumerate(NAMES):
        f = fit.fit(n)
        assert f.n_missing == int((~valid[:, j]).sum())
        assert np.all(np.isnan(f.residuals[~f.used]))
        assert f.max_gap_phase >= 0.035 / T


@pytest.mark.parametrize("degree", [3, 5])
def test_periodic_spline_converges_at_theoretical_rate(degree):
    """Smooth, not band-limited truth q = exp(0.4 sin(2 pi tau)) cos(2 pi tau)."""
    t = np.linspace(0.0, T, 1401)
    tau = t / T

    def q_true(tt):
        s = 2 * np.pi * tt / T
        return np.exp(0.4 * np.sin(s)) * np.cos(s)

    def v_true(tt):
        s = 2 * np.pi * tt / T
        return 2 * np.pi / T * np.exp(0.4 * np.sin(s)) * (0.4 * np.cos(s) ** 2 - np.sin(s))

    h = history(t, q_true(t)[:, None], names=("knee_angle_r",), units=("rad",))
    errs = []
    for n in (16, 32):
        st = tf.FitSettings("periodic_spline", 0.0, 2, (), "uniform", 0.1, "fixture",
                            spline_degree=degree, n_intervals=n)
        f = tf.fit_stride(h, stride(), st)
        assert f.ok
        errs.append((np.max(np.abs(f.evaluate(GRID)[:, 0] - q_true(GRID))),
                     np.max(np.abs(f.evaluate(GRID, 1)[:, 0] - v_true(GRID)))))
    order_q = math.log2(errs[0][0] / errs[1][0])
    order_v = math.log2(errs[0][1] / errs[1][1])
    assert order_q >= degree + 1 - 0.3
    assert order_v >= degree - 0.3
    if degree == 5:
        assert errs[1][0] <= 2e-7 and errs[1][1] <= 2e-5
    assert tau[-1] == 1.0


# ---------------------------------------------------------------------------
# Noisy data: bias/variance trade-off and residual reporting
# ---------------------------------------------------------------------------


SIGMA_1DEG = math.radians(1.0)


def _monte_carlo(settings_list, sigma=SIGMA_1DEG, n_rep=150, dt=0.005):
    t = np.arange(0.0, T + 1e-9, dt)
    q, _ = truth(t)
    qg, vg = truth(GRID)
    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, sigma, (n_rep, t.size))
    out = []
    for st in settings_list:
        qa, va, rr = [], [], []
        for k in range(n_rep):
            h = history(t, (q["knee_angle_r"] + noise[k])[:, None], names=("knee_angle_r",), units=("rad",))
            f = tf.fit_stride(h, stride(), st)
            qa.append(f.evaluate(GRID)[:, 0])
            va.append(f.evaluate(GRID, 1)[:, 0])
            rr.append(f.fit("knee_angle_r").rms_residual)
        qa, va = np.array(qa), np.array(va)
        out.append({
            "bias2_q": float(np.mean((qa.mean(0) - qg["knee_angle_r"]) ** 2)),
            "var_q": float(np.mean(qa.var(0))),
            "bias2_v": float(np.mean((va.mean(0) - vg["knee_angle_r"]) ** 2)),
            "var_v": float(np.mean(va.var(0))),
            "rms_residual": float(np.mean(rr)),
            "edf": f.fit("knee_angle_r").effective_dof,
            "n": t.size,
        })
    return out, sigma


def test_noisy_spline_shows_bias_variance_trade_off_and_reports_residuals():
    lams = [1e-14, 1e-11, 1e-9, 1e-7, 1e-5]
    res, sigma = _monte_carlo([spline(n=60, d=5, lam=lam, m=3, drift=()) for lam in lams])
    b2 = [r["bias2_q"] for r in res]
    var = [r["var_q"] for r in res]
    edf = [r["edf"] for r in res]
    # Smoothing trades variance for bias, monotonically, for angles and velocities.
    assert all(np.diff(edf) < 0)
    assert all(np.diff(var) < 0) and all(np.diff([r["var_v"] for r in res]) < 0)
    assert all(np.diff(b2[1:]) > 0) and all(np.diff([r["bias2_v"] for r in res])[1:] > 0)
    mse = [b + v for b, v in zip(b2, var, strict=True)]
    k = int(np.argmin(mse))
    assert 0 < k < len(lams) - 1  # interior optimum: neither extreme is best
    # Residuals are reported; near the optimum they estimate the noise level,
    # with the expected (1 - edf/n) deflation.
    r = res[k]
    assert r["rms_residual"] == pytest.approx(sigma * math.sqrt(1 - r["edf"] / r["n"]), rel=0.05)
    # Over-smoothing inflates residuals above the noise level (distortion is visible, not hidden).
    assert res[-1]["rms_residual"] > 1.2 * sigma
    # The smoothed angle error at the optimum is well below the raw noise.
    assert math.sqrt(mse[k]) < 0.5 * sigma


def test_noisy_fourier_variance_matches_theory_and_bias_falls_with_harmonics():
    """Uniform full-period sampling: mean pointwise variance = sigma^2 (2N+1)/n_samples."""
    ns = [2, 4, 8, 16]
    res, sigma = _monte_carlo([fourier(n=n, drift=()) for n in ns])
    for n, r in zip(ns, res, strict=True):
        assert r["edf"] == pytest.approx(2 * n + 1, rel=1e-9)
        # one end sample duplicates the start phase, so the closed window has n+1 samples
        assert r["var_q"] == pytest.approx(sigma ** 2 * (2 * n + 1) / r["n"], rel=0.2)
    assert res[0]["bias2_q"] > 1e3 * res[1]["bias2_q"]  # truth has harmonics up to 4
    # N >= 4 is unbiased: the Monte Carlo "bias^2" is then only the sampling
    # noise of the mean, var / n_rep (150 repetitions).
    assert res[2]["bias2_q"] < 3.0 * res[2]["var_q"] / 150


def test_velocity_from_fit_is_far_less_noisy_than_raw_finite_differences():
    rng = np.random.default_rng(2)
    t = np.arange(0.0, T + 1e-9, 0.005)
    q, v = truth(t)
    sigma = math.radians(1.0)
    y = q["knee_angle_r"] + rng.normal(0, sigma, t.size)
    f = tf.fit_stride(history(t, y[:, None], names=("knee_angle_r",), units=("rad",)), stride(),
                      spline(n=60, d=5, lam=1e-9, m=3, drift=()))
    d = f.derivative_diagnostics()["knee_angle_r"]
    err_fit = np.sqrt(np.mean((f.evaluate(t[1:-1], 1)[:, 0] - v["knee_angle_r"][1:-1]) ** 2))
    assert d["raw_fd_rms_difference"] > 5 * err_fit
    assert d["fd_consistency"] < 1e-6


# ---------------------------------------------------------------------------
# Continuity at stride boundaries and analytic consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [3, 5])
def test_spline_boundary_continuity_to_declared_order(degree):
    rng = np.random.default_rng(5)
    t = np.arange(0.0, 2 * T, 0.004)
    h = history(t)
    noisy = history(t, h.values + rng.normal(0, 0.01, h.values.shape))
    fit = tf.fit_stride(noisy, stride(0.1, 0.1 + T), spline(n=24, d=degree, lam=1e-8, m=2))
    assert fit.settings.continuity_order == degree - 1
    jumps = fit.boundary_continuity(degree)
    for n in NAMES:
        for r in range(degree):
            assert jumps[n][r] <= 1e-9 * T ** -r, (n, r, jumps[n][r])
        assert jumps[n][degree] > 1e-6 * T ** -degree  # order d is genuinely discontinuous
    # The periodic extension matches across the boundary (drift continues).
    tb = np.array([0.1 + T - 1e-3, 0.1 + T + 1e-3])
    q_next = fit.evaluate(tb + T)
    q_now = fit.evaluate(tb)
    drift = np.array([0, 0, 0, fit.fit("pelvis_tx").drift_rate * T])
    np.testing.assert_allclose(q_next - q_now, np.tile(drift, (2, 1)), atol=1e-12)


def test_left_limit_basis_matches_evaluation_just_inside_the_stride():
    st = spline(n=12, d=5)
    for r in range(5):
        exact = tf._periodic_basis_at_boundary(st, r, "end")
        near = tf._spline_basis(np.array([1.0 - 1e-9]), 12, 5, r)[0]
        np.testing.assert_allclose(exact, near, atol=1e-5 * 12.0 ** r)


def test_fourier_boundary_continuity_all_orders():
    rng = np.random.default_rng(6)
    t = np.arange(0.0, T + 1e-9, 0.01)
    h = history(t)
    fit = tf.fit_stride(history(t, h.values + rng.normal(0, 0.01, h.values.shape)), stride(), fourier(n=8))
    assert fit.settings.continuity_order is None
    for n, jumps in fit.boundary_continuity(4).items():
        assert all(j <= 1e-9 * T ** -r for r, j in enumerate(jumps)), (n, jumps)


def test_velocity_is_the_analytic_derivative_of_the_fitted_angle():
    t = np.arange(0.0, T + 1e-9, 0.01)
    rng = np.random.default_rng(8)
    h = history(t)
    for st in (fourier(n=8, lam=1e-8), spline(n=20, d=3, lam=1e-8, m=2)):
        fit = tf.fit_stride(history(t, h.values + rng.normal(0, 0.01, h.values.shape)), stride(), st)
        tg = np.linspace(0.01, T - 0.01, 50)
        dt = 1e-6
        fd = (fit.evaluate(tg + dt) - fit.evaluate(tg - dt)) / (2 * dt)
        np.testing.assert_allclose(fit.evaluate(tg, 1), fd, atol=1e-5, rtol=1e-7)
        fd2 = (fit.evaluate(tg + dt, 1) - fit.evaluate(tg - dt, 1)) / (2 * dt)
        np.testing.assert_allclose(fit.evaluate(tg, 2), fd2, atol=1e-3, rtol=1e-6)
        assert max(d["fd_consistency"] for d in fit.derivative_diagnostics().values()) < 1e-6


# ---------------------------------------------------------------------------
# Time-base irregularity and missing samples (explicit handling)
# ---------------------------------------------------------------------------


def test_time_base_must_be_strictly_increasing_and_finite():
    t = np.arange(0.0, 0.1, 0.01)
    with pytest.raises(tf.TrajectoryFitError, match="strictly increasing"):
        history(np.r_[t[:5], t[4], t[6:]])
    with pytest.raises(tf.TrajectoryFitError, match="finite"):
        history(np.r_[t[:-1], np.nan])


def test_stride_must_lie_inside_the_recorded_time_base():
    t = np.arange(0.0, 0.6, 0.01)
    with pytest.raises(tf.TrajectoryFitError, match="beyond the recorded"):
        tf.fit_stride(history(t), stride(), fourier())


def test_long_gap_is_flagged_and_unsupported_spline_basis_is_underdetermined():
    t = np.arange(0.0, T + 1e-9, 0.005)
    valid = np.ones((t.size, 4), bool)
    valid[(t > 0.2) & (t < 0.42)] = False  # 31 % of the stride missing
    h = history(t, valid=valid)
    f0 = tf.fit_stride(h, stride(), spline(n=40, d=3, lam=0.0, m=2, gap=0.1))
    assert all(c.gap_flagged for c in f0.coordinate_fits)
    assert all(c.status == "underdetermined" for c in f0.coordinate_fits)  # B-splines with no data
    f1 = tf.fit_stride(h, stride(), spline(n=40, d=3, lam=1e-6, m=2, gap=0.1))
    assert all(c.status == "ok" and c.gap_flagged for c in f1.coordinate_fits)  # penalty bridges, flag stays
    rep = f1.report()
    assert all(r["gap_flagged"] for r in rep["coordinates"])
    assert rep["coordinates"][0]["max_gap_phase"] == pytest.approx(0.225 / T, abs=0.01)


def test_insufficient_samples_give_no_fit():
    t = np.arange(0.0, T + 1e-9, 0.1)  # 8 samples < 2*6+1 coefficients
    f = tf.fit_stride(history(t), stride(), fourier(n=6))
    assert all(c.status == "insufficient_samples" for c in f.coordinate_fits)
    assert np.all(np.isnan(f.evaluate(GRID)))


def test_explicit_weights_are_required_and_zero_weight_equals_missing():
    rng = np.random.default_rng(9)
    t = np.arange(0.0, T + 1e-9, 0.01)
    h0 = history(t)
    y = h0.values + rng.normal(0, 0.01, h0.values.shape)
    st = fourier(n=6).replace(weighting="explicit")
    with pytest.raises(tf.TrajectoryFitError, match="needs sample_weights"):
        tf.fit_stride(history(t, y), stride(), st)
    with pytest.raises(tf.TrajectoryFitError, match="weighting='uniform'"):
        tf.fit_stride(history(t, y), stride(), fourier(), sample_weights=np.ones(t.size))
    w = np.ones(t.size)
    w[10:20] = 0.0
    valid = np.ones(y.shape, bool)
    valid[10:20] = False
    a = tf.fit_stride(history(t, y), stride(), st, sample_weights=w)
    b = tf.fit_stride(history(t, y, valid), stride(), fourier(n=6))
    np.testing.assert_allclose(a.evaluate(GRID), b.evaluate(GRID), atol=1e-12)


# ---------------------------------------------------------------------------
# Stride definition without force data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source,definition", [
    ("force_plate", "vertical GRF threshold"),
    ("synthetic", "GRF > 20 N touchdown"),
    ("manual_kinematic", "COP onset"),
    ("marker_kinematic", "force-plate contact"),
    ("synthetic", "Fz threshold 50 N on load cell"),
])
def test_force_derived_stride_events_are_rejected(source, definition):
    with pytest.raises(tf.ProhibitedEventSourceError):
        tf.StrideWindow(0.0, T, "right", source, definition)


def test_unknown_event_source_and_bad_phase_rejected():
    with pytest.raises(tf.TrajectoryFitError, match="event_source"):
        tf.StrideWindow(0.0, T, "right", "accelerometer", "peak")
    with pytest.raises(tf.TrajectoryFitError, match="contralateral_phase"):
        tf.StrideWindow(0.0, T, "right", "synthetic", "x", 1.0)


def test_force_like_coordinates_are_rejected():
    with pytest.raises(tf.ProhibitedEventSourceError):
        history(np.arange(0, 0.1, 0.01), np.zeros((10, 1)), names=("RGroundReactionForce_y",), units=("m",))


def test_public_api_has_no_force_inputs():
    for name in tf.__all__:
        obj = getattr(tf, name)
        if inspect.isfunction(obj) or inspect.isclass(obj):
            try:
                params = inspect.signature(obj).parameters
            except (TypeError, ValueError):
                continue
            for p in params:
                assert not tf._looks_force_derived(p), (name, p)


def test_kinematic_events_define_strides_and_variability():
    t = np.arange(0.0, 4 * T, 0.004)  # the hip maximum at 0.175 s is within min_separation_s of the start
    h = history(t)
    ev = tf.coordinate_extremum_events(h, "hip_flexion_r", "max", min_separation_s=0.4)
    # true maximum of hip_flexion_r phase, from a dense grid
    g = np.linspace(0, T, 200001)
    tmax = g[np.argmax(truth(g)[0]["hip_flexion_r"])]
    assert ev.size == 3
    np.testing.assert_allclose(np.diff(ev), T, atol=1e-6)
    np.testing.assert_allclose(np.mod(ev, T), tmax, atol=2e-5)
    strides = tf.strides_from_events(ev, "right", "coordinate_extremum", "maximum of hip_flexion_r")
    assert len(strides) == 2 and not strides[0].approved
    fits = tf.fit_strides(h, strides, fourier(n=6))
    var = tf.stride_variability(fits)
    assert max(v["angle_rms_sd"] for v in var.values()) < 1e-6
    assert max(v["velocity_rms_sd"] for v in var.values()) < 1e-4


def _hip_record(n_strides=5, dt=0.005):
    t = np.arange(0.0, n_strides * T + 1e-9, dt)
    return t, truth(t)[0]["hip_flexion_r"]


def test_event_detector_rejects_noise_ripples_and_unverifiable_edge_events():
    """Regression: noisy local maxima away from the true peak are not events (sigma = 2 deg)."""
    t, y = _hip_record()
    clean = tf.coordinate_extremum_events(history(t, y[:, None], names=("hip_flexion_r",), units=("rad",)),
                                          "hip_flexion_r", "max", 0.5 * T)
    # true peaks at 0.175 + k T; the first lies within min_separation_s of the record start
    np.testing.assert_allclose(clean, 0.175 + T * np.arange(1, 5), atol=2e-3)
    rng = np.random.default_rng(12)
    raw_err, ref_err = [], []
    for _ in range(50):
        h = history(t, (y + rng.normal(0, math.radians(2.0), t.size))[:, None], names=("hip_flexion_r",),
                    units=("rad",))
        ev = tf.coordinate_extremum_events(h, "hip_flexion_r", "max", 0.5 * T)
        ev_ref = tf.coordinate_extremum_events(h, "hip_flexion_r", "max", 0.5 * T, refine_half_width_s=0.1)
        assert ev.size == clean.size and ev_ref.size == clean.size  # no spurious or missed events
        raw_err.append(np.diff(ev) - T)
        ref_err.append(np.diff(ev_ref) - T)
    rms_raw = np.sqrt(np.mean(np.concatenate(raw_err) ** 2))
    rms_ref = np.sqrt(np.mean(np.concatenate(ref_err) ** 2))
    # least-squares refinement over the peak averages the noise (observed ~29 ms -> ~5 ms)
    assert rms_ref < 0.4 * rms_raw and rms_ref < 0.010
    with pytest.raises(tf.TrajectoryFitError, match="refine_half_width_s"):
        tf.coordinate_extremum_events(h, "hip_flexion_r", "max", 0.5 * T, refine_half_width_s=0.0)


def test_event_detector_skips_invalid_samples():
    t, y = _hip_record(3)
    valid = np.ones((t.size, 1), bool)
    k = int(np.argmin(np.abs(t - (0.175 + T))))
    valid[k - 1:k + 2] = False  # the samples at the second peak are missing
    ev = tf.coordinate_extremum_events(history(t, np.where(valid, y[:, None], np.nan), valid,
                                               names=("hip_flexion_r",), units=("rad",)),
                                       "hip_flexion_r", "max", 0.5 * T)
    assert np.all(np.abs(ev - (0.175 + T)) > 0.004)  # never reported at a missing sample


def test_contralateral_phase_from_events():
    s = tf.strides_from_events([0.0, 0.7, 1.4], "right", "synthetic", "x", contralateral_events=[0.36, 1.05])
    assert s[0].contralateral_phase == pytest.approx(0.36 / 0.7)
    assert s[1].contralateral_phase == pytest.approx(0.35 / 0.7)


# ---------------------------------------------------------------------------
# Bilateral / foot-exchange mapping
# ---------------------------------------------------------------------------


def _bilateral_history(t, offset=0.0):
    q, _ = truth(t)
    ql, _ = truth(t + T / 2)
    names = ("hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l")
    vals = np.column_stack([q["hip_flexion_r"], ql["hip_flexion_r"] + offset, q["knee_angle_r"], ql["knee_angle_r"]])
    return history(t, vals, names=names, units=("rad",) * 4)


def test_bilateral_asymmetry_is_reported_not_imposed():
    t = np.arange(0.0, T + 1e-9, 0.005)
    sym = tf.fit_stride(_bilateral_history(t), stride(phi=0.5), fourier(n=6, drift=()))
    out = {tuple(r["pair"]): r for r in tf.bilateral_asymmetry(sym)}
    assert set(out) == {("hip_flexion_r", "hip_flexion_l"), ("knee_angle_r", "knee_angle_l")}
    assert all(r["angle_max_difference"] < 1e-10 and r["velocity_max_difference"] < 1e-8 for r in out.values())
    asym = tf.fit_stride(_bilateral_history(t, 0.05), stride(phi=0.5), fourier(n=6, drift=()))
    r = {tuple(r["pair"]): r for r in tf.bilateral_asymmetry(asym)}[("hip_flexion_r", "hip_flexion_l")]
    assert r["angle_rms_difference"] == pytest.approx(0.05, abs=1e-10)  # left/right kept as measured
    np.testing.assert_allclose(asym.fit("hip_flexion_l").residuals[asym.fit("hip_flexion_l").used], 0, atol=1e-10)
    with pytest.raises(tf.TrajectoryFitError, match="contralateral_phase"):
        tf.bilateral_asymmetry(tf.fit_stride(_bilateral_history(t), stride(),
                                             fourier(n=6, drift=())))


# ---------------------------------------------------------------------------
# Raw preservation, IK input, reporting, settings
# ---------------------------------------------------------------------------


def _fake_ik(t, coords, status):
    names = ("pelvis_tilt", "knee_angle_r", "pro_sup_r")
    return types.SimpleNamespace(
        trial_id="IKX", trial_sha256="abc", model_sha256="0123456789abcdef", timestamps_s=t,
        coordinate_names=names, coordinate_units=("rad", "rad", "rad"), free=(True, True, False),
        coordinates=coords, status=status, valid=np.array([s == "converged" for s in status]),
        coordinate_diagnostics=(types.SimpleNamespace(coordinate="knee_angle_r", range=(0.0, 1.2)),))


def test_from_ik_result_preserves_raw_values_and_excludes_failed_frames():
    t = np.arange(0.0, T + 1e-9, 0.01)
    q, _ = truth(t)
    coords = np.column_stack([0.1 * np.sin(2 * np.pi * t / T), q["knee_angle_r"], np.full(t.size, 1.48353)])
    status = ["converged"] * t.size
    status[5] = "underdetermined"
    status[9] = "not_converged"
    coords[12, :2] = np.nan
    status[12] = "no_markers"
    ik = _fake_ik(t, coords.copy(), tuple(status))
    h = tf.CoordinateHistory.from_ik_result(ik)
    assert h.coordinate_names == ("pelvis_tilt", "knee_angle_r")  # free coordinates only
    np.testing.assert_array_equal(h.values, coords[:, :2])  # bit-identical, NaN included
    assert not h.values.flags.writeable and not h.valid.flags.writeable
    assert list(np.flatnonzero(~h.valid[:, 0])) == [5, 9, 12]
    before = h.values.copy()
    fit = tf.fit_stride(h, stride(), fourier(n=6, drift=()))
    np.testing.assert_array_equal(h.values, before)
    np.testing.assert_array_equal(ik.coordinates, coords)
    assert fit.fit("knee_angle_r").n_missing == 3
    rd = fit.range_diagnostics(tf.ranges_from_ik_result(ik))
    assert rd[0]["coordinate"] == "knee_angle_r"
    tw = t[fit.fit("knee_angle_r").sample_index]
    qk = fit.evaluate(tw, 0, ("knee_angle_r",))[:, 0]
    assert rd[0]["n_above"] == int(np.sum(qk > 1.2)) > 0 and rd[0]["n_below"] == int(np.sum(qk < 0.0))


def test_report_contents_and_no_implicit_approval():
    t = np.arange(0.0, T + 1e-9, 0.01)
    fit = tf.fit_stride(history(t), stride(), spline(n=20, d=5, lam=1e-9))
    rep = fit.report(ranges={"knee_angle_r": (0.0, 2.0)})
    assert rep["schema"] == tf.REPORT_SCHEMA
    assert rep["force_data_used"] is False
    assert rep["scientific_settings_approved"] is False
    assert rep["settings"]["approved"] is False and rep["stride"]["approved"] is False
    row = rep["coordinates"][0]
    for key in ("rms_residual", "max_abs_residual", "effective_dof", "gcv", "boundary_jumps",
                "velocity_fd_consistency", "velocity_raw_fd_rms_difference", "n_missing", "dt_max_s"):
        assert key in row
    assert rep["range_diagnostics"][0]["n_above"] == 0
    fit.report_json()  # serializable


def test_settings_have_no_implicit_defaults_and_are_validated():
    with pytest.raises(TypeError):
        tf.FitSettings("fourier", n_harmonics=4)  # type: ignore[call-arg]
    with pytest.raises(tf.TrajectoryFitError):
        fourier(n=0)
    with pytest.raises(tf.TrajectoryFitError):
        spline(n=4, d=3)
    with pytest.raises(tf.TrajectoryFitError):
        spline(d=3, m=4)
    with pytest.raises(tf.TrajectoryFitError):
        fourier(lam=-1.0)
    with pytest.raises(tf.TrajectoryFitError):
        tf.FitSettings("fourier", 0.0, 2, (), "uniform", 0.2, "  ", n_harmonics=4)
    st = fourier().replace(approval_reference="hypothetical")
    assert st.approved and not fourier().approved


def test_smoothing_sensitivity_reports_monotone_effective_dof():
    rng = np.random.default_rng(10)
    t = np.arange(0.0, T + 1e-9, 0.005)
    h = history(t)
    noisy = history(t, h.values + rng.normal(0, 0.01, h.values.shape))
    out = tf.smoothing_sensitivity(noisy, stride(), spline(n=40, d=5, m=3), "smoothing", [1e-12, 1e-9, 1e-6])
    edf = [r["coordinates"]["knee_angle_r"]["effective_dof"] for r in out]
    assert all(np.diff(edf) < 0)
    assert out[0]["coordinates"]["knee_angle_r"]["max_angle_change"] == 0.0
    assert out[-1]["coordinates"]["knee_angle_r"]["max_velocity_change"] > 0.0
    out_n = tf.smoothing_sensitivity(noisy, stride(), fourier(), "n_harmonics", [4, 8])
    assert out_n[1]["coordinates"]["knee_angle_r"]["effective_dof"] == pytest.approx(17)


def test_angle_wrap_is_flagged():
    t = np.arange(0.0, T + 1e-9, 0.01)
    y = np.mod(3.0 + 0.5 * np.sin(2 * np.pi * t / T) + math.pi, 2 * math.pi) - math.pi
    f = tf.fit_stride(history(t, y[:, None], names=("pelvis_tilt",), units=("rad",)), stride(),
                      fourier(drift=()))
    assert f.fit("pelvis_tilt").possible_angle_wrap


# ---------------------------------------------------------------------------
# End to end from marker trials: force channels change nothing
# ---------------------------------------------------------------------------


def test_force_channels_in_the_marker_file_do_not_change_the_fit():
    """IK of the same markers with and without force channels in the file, then BIO-04: bit-identical."""
    b3 = pytest.importorskip("test_bio03_inverse_kinematics")
    import ik_fixtures as fx

    from running_contact_validation.biomechanics import inverse_kinematics as ik
    from running_contact_validation.biomechanics.mocap import (
        FrameDeclaration,
        TrialMetadata,
    )
    from running_contact_validation.biomechanics.mocap_adapters import (
        marker_trial_from_export,
    )

    rate = 50.0
    poses = fx.running_poses(round(T * rate) + 1, rate)
    frame = FrameDeclaration("lab", ("forward", "left", "up"))
    p_src = b3.synth(poses) @ frame.matrix_to_source().T * 1000.0
    meta = TrialMetadata("BIO04-F", "SYN03", "overground")
    fits, events = [], []
    for with_force in (False, True):
        exp = b3._export(p_src, with_force)
        exp = dataclasses.replace(exp, point_rate_hz=rate, timestamps=np.arange(p_src.shape[0]) / rate)
        trial = marker_trial_from_export(exp, metadata=meta, anthropometry=b3.ANTHRO, frame=frame).in_units("m", "s")
        res = ik.solve_inverse_kinematics(trial, b3.TEMPLATE_XML, b3.mapping(), b3.settings())
        h = tf.CoordinateHistory.from_ik_result(res)
        st = tf.FitSettings("fourier", 0.0, 2, ("pelvis_tx",), "uniform", 0.2, "fixture", n_harmonics=8)
        fits.append(tf.fit_stride(h, stride(), st))
        events.append(tf.coordinate_extremum_events(h, "hip_flexion_r", "max", 0.4))
    assert fits[0].ok
    for a, b in zip(fits[0].coordinate_fits, fits[1].coordinate_fits, strict=True):
        np.testing.assert_array_equal(a.coefficients, b.coefficients)
    np.testing.assert_array_equal(events[0], events[1])
    # And the fitted kinematics reproduce the known synthetic poses.
    tg = np.arange(len(poses)) / rate
    for name in ("hip_flexion_r", "knee_angle_l", "pelvis_tilt"):
        q_true = np.array([p[name] for p in poses])
        np.testing.assert_allclose(fits[0].evaluate(tg, 0, (name,))[:, 0], q_true, atol=1e-8)
    assert fits[0].fit("pelvis_tx").drift_rate == pytest.approx(3.5, abs=1e-8)


# ---------------------------------------------------------------------------
# Approved configuration (D13 Q1-Q6; spec Section 38, PR #52 review 6208631807)
# ---------------------------------------------------------------------------


def test_approved_constants_match_section_38():
    assert tf.APPROVAL_D13_Q1_Q6.startswith("PR #52 review 6208631807")
    assert tf.APPROVED_REFERENCE_SIDE == "right" and tf.APPROVED_EVENT_REFINE_HALF_WIDTH_S == 0.1
    g = np.array(tf.APPROVED_LAMBDA_GRID)
    assert g[0] == pytest.approx(1e-16) and g[-1] == pytest.approx(1e-6) and g.size == 21
    np.testing.assert_allclose(np.diff(np.log10(g)), 0.5)
    assert tf.APPROVED_MAX_KNOT_SPACING_S == 0.01
    th = tf.APPROVED_FLAG_THRESHOLDS
    assert th["rms_residual_rad"] == pytest.approx(math.radians(2.0)) and th["rms_residual_m"] == 0.005
    assert (th["max_gap_phase"], th["end_mismatch_factor"], th["stride_duration_relative"],
            th["min_continuity_order"]) == (0.10, 3.0, 0.03, 2)


def test_approved_fit_settings():
    st = tf.approved_fit_settings(0.7, NAMES, "test")
    assert st.approved and st.approval_reference == tf.APPROVAL_D13_Q1_Q6
    assert (st.family, st.spline_degree, st.penalty_order, st.n_intervals) == ("periodic_spline", 5, 3, 70)
    assert st.weighting == "uniform" and st.max_gap_phase == 0.10
    assert st.linear_drift_coordinates == ("pelvis_tx",)  # overground and treadmill alike (Q5)
    assert st.continuity_order == 4
    assert tf.approved_fit_settings(0.705, ("knee_angle_r",), "t").n_intervals == 71  # spacing <= 10 ms
    assert tf.approved_fit_settings(0.705, ("knee_angle_r",), "t").linear_drift_coordinates == ()


def _noisy_multi_stride(n_strides=4, sigma_deg=1.0, seed=21):
    t = np.arange(0.0, n_strides * T + 1e-9, 0.005)
    q, _ = truth(t)
    ql, _ = truth(t + T / 2)
    names = ("hip_flexion_r", "hip_flexion_l", "knee_angle_r", "pelvis_tx")
    clean = np.column_stack([q["hip_flexion_r"], ql["hip_flexion_r"], q["knee_angle_r"], q["pelvis_tx"]])
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, math.radians(sigma_deg), clean.shape)
    noise[:, 3] = rng.normal(0, 0.002, t.size)  # 2 mm on the translation
    return t, names, clean, history(t, clean + noise, names=names, units=("rad", "rad", "rad", "m"))


def test_approved_strides_use_refined_right_hip_maximum():
    _t, _names, _clean, h = _noisy_multi_stride()
    strides = tf.approved_strides(h, 0.5 * T)
    assert len(strides) == 2  # peaks at 0.875, 1.575, 2.275 s (0.175 s is too close to the start)
    for s in strides:
        assert s.approved and s.reference_side == "right" and s.event_source == "coordinate_extremum"
        assert s.duration_s == pytest.approx(T, abs=0.01)
        assert s.contralateral_phase == pytest.approx(0.5, abs=0.02)


def test_gcv_selection_is_per_coordinate_and_recorded():
    _t, names, _clean, h = _noisy_multi_stride()
    st = tf.approved_fit_settings(T, names, "test")
    fit = tf.fit_stride_gcv(h, stride(), st, tf.APPROVED_LAMBDA_GRID)
    sel = fit.smoothing_selection
    assert sel["grid"] == list(tf.APPROVED_LAMBDA_GRID)
    for c in fit.coordinate_fits:
        k = int(np.argmin(sel["coordinates"][c.name]["gcv"]))
        assert c.smoothing == tf.APPROVED_LAMBDA_GRID[k]
        assert not sel["coordinates"][c.name]["at_grid_edge"]
        # the selected fit is the one fit_stride gives with that lam
        ref = tf.fit_stride(h, stride(), st.replace(smoothing=c.smoothing)).fit(c.name)
        np.testing.assert_array_equal(ref.coefficients, c.coefficients)
    # GCV beats the raw noise and lands near the best grid value (truth known here)
    q, _v = truth(GRID)
    err = np.sqrt(np.mean((fit.evaluate(GRID, 0, ("knee_angle_r",))[:, 0] - q["knee_angle_r"]) ** 2))
    assert err < 0.5 * math.radians(1.0)
    errs = [np.sqrt(np.mean((tf.fit_stride(h, stride(), st.replace(smoothing=lam)).evaluate(GRID, 0, ("knee_angle_r",))
                             [:, 0] - q["knee_angle_r"]) ** 2)) for lam in tf.APPROVED_LAMBDA_GRID]
    assert err <= 1.5 * min(errs)
    rep = fit.report()
    assert rep["scientific_settings_approved"] is False  # the stride() fixture is not an approved stride
    assert rep["smoothing_selection"]["rule"].startswith("minimum GCV")
    with pytest.raises(tf.TrajectoryFitError, match="lambda_grid"):
        tf.fit_stride_gcv(h, stride(), st, [1e-9])


def test_fit_strides_approved_end_to_end_and_quality_flags():
    _t, _names, _clean, h = _noisy_multi_stride()
    strides = tf.approved_strides(h, 0.5 * T)
    fits = tf.fit_strides_approved(h, strides)
    assert all(f.ok for f in fits)
    assert all(f.report()["scientific_settings_approved"] for f in fits)
    assert fits[0].fit("pelvis_tx").drift_rate == pytest.approx(3.5, abs=0.02)
    flags = tf.quality_flags(fits, ranges={"knee_angle_r": (0.0, 2.1)})
    assert flags["approval_reference"] == tf.APPROVAL_D13_Q1_Q6
    for s in flags["strides"]:
        assert not s["duration_flagged"] and not s["continuity_flagged"]
        assert all(v == [] for v in s["coordinates"].values()), s["coordinates"]


def test_quality_flags_trigger_on_their_conditions():
    t, names, _clean, h = _noisy_multi_stride()
    st = tf.approved_fit_settings(T, names, "test")
    # wrong stride duration (+80 ms): duration and boundary flags; tight range: out_of_range;
    # over-smoothing: residual
    good = tf.fit_stride_gcv(h, stride(0.875, 0.875 + T), st, tf.APPROVED_LAMBDA_GRID)
    bad_t = tf.fit_stride_gcv(h, stride(0.875, 0.875 + T + 0.08), st, tf.APPROVED_LAMBDA_GRID)
    smooth = tf.fit_stride(h, stride(0.875, 0.875 + T), st.replace(smoothing=1e-4))
    f = tf.quality_flags([good, bad_t, smooth], ranges={"knee_angle_r": (0.0, 1.5)})
    g, b, sm = f["strides"]
    assert "out_of_range" in g["coordinates"]["knee_angle_r"]
    assert b["duration_flagged"] and not g["duration_flagged"]
    # observed end mismatch / RMS residual: 4.1, 5.7, 6.0 (threshold 3) for the three angles
    assert all("end_mismatch" in b["coordinates"][n] for n in ("hip_flexion_r", "hip_flexion_l", "knee_angle_r"))
    assert "rms_residual" in sm["coordinates"]["knee_angle_r"]
    valid = h.valid.copy()
    valid[(t > 1.0) & (t < 1.1)] = False
    gap = tf.fit_stride(history(t, h.values, valid, names=names, units=h.coordinate_units),
                        stride(0.875, 0.875 + T), st.replace(smoothing=1e-10))
    assert "gap" in tf.quality_flags([gap])["strides"][0]["coordinates"]["knee_angle_r"]
    cubic1 = tf.FitSettings("periodic_spline", 1e-9, 1, (), "uniform", 0.1, "t", spline_degree=1, n_intervals=40)
    lin = tf.fit_stride(h, stride(0.875, 0.875 + T), cubic1, ("knee_angle_r",))
    assert tf.quality_flags([lin])["strides"][0]["continuity_flagged"]
