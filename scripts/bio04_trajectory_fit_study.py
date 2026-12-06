"""BIO-04 candidate benchmark: periodic smoothing families on synthetic noisy joint trajectories.

Compares the candidate fitting families of
``running_contact_validation.biomechanics.trajectory_fitting`` (D13 is
unresolved; nothing here selects a production default). All data are
synthetic; no force data exist in this study.

Truths (one 0.7 s stride, knee-like angle, rad):

* ``smooth``: band-limited (harmonics <= 4);
* ``sharp``: ``smooth`` plus a periodized Gaussian bump of width 0.025 stride
  (~18 ms) and amplitude 0.08 rad, a stand-in for an impact transient that no
  low-order basis represents exactly.

Sampling: 200 Hz over the closed stride; ``irregular`` adds +-30 % timing
jitter and drops 10 % of samples at random plus one 25 ms gap. Gaussian noise
sigma in {0.5, 2} deg. Each configuration uses the same 100 noise
realizations for every candidate.

Metrics, over a dense phase grid: RMS angle error (deg), RMS velocity error
(deg/s), absolute peak-velocity error (deg/s), mean RMS residual (deg) and
effective DOF. "oracle" is the candidate setting with the lowest mean angle
MSE (not available in practice); "GCV" picks, per realization, the setting
with the lowest GCV score in each family.

Usage::

    uv run python scripts/bio04_trajectory_fit_study.py [--reps 100] [--json out.json] [--events-only]

The event and period-error studies (Q1) run after the family benchmark
(or alone with ``--events-only``).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from running_contact_validation.biomechanics import trajectory_fitting as tf

T = 0.7
DEG = 180.0 / math.pi
GRID = np.linspace(0.0, T, 1401)


def truth(kind: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 2 * np.pi / T
    p = w * t
    q = 0.9 + 0.75 * np.sin(p + 1.2) + 0.2 * np.cos(2 * p + 0.3) + 0.05 * np.sin(4 * p)
    v = w * (0.75 * np.cos(p + 1.2) - 0.4 * np.sin(2 * p + 0.3) + 0.2 * np.cos(4 * p))
    if kind == "sharp":
        a, s, c = 0.08, 0.025, 0.12
        tau = t / T
        for k in (-1, 0, 1):
            d = tau - c - k
            g = a * np.exp(-0.5 * (d / s) ** 2)
            q = q + g
            v = v + g * (-d / s ** 2) / T
    return q, v


def sampling(kind: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    dt = 1.0 / 200.0
    t = np.arange(0.0, T + 1e-9, dt)
    ok = np.ones(t.size, bool)
    if kind == "irregular":
        t[1:-1] += rng.uniform(-0.3, 0.3, t.size - 2) * dt
        ok = rng.random(t.size) > 0.10
        ok[(t > 0.40) & (t < 0.425)] = False
    return t, ok


def candidates() -> dict[str, list[tf.FitSettings]]:
    base = {"linear_drift_coordinates": (), "weighting": "uniform", "max_gap_phase": 0.1,
            "description": "BIO-04 benchmark candidate (not approved)"}
    return {
        "fourier": [tf.FitSettings("fourier", 0.0, 2, n_harmonics=n, **base) for n in (4, 6, 8, 10, 12, 15, 20, 25)],
        "spline3_m2": [tf.FitSettings("periodic_spline", lam, 2, spline_degree=3, n_intervals=70, **base)
                       for lam in np.logspace(-12, -5, 15)],
        "spline5_m3": [tf.FitSettings("periodic_spline", lam, 3, spline_degree=5, n_intervals=70, **base)
                       for lam in np.logspace(-16, -8, 17)],
    }


def label(st: tf.FitSettings) -> str:
    return f"N={st.n_harmonics}" if st.family == "fourier" else f"lam={st.smoothing:.1e}"


def run(reps: int) -> dict:
    out = {}
    cands = candidates()
    for truth_kind in ("smooth", "sharp"):
        qg, vg = truth(truth_kind, GRID)
        for samp in ("regular", "irregular"):
            for sigma_deg in (0.5, 2.0):
                key = f"{truth_kind}/{samp}/sigma={sigma_deg}deg"
                rng = np.random.default_rng(20261205)
                t, ok = sampling(samp, rng)
                q, _ = truth(truth_kind, t)
                noise = rng.normal(0.0, sigma_deg / DEG, (reps, t.size))
                stride = tf.StrideWindow(0.0, T, "right", "synthetic", "known synthetic period")
                # raw three-point finite-difference velocity error (reference)
                fd_err = []
                res_fam = {}
                for fam, sts in cands.items():
                    errs = np.zeros((len(sts), reps, 4))  # q mse, v mse, peak v err, rms residual
                    gcv = np.zeros((len(sts), reps))
                    edf = np.zeros(len(sts))
                    for r in range(reps):
                        y = np.where(ok, q + noise[r], np.nan)
                        h = tf.CoordinateHistory("BENCH", "synthetic", t, ("knee_angle_r",), ("rad",),
                                                 y[:, None], ok[:, None], "BIO-04 benchmark")
                        if fam == "fourier":
                            fd_err.append(_raw_fd_rms(t, y, ok, truth_kind))
                        for i, st in enumerate(sts):
                            f = tf.fit_stride(h, stride, st)
                            cf = f.fit("knee_angle_r")
                            qa, va = f.evaluate(GRID)[:, 0], f.evaluate(GRID, 1)[:, 0]
                            errs[i, r] = (np.mean((qa - qg) ** 2), np.mean((va - vg) ** 2),
                                          abs(np.max(np.abs(va)) - np.max(np.abs(vg))), cf.rms_residual)
                            gcv[i, r] = cf.gcv
                            edf[i] = cf.effective_dof
                    mean = errs.mean(axis=1)
                    best = int(np.argmin(mean[:, 0]))
                    pick = np.argmin(gcv, axis=0)
                    sel = errs[pick, np.arange(reps)]
                    res_fam[fam] = {
                        "sweep": [{"setting": label(st), "effective_dof": float(edf[i]),
                                   "angle_rmse_deg": float(math.sqrt(mean[i, 0]) * DEG),
                                   "velocity_rmse_deg_s": float(math.sqrt(mean[i, 1]) * DEG),
                                   "peak_velocity_error_deg_s": float(mean[i, 2] * DEG),
                                   "rms_residual_deg": float(mean[i, 3] * DEG)} for i, st in enumerate(sts)],
                        "oracle": label(sts[best]),
                        "oracle_angle_rmse_deg": float(math.sqrt(mean[best, 0]) * DEG),
                        "oracle_velocity_rmse_deg_s": float(math.sqrt(mean[best, 1]) * DEG),
                        "gcv_angle_rmse_deg": float(math.sqrt(sel[:, 0].mean()) * DEG),
                        "gcv_velocity_rmse_deg_s": float(math.sqrt(sel[:, 1].mean()) * DEG),
                        "gcv_peak_velocity_error_deg_s": float(sel[:, 2].mean() * DEG),
                        "gcv_rms_residual_deg": float(sel[:, 3].mean() * DEG),
                        "gcv_choices": sorted({label(sts[i]) for i in pick}),
                    }
                out[key] = {"n_samples": int(ok.sum()), "raw_fd_velocity_rmse_deg_s": float(np.mean(fd_err) * DEG),
                            "families": res_fam}
    return out


def _raw_fd_rms(t, y, ok, kind) -> float:
    k = np.arange(1, t.size - 1)
    m = ok[k - 1] & ok[k] & ok[k + 1]
    k = k[m]
    t0, t1, t2 = t[k - 1], t[k], t[k + 1]
    d = (-(t2 - t1) / ((t1 - t0) * (t2 - t0)) * y[k - 1]
         + ((t2 - t1) - (t1 - t0)) / ((t1 - t0) * (t2 - t1)) * y[k]
         + (t1 - t0) / ((t2 - t1) * (t2 - t0)) * y[k + 1])
    return float(np.sqrt(np.mean((d - truth(kind, t1)[1]) ** 2)))


def event_study(reps: int) -> list[dict]:
    """Stride-duration error of the candidate kinematic event detector (Q1).

    Five 0.7 s strides at 200 Hz of the band-limited hip/knee truths of the
    unit tests, Gaussian noise sigma in {0.5, 2} deg. For each event
    definition and refinement half-width, the RMS and max error of the
    detected stride durations (differences of consecutive events) against T,
    and the number of realizations whose event count differs from the
    noise-free count (spurious or missed events).
    """
    t = np.arange(0.0, 5 * T + 1e-9, 0.005)
    p = 2 * np.pi / T * t
    sig = {"hip_flexion_r": 0.35 + 0.55 * np.sin(p) + 0.08 * np.cos(2 * p) - 0.03 * np.sin(3 * p),
           "knee_angle_r": 0.9 + 0.75 * np.sin(p + 1.2) + 0.2 * np.cos(2 * p + 0.3) + 0.05 * np.sin(4 * p)}

    def detect(y, name, kind, hw):
        h = tf.CoordinateHistory("EV", "synthetic", t, (name,), ("rad",), y[:, None], np.ones((t.size, 1), bool),
                                 "BIO-04 event study")
        return tf.coordinate_extremum_events(h, name, kind, 0.5 * T, hw)

    rng = np.random.default_rng(20261206)
    out = []
    for name, kind in (("hip_flexion_r", "max"), ("knee_angle_r", "min")):
        for hw in (None, 0.03, 0.06, 0.1):
            n0 = detect(sig[name], name, kind, hw).size
            for sd in (0.5, 2.0):
                errs, bad = [], 0
                for _ in range(reps):
                    ev = detect(sig[name] + rng.normal(0.0, sd / DEG, t.size), name, kind, hw)
                    if ev.size == n0:
                        errs.append(np.diff(ev) - T)
                    else:
                        bad += 1
                e = np.concatenate(errs) if errs else np.array([math.nan])
                out.append({"event": f"{kind} of {name}", "refine_half_width_s": hw, "sigma_deg": sd,
                            "duration_rms_error_ms": float(1e3 * np.sqrt(np.mean(e ** 2))),
                            "duration_max_error_ms": float(1e3 * np.max(np.abs(e))),
                            "wrong_event_count": f"{bad}/{reps}"})
    return out


def period_error_study() -> list[dict]:
    """Fit distortion caused by a wrong stride duration (Q1): noise-free, smooth truth.

    The stride window is [0, T + dT] on 200 Hz samples of the true T-periodic
    knee-like angle; the fit (quintic periodic spline, n = 70, lam = 0) is
    forced to period T + dT. Reported: RMS angle/velocity error over the true
    stride (phase-matched) and the RMS residual.
    """
    t = np.arange(0.0, 2 * T, 0.005)
    q, _ = truth("smooth", t)
    out = []
    for d_ms in (1.0, 2.0, 5.0, 10.0, 20.0):
        Tw = T + d_ms * 1e-3
        h = tf.CoordinateHistory("PE", "synthetic", t, ("knee_angle_r",), ("rad",), q[:, None],
                                 np.ones((t.size, 1), bool), "BIO-04 period-error study")
        st = tf.FitSettings("periodic_spline", 0.0, 3, (), "uniform", 0.1, "BIO-04 benchmark candidate (not approved)",
                            spline_degree=5, n_intervals=70)
        f = tf.fit_stride(h, tf.StrideWindow(0.0, Tw, "right", "synthetic", "perturbed period"), st)
        g = np.linspace(0.0, T, 1401, endpoint=False)
        qg, vg = truth("smooth", g)
        out.append({"duration_error_ms": d_ms,
                    "angle_rmse_deg": float(np.sqrt(np.mean((f.evaluate(g)[:, 0] - qg) ** 2)) * DEG),
                    "velocity_rmse_deg_s": float(np.sqrt(np.mean((f.evaluate(g, 1)[:, 0] - vg) ** 2)) * DEG),
                    "rms_residual_deg": f.fit("knee_angle_r").rms_residual * DEG})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--json", default=None)
    ap.add_argument("--events-only", action="store_true", help="run only the event and period-error studies")
    a = ap.parse_args()
    res = {} if a.events_only else run(a.reps)
    if res:
        print("| case | raw FD vel RMSE (deg/s) | family | oracle | oracle angle / vel RMSE | GCV angle / vel RMSE "
              "| GCV peak-vel err | GCV resid RMS |")
        print("|---|---|---|---|---|---|---|---|")
    for key, r in res.items():
        for fam, f in r["families"].items():
            print(f"| {key} | {r['raw_fd_velocity_rmse_deg_s']:.1f} | {fam} | {f['oracle']} | "
                  f"{f['oracle_angle_rmse_deg']:.3f} / {f['oracle_velocity_rmse_deg_s']:.2f} | "
                  f"{f['gcv_angle_rmse_deg']:.3f} / {f['gcv_velocity_rmse_deg_s']:.2f} | "
                  f"{f['gcv_peak_velocity_error_deg_s']:.2f} | {f['gcv_rms_residual_deg']:.3f} |")
    ev = event_study(3 * a.reps)
    print("\n| event | refine half-width (s) | sigma (deg) | T RMS error (ms) | T max error (ms) | wrong count |")
    print("|---|---|---|---|---|---|")
    for r in ev:
        print(f"| {r['event']} | {r['refine_half_width_s']} | {r['sigma_deg']} | {r['duration_rms_error_ms']:.1f} | "
              f"{r['duration_max_error_ms']:.1f} | {r['wrong_event_count']} |")
    pe = period_error_study()
    print("\n| T error (ms) | angle RMSE (deg) | velocity RMSE (deg/s) | RMS residual (deg) |")
    print("|---|---|---|---|")
    for r in pe:
        print(f"| {r['duration_error_ms']} | {r['angle_rmse_deg']:.3f} | {r['velocity_rmse_deg_s']:.2f} | "
              f"{r['rms_residual_deg']:.3f} |")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"families": res, "events": ev, "period_error": pe}, fh, indent=1)


if __name__ == "__main__":
    main()
