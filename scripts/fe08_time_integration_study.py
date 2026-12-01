"""FE-08 study: candidate implicit time integrators for the foam FE dynamics.

Run inside the FE container from the repository root::

    docker compose run --rm fe python3 scripts/fe08_time_integration_study.py [section ...]

Sections (default: all): ``spectral``, ``vibration``, ``free``, ``viscous``,
``impact``. Prints the Markdown tables used in the FE-08 pull request.

Candidates compared (``running_contact_validation.solvers.implicit_dynamics``):
trapezoidal Newmark, implicit midpoint (= generalized-alpha ``rho_inf = 1``),
HHT-alpha, generalized-alpha (``rho_inf = 0.9, 0.8, 0.5``) and first-order
damped Newmark. All benchmark parameters are SYNTHETIC
(``tests/benchmarks/dynamics_problems.py``); nothing is fitted to measured
running data, and no scheme is selected here (spec Section 25.6 item 4).
Units: m, s, kg, Pa, N, J.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import scipy.linalg as sla

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

import dynamics_problems as dp

from running_contact_validation.solvers.implicit_dynamics import (
    Scheme,
    angular_momentum,
    integrate,
    linear_momentum,
    spectral_properties,
)

SCHEMES = [
    Scheme.average_acceleration(),
    Scheme.midpoint(),
    Scheme.hht(0.1),
    Scheme.generalized_alpha(0.9),
    Scheme.generalized_alpha(0.8),
    Scheme.generalized_alpha(0.5),
    Scheme.newmark_damped(0.6),
]
IMPACT_SCHEMES = [
    Scheme.average_acceleration(),
    Scheme.midpoint(),
    Scheme.hht(0.1),
    Scheme.generalized_alpha(0.8),
    Scheme.generalized_alpha(0.5),
]


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def spectral():
    print("### Linear amplification analysis (undamped SDOF, Omega = omega dt)\n")
    rows = []
    for s in SCHEMES:
        r = [s.name, str(s.order), f"{spectral_properties(s, 1e9)['rho']:.3f}"]
        for W in (0.1, 0.5, 1.0):
            p = spectral_properties(s, W)
            r.append(f"{p['xi_bar']:.2e} / {p['period_error']:.2e}")
        rows.append(r)
    table(
        ["scheme", "order", "rho_inf", "xi_bar / dT/T at 0.1", "at 0.5", "at 1.0"],
        rows,
    )


def vibration(block, sys, w, phi):
    print("### Elastic free vibration, lowest mode (small amplitude, no contact)\n")
    T = 2 * math.pi / w[0]
    print(
        f"Mesh {dp.MESH[0]}x{dp.MESH[1]} P1 triangles, {sys.n} dofs; reference "
        f"omega_1 = {w[0]:.3f} rad/s (f_1 = {w[0] / 2 / math.pi:.2f} Hz) from K0 phi = omega^2 M phi.\n"
    )
    rows = []
    for s in SCHEMES:
        errs = []
        for N in (10, 20, 40, 80):
            tr = integrate(sys, s, np.zeros(sys.n), 1e-3 * phi[:, 0], T / N, 4 * N)
            wb = dp.modal_frequency(tr, sys, phi[:, 0], w[0])
            pred = (
                1.0 / (1.0 + spectral_properties(s, w[0] * T / N)["period_error"]) - 1.0
            )
            errs.append((N, wb / w[0] - 1.0, pred))
        rate = math.log2(abs(errs[-2][1] / errs[-1][1]))
        rows.append(
            [s.name] + [f"{e:.2e} ({p:.2e})" for _, e, p in errs] + [f"{rate:.2f}"]
        )
    table(
        ["scheme", "N=10 (analytic)", "N=20", "N=40", "N=80", "order"],
        rows,
    )


def free_flight(block, sys, w, phi, eta=0.0, title="Large-amplitude free flight"):
    print(
        f"### {title} (rotation 50 rad/s + translation + mode-1 deformation, eta = {eta} Pa s)\n"
    )
    T1 = 2 * math.pi / w[0]
    amp = (
        w[0] * 1.5e-3 / np.abs(phi[:, 0]).max()
    )  # ~1.5 mm modal displacement amplitude
    u0, v0 = dp.spin_state(sys, phi[:, 0], 50.0, (0.5, -0.3), amp)
    X = sys.reference_positions
    rows = []
    for s in SCHEMES:
        for N in (20, 40, 80):
            tr = integrate(sys, s, u0, v0, T1 / N, 3 * N)
            E0 = tr.energy[0]
            P = np.array([linear_momentum(sys.mass, v) for v in tr.v])
            L = np.array(
                [angular_momentum(sys.mass, X, u, v) for u, v in zip(tr.u, tr.v)]
            )
            pscale = np.abs(sys.mass @ v0).sum()
            r = [
                s.name,
                str(N),
                f"{np.max(np.abs(tr.energy - E0)) / E0:.2e}",
                f"{tr.algorithmic_dissipation[-1] / E0:+.2e}",
            ]
            if eta > 0:
                loss = E0 - tr.energy[-1]
                r += [
                    f"{tr.viscous_work[-1] / E0:.4f}",
                    f"{tr.algorithmic_dissipation[-1] / loss:+.2e}",
                ]
            r += [
                f"{np.max(np.abs(P - P[0])) / pscale:.1e}",
                f"{np.max(np.abs(L - L[0])) / abs(L[0]):.1e}",
                f"{tr.newton_iterations.mean():.2f}/{tr.newton_iterations.max()}",
                f"{tr.runtime_s:.2f}",
            ]
            rows.append(r)
    head = ["scheme", "steps/T1", "max abs(E-E0)/E0", "D_alg/E0"]
    if eta > 0:
        head += ["int D dt / E0", "D_alg / (E0-E)"]
    head += ["max dP / sum abs(Mv)", "max dL/L0", "Newton mean/max", "runtime [s]"]
    table(head, rows)


IMPACT_DTS = (4e-5, 2e-5, 1e-5, 5e-6)
IMPACT_CASES = [
    ("penalty", 10.0),
    ("penalty", 100.0),
    ("penalty", 1000.0),
    ("exact", None),
]


def _label(enf, kap):
    return "exact" if kap is None else f"penalty kappa={kap:g}"


def impact(block):
    T_end = 1.5e-3
    print(
        "### Impact on the rigid plane (rigid downward velocity 1 m/s, initial gap 0.2 mm, "
        f"no gravity, {T_end * 1e3:g} ms; block separates at about 1.1 ms)\n"
    )
    P = dp.impact_problem(block, "penalty", kappa=10.0)
    d = dp.boundary_dofs(block.V, dp.bottom, 1)
    m_node = float(np.asarray(P.sys.mass.sum(axis=1)).ravel()[d].max())
    # At u = 0 the bottom face is separated, so K0 has no penalty term.
    K0 = P.sys.tangent(np.zeros(P.sys.n), np.zeros(P.sys.n), 0.0, 1.0, 0.0).toarray()
    w_max = math.sqrt(sla.eigh(K0, P.sys.mass.toarray(), eigvals_only=True).max())
    print(
        f"Highest elastic mesh frequency omega_max = {w_max:.3g} rad/s. Penalty contact frequency "
        "omega_c = sqrt(k_n b_c h / m_node) (largest bottom-node row-sum mass):\n"
    )
    for kap in (10.0, 100.0, 1000.0):
        kn = dp.impact_problem(block, "penalty", kappa=kap).k_n
        wc = math.sqrt(kn * 0.09 * dp.L / dp.MESH[0] / m_node)
        print(
            f"- kappa = {kap:g}: k_n = {kn:.3g} Pa/m, omega_c = {wc:.3g} rad/s, "
            f"omega_c dt = {wc * 1e-5:.2g} at dt = 1e-5 s"
        )
    print()
    results = {}
    for eta in (0.0, dp.ETA):
        for enf, kap in IMPACT_CASES:
            for s in IMPACT_SCHEMES:
                for dt in IMPACT_DTS:
                    Pi = dp.impact_problem(block, enf, kappa=kap or 1.0, eta=eta)
                    tr = integrate(
                        Pi.sys,
                        s,
                        Pi.u0,
                        Pi.v0,
                        dt,
                        round(T_end / dt),
                        bounds=Pi.bounds,
                        raise_on_failure=False,
                    )
                    results[(eta, enf, kap, s.name, dt)] = (
                        None if tr.failed else dp.impact_metrics(tr, Pi),
                        tr.failure,
                    )
    for eta in (0.0, dp.ETA):
        print(f"#### Rebound ratio vy_end / v_impact, eta = {eta:g} Pa s\n")
        rows = []
        for enf, kap in IMPACT_CASES:
            for s in IMPACT_SCHEMES:
                r = [_label(enf, kap), s.name]
                for dt in IMPACT_DTS:
                    m, why = results[(eta, enf, kap, s.name, dt)]
                    r.append("FAILED" if m is None else f"{m.rebound_ratio:.4f}")
                rows.append(r)
        table(["contact", "scheme"] + [f"dt={dt:.0e}" for dt in IMPACT_DTS], rows)
        print(f"#### Diagnostics at dt = 1e-5 s, eta = {eta:g} Pa s\n")
        rows = []
        for enf, kap in IMPACT_CASES:
            for s in IMPACT_SCHEMES:
                m, why = results[(eta, enf, kap, s.name, 1e-5)]
                if m is None:
                    rows.append([_label(enf, kap), s.name, "FAILED: " + why] + [""] * 8)
                    continue
                rows.append(
                    [
                        _label(enf, kap),
                        s.name,
                        f"{(m.t_release - m.t_contact) * 1e3:.3f}",
                        f"{m.max_penetration * 1e6:.2f}",
                        f"{m.peak_force:.0f}",
                        str(m.contact_episodes),
                        f"{m.energy_ratio:.3f}",
                        f"{m.alg_dissipation:+.3f}",
                        f"{m.contact_work:+.3f}",
                        f"{m.newton_mean:.2f}/{m.newton_max}/{m.pdas_switches}",
                        f"{m.runtime_s:.2f}",
                    ]
                )
        table(
            [
                "contact",
                "scheme",
                "contact dur. [ms]",
                "max pen. [um]",
                "peak F [N]",
                "episodes",
                "E_end/E0",
                "D_alg/E0",
                "W_c/E0",
                "Newton mean/max/PDAS",
                "runtime [s]",
            ],
            rows,
        )
    print("#### Peak contact force [N] versus dt (eta = 40 Pa s, midpoint)\n")
    rows = []
    for enf, kap in IMPACT_CASES:
        r = [_label(enf, kap)]
        for dt in IMPACT_DTS:
            m, _ = results[(dp.ETA, enf, kap, "midpoint", dt)]
            r.append("FAILED" if m is None else f"{m.peak_force:.0f}")
        rows.append(r)
    table(["contact"] + [f"dt={dt:.0e}" for dt in IMPACT_DTS], rows)


def main(argv):
    sections = argv or ["spectral", "vibration", "free", "viscous", "impact"]
    if "spectral" in sections:
        spectral()
    block = dp.make_block()
    if {"vibration", "free", "viscous"} & set(sections):
        sys0 = dp.system(block)
        w, phi = dp.lowest_modes(sys0, 1)
    if "vibration" in sections:
        vibration(block, sys0, w, phi)
    if "free" in sections:
        free_flight(block, sys0, w, phi)
    if "viscous" in sections:
        sysv = dp.system(block, dp.ETA)
        free_flight(block, sysv, w, phi, eta=dp.ETA, title="Viscous free flight")
    if "impact" in sections:
        impact(block)


if __name__ == "__main__":
    main(sys.argv[1:])
