"""FE-07 study: carbon-plate beam theory and perfectly bonded beam-foam coupling.

Run inside the FE container from the repository root::

    docker compose run --rm fe python3 scripts/fe07_plate_study.py [synthetic|realistic|all]

Prints the Markdown tables used in the FE-07 pull request and recommendation.
For each scenario:

1. convergence of the continuum-layer reference;
2. candidate couplings (C1 centreline tie, C2 rigid-section slot tie, C3
   mortar) x beam theory (Euler-Bernoulli, Timoshenko) x mesh, against the
   reference, for a bonded sandwich cantilever and a supported "foundation"
   case with plate terminations inside the foam;
3. Euler-Bernoulli versus Timoshenko sensitivity to the plate's transverse
   shear modulus ``G13`` (and, synthetic only, thickness ``h``);
4. finite-rotation objectivity of the nonlinear (hyperfoam) bonded cantilever
   for exact and small-rotation beam/tie combinations, and its energy balance;
5. mass accounting (synthetic only).

Scenarios: ``synthetic`` (original illustrative values) and ``realistic``
(researcher-supplied approximate values from the PR #25 review plus the
assumptions listed in ``plate_problems.realistic_scenario``). Nothing is
fitted to measured data. Units: m, Pa, N, N m, J.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

from plate_problems import (
    KAPPA,
    SYNTHETIC,
    PlateProblem,
    Scenario,
    nonlinear_cantilever,
    realistic_scenario,
)

EB, TI = "linear_euler_bernoulli", "linear_timoshenko"
REF_N, REF_ROWS = 8, 8


def fibre_stress(res, sc: Scenario, stations):
    b = sc.width(stations)
    return np.abs(res.N) / (b * sc.h) + 6.0 * np.abs(res.M) / (b * sc.h**2)


def errors(r, ref, sc, stations):
    s_r, s_ref = fibre_stress(r, sc, stations), fibre_stress(ref, sc, stations)
    return {
        "probe": r.probe / ref.probe - 1.0,
        "energy": r.energy_total / ref.energy_total - 1.0,
        "M": np.abs(r.M - ref.M).max() / np.abs(ref.M).max(),
        "fibre": np.abs(s_r - s_ref).max() / s_ref.max(),
        "N_abs": np.abs(r.N - ref.N).max(),
    }


def reference(case, sc, n=REF_N, rows=REF_ROWS):
    return PlateProblem(
        case, "reference", n=n, degree=2, plate_rows=rows, scenario=sc
    ).solve()


def shear_parameter(sc: Scenario, x=None):
    """``phi = 12 EI / (GA_s lambda^2)``, ``lambda = (4 EI / k)^(1/4)``, ``k = E_f b / y0``.

    Order-of-magnitude Winkler estimate of the bending wavelength of the plate
    on the foam below it; ``phi`` is the ratio of shear to bending
    compliance at that length scale.
    """
    x = 0.5 * sc.L if x is None else x
    b = float(sc.width(np.array([x]))[0])
    E_f = 2 * sc.foam.mu * (1 + sc.foam.poisson_ratio)
    EI = sc.e1 * b * sc.h**3 / 12
    k = E_f * b / sc.y0
    lam = (4 * EI / k) ** 0.25
    return 12 * EI / (KAPPA * sc.g13 * b * sc.h * lam**2), lam, EI


def table_reference(sc):
    print(f"\n### {sc.name}: 1. Continuum-layer reference convergence (P2)\n")
    print(
        "| case | n | plate rows | dofs | probe u_y [m] | energy [J] | max M [N m] | rel. change probe |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for case in ("cantilever", "foundation"):
        prev = None
        for n, rows in ((2, 2), (4, 4), (8, 8)):
            r = PlateProblem(
                case, "reference", n=n, degree=2, plate_rows=rows, scenario=sc
            ).solve()
            ch = "" if prev is None else f"{r.probe / prev - 1:+.2e}"
            print(
                f"| {case} | {n} | {rows} | {r.n_dofs} | {r.probe:.6e} | {r.energy_total:.6e} | "
                f"{np.abs(r.M).max():.5f} | {ch} |"
            )
            prev = r.probe


METHODS_FULL = [
    ("C2", EB, 2, 1),
    ("C2", TI, 2, 1),
    ("C1", EB, 2, 1),
    ("C1", TI, 2, 1),
    ("C2", EB, 1, 1),
    ("C2", TI, 1, 1),
    ("C3", EB, 1, 2),
    ("C3", TI, 1, 2),
]


def table_methods(sc, methods=METHODS_FULL, ns=(1, 2, 4)):
    print(
        f"\n### {sc.name}: 2. Candidate couplings against the reference (n = {REF_N})\n"
    )
    print("Errors: probe displacement, total strain energy (= half external work),")
    print(
        "max plate moment error / max |M|, max extreme-fibre stress error / max fibre stress.\n"
    )
    print(
        "| case | method | beam | foam | n | dofs | probe | energy | M | fibre | max abs N err [N] | time [s] |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for case in ("cantilever", "foundation"):
        ref = reference(case, sc)
        st = sc.stations(case)
        for method, form, deg, every in methods:
            for n in ns:
                t = time.perf_counter()
                r = PlateProblem(
                    case,
                    method,
                    n=n,
                    degree=deg,
                    beam_form=form,
                    beam_every=every,
                    scenario=sc,
                ).solve()
                dt = time.perf_counter() - t
                e = errors(r, ref, sc, st)
                lbl = method + ("" if every == 1 else f" (beam every {every})")
                print(
                    f"| {case} | {lbl} | {form.split('_')[1][:4]} | P{deg} | {n} | {r.n_dofs} | "
                    f"{e['probe']:+.2e} | {e['energy']:+.2e} | {e['M']:.2e} | {e['fibre']:.2e} | "
                    f"{e['N_abs']:.3g} | {dt:.2f} |"
                )


def table_shear(sc_of, params, cases, label):
    print(
        f"\n### {label}: 3. Euler-Bernoulli vs Timoshenko (C2, P2, n = 4; reference n = {REF_N})\n"
    )
    print(
        "`phi = 12 EI/(GA_s lambda^2)` with the Winkler length `lambda = (4 EI / k)^(1/4)`,"
    )
    print("`k = E_foam b / y0` (order-of-magnitude only). `|T-EB|` is the relative")
    print(
        "difference between the two beam predictions (independent of the reference).\n"
    )
    print(
        "| case | h [mm] | G13 [GPa] | lambda [mm] | phi | EB probe err | T probe err | |T-EB| probe | "
        "EB M err | T M err | |T-EB| max M |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for case in cases:
        for h, g in params:
            sc = sc_of(h, g)
            ref = reference(case, sc)
            phi, lam, _ = shear_parameter(sc)
            rr = {}
            for form in (EB, TI):
                rr[form] = PlateProblem(
                    case, "C2", n=4, degree=2, beam_form=form, scenario=sc
                ).solve()
            e = {f: errors(rr[f], ref, sc, sc.stations(case)) for f in rr}
            d_probe = abs(rr[TI].probe / rr[EB].probe - 1)
            d_M = np.abs(rr[TI].M - rr[EB].M).max() / np.abs(rr[TI].M).max()
            print(
                f"| {case} | {h * 1e3:g} | {g / 1e9:g} | {lam * 1e3:.1f} | {phi:.4f} | "
                f"{e[EB]['probe']:+.2e} | {e[TI]['probe']:+.2e} | {d_probe:.2e} | "
                f"{e[EB]['M']:.2e} | {e[TI]['M']:.2e} | {d_M:.2e} |"
            )


def table_rotation(sc, P, combos):
    print(
        f"\n### {sc.name}: 4. Finite rotation: hyperfoam bonded cantilever, clamp rotated rigidly by alpha\n"
    )
    print(
        "Objectivity error: max |x_alpha - (c + R(alpha)(x_0 - c))| / max |u_0| (should be round-off)."
    )
    print(
        "Energy: |stored (foam + beam) - path-integrated dead-load work| / stored, alpha = 0.\n"
    )
    print(f"Dead tip load P = {P} N.\n")
    print(
        "| beam | tie | tip u_y(alpha=0) [m] | alpha = 0.1 | alpha = 0.5 | alpha = 1.0 | energy balance |"
    )
    print("|---|---|---|---|---|---|---|")
    c = np.array([0.0, 0.5 * sc.H])
    for form, exact in combos:
        r0 = nonlinear_cantilever(form, exact, 0.0, P=P, sc=sc)
        x0 = r0.coords + r0.u_s.reshape(-1, 2)
        errs = []
        for a in (0.1, 0.5, 1.0):
            ra = nonlinear_cantilever(form, exact, a, P=P, sc=sc)
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            xa = ra.coords + ra.u_s.reshape(-1, 2)
            errs.append(np.abs(xa - ((x0 - c) @ R.T + c)).max() / np.abs(r0.u_s).max())
        stored = r0.foam_energy + r0.beam_energy
        eb = abs(stored - r0.work) / stored
        print(
            f"| {form} | {'exact' if exact else 'linearized'} | {r0.u_s.reshape(-1, 2)[:, 1].min():.5e} | "
            + " | ".join(f"{e:.1e}" for e in errs)
            + f" | {eb:.1e} |"
        )


def table_mass(sc):
    print(
        f"\n### {sc.name}: 5. Mass accounting (foam 200 kg/m^3, plate {sc.rho_p:g} kg/m^3)\n"
    )
    rho_f = 200.0

    def bint(x0, x1):
        s = np.linspace(x0, x1, 2001)
        return np.trapezoid(sc.width(s), s)

    foam_block = rho_f * sc.H * bint(0, sc.L)
    xa, xb = sc.span("foundation")
    overlap = rho_f * sc.h * bint(xa, xb)
    plate = sc.rho_p * sc.h * bint(xa, xb)
    print("| quantity | value [kg] |")
    print("|---|---|")
    print(f"| foam block without slot (C1 mesh) | {foam_block:.6f} |")
    print(f"| foam with plate slot removed (C2/C3 mesh) | {foam_block - overlap:.6f} |")
    print(f"| plate, int mu dS (whole plate) | {plate:.6f} |")
    print(
        f"| C1 double-counted foam in plate volume | {overlap:.6f} ({overlap / plate:.1%} of plate mass) |"
    )


ALL_COMBOS = [
    ("reissner", True),
    ("corotational_euler_bernoulli", True),
    ("reissner", False),
    ("linear_timoshenko", False),
    ("linear_euler_bernoulli", False),
]


def run_synthetic():
    sc = SYNTHETIC
    table_reference(sc)
    table_methods(sc)
    table_shear(
        lambda h, g: sc.with_(h=h, g13=g),
        [(h, g) for h in (1e-3, 2e-3, 3e-3) for g in (0.5e9, 2e9, 4e9, 20e9)],
        ("foundation",),
        "synthetic",
    )
    table_rotation(sc, -200.0, ALL_COMBOS)
    table_mass(sc)


def run_realistic():
    sc = realistic_scenario()
    _phi, lam, EI = shear_parameter(sc)
    print("\n## Realistic scenario (researcher-supplied approximate values)\n")
    print(
        f"Foam E = 250 kPa, nu = 0.1 (hyperfoam mu = {sc.foam.mu:.4g} Pa, beta = {sc.foam.beta:g}); "
        f"plate EI = {EI:.4g} N m^2, h = {sc.h * 1e3:g} mm, L = {sc.L} m. Assumed: b = 0.09 m, "
        f"H = {sc.H * 1e3:g} mm, plate bottom at {sc.y0 * 1e3:g} mm, E1 = 12 EI/(b h^3) = "
        f"{sc.e1 / 1e9:.4g} GPa, EA = {sc.e1 * 0.09 * sc.h:.4g} N, E2 = {sc.e2 / 1e9:g} GPa. "
        f"Winkler length lambda = {lam * 1e3:.1f} mm."
    )
    table_reference(sc)
    table_methods(
        sc,
        methods=[
            ("C2", EB, 2, 1),
            ("C2", TI, 2, 1),
            ("C1", EB, 2, 1),
            ("C2", EB, 1, 1),
            ("C3", EB, 1, 2),
        ],
        ns=(1, 2, 4),
    )
    table_shear(
        lambda h, g: realistic_scenario(g13=g, h=h),
        [(1e-3, g) for g in (0.25e9, 0.5e9, 1e9, 2e9, 4e9, 10e9)],
        ("foundation", "cantilever"),
        "realistic",
    )
    table_rotation(sc, -0.5, ALL_COMBOS[:3] + ALL_COMBOS[3:4])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    if which in ("synthetic", "all"):
        run_synthetic()
    if which in ("realistic", "all"):
        run_realistic()
    print(f"\nTotal runtime {time.perf_counter() - t0:.1f} s")
