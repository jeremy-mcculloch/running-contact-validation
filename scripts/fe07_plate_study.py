"""FE-07 study: carbon-plate beam theory and perfectly bonded beam-foam coupling.

Run inside the FE container from the repository root::

    docker compose run --rm fe python3 scripts/fe07_plate_study.py

Prints the Markdown tables used in the FE-07 pull request and recommendation:

1. convergence of the continuum-layer reference;
2. candidate couplings (C1 centreline tie, C2 rigid-section slot tie, C3
   mortar) x beam theory (Euler-Bernoulli, Timoshenko) x mesh, against the
   reference, for a bonded sandwich cantilever and a supported "foundation"
   case with plate terminations inside the foam;
3. Euler-Bernoulli versus Timoshenko sensitivity to the plate's transverse
   shear modulus ``G13`` and thickness ``h``;
4. finite-rotation objectivity of the nonlinear (hyperfoam) bonded cantilever
   for exact and small-rotation beam/tie combinations, and its energy balance;
5. mass accounting.

All parameters are SYNTHETIC; nothing is fitted to measured data.
Units: m, Pa, N, N m, J.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

from plate_problems import (
    E1,
    G13,
    HB,
    HP,
    LB,
    RHO_P,
    WIDTH,
    PlateProblem,
    nonlinear_cantilever,
)

EB, TI = "linear_euler_bernoulli", "linear_timoshenko"
REF_N, REF_ROWS = 8, 8


def fibre_stress(res, h, stations):
    b = WIDTH(stations)
    return np.abs(res.N) / (b * h) + 6.0 * np.abs(res.M) / (b * h**2)


def errors(r, ref, h, stations):
    s_r, s_ref = fibre_stress(r, h, stations), fibre_stress(ref, h, stations)
    return {
        "probe": r.probe / ref.probe - 1.0,
        "energy": r.energy_total / ref.energy_total - 1.0,
        "M": np.abs(r.M - ref.M).max() / np.abs(ref.M).max(),
        "fibre": np.abs(s_r - s_ref).max() / s_ref.max(),
        "N_abs": np.abs(r.N - ref.N).max(),
    }


def reference(case, h=HP, g13=G13, n=REF_N, rows=REF_ROWS):
    return PlateProblem(
        case, "reference", n=n, degree=2, plate_rows=rows, h=h, g13=g13
    ).solve()


def table_reference():
    print("\n### 1. Continuum-layer reference convergence (P2, plate rows = 2n)\n")
    print(
        "| case | n | dofs | probe u_y [m] | energy [J] | max M [N m] | rel. change probe |"
    )
    print("|---|---|---|---|---|---|---|")
    for case in ("cantilever", "foundation"):
        prev = None
        for n in (2, 4, 8):
            r = PlateProblem(case, "reference", n=n, degree=2, plate_rows=n).solve()
            ch = "" if prev is None else f"{r.probe / prev - 1:+.2e}"
            print(
                f"| {case} | {n} | {r.n_dofs} | {r.probe:.6e} | {r.energy_total:.6e} | "
                f"{np.abs(r.M).max():.5f} | {ch} |"
            )
            prev = r.probe


def table_methods():
    from plate_problems import STATIONS

    print("\n### 2. Candidate couplings against the reference\n")
    print("Errors: probe displacement, total strain energy (= half external work),")
    print(
        "max plate moment error / max |M|, max extreme-fibre stress error / max fibre stress.\n"
    )
    print(
        "| case | method | beam | foam | n | dofs | probe | energy | M | fibre | max abs N err [N] | time [s] |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for case in ("cantilever", "foundation"):
        ref = reference(case)
        st = STATIONS[case]
        for method, form, deg, every in [
            ("C2", EB, 2, 1),
            ("C2", TI, 2, 1),
            ("C1", EB, 2, 1),
            ("C1", TI, 2, 1),
            ("C2", EB, 1, 1),
            ("C2", TI, 1, 1),
            ("C3", EB, 1, 2),
            ("C3", TI, 1, 2),
        ]:
            for n in (1, 2, 4):
                t = time.perf_counter()
                r = PlateProblem(
                    case, method, n=n, degree=deg, beam_form=form, beam_every=every
                ).solve()
                dt = time.perf_counter() - t
                e = errors(r, ref, HP, st)
                lbl = method + ("" if every == 1 else f" (beam every {every})")
                print(
                    f"| {case} | {lbl} | {form.split('_')[1][:4]} | P{deg} | {n} | {r.n_dofs} | "
                    f"{e['probe']:+.2e} | {e['energy']:+.2e} | {e['M']:.2e} | {e['fibre']:.2e} | "
                    f"{e['N_abs']:.2f} | {dt:.2f} |"
                )


def table_shear():
    from plate_problems import STATIONS

    print("\n### 3. Euler-Bernoulli vs Timoshenko (C2, P2, n = 4), foundation case\n")
    print("`phi = 12 EI/(GA_s lambda^2)` with the elastic-foundation length")
    print(
        "`lambda = (4 EI / k)^(1/4)`, `k = E_foam b / H_below` (order-of-magnitude only).\n"
    )
    print(
        "| h [mm] | G13 [GPa] | phi | EB probe err | T probe err | EB M err | T M err | EB fibre err | T fibre err |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    from plate_problems import FOAM, Y0

    E_f = 2 * FOAM.mu * (1 + FOAM.poisson_ratio)
    b0 = float(WIDTH(np.array([0.06]))[0])
    for h in (1e-3, 2e-3, 3e-3):
        for g in (0.5e9, 2e9, 4e9, 20e9):
            ref = reference("foundation", h=h, g13=g, n=4, rows=8)
            EI = E1 * b0 * h**3 / 12
            k = E_f * b0 / Y0
            lam = (4 * EI / k) ** 0.25
            phi = 12 * EI / (5 / 6 * g * b0 * h * lam**2)
            row = []
            for form in (EB, TI):
                r = PlateProblem(
                    "foundation", "C2", n=4, degree=2, beam_form=form, h=h, g13=g
                ).solve()
                row.append(errors(r, ref, h, STATIONS["foundation"]))
            print(
                f"| {h * 1e3:.0f} | {g / 1e9:g} | {phi:.3f} | {row[0]['probe']:+.2e} | {row[1]['probe']:+.2e} | "
                f"{row[0]['M']:.2e} | {row[1]['M']:.2e} | {row[0]['fibre']:.2e} | {row[1]['fibre']:.2e} |"
            )


def table_rotation():
    print(
        "\n### 4. Finite rotation: hyperfoam bonded cantilever, clamp rotated rigidly by alpha\n"
    )
    print(
        "Objectivity error: max |x_alpha - (c + R(alpha)(x_0 - c))| / max |u_0| (should be round-off)."
    )
    print(
        "Energy: |stored (foam + beam) - path-integrated dead-load work| / stored, alpha = 0.\n"
    )
    print(
        "| beam | tie | tip u_y(alpha=0) [m] | alpha = 0.1 | alpha = 0.5 | alpha = 1.0 | energy balance |"
    )
    print("|---|---|---|---|---|---|---|")
    c = np.array([0.0, 0.5 * HB])
    for form, exact in [
        ("reissner", True),
        ("corotational_euler_bernoulli", True),
        ("reissner", False),
        ("linear_timoshenko", False),
        ("linear_euler_bernoulli", False),
    ]:
        r0 = nonlinear_cantilever(form, exact, 0.0)
        x0 = r0.coords + r0.u_s.reshape(-1, 2)
        errs = []
        for a in (0.1, 0.5, 1.0):
            ra = nonlinear_cantilever(form, exact, a)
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


def table_mass():
    print(
        "\n### 5. Mass accounting (synthetic densities: foam 200 kg/m^3, plate 1500 kg/m^3)\n"
    )
    rho_f = 200.0
    b = WIDTH

    def bint(x0, x1):
        s = np.linspace(x0, x1, 2001)
        return np.trapezoid(b(s), s)

    foam_block = rho_f * HB * bint(0, LB)
    xa, xb = 0.01, 0.11
    overlap = rho_f * HP * bint(xa, xb)
    plate = RHO_P * HP * bint(xa, xb)
    print("| quantity | value [kg] |")
    print("|---|---|")
    print(f"| foam block without slot (C1 mesh) | {foam_block:.6f} |")
    print(f"| foam with plate slot removed (C2/C3 mesh) | {foam_block - overlap:.6f} |")
    print(f"| plate, int mu dS (whole plate) | {plate:.6f} |")
    print(
        f"| C1 double-counted foam in plate volume | {overlap:.6f} ({overlap / plate:.1%} of plate mass) |"
    )


if __name__ == "__main__":
    t0 = time.perf_counter()
    table_reference()
    table_methods()
    table_shear()
    table_rotation()
    table_mass()
    print(f"\nTotal runtime {time.perf_counter() - t0:.1f} s")
