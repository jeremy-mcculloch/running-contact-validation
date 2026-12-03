"""FE-13 study: exact-contact impact loss and the shoe energy audit.

Run from the repository root. The ``bar`` section is pure NumPy/SciPy::

    uv run python scripts/fe13_energy_audit.py bar

and the FE sections need the pinned FE container::

    docker compose run --rm fe python3 scripts/fe13_energy_audit.py [section ...]

Sections (default: all FE sections): ``bar`` (1D bar, exact semi-discrete
reference against generalized-alpha), ``ledger`` (FE-10 demonstration energy
ledger with and without the plate), ``limits`` (rigid motion, viscosity
sweep, slow onset), ``dt``, ``mesh``, ``velocity`` (approach velocity and
impact phase), ``penalty`` (controlled comparison with resolved penalty
contact). Prints the Markdown tables of ``docs/fe13_energy_audit.md``.

Everything is synthetic or illustrative; no measured running data are used.
Units: m, s, kg, N, J.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print(flush=True)


# --------------------------------------------------------------------------
# 1D bar (pure NumPy)
# --------------------------------------------------------------------------


def bar():
    from energy_audit_systems import ElasticBar, bar_drop

    print("### 1D bar drop: exact semi-discrete reference vs generalized-alpha 0.8\n")
    print(
        "Bar L = 0.1 m, E = 1 MPa, rho = 200 kg/m^3, A = 1 m^2, Kelvin-Voigt "
        "eta; uniform velocity -1 m/s, gap 0.1 mm, 3 wave transits. "
        "Energies are fractions of the initial kinetic energy E_0 = 10 J.\n"
    )
    rows = []
    for eta in (0.0, 50.0):
        for n in (10, 20, 40):
            for mass in ("consistent", "lumped"):
                b = ElasticBar(n, eta=eta, lumped=mass == "lumped")
                ref = b.semi_discrete()
                rows.append(
                    [
                        f"{eta:g}",
                        str(n),
                        mass,
                        "exact semi-discrete",
                        str(ref.n_impacts),
                        f"{ref.impact_loss / b.E0:.5f}",
                        f"{ref.viscous_dissipation / b.E0:.5f}",
                        "-",
                        f"{(ref.impact_loss + ref.viscous_dissipation) / b.E0:.5f}",
                        f"{b.rebound(ref.v):.5f}",
                    ]
                )
                if mass == "lumped" and n != 10:
                    continue
                for dt in (2.5e-5, 6.25e-6, 1.5625e-6):
                    tr = bar_drop(b, dt)
                    loss = (tr.energy[0] - tr.energy[-1]) / b.E0
                    wv = tr.viscous_work[-1] / b.E0
                    act = tr.reaction[:, 0] > 0
                    n_imp = int(np.count_nonzero(~act[:-1] & act[1:]))
                    rows.append(
                        [
                            f"{eta:g}",
                            str(n),
                            mass,
                            f"gen-alpha dt = {dt:.3g}",
                            str(n_imp),
                            f"{-tr.contact_work[-1] / b.E0:.5f}",
                            f"{wv:.5f}",
                            f"{tr.algorithmic_dissipation[-1] / b.E0:.5f}",
                            f"{loss:.5f}",
                            f"{b.rebound(tr.v[-1]):.5f}",
                        ]
                    )
    table(
        [
            "eta [Pa s]",
            "elements",
            "mass",
            "solution",
            "impacts",
            "impact / contact loss",
            "W_visc",
            "D_alg",
            "total loss",
            "rebound v/V",
        ],
        rows,
    )


# --------------------------------------------------------------------------
# FE helpers
# --------------------------------------------------------------------------


def _fe():
    import energy_audit_problems as ea
    import shoe_fe_problems as sfp

    return ea, sfp


def case(plate=True, n=1, dt=2e-4, eta=300.0, shoe=None, motion_kw=None, **dkw):
    from running_contact_validation.dynamics.synthetic_shoe import (
        heel_strike_motion,
        illustrative_definition,
    )

    _ea, sfp = _fe()
    sh = shoe or (sfp.SHOE if plate else sfp.SHOE_NO_PLATE)
    d = illustrative_definition(sh, n, eta=eta, **dkw)
    m = heel_strike_motion(sh, dt=dt, **(motion_kw or {}))
    return d, m


def audit(d, m, settings=None):
    ea, _sfp = _fe()
    t0 = time.perf_counter()
    r, b = ea.audited_run(d, m, settings)
    el = time.perf_counter() - t0
    L = ea.audit_ledger(r, b)
    f = L.final()
    dtv = r.step_end - r.step_start
    f["impulse_y"] = float(np.sum(r.ground_force[:, 1] * dtv))
    f["angular_impulse_O"] = float(np.sum(r.ground_moment_origin * dtv))
    f["runtime"] = el
    f["spurious_v"] = float(np.max(L.extra["max_spurious_normal_velocity"]))
    f["max_stored"] = float(np.max(r.stored_energy))
    f["newton"] = float(np.mean(r.newton_iterations))
    f["dofs"] = r.backend["foam_dofs"] + 3 * r.backend["beam_nodes"]
    f["n_contact"] = r.backend["contact_candidates"]
    return f, L, r


def e(x, p=3):
    return f"{x:.{p}e}"


AUDIT_HEADER = [
    "W_visc [J]",
    "L_c [J]",
    "D_alg [J]",
    "W_visc + L_c + D_alg [J]",
    "Moreau, first touchdowns [J]",
    "impacts (re-impacts)",
    "max spurious v_n [m/s]",
]


def audit_cols(f):
    return [
        f"{f['viscous_dissipation']:.5f}",
        e(f["unattributed_contact_loss"]),
        e(f["algorithmic_dissipation"], 2),
        f"{f['total_loss']:.5f}",
        e(f["inelastic_impact_loss_first"]),
        f"{f['impacts']:.0f} ({f['reimpacts']:.0f})",
        f"{f['spurious_v']:.2e}",
    ]


# --------------------------------------------------------------------------
# FE sections
# --------------------------------------------------------------------------


def ledger():
    from running_contact_validation.dynamics.energy_audit import LEDGER_TERMS

    print("### Energy ledger of the FE-10 demonstration (n = 1, dt = 2e-4 s)\n")
    out = {}
    for plate in (True, False):
        d, m = case(plate)
        f, _, _ = audit(d, m)
        out[plate] = f
    names = [
        *LEDGER_TERMS,
        "closure_residual",
        "delta_foam_energy",
        "delta_plate_energy",
        "viscous_dissipation_secant",
        "ground_work_impact",
        "ground_work_release",
        "ground_work_persistent",
        "ground_work_open",
        "inelastic_impact_loss_first",
        "inelastic_impact_loss_all",
    ]
    rows = [[k, f"{out[True][k]:.6e}", f"{out[False][k]:.6e}"] for k in names]
    rows.append(
        [
            "max stored energy",
            f"{out[True]['max_stored']:.4f}",
            f"{out[False]['max_stored']:.4f}",
        ]
    )
    table(["term (cumulative to t = 80 ms)", "with plate", "no plate"], rows)


def limits():
    _ea, sfp = _fe()
    from running_contact_validation.dynamics.synthetic_shoe import (
        illustrative_definition,
    )

    print(
        "### Rigid motion without contact (constant velocity, gravity on, dt = 2e-4 s)\n"
    )
    rows = []
    for plate in (True, False):
        sh = sfp.SHOE if plate else sfp.SHOE_NO_PLATE
        d = illustrative_definition(sh, 1)
        m = sfp.uniform_acceleration_motion(
            (0.5 * sh.L, sh.H + 0.02), (0.3, -0.2), (0.0, 0.0), 0.05, 2e-4, 100
        )
        f, _L, _ = audit(d, m)
        rows.append(
            [
                "plate" if plate else "no plate",
                e(f["delta_kinetic"]),
                e(f["gravity_work"]),
                e(f["attachment_work"]),
                e(abs(f["delta_stored"]), 1),
                e(f["viscous_dissipation"], 1),
                e(f["unattributed_contact_loss"], 1),
                e(f["algorithmic_dissipation"], 1),
            ]
        )
    table(
        [
            "case",
            "dK [J]",
            "W_grav [J]",
            "W_attach [J]",
            "abs(dV) [J]",
            "W_visc [J]",
            "L_c [J]",
            "D_alg [J]",
        ],
        rows,
    )

    print("### Viscosity sweep (heel strike, n = 1, dt = 5e-5 s)\n")
    rows = []
    for plate in (True, False):
        for eta in (300.0, 100.0, 30.0, 10.0, 0.0):
            d, m = case(plate, dt=5e-5, eta=eta)
            f, _, _ = audit(d, m)
            rows.append(["plate" if plate else "no plate", f"{eta:g}", *audit_cols(f)])
    table(["case", "eta [Pa s]", *AUDIT_HEADER], rows)

    print(
        "### Slow contact onset: quasi-static compression (phi = 0.02, quintic 50 ms ramp, no plate)\n"
    )
    rows = []
    for eta in (300.0, 0.0):
        for dt in (5e-4, 2.5e-4, 1.25e-4):
            d = illustrative_definition(
                sfp.SHOE_NO_PLATE, 1, eta=eta, gravity=(0.0, 0.0)
            )
            m = sfp.compression_motion(
                sfp.SHOE_NO_PLATE,
                phi=0.02,
                clearance=5e-4,
                depth=4e-3,
                ramp=0.05,
                hold=0.02,
                dt=dt,
            )
            f, _, _ = audit(d, m)
            rows.append(
                [f"{eta:g}", f"{dt:g}", f"{f['attachment_work']:.5f}", *audit_cols(f)]
            )
    table(["eta [Pa s]", "dt [s]", "W_attach [J]", *AUDIT_HEADER], rows)


def dt_study():
    print("### Time-step convergence (heel strike, n = 1)\n")
    for plate in (True, False):
        for eta in (300.0, 0.0):
            rows = []
            dts = (2e-4, 1e-4, 5e-5, 2.5e-5, 1.25e-5)
            for dt in dts:
                d, m = case(plate, dt=dt, eta=eta)
                f, _, _ = audit(d, m)
                rows.append(
                    [
                        f"{dt:g}",
                        f"{f['impulse_y']:.7f}",
                        f"{f['angular_impulse_O']:.7f}",
                        *audit_cols(f),
                        f"{f['runtime']:.0f}",
                    ]
                )
            print(f"{'plate' if plate else 'no plate'}, eta = {eta:g} Pa s:\n")
            table(
                [
                    "dt [s]",
                    "impulse [N s]",
                    "ang. impulse O [N m s]",
                    *AUDIT_HEADER,
                    "runtime [s]",
                ],
                rows,
            )


def mesh_study():
    from running_contact_validation.dynamics.synthetic_shoe import SyntheticShoe

    print("### Mesh and contact-node spacing (heel strike, dt = 5e-5 s)\n")
    for eta in (300.0, 0.0):
        rows = []
        variants = [
            ("n = 1", None, 1),
            ("n = 2", None, 2),
            ("n = 4", None, 4),
            ("dx / 2 only (54 x 5)", SyntheticShoe(nx=54), 1),
            ("dy / 2 only (27 x 10)", SyntheticShoe(ny_below=4, ny_above=6), 1),
        ]
        for name, shoe, n in variants:
            d, m = case(True, n=n, dt=5e-5, eta=eta, shoe=shoe)
            f, _, _ = audit(d, m)
            rows.append(
                [
                    name,
                    str(f["dofs"]),
                    str(f["n_contact"]),
                    f"{f['impulse_y']:.6f}",
                    *audit_cols(f),
                    f"{f['runtime']:.0f}",
                ]
            )
        print(f"plate, eta = {eta:g} Pa s:\n")
        table(
            [
                "mesh",
                "dofs",
                "contact nodes",
                "impulse [N s]",
                *AUDIT_HEADER,
                "runtime [s]",
            ],
            rows,
        )


def velocity():
    print(
        "### Approach velocity (loading half-period T) and impact phase (plate, n = 1, dt = 5e-5 s)\n"
    )
    for eta in (300.0, 0.0):
        rows = []
        for T in (0.08, 0.04, 0.02):
            d, m = case(True, dt=5e-5, eta=eta, motion_kw={"T": T})
            f, _, _ = audit(d, m)
            k = 0.5 * math.pi
            A = 0.001 + 0.005
            v_heel = A * k / T * math.cos(math.asin(0.001 / A))
            rows.append(
                [
                    f"T = {T:g} s",
                    f"{v_heel:.3f}",
                    f"{f['impulse_y']:.6f}",
                    *audit_cols(f),
                ]
            )
        for j in (1, 2, 3):
            shift = j * 0.25 * 0.367 * 5e-5  # j * 4.59 um = j * 0.40 v_heel dt
            gap0 = 0.001 + shift
            d, m = case(True, dt=5e-5, eta=eta, motion_kw={"gap0": gap0})
            f, _, _ = audit(d, m)
            rows.append(
                [
                    f"gap0 + {1e6 * shift:.2f} um ({shift / (0.232 * 5e-5):.2f} v dt)",
                    "0.232",
                    f"{f['impulse_y']:.6f}",
                    *audit_cols(f),
                ]
            )
        print(f"eta = {eta:g} Pa s:\n")
        table(
            ["case", "heel approach speed [m/s]", "impulse [N s]", *AUDIT_HEADER], rows
        )


def penalty():
    from running_contact_validation.contact.normal_penalty import (
        NormalPenaltyParameters,
    )

    print(
        "### Controlled comparison with resolved penalty contact (plate, n = 1, dt = 2.5e-5 s)\n"
    )
    rows = []
    for eta in (300.0, 0.0):
        d, m = case(True, dt=2.5e-5, eta=eta)
        f, _, _ = audit(d, m)
        rows.append(["exact", f"{eta:g}", f"{f['impulse_y']:.6f}", *audit_cols(f), "-"])
        for k_n in (2e8, 2e9):
            dp, mp = case(
                True,
                dt=2.5e-5,
                eta=eta,
                contact_method="penalty",
                penalty=NormalPenaltyParameters(k_n, "quadratic", 1e-5),
            )
            f, _, _r = audit(dp, mp)
            # resolved-penalty criterion of Section 29: omega_c dt with the
            # smallest effective contact-node mass of the backend mass operator
            rows.append(
                [
                    f"penalty k_n = {k_n:.0e}",
                    f"{eta:g}",
                    f"{f['impulse_y']:.6f}",
                    *audit_cols(f),
                    f"{e(f['delta_contact_potential'], 1)}",
                ]
            )
    table(
        ["contact", "eta [Pa s]", "impulse [N s]", *AUDIT_HEADER, "dE_c end [J]"], rows
    )


SECTIONS = {
    "bar": bar,
    "ledger": ledger,
    "limits": limits,
    "dt": dt_study,
    "mesh": mesh_study,
    "velocity": velocity,
    "penalty": penalty,
}
FE_SECTIONS = ("ledger", "limits", "dt", "mesh", "velocity", "penalty")


def main(argv):
    names = argv or list(FE_SECTIONS)
    for nme in names:
        if nme not in SECTIONS:
            raise SystemExit(f"unknown section {nme!r}; choose from {sorted(SECTIONS)}")
    for nme in names:
        t0 = time.perf_counter()
        SECTIONS[nme]()
        print(f"<!-- section {nme}: {time.perf_counter() - t0:.0f} s -->\n", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
