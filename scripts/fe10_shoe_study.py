"""FE-10 study: end-to-end shoe FE component model (demonstration and verification).

Run inside the pinned FE container from the repository root::

    docker compose run --rm fe python3 scripts/fe10_shoe_study.py [section ...]

Sections (default: all): ``demo``, ``quasistatic``, ``dt``, ``mesh``,
``options``, ``penalty``. Prints the Markdown tables used in the FE-10 pull
request and ``docs/shoe_fe_model.md``. ``demo`` also writes the
demonstration histories to ``fe10_demo.csv`` in the current directory
(``--no-csv`` to skip).

Model: :class:`running_contact_validation.dynamics.fe_backend.ShoeFEBackend`
through the FE-09 driver ``simulate``. Shoe, materials and motion are
ILLUSTRATIVE (``running_contact_validation.dynamics.synthetic_shoe``);
nothing is fitted to measured running data. Units: m, s, kg, N, N m, J.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

import shoe_fe_problems as sp

from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.dynamics.fe_backend import (
    FEBackendSettings,
    ShoeFEBackend,
)
from running_contact_validation.dynamics.shoe_component import simulate
from running_contact_validation.dynamics.shoe_interface import shoe_mass_properties
from running_contact_validation.dynamics.synthetic_shoe import illustrative_definition
from running_contact_validation.solvers.implicit_dynamics import Scheme

WRITE_CSV = True


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def timed(d, m, settings=None, **kw):
    t0 = time.perf_counter()
    r = simulate(d, m, ShoeFEBackend(settings), store_fields=False, **kw)
    return r, time.perf_counter() - t0


def summary(r) -> dict[str, float]:
    out = sp.metrics(r)
    out["lin_resid"] = float(
        np.max(np.abs(r.linear_momentum_residual).max(1) / r.momentum_scale)
    )
    out["ang_resid"] = float(
        np.max(np.abs(r.angular_momentum_residual) / r.angular_momentum_scale)
    )
    out["newton_mean"] = float(r.newton_iterations.mean())
    out["newton_max"] = int(r.newton_iterations.max())
    out["tensile_steps"] = int(r.tensile_contact.sum())
    out["min_fn"] = float(r.min_normal_force.min())
    return out


def demo():
    print("### Demonstration: illustrative heel strike -> flat -> lift-off\n")
    d, m = sp.demo_case(1, 2e-4)
    b = ShoeFEBackend()
    t0 = time.perf_counter()
    r = simulate(d, m, b)
    el = time.perf_counter() - t0
    mp = shoe_mass_properties(d)
    s = summary(r)
    desc = r.backend
    print(
        f"Mesh: {desc['n_nodes']} nodes, {desc['n_cells']} P1 triangles, "
        f"{desc['foam_dofs']} foam dofs; plate: {desc['beam_nodes']} beam nodes, {desc['tie']}; "
        f"{desc['contact_candidates']} contact candidates, {desc['attachment_nodes']} attachment nodes; "
        f"{desc['scheme']}, dt = 2e-4 s, {r.status.steps_completed} steps, runtime {el:.1f} s "
        f"(DOLFINx {desc['dolfinx']}).\n"
    )
    table(
        ["quantity", "value"],
        [
            ["foam mass int rho b dA [kg]", f"{mp.foam_mass:.10g}"],
            ["plate mass int mu dS [kg]", f"{mp.plate_mass:.10g}"],
            ["backend mass operator [kg]", f"{r.backend_mass:.10g}"],
            ["mass mismatch", f"{r.mass_mismatch:.1e}"],
            ["vertical ground impulse [N s]", f"{s['impulse_y']:.10g}"],
            ["angular impulse about O [N m s]", f"{s['angular_impulse_O']:.10g}"],
            ["peak 4 ms window force [N]", f"{s['peak_window_force']:.10g}"],
            ["peak step-average force [N]", f"{r.ground_force[:, 1].max():.6g}"],
            ["max stored (foam + plate) energy [J]", f"{r.stored_energy.max():.6g}"],
            ["viscous dissipation [J]", f"{s['viscous_dissipation']:.10g}"],
            [
                "unattributed (impact) contact loss [J]",
                f"{s['unattributed_contact_loss']:.4g}",
            ],
            [
                "algorithmic dissipation D_alg [J]",
                f"{s['algorithmic_dissipation']:.3e}",
            ],
            ["attachment work [J]", f"{r.attachment_work[-1]:.6g}"],
            ["gravity work [J]", f"{r.gravity_work[-1]:.6g}"],
            ["max linear momentum residual / scale", f"{s['lin_resid']:.1e}"],
            ["max angular momentum residual / scale", f"{s['ang_resid']:.1e}"],
            [
                "max attachment constraint residual [m]",
                f"{r.attachment_constraint_residual.max():.1e}",
            ],
            ["plate tie residual (end) [m]", f"{b.tie_residual():.1e}"],
            [
                "Newton iterations mean / max",
                f"{s['newton_mean']:.2f} / {s['newton_max']}",
            ],
            [
                "steps flagged tensile (min f_n [N])",
                f"{s['tensile_steps']} ({s['min_fn']:.2e})",
            ],
        ],
    )
    print(
        "Reference values for tests/benchmarks/test_shoe_fe_model.py::DEMO_REFERENCE:\n"
    )
    for k in (
        "impulse_y",
        "angular_impulse_O",
        "peak_window_force",
        "viscous_dissipation",
    ):
        print(f'    "{k}": {s[k]!r},')
    print()
    rows = []
    for t in (
        0.005,
        0.010,
        0.015,
        0.020,
        0.025,
        0.030,
        0.040,
        0.050,
        0.060,
        0.070,
        0.076,
    ):
        k = int(np.searchsorted(r.step_end, t - 1e-12))
        rows.append(
            [
                f"{r.step_end[k] * 1e3:.1f}",
                f"{r.ground_force[k, 1]:.2f}",
                f"{r.ground_moment_origin[k]:.3f}",
                f"{r.ground_moment_attachment[k]:.3f}",
                "-"
                if math.isnan(r.center_of_pressure[k, 0])
                else f"{r.center_of_pressure[k, 0] * 1e3:.1f}",
                f"{r.attachment_force[k, 1]:.2f}",
                str(int(r.n_active_contact[k])),
            ]
        )
    table(
        [
            "t [ms]",
            "F_y ground [N]",
            "M_O [N m]",
            "M_attach [N m]",
            "COP x [mm]",
            "F_y attach [N]",
            "active",
        ],
        rows,
    )
    if WRITE_CSV:
        cols = np.column_stack(
            [
                r.step_start,
                r.step_end,
                r.ground_force,
                r.ground_moment_origin,
                r.ground_moment_attachment,
                r.center_of_pressure,
                r.attachment_force,
                r.attachment_moment_attachment,
                r.n_active_contact,
            ]
        )
        header = (
            "t0_s,t1_s,Fx_N,Fy_N,M_origin_Nm,M_attach_Nm,cop_x_m,cop_y_m,"
            "FAx_N,FAy_N,MA_attach_Nm,n_active"
        )
        np.savetxt("fe10_demo.csv", cols, delimiter=",", header=header, comments="")
        print("Histories written to fe10_demo.csv\n")


def quasistatic():
    print(
        "### Quasi-static compression vs independent FE-05 SNES-VI static solution (no plate, no gravity)\n"
    )
    rows = []
    for phi in (0.0, 0.03):
        d = illustrative_definition(sp.SHOE_NO_PLATE, 1, gravity=(0.0, 0.0))
        m = sp.compression_motion(
            sp.SHOE_NO_PLATE,
            phi=phi,
            clearance=5e-4,
            depth=4e-3,
            ramp=0.05,
            hold=0.02,
            dt=5e-4,
        )
        r, _ = timed(d, m)
        ref = sp.static_reference(d, m.position[-1], m.angle[-1])
        rows.append(
            [
                f"{phi:g}",
                f"{ref.force_y:.6f}",
                f"{r.ground_force[-1, 1] / ref.force_y - 1:.1e}",
                f"{ref.moment_origin:.6f}",
                f"{r.ground_moment_origin[-1] / ref.moment_origin - 1:.1e}",
                f"{(r.center_of_pressure[-1, 0] - ref.center_of_pressure_x) * 1e3:.1e}",
                f"{ref.active} / {r.n_active_contact[-1]}",
            ]
        )
    table(
        [
            "phi [rad]",
            "F_y ref [N]",
            "rel. err. F_y",
            "M_O ref [N m]",
            "rel. err. M_O",
            "COP err. [mm]",
            "active ref / FE-10",
        ],
        rows,
    )


def dt_study():
    print("### Time-step convergence (n = 1 mesh, full stance)\n")
    rows, prev = [], None
    for dt in (4e-4, 2e-4, 1e-4, 5e-5, 2.5e-5):
        d, m = sp.demo_case(1, dt)
        r, el = timed(d, m)
        s = summary(r)
        rows.append(
            [
                f"{dt:g}",
                f"{s['impulse_y']:.7f}",
                f"{s['angular_impulse_O']:.7f}",
                f"{s['peak_window_force']:.4f}",
                f"{s['mean_force_20_24ms']:.3f}",
                f"{s['viscous_dissipation']:.5f}",
                f"{s['unattributed_contact_loss']:.2e}",
                f"{s['algorithmic_dissipation']:.1e}",
                f"{s['ang_resid']:.1e}",
                f"{s['newton_mean']:.2f}",
                f"{el:.0f}",
            ]
        )
        prev = s
    del prev
    table(
        [
            "dt [s]",
            "impulse [N s]",
            "ang. impulse O [N m s]",
            "peak 4 ms force [N]",
            "mean F 20-24 ms [N]",
            "D_visc [J]",
            "contact loss [J]",
            "D_alg [J]",
            "max ang. resid",
            "Newton",
            "runtime [s]",
        ],
        rows,
    )


def mesh_study():
    print("### Mesh convergence (dt = 1e-4 s, full stance)\n")
    rows = []
    sh = sp.SHOE
    for n in (1, 2, 4, 8):
        d, m = sp.demo_case(n, 1e-4)
        r, el = timed(d, m)
        s = summary(r)
        desc = r.backend
        rows.append(
            [
                str(n),
                (
                    f"{1e3 * sh.L / (sh.nx * n):.3g} x {1e3 * sh.y0 / (sh.ny_below * n):.3g}/"
                    f"{1e3 * (sh.H - sh.y0 - sh.h) / (sh.ny_above * n):.3g}"
                ),
                str(desc["foam_dofs"] + 3 * desc["beam_nodes"]),
                f"{s['impulse_y']:.7f}",
                f"{s['angular_impulse_O']:.7f}",
                f"{s['peak_window_force']:.4f}",
                f"{s['viscous_dissipation']:.5f}",
                f"{s['newton_mean']:.2f}",
                f"{el:.0f}",
            ]
        )
    table(
        [
            "n",
            "cell size dx x dy below/above [mm]",
            "dofs",
            "impulse [N s]",
            "ang. impulse O [N m s]",
            "peak 4 ms force [N]",
            "D_visc [J]",
            "Newton",
            "runtime [s]",
        ],
        rows,
    )


def options():
    print("### Open numerical options (n = 1, dt = 1e-4 s, full stance)\n")
    cases = [
        (
            "gen-alpha 0.8, rates=integrator, momentum averages (default)",
            FEBackendSettings(),
        ),
        (
            "gen-alpha 0.8, rates=prescribed",
            FEBackendSettings(attachment_rates="prescribed"),
        ),
        (
            "gen-alpha 0.8, alpha-level averages",
            FEBackendSettings(force_averaging="alpha_level"),
        ),
        ("midpoint (rho_inf = 1)", FEBackendSettings(scheme=Scheme.midpoint())),
    ]
    rows = []
    for label, st in cases:
        d, m = sp.demo_case(1, 1e-4)
        try:
            r, _ = timed(d, m, st)
        except RuntimeError as exc:
            rows.append([label, "failed: " + str(exc)[:80], "", "", "", "", ""])
            continue
        s = summary(r)
        status = (
            "ok" if r.status.completed else f"stopped at step {r.status.failed_step}"
        )
        rows.append(
            [
                label,
                status,
                f"{s['impulse_y']:.7f}",
                f"{s['peak_window_force']:.4f}",
                f"{s['lin_resid']:.1e}",
                f"{s['ang_resid']:.1e}",
                f"{s['tensile_steps']} ({s['min_fn']:.1e})",
            ]
        )
    table(
        [
            "option",
            "status",
            "impulse [N s]",
            "peak 4 ms force [N]",
            "max lin. resid",
            "max ang. resid",
            "tensile steps (min f_n [N])",
        ],
        rows,
    )
    print("Midpoint rule without the plate (same motion):\n")
    rows = []
    for dt in (1e-4, 5e-5):
        d = illustrative_definition(sp.SHOE_NO_PLATE, 1)
        _, m = sp.demo_case(1, dt)
        r, _el = timed(d, m, FEBackendSettings(scheme=Scheme.midpoint()))
        s = summary(r)
        status = (
            "ok" if r.status.completed else f"stopped at step {r.status.failed_step}"
        )
        rows.append(
            [
                f"{dt:g}",
                status,
                f"{s['impulse_y']:.7f}",
                f"{s['algorithmic_dissipation']:.2e}",
                f"{s['unattributed_contact_loss']:.2e}",
            ]
        )
    table(["dt [s]", "status", "impulse [N s]", "D_alg [J]", "contact loss [J]"], rows)


def penalty():
    print(
        "### Penalty baseline vs exact contact (quasi-static compression with plate, phi = 0.02)\n"
    )
    kw = {
        "phi": 0.02,
        "clearance": 5e-4,
        "depth": 4e-3,
        "ramp": 0.05,
        "hold": 0.02,
        "dt": 5e-4,
    }
    d = illustrative_definition(sp.SHOE, 1)
    m = sp.compression_motion(sp.SHOE, **kw)
    r, _ = timed(d, m)
    F = r.ground_force[-1, 1]
    rows = [["exact", f"{F:.6f}", "-", f"{r.min_gap[-1]:.2e}"]]
    for k_n in (2e7, 2e8, 2e9, 2e10):
        dp = illustrative_definition(
            sp.SHOE,
            1,
            contact_method="penalty",
            penalty=NormalPenaltyParameters(k_n, "quadratic", 1e-5),
        )
        rp, _ = timed(dp, m)
        rows.append(
            [
                f"penalty k_n = {k_n:.0e} Pa/m",
                f"{rp.ground_force[-1, 1]:.6f}",
                f"{rp.ground_force[-1, 1] / F - 1:.2e}",
                f"{rp.min_gap[-1]:.2e}",
            ]
        )
    table(["method", "F_y [N]", "rel. diff.", "min gap [m]"], rows)


SECTIONS = {
    "demo": demo,
    "quasistatic": quasistatic,
    "dt": dt_study,
    "mesh": mesh_study,
    "options": options,
    "penalty": penalty,
}


def main(argv):
    global WRITE_CSV
    if "--no-csv" in argv:
        WRITE_CSV = False
        argv = [a for a in argv if a != "--no-csv"]
    names = argv or list(SECTIONS)
    for n in names:
        SECTIONS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
