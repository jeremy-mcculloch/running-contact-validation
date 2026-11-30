"""FE-05 review study: exact (active-set) nodal contact vs. regularized penalty contact.

Run inside the FE container from the repository root::

    docker compose run --rm fe python3 scripts/fe05_exact_contact_study.py

Compares the production exact contact (PETSc SNESVINEWTONRSLS,
``contact/exact_normal_ufl.py``) and the reference primal-dual active-set solver
(``contact/active_set_ufl.py``) with the penalty formulation of this PR on the
same synthetic hyperfoam block problems. Penalty runs use the candidate rule
``k_n = kappa E_ref / h`` and ``eps = 0.1 p_ref / k_n``. Wall times exclude
form compilation and are serial. All parameters are SYNTHETIC. Units: m, N, s.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

from contact_problems import (
    E_REF,
    MIDSOLE,
    BlockProblem,
    H,
    L,
    homogeneous_compression,
)

from running_contact_validation.contact.active_set_ufl import ActiveSetContactSolver
from running_contact_validation.contact.exact_normal_ufl import ExactNormalContact
from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.fe.variable_width import assemble_total

Q = 1.0e5


def uniform(x):
    return Q + 0 * x[0]


def smooth(x):
    return 0.6e5 * np.sin(np.pi * x[0] / L) ** 2 * (0.5 + x[0] / L)


def eccentric(x):
    return np.where(x[0] > 0.5 * L, 1.2e5, 0.0)


CASES = {
    "uniform (full contact)": {
        "load": uniform,
        "support": "roller",
        "width": MIDSOLE,
        "steps": [1.0],
    },
    "smooth (partial contact)": {
        "load": smooth,
        "support": "roller",
        "width": None,
        "steps": [0.5, 1.0],
    },
    "eccentric (partial contact)": {
        "load": eccentric,
        "support": "pin",
        "width": None,
        "steps": [0.2, 0.4, 0.6, 0.8, 1.0],
    },
}
MESHES = [(24, 8), (48, 16), (96, 32), (192, 64)]


def build(case, n, params):
    kw = {"load": case["load"], "support": case["support"]}
    if case["width"] is not None:
        kw["contact_width"] = case["width"]
    return BlockProblem(n, params, **kw)


def mean_top_uy(pb):
    return assemble_total(pb.u[1] * pb.ds_top) / L


def run_exact(case, n):
    pb = build(case, n, NormalPenaltyParameters(1e10, "ramp"))  # penalty unused
    solver = ActiveSetContactSolver(
        pb.R_int - pb.R_ext, pb.K_int, pb.u, pb.boundary.facets, pb.bcs
    )
    its = changes = 0
    t = 0.0
    for s in case["steps"]:
        pb.load_scale.value = s
        r = solver.solve()
        if not r.converged:
            raise RuntimeError(f"active set did not converge: {r}")
        its += r.iterations
        changes += r.active_set_changes
        t += r.solve_time
    W = pb.applied_force()
    return {
        "its": its,
        "changes": changes,
        "time": t,
        "uy": mean_top_uy(pb),
        "pen": max(0.0, -r.min_gap),
        "balance": abs(solver.total_reaction() / W - 1),
        "moment": abs(solver.moment_about() + pb.applied_moment()) / (W * L),
        "active": r.active_count,
    }


def run_vi(case, n):
    pb = build(case, n, NormalPenaltyParameters(1e10, "ramp"))  # penalty unused
    contact = ExactNormalContact(
        pb.R_int - pb.R_ext, pb.K_int, pb.u, pb.boundary.facets, pb.bcs
    )
    its = 0
    t0 = time.perf_counter()
    for s in case["steps"]:
        pb.load_scale.value = s
        its += contact.solve()
    t = time.perf_counter() - t0
    d = contact.diagnostics()
    W = pb.applied_force()
    return {
        "its": its,
        "time": t,
        "uy": mean_top_uy(pb),
        "pen": d.max_penetration,
        "balance": abs(d.force[1] / W - 1),
        "moment": abs(d.moment_z + pb.applied_moment()) / (W * L),
    }


def run_penalty(case, n, kappa, reg):
    h = L / n[0]
    k = kappa * E_REF / h
    p_ref = 1.0e5
    eps = None if reg == "ramp" else 0.1 * p_ref / k
    pb = build(case, n, NormalPenaltyParameters(k, reg, eps))
    t0 = time.perf_counter()
    its = pb.solve(case["steps"])
    t = time.perf_counter() - t0
    d = pb.diagnostics()
    W = pb.applied_force()
    return {
        "its": sum(its),
        "time": t,
        "uy": mean_top_uy(pb),
        "pen": d.max_penetration,
        "balance": abs(d.normal_force / W - 1),
        "moment": abs(d.moment_z + pb.applied_moment()) / (W * L),
        "k": k,
    }


def g(x, p=3):
    return f"{x:.{p}g}"


def main() -> None:
    print("## Exact active-set contact vs. penalty contact\n")
    _, lam2 = homogeneous_compression(Q)
    print(
        f"Uniform-load analytic mean top displacement (zero penetration): {(lam2 - 1) * H:.12g} m.\n"
    )
    for name, case in CASES.items():
        print(f"### {name}\n")
        print(
            "| mesh | method | Newton its (= LU factorizations) | active-set changes | "
            "solve time [s] | max penetration [m] | rel. diff mean top u_y vs exact | "
            "|F/W-1| | moment residual / (W L) |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for n in MESHES:
            ex = run_exact(case, n)
            print(
                f"| {n[0]}x{n[1]} | exact active set (reference) | {ex['its']} | {ex['changes']} | "
                f"{ex['time']:.3f} | {g(ex['pen'])} | 0 | {g(ex['balance'], 2)} | "
                f"{g(ex['moment'], 2)} |"
            )
            vi = run_vi(case, n)
            print(
                f"| | exact SNES VI (production) | {vi['its']} | – | {vi['time']:.3f} | "
                f"{g(vi['pen'])} | {g(abs(vi['uy'] / ex['uy'] - 1))} | {g(vi['balance'], 2)} | "
                f"{g(vi['moment'], 2)} |"
            )
            for kappa, reg in [(100.0, "quadratic"), (100.0, "ramp"), (1000.0, "ramp")]:
                pe = run_penalty(case, n, kappa, reg)
                diff = abs(pe["uy"] / ex["uy"] - 1)
                print(
                    f"| | penalty {reg} kappa={kappa:g} (k_n={pe['k']:.2g}) | {pe['its']} | – | "
                    f"{pe['time']:.3f} | {g(pe['pen'])} | {g(diff)} | {g(pe['balance'], 2)} | "
                    f"{g(pe['moment'], 2)} |"
                )
        print()


if __name__ == "__main__":
    main()
