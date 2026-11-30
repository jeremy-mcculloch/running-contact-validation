"""FE-05 contact study: regularization, penalty, smoothing, mesh and quadrature sensitivity.

Run inside the FE container from the repository root::

    docker compose run --rm fe python3 scripts/fe05_contact_study.py

Prints Markdown tables used in the FE-05 pull request. All parameters are
SYNTHETIC; nothing is fitted to measured data. Units: m, Pa, Pa/m, N, J.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np
from scipy.integrate import quad

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

from contact_problems import (
    CONTACT,
    CONTACT_TAG,
    E_REF,
    FOAM,
    MIDSOLE,
    PLANE,
    BlockProblem,
    H,
    L,
    facet_tags,
    homogeneous_compression,
    make_domain,
)
from dolfinx import fem

from running_contact_validation.contact import normal_penalty as npc
from running_contact_validation.contact import normal_penalty_ufl as cu
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
)
from running_contact_validation.fe.variable_width import assemble_total

K_N = 1.0e10
EPS = 2.0e-6


def graded(x):
    return 0.8e5 * (0.5 + x[0] / L)


def smooth(x):
    return 0.6e5 * np.sin(np.pi * x[0] / L) ** 2 * (0.5 + x[0] / L)


def eccentric(x):
    return np.where(x[0] > 0.5 * L, 1.2e5, 0.0)


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def g(x, p=4):
    return f"{x:.{p}g}" if x is not None else "n/a"


def solve(pb, scales):
    t0 = time.perf_counter()
    its = pb.solve(scales)
    return its, time.perf_counter() - t0


def main() -> None:
    print("## FE-05 contact study\n")
    print(
        f"Block {L} m x {H} m, P1 triangles, hyperfoam mu={FOAM.mu:g} Pa, alpha={FOAM.alpha}, "
        f"beta={FOAM.beta} (E_ref={E_REF:.4g} Pa); midsole b(X) linear 0.07->0.09 m; "
        "contact b_c(X) linear 0.05->0.08 m unless stated; plane y=0, n=(0,1). "
        "Newton: full LU, rtol 1e-11, atol 1e-10 (residual in N).\n"
    )

    # 1. Regularization candidates
    print("### 1. Regularization candidates (k_n = 1e10 Pa/m, eps = 2e-6 m)\n")
    q = 1.0e5
    _lam1, lam2 = homogeneous_compression(q)
    rows = []
    for reg, eps in [
        ("ramp", None),
        ("quadratic", EPS),
        ("softplus", EPS),
        ("hyperbolic", EPS),
    ]:
        params = NormalPenaltyParameters(K_N, reg, eps)
        pb = BlockProblem(
            (24, 8), params, contact_width=MIDSOLE, load=lambda x: q + 0 * x[0]
        )
        its_h, _ = solve(pb, [0.25, 0.5, 0.75, 1.0])
        d = pb.diagnostics()
        delta = float(npc.smooth_positive_inverse(q / K_N, reg, eps))
        phys = (lam2 - 1) * H
        sep = float(npc.contact_pressure(10 * EPS, params))
        ecc = BlockProblem((48, 12), params, load=eccentric, support="pin")
        try:
            its_e, _ = solve(ecc, [0.2, 0.4, 0.6, 0.8, 1.0])
            e_str = str(sum(its_e))
        except RuntimeError as exc:
            e_str = f"FAILED ({exc})"
        lo, hi = npc.regularization_bounds(reg, eps)
        rows.append(
            [
                reg,
                "C0" if reg == "ramp" else ("C1" if reg == "quadratic" else "C-inf"),
                g(d.max_penetration),
                g(delta),
                g(abs(pb.top_corner_uy() - (phys - delta)), 2),
                f"[{g(lo, 2)}, {g(hi, 2)}]",
                g(sep, 3),
                str(sum(its_h)),
                e_str,
            ]
        )
    print(
        f"Homogeneous compression q = {q:g} Pa: physical compression (lambda_2 - 1) H = "
        f"{(lam2 - 1) * H:.6g} m (independent of the regularization).\n"
    )
    table(
        [
            "s(d)",
            "smoothness",
            "FE penetration [m]",
            "analytic s^-1(q/k_n) [m]",
            "|top u_y - ref| [m]",
            "s - ramp bounds [m]",
            "p_n at g = +10 eps [Pa]",
            "Newton its (homog., 4 steps)",
            "Newton its (eccentric partial contact, 5 steps)",
        ],
        rows,
    )

    # 2. Penalty sweep
    print("### 2. Penalty stiffness sweep (graded load, 24x8; cond on 12x4)\n")
    h = L / 24
    ref = BlockProblem(
        (24, 8), NormalPenaltyParameters(K_N, "ramp"), load=graded, bilateral=True
    )
    solve(ref, [0.5, 1.0])
    uy_ref = ref.top_corner_uy()
    for reg, eps in [("ramp", None), ("quadratic", EPS)]:
        rows = []
        for k in [1e8, 1e9, 1e10, 1e11, 1e12]:
            params = NormalPenaltyParameters(k, reg, eps)
            pb = BlockProblem((24, 8), params, load=graded)
            its, _ = solve(pb, [0.5, 1.0])
            d = pb.diagnostics()
            sm = BlockProblem((12, 4), params, load=graded)
            solve(sm, [0.5, 1.0])
            rows.append(
                [
                    g(k),
                    g(k * h / E_REF, 3),
                    g(d.max_penetration),
                    g(d.mean_penetration),
                    g(abs(pb.top_corner_uy() - uy_ref) / abs(uy_ref), 3),
                    g(sm.jacobian_condition_number(), 3),
                    str(sum(its)),
                ]
            )
        print(f"`{reg}`" + (f" (eps = {eps:g} m)" if eps else "") + "\n")
        table(
            [
                "k_n [Pa/m]",
                "kappa = k_n h / E_ref",
                "max penetration [m]",
                "mean penetration [m]",
                "rel. error vs bilateral limit (top corner u_y)",
                "cond(J)",
                "Newton its",
            ],
            rows,
        )

    # 3. Smoothing-length sweep (analytic homogeneous overlap and FE)
    print(
        "### 3. Smoothing-length sensitivity (homogeneous compression, k_n = 1e10 Pa/m)\n"
    )
    rows = []
    d_ramp = q / K_N
    for eps in [1e-7, 1e-6, 1e-5, 1e-4]:
        row = [g(eps), g(eps / d_ramp, 3)]
        for reg in ("quadratic", "softplus", "hyperbolic"):
            params = NormalPenaltyParameters(K_N, reg, eps)
            pb = BlockProblem(
                (12, 4), params, contact_width=MIDSOLE, load=lambda x: q + 0 * x[0]
            )
            solve(pb, [0.25, 0.5, 0.75, 1.0])
            row.append(g(pb.diagnostics().max_penetration - d_ramp, 3))
        rows.append(row)
    print(
        f"Ramp penetration q/k_n = {d_ramp:g} m. Entries: FE penetration minus ramp value [m].\n"
    )
    table(["eps [m]", "eps / (q/k_n)", "quadratic", "softplus", "hyperbolic"], rows)

    # 4. Mesh refinement
    print(
        "### 4. Mesh refinement (smooth load, quadratic, k_n = 1e10 Pa/m, eps = 2e-6 m)\n"
    )
    rows = []
    params = NormalPenaltyParameters(K_N, "quadratic", EPS)
    for n in [(12, 4), (24, 8), (48, 16), (96, 32), (192, 64)]:
        pb = BlockProblem(n, params, load=smooth)
        its, dt = solve(pb, [0.5, 1.0])
        d = pb.diagnostics()
        uy_mean = assemble_total(pb.u[1] * pb.ds_top) / L
        rows.append(
            [
                f"{n[0]}x{n[1]}",
                g(uy_mean, 10),
                g(d.penalty_energy, 10),
                g(d.center_of_pressure[0], 10),
                g(d.max_penetration, 6),
                g(d.closed_contact_length, 5),
                g(abs(d.normal_force / pb.applied_force() - 1), 2),
                str(sum(its)),
                f"{dt:.2f}",
            ]
        )
    table(
        [
            "mesh",
            "mean top u_y [m]",
            "penalty energy [J]",
            "COP x [m]",
            "max penetration [m]",
            "closed contact length [m]",
            "|F_c/W - 1|",
            "Newton its",
            "solve time [s]",
        ],
        rows,
    )

    # 5. Contact quadrature degree
    print("### 5. Contact quadrature degree (smooth load, 48x16, quadratic)\n")
    rows = []
    for deg in [1, 2, 4, 6, 8]:
        pb = BlockProblem((48, 16), params, load=smooth, contact_degree=deg)
        its, _ = solve(pb, [0.5, 1.0])
        d = pb.diagnostics()
        rows.append(
            [
                str(deg),
                g(d.penalty_energy, 10),
                g(d.center_of_pressure[0], 10),
                g(d.max_penetration, 8),
                g(abs(d.normal_force / pb.applied_force() - 1), 2),
                str(sum(its)),
            ]
        )
    table(
        [
            "degree",
            "penalty energy [J]",
            "COP x [m]",
            "max penetration [m]",
            "|F_c/W - 1|",
            "its",
        ],
        rows,
    )

    # 6. Rigid-rotation quadrature error (partial contact, analytic reference)
    print(
        "### 6. Partial-contact quadrature error (rigid rotation, contact edge at X = L/e)\n"
    )
    bc = CONTACT
    theta, xc = 2e-3, L / math.e
    delta0 = xc * math.sin(theta)
    rows = []
    for reg, eps in [("ramp", None), ("quadratic", EPS), ("quadratic", 1e-5)]:
        params = NormalPenaltyParameters(K_N, reg, eps)
        F_ref = rotation_reference_force(params, theta, delta0)
        for deg in (2, 4):
            errs = []
            for n in (8, 32, 128):
                domain = make_domain((n, 2))
                V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
                u = rigid_rotation(V, theta, delta0)
                bnd = cu.ContactBoundary(
                    domain, facet_tags(domain), CONTACT_TAG, bc, deg
                )
                d = cu.contact_diagnostics(u, PLANE, params, bnd)
                errs.append(abs(d.normal_force / F_ref - 1))
            rows.append(
                [reg + (f" eps={eps:g}" if eps else ""), str(deg)]
                + [g(e, 2) for e in errs]
            )
    table(["s(d)", "degree", "n=8", "n=32", "n=128"], rows)


def rotation_reference_force(params, theta, delta0):
    """Adaptive-quadrature force for u = R(theta) X - X + (0, -delta0)."""
    s = math.sin(theta)

    def integrand(X):
        return float(CONTACT(X)) * float(npc.contact_pressure(X * s - delta0, params))

    return quad(
        integrand, 0, L, points=[delta0 / s], epsabs=0, epsrel=1e-13, limit=400
    )[0]


def rigid_rotation(V, theta, delta0):
    c, s = math.cos(theta), math.sin(theta)
    u = fem.Function(V)
    u.interpolate(
        lambda x: np.vstack(
            [c * x[0] - s * x[1] - x[0], s * x[0] + c * x[1] - x[1] - delta0]
        )
    )
    return u


if __name__ == "__main__":
    main()
