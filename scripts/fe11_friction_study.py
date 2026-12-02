"""FE-11 friction model-selection study (synthetic benchmarks, pure NumPy).

Prints the tables used in ``docs/friction_model_selection.md``. Every
parameter is a **synthetic** benchmark value; no friction coefficient here is
an outsole property, and nothing is fitted to measured GRFs (spec Section 1).

    uv run python scripts/fe11_friction_study.py            # all tables
    uv run python scripts/fe11_friction_study.py oscillator # one table

Tables: ``steady``, ``creep``, ``oscillator``, ``epsilon``, ``belt``, ``sole``.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

from friction_references import CoulombOscillatorReference
from friction_systems import (
    SoleParameters,
    block_system,
    piecewise_linear,
    sole_system,
)

from running_contact_validation.contact.friction_candidates import (
    SLIP,
    FrictionLaw,
    FrictionStepFailure,
    integrate_friction,
    regularized_creep_rate,
    regularized_shape,
)
from running_contact_validation.contact.ground_motion import GroundMotion

MU = 0.5  # synthetic
OSC = {"m": 1.0, "k": 1000.0, "c": 4.0, "mu": MU, "N": 10.0}
OSC_T = [0.0, 0.1, 0.5, 0.9, 1.2]
OSC_X = [0.0, 0.0, 0.04, -0.01, -0.01]
T_END = 1.6


def candidates(k_t: float = 1e5, eps: float = 1e-3):
    return [
        FrictionLaw.coulomb(MU),
        FrictionLaw.regularized(MU, eps, "algebraic"),
        FrictionLaw.regularized(MU, eps, "tanh"),
        FrictionLaw.tangential_penalty(MU, k_t),
    ]


def run_oscillator(law, dt, ground=None, shift=0.0):
    base = piecewise_linear(OSC_T, OSC_X)

    def drv(t):
        x, v = base(t)
        return x + shift * t, v + shift

    s = block_system(
        OSC["m"], OSC["k"], OSC["c"], lambda t: OSC["N"], driver=drv, ground=ground
    )
    return integrate_friction(
        s,
        law,
        np.zeros(2),
        np.array([shift, 0.0]),
        dt,
        round(T_END / dt),
        initial_reaction=([OSC["N"]], [0.0]),
        raise_on_failure=False,
    )


def table_steady():
    print(
        "\n## Steady driven sliding, V = 0.2 m/s, N = 40 N (expected Coulomb force -mu N = -20 N)"
    )
    print("| law | lambda_t [N] | relative deficit | analytic deficit |")
    print("|---|---|---|---|")
    m, k, c, N, V = 0.5, 2e4, 200.0, 40.0, 0.2
    s = block_system(
        m, k, c, lambda t: N, driver=piecewise_linear([0.0, 1.0], [0.0, V])
    )
    for law in candidates():
        tr = integrate_friction(
            s, law, np.zeros(2), np.zeros(2), 5e-4, 1000, initial_reaction=([N], [0.0])
        )
        lt = tr.tangential_reaction[-1, 0]
        exp = 0.0
        if law.kind == "regularized":
            exp = 1.0 - float(regularized_shape(V / law.eps_v, law.shape))
        print(f"| {law.name} | {lt:.9f} | {1 + lt / (MU * N):.3e} | {exp:.3e} |")


def table_creep():
    print("\n## Sub-threshold load q = |F|/(mu N) held for 1 s (N = 20 N)")
    print("| law | q | displacement after 1 s [m] | analytic |")
    print("|---|---|---|---|")
    N = 20.0
    for q in (0.3, 0.6, 0.9):
        F = q * MU * N
        for law in candidates():
            s = block_system(
                1.0, 0.0, 0.0, lambda t: N, tangential_load=lambda t, F=F: F
            )
            if law.kind == "tangential_penalty":
                s.damping[0, 0] = 2.0 * np.sqrt(law.k_t)
            tr = integrate_friction(
                s,
                law,
                np.zeros(2),
                np.zeros(2),
                1e-3,
                1000,
                # the tangential penalty starts unstrained (its history is lambda_t)
                initial_reaction=(
                    [N],
                    [0.0 if law.kind == "tangential_penalty" else -F],
                ),
            )
            if law.kind == "coulomb":
                ana = "0 (exact stick)"
            elif law.kind == "regularized":
                ana = f"{float(regularized_creep_rate(q, law.eps_v, law.shape)) * 1.0:.4e} (creep)"
            else:
                ana = f"{F / law.k_t:.4e} (elastic F/k_t)"
            print(f"| {law.name} | {q} | {tr.u[-1, 0]:.4e} | {ana} |")


def oscillator_reference():
    ref = CoulombOscillatorReference(**OSC, times=OSC_T, positions=OSC_X, t_end=T_END)
    tf = np.linspace(0, T_END, 400001)
    lamf = ref.evaluate(tf)[2]
    Iref = np.concatenate([[0], np.cumsum(0.5 * (lamf[1:] + lamf[:-1]) * np.diff(tf))])
    slip = sum(
        abs(ref._slip_state(p, p.t1)[0] - p.x0) for p in ref.phases if p.kind == "slip"
    )
    return ref, tf, Iref, slip


def table_oscillator():
    ref, tf, Iref, slip = oscillator_reference()
    print(
        "\n## Stick-slip-stick-reverse-stick oscillator vs. event-driven Coulomb reference "
        f"(m = 1 kg, k = 1000 N/m, c = 4 N s/m, mu N = 5 N; reference D_f = {MU * OSC['N'] * slip:.6f} J)"
    )
    print(
        "| law | dt [s] | max |x - x_ref| [m] | max impulse error [N s] | "
        "D_f [J] | D_alg [J] | Newton mean/max | restarts |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for law in candidates():
        for dt in (1e-3, 2.5e-4, 6.25e-5):
            tr = run_oscillator(law, dt)
            x = ref.evaluate(tr.t)[0]
            imp = np.concatenate([[0], np.cumsum(tr.force_average[:, 0, 0] * dt)])
            ei = np.max(np.abs(imp - np.interp(tr.t, tf, Iref)))
            print(
                f"| {law.name} | {dt:g} | {np.max(np.abs(tr.u[:, 0] - x)):.2e} | {ei:.2e} | "
                f"{tr.friction_dissipation[-1]:.6f} | {tr.algorithmic_dissipation[-1]:.1e} | "
                f"{tr.newton_iterations.mean():.2f}/{tr.newton_iterations.max()} | "
                f"{tr.augmentation_restarts.sum()} |"
            )


def table_epsilon():
    ref, tf, Iref, _ = oscillator_reference()
    print(
        "\n## Regularization velocity sweep (algebraic shape, oscillator, dt = 2.5e-4 s)"
    )
    print(
        "| eps_v [m/s] | max |x - x_ref| [m] | impulse error [N s] | Newton mean/max | restarts | status |"
    )
    print("|---|---|---|---|---|---|")
    for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        law = FrictionLaw.regularized(MU, eps)
        tr = run_oscillator(law, 2.5e-4)
        x = ref.evaluate(tr.t)[0]
        n = tr.t.size
        imp = np.concatenate([[0], np.cumsum(tr.force_average[:, 0, 0] * 2.5e-4)])
        ei = np.max(np.abs(imp - np.interp(tr.t, tf, Iref)))
        it = tr.newton_iterations
        print(
            f"| {eps:g} | {np.max(np.abs(tr.u[:, 0] - x[:n])):.2e} | {ei:.2e} | "
            f"{it.mean():.2f}/{it.max()} | {tr.augmentation_restarts.sum()} | "
            f"{'FAILED ' + tr.failure if tr.failed else 'ok'} |"
        )


def table_belt():
    print(
        "\n## Treadmill (V_belt = 3 m/s) vs. stationary ground, oscillator, dt = 5e-4 s"
    )
    print(
        "| law | max |x_lab - v_g t - x| [m] | max |dlambda_t| [N] | status identical | D_f lab/ground |"
    )
    print("|---|---|---|---|---|")
    for law in candidates():
        a = run_oscillator(law, 5e-4)
        b = run_oscillator(law, 5e-4, ground=GroundMotion.treadmill(3.0), shift=-3.0)
        dx = np.max(np.abs(b.u[:, 0] + 3.0 * b.t - a.u[:, 0]))
        dl = np.max(np.abs(b.tangential_reaction - a.tangential_reaction))
        print(
            f"| {law.name} | {dx:.1e} | {dl:.1e} | {np.array_equal(a.status, b.status)} | "
            f"{b.friction_dissipation[-1] / a.friction_dissipation[-1]:.12f} |"
        )


def sole_run(n_nodes, dt, law, ground=None):
    par = SoleParameters()
    s, u0, v0, att = sole_system(n_nodes, par, ground=ground)
    t0 = time.perf_counter()
    try:
        tr = integrate_friction(s, law, u0, v0, dt, round(par.stance / dt))
    except FrictionStepFailure as exc:
        return None, str(exc), time.perf_counter() - t0
    fb = tr.force_average
    xs = np.array([s.contact_positions(u) for u in tr.u])
    xm = 0.5 * (xs[:-1] + xs[1:])
    Fx, Fy = fb[..., 0].sum(1), fb[..., 1].sum(1)
    Mo = np.sum(xm[..., 0] * fb[..., 1] - xm[..., 1] * fb[..., 0], axis=1)
    rA = np.array(
        [att(0.5 * (a + b))[2] for a, b in zip(tr.t[:-1], tr.t[1:], strict=True)]
    )
    MA = Mo - (rA[:, 0] * Fy - rA[:, 1] * Fx)  # about the attachment origin (mid-step)
    out = {
        "Ix": Fx.sum() * dt,
        "Iy": Fy.sum() * dt,
        "Igross": np.abs(Fx).sum() * dt,
        "Mo": Mo.sum() * dt,
        "MA": MA.sum() * dt,
        "Fy_peak": Fy.max(),
        "Fx_min": Fx.min(),
        "Fx_max": Fx.max(),
        "slip": float(np.mean(tr.status == SLIP)),
        "Df": tr.friction_dissipation[-1],
        "Dfbar": tr.average_friction_dissipation[-1],
        "Wv": tr.viscous_work[-1],
        "Dalg": tr.algorithmic_dissipation[-1],
        "it": tr.newton_iterations,
        "rs": int(tr.augmentation_restarts.sum()),
        "ln_min": float(tr.normal_reaction.min()),
    }
    return out, "", time.perf_counter() - t0


def table_sole():
    par = SoleParameters()
    print(
        "\n## Synthetic heel-to-toe sole (L = 0.25 m, k_n = 2e5 N/m, k_s = 6e4 N/m, mu = 0.5), "
        f"stance {par.stance} s"
    )
    print(
        "| law | nodes | dt [s] | I_x [N s] | gross |I_x| [N s] | I_y [N s] | angular impulse O / A [N m s] | "
        "F_y peak [N] | F_x min/max [N] | slip frac | D_f [J] | D_f(f_bar) [J] | W_visc [J] | D_alg [J] | "
        "Newton mean/max | restarts | runtime [s] |"
    )
    print("|" + "---|" * 17)
    k_t_node = (
        2e5 / 10
    )  # per node, comparable to the per-node foundation normal stiffness
    laws = [
        FrictionLaw.frictionless(),
        FrictionLaw.coulomb(MU),
        FrictionLaw.regularized(MU, 1e-3),
        FrictionLaw.regularized(MU, 1e-2),
        FrictionLaw.tangential_penalty(MU, k_t_node),
    ]
    cases = [
        (11, 2e-4),
        (11, 1e-4),
        (11, 5e-5),
        (11, 2.5e-5),
        (21, 2e-4),
        (41, 2e-4),
        (81, 2e-4),
    ]
    for law in laws:
        for n, dt in (
            cases if law.kind == "coulomb" else [(11, 1e-4), (11, 5e-5), (41, 2e-4)]
        ):
            o, err, rt = sole_run(n, dt, law)
            if o is None:
                print(f"| {law.name} | {n} | {dt:g} | FAILED: {err} |")
                continue
            print(
                f"| {law.name} | {n} | {dt:g} | {o['Ix']:.4f} | {o['Igross']:.3f} | {o['Iy']:.4f} | "
                f"{o['Mo']:.4f} / {o['MA']:.4f} | {o['Fy_peak']:.1f} | {o['Fx_min']:.1f}/{o['Fx_max']:.1f} | "
                f"{o['slip']:.3f} | {o['Df']:.4f} | {o['Dfbar']:.4f} | {o['Wv']:.4f} | {o['Dalg']:.1e} | "
                f"{o['it'].mean():.2f}/{o['it'].max()} | {o['rs']} | {rt:.1f} |"
            )
    print("\n### Treadmill invariance of the sole (Coulomb, 11 nodes, dt = 1e-4 s)")
    a, _, _ = sole_run(11, 1e-4, FrictionLaw.coulomb(MU))
    b, _, _ = sole_run(
        11, 1e-4, FrictionLaw.coulomb(MU), ground=GroundMotion.treadmill(3.0)
    )
    for key in ("Ix", "Iy", "Df"):
        print(f"- {key}: stationary {a[key]:.10f}, belt 3 m/s {b[key]:.10f}")


TABLES = {
    "steady": table_steady,
    "creep": table_creep,
    "oscillator": table_oscillator,
    "epsilon": table_epsilon,
    "belt": table_belt,
    "sole": table_sole,
}


def main(argv: list[str]) -> None:
    names = argv or list(TABLES)
    print(
        "FE-11 friction study: synthetic benchmark parameters only (not outsole properties)."
    )
    print(f"numpy {np.__version__}, python {sys.version.split()[0]}")
    for name in names:
        TABLES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
