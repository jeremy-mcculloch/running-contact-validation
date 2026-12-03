# FE-13: Exact-contact impact loss and the shoe energy audit

**Status: study report, interpretation pending researcher approval (issue #41).** Nothing here changes the approved model. The production backend (`dynamics/fe_backend.py`), the approved assumptions of Sections 26, 29 and 31 (exact nodal Signorini contact, consistent mass, generalized-alpha `rho_inf = 0.8`, nonzero foam viscosity for production) and the FE-10 reported quantities are unchanged. `docs/shoe_fe_model.md` and `docs/scientific_specification.md` are deliberately **not** edited: the issue requires approval of the interpretation first. The proposals are in the last section.

| Module | Content | FEniCSx |
|---|---|---|
| `dynamics/energy_audit.py` | `EnergyLedger`/`energy_ledger` (signed, cumulative ledger and identity), `impact_compliance` (Delassus operator), `inelastic_impact_loss` (e = 0 impact LCP), `event_driven_signorini` (exact semi-discrete reference, linear systems) | no |
| `tests/unit/energy_audit_systems.py` | 1D bar drop with consistent or lumped mass, Kelvin–Voigt viscosity | no |
| `tests/unit/test_energy_audit.py` | Formula, reference and ledger tests; bar benchmark | no |
| `tests/benchmarks/energy_audit_problems.py` | `AuditedShoeFEBackend`: read-only per-step audit of the unchanged FE-10 backend | yes |
| `tests/benchmarks/test_shoe_energy_audit.py` | Regression tests: energy terms stay separately reported | yes |
| `scripts/fe13_energy_audit.py` | The study (all tables below) | `bar`: no; others: yes |

Commands (repository root):

```bash
uv run python scripts/fe13_energy_audit.py bar
docker compose run --rm fe python3 scripts/fe13_energy_audit.py ledger limits dt mesh velocity penalty
uv run pytest tests/unit/test_energy_audit.py
docker compose run --rm fe python3 -m pytest tests/benchmarks/test_shoe_energy_audit.py
```

Every case is synthetic or illustrative (`dynamics/synthetic_shoe.py`, the 1D bar). No measured running GRF, moment, COP or force-derived event is used anywhere.

## 1. Energy ledger

### 1.1 Terms, signs and definitions

All quantities are in the lab frame `L`, cumulative from `t_0`, in joules. A *work* term is work done **on the shoe**. A *dissipation/loss* term is energy removed from the shoe, positive when energy is removed. Step-average forces `f_bar` are the approved momentum-consistent averages (Section 31). `Delta x` is the nodal displacement over a step.

| term | definition | source |
|---|---|---|
| `Delta K` | `K - K_0`, `K = 1/2 v^T M v` (consistent mass, Newmark `v`) | mass operator |
| `Delta V` | `V - V_0`, foam hyperfoam energy `int b W dA` + plate corotational strain energy | stored-energy forms |
| `W_attach` | `sum f_bar_A . Delta x` at the attachment nodes (foot on shoe) | attachment reactions |
| `W_grav` | `sum m g . Delta x_G` | gravity |
| `W_ground` | `sum f_bar_c . Delta x` at the contact nodes (ground on shoe) | contact reactions |
| `W_drive` | `sum dt F_bar_ground . v_g` (belt drive; 0 on stationary ground) | Section 27 |
| `Delta E_c` | penalty potential change (0 for exact contact) | penalty form |
| `W_visc` | `sum dt D(z_mid, v_mid)`, `D = int b 2 eta E_dot : E_dot dA >= 0` | dissipation-rate form |
| `D_c` | `sum mu lambda_n abs(Delta s)` over slipping nodes (friction; 0 here) | Coulomb law |
| `L_c` | `-(W_ground - W_drive + Delta E_c + D_c)`, unattributed contact loss | contact reactions |
| `D_alg` | `W_attach + W_ground + W_grav - W_visc - (Delta K + Delta V)` | residual |

These are identically related by

    W_attach + W_grav + W_drive = Delta K + Delta V + Delta E_c + W_visc + D_c + L_c + D_alg.

The audit adds these read-only diagnostics (`AuditedShoeFEBackend`). None of them enters the identity.

- the foam/plate split of `Delta V`;
- `W_visc,secant = sum dt D(z_mid, (z_{n+1} - z_n)/dt)`;
- `W_ground` split by the nodal contact transition over the step: impact (open to active), release, persistent contact, open;
- impact events and the e = 0 semi-discrete loss estimate (Section 2.2);
- the largest Newmark normal velocity of a node that stays in contact.

### 1.2 No double counting

Each loss channel comes from its own source:

- `W_visc` from the constitutive dissipation-rate form only;
- `D_c` from the friction law only;
- `L_c` from the contact reaction only;
- `D_alg` is the remainder.

The checks below are tested in `tests/benchmarks/test_shoe_energy_audit.py` and `tests/unit/test_energy_audit.py`.

1. **Persistent frictionless exact contact does exactly zero work** (`Delta y = 0`, `f_x = 0`). All of `W_ground` sits on impact steps. The momentum-averaging tail on release/open steps is a correction of about 1e-4 of `L_c` (ledger table).
2. **`W_visc` is not fed by the contact.**
   - With `eta = 0`, `W_visc` is exactly 0 while `L_c > 0` and `D_alg > 0`.
   - With `eta > 0`, the secant-velocity integral agrees with the Newmark-velocity integral to about 2e-4 (demo).
   - The spurious Newmark velocity of landed nodes (Section 2.3) therefore adds no viscous dissipation through the integrand.
3. **`D_alg` is not the contact loss.** In rigid motion without contact every loss term is below 1e-10 of the kinetic energy. In the demo, `abs(D_alg)` is below 1e-4 of `W_visc`.
4. **The bookkeeping identity closes to round-off** (`closure_residual = 0` to 1e-17 J), and `energy_ledger` rebuilds `L_c` and `D_alg` independently of the driver and checks them against it.

Note that point 2 is a statement about bookkeeping. Section 2.4 shows that, with viscosity, the *dynamics* of the time-discrete impact hand most of the semi-discrete impact loss to the foam viscosity. That loss is then correctly counted as viscous dissipation of the computed motion, but the motion it comes from is a numerical one.

### 1.3 FE-10 demonstration ledger (n = 1, dt = 2e-4 s, illustrative)

TABLE_LEDGER

The audit reproduces the FE-10 values exactly (`W_visc = 0.8540 J`, `L_c = 5.79e-3 J`, `D_alg = -7.1e-5 J`; `docs/shoe_fe_model.md`). The plate strain energy returns to 8e-11 J at lift-off.

## 2. Origin of the impact loss

### 2.1 Semi-discrete problem

Exact nodal contact with a consistent mass gives the semi-discrete problem

    M a + f(u, v) = r_A + f_g + G^T lambda,   0 <= lambda _|_ g(u) >= 0.

This is a measure differential inclusion. When a node reaches the ground with normal velocity `v_k^- < 0`, a bounded force cannot stop it. The velocity must jump, by an impulse `Lambda` along the constraint:

    v^+ = v^- + M_c^{-1} G^T Lambda.

Here `M_c^{-1}` is the impulse-to-velocity map with:

- the attachment dofs prescribed;
- the plate tie as a bilateral constraint;
- nodes already in contact held in contact.

The contact law fixes only `v_k^+ >= 0`. **The constraints therefore do not determine the impact. An impact law (a restitution coefficient e) is an additional, implicit modelling choice that is not part of the continuum constitutive model.** The continuum elastic Signorini problem needs no such law, because a wave carries the momentum away.

Position-level time stepping of this inclusion converges to `e = 0` (Moreau). The perfectly inelastic impact gives, with the Delassus operator `W = G M_c^{-1} G^T`:

    Lambda = -W^{-1} v_I^-,   Delta K = -1/2 (v_I^-)^T W^{-1} v_I^-        (impact LCP if some Lambda < 0)

For one node this is `1/2 m_eff v^2` with `m_eff = 1/(M_c^{-1})_kk`. A consistent mass gives `m_eff ~ rho b h_x h_y`. The rolling contact has about `L/h_x` touchdowns, so the total semi-discrete impact loss scales like `rho b L h_y v^2`: it is **O(h) and vanishes under mesh refinement** at a fixed approach velocity. It is a spatial-discretization artifact, not friction and not viscoelasticity. Physically it is the kinetic energy of the impacting node's tributary mass, which the continuum would carry away as a wave.

### 2.2 Exact semi-discrete reference (1D bar)

`event_driven_signorini` integrates a linear semi-discrete system with one nodal Signorini constraint and the e = 0 law exactly. It uses matrix exponentials between events, bisection event location, the Moreau velocity jump at impact, and release when the contact force turns tensile. Free oscillation and point-mass drop tests reproduce closed forms to 1e-10 (unit tests).

The 1D bar benchmark (`L = 0.1 m`, `E = 1 MPa`, `rho = 200 kg/m^3`, `V = 1 m/s`, 3 wave transits, `E_0 = 10 J`) has a known continuum answer: for `eta = 0` it rebounds with `+V` and no loss.

TABLE_BAR

The bar results:

- **Semi-discrete (exact):** one impact only. The loss equals `1/2 m_eff V^2` and halves when `h` is halved (2.89, 1.44, 0.72 %). The elastic rebound tends to `V` (0.940, 0.962, 0.976). A lumped mass loses more (`m_eff = m_node`).
- **Generalized-alpha 0.8, `eta = 0`:**
  - It does **not** converge to the semi-discrete solution. The node chatters, with 3–9 micro-impacts where the reference has 1.
  - The total loss is 1.5–2x the e = 0 loss and is not monotone in `dt` at the finer meshes.
  - It still falls roughly like `O(h)` (5.9 %, 2.9 %, 1.4 % at the smallest `dt`).
  - The split between "contact work" and `D_alg` is meaningless: `D_alg` is *negative*, down to -2.7 % of `E_0`, and `-W_c` overstates the loss.
- **Generalized-alpha 0.8, `eta = 50 Pa s`:**
  - The total loss and the rebound agree with the semi-discrete reference to about 1e-3 at 20–40 elements. The rebound converges in `dt` and `h`, as Section 29 found.
  - The *split* differs. The generalized-alpha viscous dissipation exceeds the exact semi-discrete viscous dissipation by almost exactly the e = 0 impact loss (n = 20: +0.0142 E_0 against 0.0144 E_0).
  - The constraint work carries less than half of the impact loss.

### 2.3 The time-discrete mechanism

At the landing step the node is placed on the ground (`Delta u_k = -g_k,n`, small), but the Newmark velocity update is purely kinematic:

    v_{n+1} = (gamma/beta) Delta u/dt + (1 - gamma/beta) v_n + dt (1 - gamma/(2 beta)) a_n
            ~ -(gamma/beta - 1) v_n = -0.98 v_n      (rho_inf = 0.8: gamma/beta = 1.98).

The landed node therefore keeps an almost fully *reversed* Newmark velocity at zero displacement. The tests check this; the FE audit records it as "max spurious v_n". This velocity alternates in sign and decays by about `rho_inf` per step, and its Newmark acceleration is `O(v/dt)`. Through the consistent-mass coupling `M_kj a_k` it exerts `O(1/dt)` alternating forces on the neighbouring nodes, which move `O(v dt)` in the meantime. The resulting energy exchange is `O(m v^2)` and does **not** vanish as `dt -> 0`. (This is the same mechanism that makes the implicit midpoint rule fail, `docs/shoe_fe_model.md`.)

- **Without viscosity,** the exchange releases nodes again (micro-impacts) and is finally removed by the algorithmic high-frequency damping and by the repeated inelastic micro-impacts. The scheme thus implies its own, `dt`- and scheme-dependent impact law.
- **With viscosity,** the local high-frequency motion excited in the neighbours is damped by the foam viscosity. The impact energy is then reported, correctly for the computed motion, as viscous dissipation.

The FE-10 `dt` table shows exactly this. `L_c` falls with `dt` while `W_visc` rises, and `W_visc + L_c` stays at 0.8594 J to 4e-4 relative (Section 3).

### 2.4 Interpretation

| loss | status | behaviour |
|---|---|---|
| semi-discrete e = 0 impact loss `sum 1/2 v^T W^{-1} v` | **numerical** (spatial discretization with nodal constraints and consistent mass) | finite as `dt -> 0`, O(h) under refinement, quadratic in approach velocity |
| additional time-discrete redistribution | **numerical** (Newmark velocity inconsistency at landed nodes) | changes the split among `L_c`, `D_alg` and `W_visc` and does not vanish as `dt -> 0` at fixed `h`; with `eta > 0` the total is nevertheless `dt`-converged |
| `W_visc` | physical constitutive dissipation **of the computed motion** | includes the damping of impact-excited local modes, an O(h) contribution of the size of the impact loss |
| `D_c` | physical (friction) | 0 here (frictionless) |
| `D_alg` | numerical (integrator) | small and of either sign; with exact contact it is not a clean integrator diagnostic, because part of the impact redistribution lands in it |

**No physical impact or contact-dissipation law is implied or needed.** The continuum model has none. The observed loss is a discretization effect that vanishes under mesh refinement. The approved Section 29 assumption (`eta > 0`, consistent mass, option (a)) remains the regime in which the totals and the rebound converge.

## 3. Convergence and sensitivity (FE, heel strike with the plate unless stated)

Columns:

- `W_visc + L_c + D_alg` is the total mechanical loss.
- "Moreau, first touchdowns" is the e = 0 estimate of Section 2.1 for each node's first impact. It uses the Newmark velocity at the start of the impact step and the Delassus operator at `z_n` (attachment dofs prescribed, tie and active nodes bilateral).
- "max spurious v_n" is the largest Newmark normal velocity of a node that stays in contact.

### 3.1 Time step

TABLE_DT

### 3.2 Mesh and contact-node spacing

TABLE_MESH

### 3.3 Viscosity limit, rigid motion and slow onset

TABLE_LIMITS

### 3.4 Approach velocity and impact phase

TABLE_VELOCITY

### 3.5 Controlled comparison with resolved penalty contact

The penalty law (Section 25.3) is run only as a controlled numerical comparison. The production method is unchanged.

TABLE_PENALTY

FINDINGS

## 4. Proposals for researcher approval (not implemented)

None of these is implemented; each needs explicit approval.

**P1 (reporting, recommended).** Report `L_c`, `D_alg` and `W_visc` as now, and add the audit diagnostics to the production driver output. The diagnostics are:

- the e = 0 semi-discrete impact-loss estimate;
- the ground work on impact steps;
- the secant viscous integral;
- the spurious-velocity indicator.

Document that `L_c` is a **numerical** loss implied by nodal Signorini constraints with a consistent mass. It is not a physical contact dissipation. With `eta > 0`, the total `W_visc + L_c + D_alg` is the `dt`-converged quantity, and its split is not. Make mesh convergence of the total and of `W_visc` an acceptance check per loading case, in addition to the impulse.

- Approval needed for: the interpretation text in `docs/shoe_fe_model.md` and the Section 29 wording.

**P2 (zero-viscosity status).** Keep `eta = 0` exact-contact dynamics **inadmissible as production results**, as Section 29 says. The audit shows why:

- the time-discrete loss is not the semi-discrete one;
- it is not monotone in `dt`;
- the node chatters;
- `D_alg` can be negative.

`eta = 0` remains a verification limit only.

**P3 (options if the O(h) impact loss must be removed rather than refined away).** These are candidates only, each with an independent benchmark plan. None is a fitted restitution or ad hoc damping.

- **(a) Mass redistribution** (Khenous, Laborde, Renard 2008): zero mass on the contact nodes, which makes the semi-discrete problem well posed and energy conserving.
  - Equations: `M -> M_r` with `M_r` preserving total mass, COM and inertia; contact nodes massless.
  - Benchmark: the bar (continuum rebound `V`, no loss) and the FE `dt`/mesh tables.
  - Section 29 explicitly did not adopt it, so it needs approval.
- **(b) Contact-stabilized Newmark** (Deuflhard, Krause, Ertel 2008): a predictor projection that removes the spurious Newmark velocity. Benchmarks as (a).
- **(c) Compliant normal contact** (a resolved penalty or Hunt–Crossley law). This is a physical model, not a numerical fix. It would need independently measured outsole/ground compliance and damping (Section 1), and it is not proposed now.

The recommendation is P1 + P2 only. The loss is small against the viscous dissipation (0.2–0.7 % at the demonstration settings), vanishes like O(h), and is already inside the impulse mesh-convergence budget of FE-10.

## 5. Limitations

- **The exact semi-discrete reference is 1D and linear, with one constraint.** For the nonlinear FE shoe, the e = 0 loss is an *estimate* from the time-discrete pre-impact velocity, not an exact semi-discrete solution.
- **The FE cases are illustrative.** They use synthetic geometry and materials, frictionless contact, and the serial backend only (the PETSc backend shares the formulation but was not audited).
- **There is no rebound for the FE shoe.** It is attached to a prescribed foot. Rebound is characterized on the bar only.
- **Not run:** mesh `n = 8` energy audits (cost), and friction cases.
