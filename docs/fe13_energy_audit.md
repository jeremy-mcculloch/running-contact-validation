# FE-13: Exact-contact impact loss and the shoe energy audit

**Status: approved (spec Section 35; PR #47 review 6177153404).** The researcher adopted P1 and P2 and settled P3 by accepting the O(h) loss under mesh refinement (Section 4). No physical model changed. The production backend now reports the audit diagnostics (`FEBackendSettings.energy_diagnostics`, default on), the driver records them in `ShoeResponse.extra["diagnostics"]`, and `energy_ledger` assembles them. `docs/shoe_fe_model.md` carries the approved interpretation.

| Module | Content | FEniCSx |
|---|---|---|
| `dynamics/energy_audit.py` | `EnergyLedger`/`energy_ledger` (signed, cumulative ledger and identity), `impact_compliance` (Delassus operator), `inelastic_impact_loss` (e = 0 impact LCP), `event_driven_signorini` (exact semi-discrete reference, linear systems) | no |
| `tests/unit/energy_audit_systems.py` | 1D bar drop with consistent or lumped mass, Kelvin–Voigt viscosity | no |
| `tests/unit/test_energy_audit.py` | Formula, reference and ledger tests; bar benchmark | no |
| `dynamics/fe_backend.py`, `dynamics/shoe_component.py` | Read-only energy diagnostics of the production backend (`ShoeStepResult.diagnostics`), recorded per grid time by the driver | yes / no |
| `tests/benchmarks/energy_audit_problems.py` | Run and ledger helpers for the study and tests | yes |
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

The backend adds these read-only diagnostics (`ShoeStepResult.diagnostics`, Section 35). None of them enters the identity.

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

| term (cumulative to t = 80 ms) | with plate | no plate |
|---|---|---|
| delta_kinetic | -1.883973e-01 | -1.609231e-01 |
| delta_stored | 7.069346e-05 | 6.714985e-05 |
| attachment_work | 6.471884e-01 | 6.546977e-01 |
| gravity_work | 2.424790e-02 | 2.042146e-02 |
| ground_work | -5.791776e-03 | -6.097645e-03 |
| drive_work | 0.000000e+00 | 0.000000e+00 |
| delta_contact_potential | 0.000000e+00 | 0.000000e+00 |
| viscous_dissipation | 8.540425e-01 | 8.299364e-01 |
| contact_dissipation | 0.000000e+00 | 0.000000e+00 |
| unattributed_contact_loss | 5.791776e-03 | 6.097645e-03 |
| algorithmic_dissipation | -7.135156e-05 | -5.897544e-05 |
| closure_residual | 0.000000e+00 | 0.000000e+00 |
| delta_foam_energy | 7.069339e-05 | 6.714985e-05 |
| delta_plate_energy | 7.737794e-11 | 0.000000e+00 |
| viscous_dissipation_secant | 8.538527e-01 | 8.297334e-01 |
| ground_work_impact | -5.791695e-03 | -6.097545e-03 |
| ground_work_release | 7.850494e-08 | 4.297983e-08 |
| ground_work_persistent | 0.000000e+00 | 0.000000e+00 |
| ground_work_open | -1.596530e-07 | -1.429967e-07 |
| inelastic_impact_loss_first | 3.938116e-04 | 4.542199e-04 |
| inelastic_impact_loss_all | 3.938116e-04 | 4.542199e-04 |
| max stored energy | 2.1840 | 2.1299 |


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

| eta [Pa s] | elements | mass | solution | impacts | impact / contact loss | W_visc | D_alg | total loss | rebound v/V |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | consistent | exact semi-discrete | 1 | 0.02887 | 0.00000 | - | 0.02887 | 0.93985 |
| 0 | 10 | consistent | gen-alpha dt = 2.5e-05 | 3 | 0.06667 | 0.00000 | -0.01973 | 0.04694 | 0.93090 |
| 0 | 10 | consistent | gen-alpha dt = 6.25e-06 | 6 | 0.08120 | 0.00000 | -0.02702 | 0.05418 | 0.91822 |
| 0 | 10 | consistent | gen-alpha dt = 1.56e-06 | 9 | 0.07504 | 0.00000 | -0.01564 | 0.05941 | 0.92311 |
| 0 | 10 | lumped | exact semi-discrete | 1 | 0.05000 | 0.00000 | - | 0.05000 | 0.92815 |
| 0 | 10 | lumped | gen-alpha dt = 2.5e-05 | 5 | 0.16032 | 0.00000 | -0.06731 | 0.09302 | 0.90569 |
| 0 | 10 | lumped | gen-alpha dt = 6.25e-06 | 6 | 0.17138 | 0.00000 | -0.07185 | 0.09954 | 0.89927 |
| 0 | 10 | lumped | gen-alpha dt = 1.56e-06 | 9 | 0.17367 | 0.00000 | -0.07276 | 0.10090 | 0.89689 |
| 0 | 20 | consistent | exact semi-discrete | 1 | 0.01443 | 0.00000 | - | 0.01443 | 0.96215 |
| 0 | 20 | consistent | gen-alpha dt = 2.5e-05 | 5 | 0.03728 | 0.00000 | -0.01981 | 0.01746 | 0.96071 |
| 0 | 20 | consistent | gen-alpha dt = 6.25e-06 | 9 | 0.05080 | 0.00000 | -0.02556 | 0.02524 | 0.95097 |
| 0 | 20 | consistent | gen-alpha dt = 1.56e-06 | 5 | 0.03938 | 0.00000 | -0.01013 | 0.02924 | 0.95667 |
| 0 | 20 | lumped | exact semi-discrete | 1 | 0.02500 | 0.00000 | - | 0.02500 | 0.95738 |
| 0 | 40 | consistent | exact semi-discrete | 1 | 0.00722 | 0.00000 | - | 0.00722 | 0.97607 |
| 0 | 40 | consistent | gen-alpha dt = 2.5e-05 | 2 | 0.00047 | 0.00000 | 0.01057 | 0.01104 | 0.98610 |
| 0 | 40 | consistent | gen-alpha dt = 6.25e-06 | 3 | 0.01667 | 0.00000 | -0.00481 | 0.01186 | 0.97483 |
| 0 | 40 | consistent | gen-alpha dt = 1.56e-06 | 6 | 0.02030 | 0.00000 | -0.00675 | 0.01355 | 0.97286 |
| 0 | 40 | lumped | exact semi-discrete | 1 | 0.01250 | 0.00000 | - | 0.01250 | 0.97417 |
| 50 | 10 | consistent | exact semi-discrete | 1 | 0.02887 | 0.30518 | - | 0.33405 | 0.78869 |
| 50 | 10 | consistent | gen-alpha dt = 2.5e-05 | 2 | 0.02364 | 0.32541 | -0.01242 | 0.33663 | 0.78698 |
| 50 | 10 | consistent | gen-alpha dt = 6.25e-06 | 4 | 0.01958 | 0.33405 | -0.01633 | 0.33731 | 0.78636 |
| 50 | 10 | consistent | gen-alpha dt = 1.56e-06 | 16 | 0.02016 | 0.33139 | -0.01449 | 0.33706 | 0.78650 |
| 50 | 10 | lumped | exact semi-discrete | 1 | 0.05000 | 0.28841 | - | 0.33841 | 0.78431 |
| 50 | 10 | lumped | gen-alpha dt = 2.5e-05 | 4 | 0.05490 | 0.31926 | -0.02498 | 0.34918 | 0.77679 |
| 50 | 10 | lumped | gen-alpha dt = 6.25e-06 | 4 | 0.04596 | 0.34744 | -0.03784 | 0.35556 | 0.77235 |
| 50 | 10 | lumped | gen-alpha dt = 1.56e-06 | 8 | 0.05420 | 0.32049 | -0.02432 | 0.35037 | 0.77573 |
| 50 | 20 | consistent | exact semi-discrete | 1 | 0.01443 | 0.31877 | - | 0.33321 | 0.78931 |
| 50 | 20 | consistent | gen-alpha dt = 2.5e-05 | 2 | 0.00844 | 0.33014 | -0.00481 | 0.33377 | 0.78905 |
| 50 | 20 | consistent | gen-alpha dt = 6.25e-06 | 3 | 0.00655 | 0.33293 | -0.00590 | 0.33358 | 0.78907 |
| 50 | 20 | consistent | gen-alpha dt = 1.56e-06 | 3 | 0.00595 | 0.33327 | -0.00570 | 0.33352 | 0.78908 |
| 50 | 20 | lumped | exact semi-discrete | 1 | 0.02500 | 0.30933 | - | 0.33433 | 0.78821 |
| 50 | 40 | consistent | exact semi-discrete | 1 | 0.00722 | 0.32583 | - | 0.33305 | 0.78940 |
| 50 | 40 | consistent | gen-alpha dt = 2.5e-05 | 2 | 0.00442 | 0.32708 | 0.00179 | 0.33330 | 0.78935 |
| 50 | 40 | consistent | gen-alpha dt = 6.25e-06 | 2 | 0.00348 | 0.33348 | -0.00383 | 0.33313 | 0.78936 |
| 50 | 40 | consistent | gen-alpha dt = 1.56e-06 | 4 | 0.00221 | 0.33393 | -0.00308 | 0.33307 | 0.78937 |
| 50 | 40 | lumped | exact semi-discrete | 1 | 0.01250 | 0.32083 | - | 0.33333 | 0.78912 |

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
  - At 20–40 elements, the constraint work carries less than half of the impact loss.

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

plate, eta = 300 Pa s:

| dt [s] | impulse [N s] | ang. impulse O [N m s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0002 | 33.6931280 | 0.5176972 | 0.85404 | 5.792e-03 | -7.14e-05 | 0.85976 | 3.938e-04 | 28 (0) | 3.26e-01 | 6 |
| 0.0001 | 33.6931931 | 0.5176918 | 0.85692 | 2.512e-03 | 6.85e-05 | 0.85950 | 3.375e-04 | 28 (0) | 3.40e-01 | 13 |
| 5e-05 | 33.6932006 | 0.5176918 | 0.85771 | 1.679e-03 | 6.98e-05 | 0.85946 | 3.396e-04 | 28 (0) | 3.51e-01 | 28 |
| 2.5e-05 | 33.6931994 | 0.5176916 | 0.85831 | 1.046e-03 | 8.83e-05 | 0.85944 | 3.335e-04 | 29 (1) | 3.04e-01 | 50 |
| 1.25e-05 | 33.6931999 | 0.5176916 | 0.85870 | 6.648e-04 | 7.38e-05 | 0.85944 | 3.347e-04 | 34 (6) | 2.74e-01 | 104 |

plate, eta = 0 Pa s:

| dt [s] | impulse [N s] | ang. impulse O [N m s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0002 | 33.5833334 | 0.5343936 | 0.00000 | 1.144e-03 | 1.15e-03 | 0.00229 | 1.103e-03 | 32 (4) | 1.07e+00 | 8 |
| 0.0001 | 33.5854503 | 0.5340327 | 0.00000 | 1.027e-03 | 6.32e-04 | 0.00166 | 1.115e-03 | 47 (19) | 1.02e+00 | 15 |
| 5e-05 | 33.5866975 | 0.5342260 | 0.00000 | 1.043e-03 | 3.32e-04 | 0.00137 | 9.475e-04 | 79 (51) | 1.42e+00 | 35 |
| 2.5e-05 | 33.5863675 | 0.5342380 | 0.00000 | 1.223e-03 | 8.74e-05 | 0.00131 | 1.106e-03 | 118 (90) | 1.02e+00 | 62 |
| 1.25e-05 | 33.5866680 | 0.5342800 | 0.00000 | 1.445e-03 | 5.89e-05 | 0.00150 | 9.492e-04 | 188 (160) | 1.47e+00 | 116 |

no plate, eta = 300 Pa s:

| dt [s] | impulse [N s] | ang. impulse O [N m s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0002 | 32.8524057 | 0.5042097 | 0.82994 | 6.098e-03 | -5.90e-05 | 0.83598 | 4.542e-04 | 28 (0) | 3.64e-01 | 3 |
| 0.0001 | 32.8525256 | 0.5042074 | 0.83257 | 3.118e-03 | 4.44e-05 | 0.83573 | 3.980e-04 | 28 (0) | 3.82e-01 | 5 |
| 5e-05 | 32.8525220 | 0.5042066 | 0.83380 | 1.787e-03 | 9.51e-05 | 0.83568 | 3.893e-04 | 28 (0) | 3.70e-01 | 8 |
| 2.5e-05 | 32.8525215 | 0.5042066 | 0.83437 | 1.202e-03 | 9.71e-05 | 0.83567 | 3.929e-04 | 30 (2) | 3.47e-01 | 18 |
| 1.25e-05 | 32.8525214 | 0.5042065 | 0.83476 | 8.418e-04 | 6.87e-05 | 0.83567 | 3.838e-04 | 33 (5) | 3.60e-01 | 36 |

no plate, eta = 0 Pa s:

| dt [s] | impulse [N s] | ang. impulse O [N m s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0002 | 32.7467470 | 0.5204592 | 0.00000 | 1.077e-03 | 1.54e-03 | 0.00262 | 1.219e-03 | 29 (1) | 8.26e-01 | 4 |
| 0.0001 | 32.7477581 | 0.5204658 | 0.00000 | 9.830e-04 | 7.84e-04 | 0.00177 | 1.008e-03 | 44 (16) | 7.78e-01 | 6 |
| 5e-05 | 32.7462383 | 0.5203923 | 0.00000 | 1.141e-03 | 2.57e-04 | 0.00140 | 1.101e-03 | 83 (55) | 5.61e-01 | 10 |
| 2.5e-05 | 32.7453645 | 0.5203196 | 0.00000 | 1.222e-03 | 7.15e-05 | 0.00129 | 1.087e-03 | 127 (99) | 7.32e-01 | 23 |
| 1.25e-05 | 32.7461137 | 0.5203525 | 0.00000 | 1.377e-03 | 5.15e-05 | 0.00143 | 1.034e-03 | 181 (153) | 7.44e-01 | 37 |

### 3.2 Mesh and contact-node spacing

plate, eta = 300 Pa s:

| mesh | dofs | contact nodes | impulse [N s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n = 1 | 464 | 28 | 33.693201 | 0.85771 | 1.679e-03 | 6.98e-05 | 0.85946 | 3.396e-04 | 28 (0) | 3.51e-01 | 33 |
| n = 2 | 1461 | 55 | 33.660831 | 0.85780 | 1.525e-03 | -8.97e-06 | 0.85931 | 1.039e-04 | 55 (0) | 2.71e-01 | 51 |
| n = 4 | 5075 | 109 | 33.645725 | 0.85780 | 1.448e-03 | -4.98e-05 | 0.85920 | 3.593e-05 | 109 (0) | 2.14e-01 | 152 |
| dx / 2 only (54 x 5) | 911 | 55 | 33.666492 | 0.85779 | 1.386e-03 | 1.04e-05 | 0.85919 | 1.854e-04 | 55 (0) | 2.58e-01 | 42 |
| dy / 2 only (27 x 10) | 744 | 28 | 33.688776 | 0.85783 | 1.661e-03 | 3.92e-05 | 0.85953 | 1.733e-04 | 28 (0) | 3.69e-01 | 29 |

plate, eta = 0 Pa s:

| mesh | dofs | contact nodes | impulse [N s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n = 1 | 464 | 28 | 33.586698 | 0.00000 | 1.043e-03 | 3.32e-04 | 0.00137 | 9.475e-04 | 79 (51) | 1.42e+00 | 29 |
| n = 2 | 1461 | 55 | 33.550315 | 0.00000 | 5.466e-04 | 4.17e-04 | 0.00096 | 4.726e-04 | 136 (81) | 5.89e-01 | 64 |
| n = 4 | 5075 | 109 | 33.535050 | 0.00000 | 3.474e-04 | 5.25e-04 | 0.00087 | 2.623e-04 | 203 (94) | 1.07e+00 | 201 |
| dx / 2 only (54 x 5) | 911 | 55 | 33.560291 | 0.00000 | 1.069e-03 | 2.95e-04 | 0.00136 | 9.617e-04 | 161 (106) | 6.18e-01 | 48 |
| dy / 2 only (27 x 10) | 744 | 28 | 33.580800 | 0.00000 | 6.158e-04 | 4.72e-04 | 0.00109 | 6.743e-04 | 70 (42) | 9.04e-01 | 42 |

### 3.3 Viscosity limit, rigid motion and slow onset

**Rigid motion without contact (constant velocity, gravity on, dt = 2e-4 s)**

| case | dK [J] | W_grav [J] | W_attach [J] | abs(dV) [J] | W_visc [J] | L_c [J] | D_alg [J] |
|---|---|---|---|---|---|---|---|
| plate | 2.275e-10 | 5.788e-03 | -5.784e-03 | 1.9e-06 | 1.9e-06 | -0.0e+00 | -3.0e-09 |
| no plate | 2.412e-10 | 4.829e-03 | -4.826e-03 | 1.2e-06 | 1.2e-06 | -0.0e+00 | -2.4e-09 |

**Viscosity sweep (heel strike, n = 1, dt = 5e-5 s)**

| case | eta [Pa s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] |
|---|---|---|---|---|---|---|---|---|
| plate | 300 | 0.85771 | 1.679e-03 | 6.98e-05 | 0.85946 | 3.396e-04 | 28 (0) | 3.51e-01 |
| plate | 100 | 0.29531 | 8.726e-04 | 1.15e-04 | 0.29630 | 3.978e-04 | 29 (1) | 4.78e-01 |
| plate | 30 | 0.09229 | 5.781e-04 | 5.04e-05 | 0.09292 | 5.353e-04 | 43 (15) | 4.49e-01 |
| plate | 10 | 0.03294 | 6.478e-04 | 4.30e-05 | 0.03363 | 6.547e-04 | 46 (18) | 4.55e-01 |
| plate | 0 | 0.00000 | 1.043e-03 | 3.32e-04 | 0.00137 | 9.475e-04 | 79 (51) | 1.42e+00 |
| no plate | 300 | 0.83380 | 1.787e-03 | 9.51e-05 | 0.83568 | 3.893e-04 | 28 (0) | 3.70e-01 |
| no plate | 100 | 0.28732 | 1.043e-03 | 1.11e-04 | 0.28847 | 4.638e-04 | 31 (3) | 4.47e-01 |
| no plate | 30 | 0.09029 | 6.850e-04 | 3.31e-05 | 0.09101 | 6.165e-04 | 43 (15) | 5.90e-01 |
| no plate | 10 | 0.03283 | 7.919e-04 | 4.72e-05 | 0.03366 | 8.407e-04 | 48 (20) | 6.18e-01 |
| no plate | 0 | 0.00000 | 1.141e-03 | 2.57e-04 | 0.00140 | 1.101e-03 | 83 (55) | 5.61e-01 |

**Slow contact onset: quasi-static compression (phi = 0.02, quintic 50 ms ramp, no plate)**

| eta [Pa s] | dt [s] | W_attach [J] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] |
|---|---|---|---|---|---|---|---|---|---|
| 300 | 0.0005 | 0.38569 | 0.05964 | 5.026e-04 | 2.03e-06 | 0.06014 | 1.921e-05 | 20 (0) | 1.07e-01 |
| 300 | 0.00025 | 0.38566 | 0.05984 | 2.643e-04 | 1.81e-06 | 0.06011 | 1.732e-05 | 20 (0) | 1.03e-01 |
| 300 | 0.000125 | 0.38565 | 0.05996 | 1.358e-04 | 4.91e-06 | 0.06010 | 1.718e-05 | 20 (0) | 1.06e-01 |
| 0 | 0.0005 | 0.32565 | 0.00000 | 6.771e-05 | 2.64e-05 | 0.00009 | 1.552e-05 | 20 (0) | 1.01e-01 |
| 0 | 0.00025 | 0.32562 | 0.00000 | 3.939e-05 | 1.67e-05 | 0.00006 | 1.525e-05 | 20 (0) | 1.02e-01 |
| 0 | 0.000125 | 0.32561 | 0.00000 | 1.464e-05 | 1.40e-05 | 0.00003 | 1.481e-05 | 20 (0) | 1.05e-01 |

### 3.4 Approach velocity and impact phase

Plate, n = 1, dt = 5e-5 s. The heel approach speed is the vertical heel-corner speed at touchdown; the gap shifts move the touchdown instant within a step.

eta = 300 Pa s:

| case | heel approach speed [m/s] | impulse [N s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] |
|---|---|---|---|---|---|---|---|---|---|
| T = 0.08 s | 0.116 | 67.165462 | 0.43269 | 4.509e-04 | 1.23e-05 | 0.43315 | 8.192e-05 | 28 (0) | 1.47e-01 |
| T = 0.04 s | 0.232 | 33.693201 | 0.85771 | 1.679e-03 | 6.98e-05 | 0.85946 | 3.396e-04 | 28 (0) | 3.51e-01 |
| T = 0.02 s | 0.465 | 17.073333 | 1.69834 | 7.917e-03 | 3.84e-04 | 1.70664 | 1.890e-03 | 28 (0) | 7.79e-01 |
| gap0 + 4.59 um (0.40 v dt) | 0.232 | 33.682262 | 0.85787 | 1.698e-03 | 6.89e-05 | 0.85964 | 3.412e-04 | 28 (0) | 3.61e-01 |
| gap0 + 9.18 um (0.79 v dt) | 0.232 | 33.671354 | 0.85803 | 1.711e-03 | 6.75e-05 | 0.85981 | 3.423e-04 | 28 (0) | 3.18e-01 |
| gap0 + 13.76 um (1.19 v dt) | 0.232 | 33.660451 | 0.85823 | 1.685e-03 | 7.14e-05 | 0.85999 | 3.436e-04 | 28 (0) | 3.12e-01 |

eta = 0 Pa s:

| case | heel approach speed [m/s] | impulse [N s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] |
|---|---|---|---|---|---|---|---|---|---|
| T = 0.08 s | 0.116 | 67.110488 | 0.00000 | 1.240e-04 | 3.32e-05 | 0.00016 | 1.124e-04 | 66 (38) | 3.82e-01 |
| T = 0.04 s | 0.232 | 33.586698 | 0.00000 | 1.043e-03 | 3.32e-04 | 0.00137 | 9.475e-04 | 79 (51) | 1.42e+00 |
| T = 0.02 s | 0.465 | 16.854958 | 0.00000 | 7.533e-03 | 1.14e-03 | 0.00867 | 5.911e-03 | 107 (79) | 2.29e+00 |
| gap0 + 4.59 um (0.40 v dt) | 0.232 | 33.575603 | 0.00000 | 1.000e-03 | 3.65e-04 | 0.00137 | 9.286e-04 | 81 (53) | 1.62e+00 |
| gap0 + 9.18 um (0.79 v dt) | 0.232 | 33.564611 | 0.00000 | 9.971e-04 | 3.56e-04 | 0.00135 | 9.909e-04 | 81 (53) | 1.66e+00 |
| gap0 + 13.76 um (1.19 v dt) | 0.232 | 33.553726 | 0.00000 | 1.024e-03 | 3.49e-04 | 0.00137 | 9.996e-04 | 88 (60) | 1.74e+00 |

### 3.5 Controlled comparison with resolved penalty contact

The penalty law (Section 25.3) is run only as a controlled numerical comparison. The production method is unchanged.

| contact | eta [Pa s] | impulse [N s] | W_visc [J] | L_c [J] | D_alg [J] | W_visc + L_c + D_alg [J] | Moreau, first touchdowns [J] | impacts (re-impacts) | max spurious v_n [m/s] | dE_c end [J] |
|---|---|---|---|---|---|---|---|---|---|---|
| exact | 300 | 33.693199 | 0.85831 | 1.046e-03 | 8.83e-05 | 0.85944 | 3.335e-04 | 29 (1) | 3.04e-01 | - |
| penalty k_n = 2e+08 | 300 | 32.472916 | 0.79040 | -1.165e-05 | -1.34e-06 | 0.79039 | 0.000e+00 | 0 (0) | 0.00e+00 | 0.0e+00 |
| penalty k_n = 2e+09 | 300 | 33.526899 | 0.85014 | -3.541e-05 | -4.14e-06 | 0.85010 | 0.000e+00 | 0 (0) | 0.00e+00 | 0.0e+00 |
| exact | 0 | 33.586368 | 0.00000 | 1.223e-03 | 8.74e-05 | 0.00131 | 1.106e-03 | 118 (90) | 1.02e+00 | - |
| penalty k_n = 2e+08 | 0 | 32.372370 | 0.00000 | 1.482e-05 | 5.27e-05 | 0.00007 | 0.000e+00 | 0 (0) | 0.00e+00 | 0.0e+00 |
| penalty k_n = 2e+09 | 0 | 33.421105 | 0.00000 | 2.647e-04 | 8.09e-04 | 0.00107 | 0.000e+00 | 0 (0) | 0.00e+00 | 0.0e+00 |

### 3.6 Findings

1. **No double counting (ledger, Section 1.2).** All exact-contact constraint work occurs on impact steps. Persistent contact does exactly zero work. `W_visc` is exactly 0 for `eta = 0` and is unchanged (to 2e-4) when it is evaluated with secant velocities. In rigid motion every loss is below 1e-9 J.

2. **`eta = 300 Pa s` (demonstration viscosity).** The *total* loss `W_visc + L_c + D_alg` is converged:
   - in `dt`: 0.85976 → 0.85944 J, constant to 1e-6 J below `dt = 2.5e-5 s`;
   - in mesh: 0.85946 / 0.85931 / 0.85920 J for n = 1, 2, 4 at `dt = 5e-5 s`.

   `W_visc` is mesh converged to 1e-4 relative. The split is not converged:
   - `L_c` falls with `dt` roughly like `dt^0.6–1` (5.8e-3 → 6.6e-4 J), and `W_visc` absorbs the difference.
   - At fixed `dt = 5e-5 s`, `L_c` is almost mesh independent (1.68 → 1.45e-3 J). There the time-discrete part dominates.

   The e = 0 semi-discrete estimate behaves as the analysis predicts. It is `dt`-converged (3.35e-4 J ± 1 %) and falls under mesh refinement (3.4e-4 → 1.0e-4 → 3.6e-5 J). Re-impacts appear only for `dt <= 2.5e-5 s` (1 and 6).

3. **Zero-viscosity limit.** The impact loss is **discretization dependent and not admissible as a production result**. This confirms Section 29.
   - The total loss is not monotone in `dt` (2.29, 1.66, 1.37, 1.31, 1.50e-3 J).
   - Re-impacts grow without bound under `dt` refinement (4 → 160).
   - The spurious Newmark normal velocities of landed nodes reach 1–1.5 m/s, against a 0.23 m/s heel approach speed.
   - Under mesh refinement the total falls (1.37, 0.96, 0.87e-3 J) and the e = 0 estimate falls like O(h) (9.5, 4.7, 2.6e-4 J).
   - The loss is set by the element size normal to the ground. Halving `dy` reduces the estimate to 6.7e-4 J; halving `dx` (twice as many contact nodes) leaves it at 9.6e-4 J. This is consistent with `sum m_eff ~ rho b L h_y`.
   - The vertical impulse differs from the viscous case by 0.3 %.

4. **Viscosity sweep.** As `eta` falls, re-impacts appear (`eta <= 30 Pa s`) and `L_c` approaches the e = 0 estimate (`eta = 10`: 6.5e-4 against 6.5e-4 J; `eta = 30`: 5.8e-4 against 5.4e-4 J). At `eta = 300 Pa s`, `L_c` exceeds the estimate at practical `dt` because it still contains the time-discrete transfer that moves into `W_visc` as `dt -> 0`.

5. **Approach velocity and impact phase.**
   - The impact loss grows roughly with the square of the approach velocity. Per halving of the loading period, the e = 0 estimate rises by 4.1x and 5.6x, and `L_c` by 3.7x and 4.7x; the shoe response is nonlinear and rotational.
   - Shifting the impact instant within a step by 0.4–1.2 `v dt` changes `L_c` by less than 2 % with viscosity and by less than 5 % without.

6. **Slow onset** (quasi-static compression). `L_c` vanishes linearly with `dt` (5.0, 2.6, 1.4e-4 J) towards the small e = 0 estimate (1.7e-5 J, 3e-5 of `W_attach`). With a smooth onset, exact contact has a negligible impact loss.

7. **Penalty comparison** (controlled; Section 25.3 baseline).
   - With `k_n = 2e8 Pa/m` (estimated `omega_c dt ~ 0.4`, resolved per Section 29), the contact loss nearly disappears: `L_c = 1.5e-5 J` and a total of 7e-5 J without viscosity, against 1.3e-3 J for exact contact. With viscosity `L_c = -1.2e-5 J`, so the penalty spring returns its energy.
   - `k_n = 2e9 Pa/m` is no longer resolved at `dt = 2.5e-5 s`. The loss then reappears as algorithmic dissipation (8e-4 J).
   - The penalty impulses are 0.5–3.6 % lower (contact compliance, as in FE-10).
   - The impact loss is therefore a property of exact nodal enforcement with a consistent mass, not of the foam model.

## 4. Proposals and decisions (approved: Section 35)

Decision (PR #47 review): **P1 and P2 adopted** (P1 implemented in this PR); **P3: the O(h) loss is accepted and controlled by `h -> 0`**, none of the options below is implemented.

**P1 (reporting, recommended).** Report `L_c`, `D_alg` and `W_visc` as now, and add the audit diagnostics to the production driver output. The diagnostics are:

- the e = 0 semi-discrete impact-loss estimate;
- the ground work on impact steps;
- the secant viscous integral;
- the spurious-velocity indicator.

Document that `L_c` is a **numerical** loss implied by nodal Signorini constraints with a consistent mass. It is not a physical contact dissipation. With `eta > 0`, the total `W_visc + L_c + D_alg` is the `dt`-converged quantity, and its split is not. Make mesh convergence of the total and of `W_visc` an acceptance check per loading case, in addition to the impulse.

- Approved and implemented: spec Section 35, `docs/shoe_fe_model.md`, the backend diagnostics and `energy_ledger`.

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
  - Section 29 did not adopt it, and Section 35 confirms that.
- **(b) Contact-stabilized Newmark** (Deuflhard, Krause, Ertel 2008): a predictor projection that removes the spurious Newmark velocity. Benchmarks as (a).
- **(c) Compliant normal contact** (a resolved penalty or Hunt–Crossley law). This is a physical model, not a numerical fix. It would need independently measured outsole/ground compliance and damping (Section 1), and it is not proposed now.

P1 + P2 were recommended and adopted. P3 was settled by accepting the loss: it is small against the viscous dissipation (0.1–0.7 % of `W_visc` over the `dt` range studied), vanishes like O(h), and is already inside the impulse mesh-convergence budget of FE-10.

## 5. Limitations

- **The exact semi-discrete reference is 1D and linear, with one constraint.** For the nonlinear FE shoe, the e = 0 loss is an *estimate* from the time-discrete pre-impact velocity, not an exact semi-discrete solution.
- **The FE cases are illustrative.** They use synthetic geometry and materials, frictionless contact, and the serial backend only (the PETSc backend shares the formulation but was not audited).
- **There is no rebound for the FE shoe.** It is attached to a prescribed foot. Rebound is characterized on the bar only.
- **Not run:** mesh `n = 8` energy audits (cost), and friction cases.
