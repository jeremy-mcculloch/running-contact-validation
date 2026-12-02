# Tangential shoe–ground friction: model comparison and recommendation (FE-11)

**Status: APPROVED (spec Section 32, 2026-12-02).** The researcher approved recommendations 1–6 of Section 7 in the review of PR #43. Exact Coulomb friction is implemented in the FE-10 backend (`dynamics/fe_backend.py`, verified in `tests/benchmarks/test_shoe_friction.py`). **No coefficient value is approved**: `mu` must come from the identification plan of Section 6. This document remains the comparative report behind that decision. Sections 4 and 5 describe the implementation plan that has now been carried out. Every coefficient below is **synthetic**: none is an outsole property, and none was fitted to measured GRFs, moments, COP or force-derived events (spec Section 1).

| Item | Location |
|---|---|
| Candidate laws and benchmark solver (pure NumPy, not wired into FE-10) | `src/running_contact_validation/contact/friction_candidates.py` |
| Independent analytic references | `tests/unit/friction_references.py` |
| Synthetic benchmark systems | `tests/unit/friction_systems.py` |
| Benchmark tests (32) | `tests/unit/test_friction_candidates.py` |
| Study tables (this document) | `uv run python scripts/fe11_friction_study.py` (about 80 s) |

## 1. Physical requirements

### 1.1 What the outsole–ground interface must represent

In running, the outsole–ground interface passes through several phases:

1. touchdown, with a residual forward or backward slip velocity of the outsole;
2. a braking phase;
3. a long mid-stance phase in which most of the contact patch sticks while the patch rolls from heel to toe;
4. propulsion;
5. toe-off, when the contact patch shrinks and the remaining nodes reach the friction bound and slip.

The model must therefore resolve:

- **stick**, where the relative tangential velocity is zero and the traction is below the bound;
- **slip**, where the traction is on the bound and opposes the slip;
- **transitions** in both directions;
- **reversals** of the slip direction between braking and propulsion;
- **simultaneous partial slip** within one contact patch (the rolling stick zone with slipping edges);
- **open nodes**, which carry no traction.

The rolling contact patch means that partial slip, not gross sliding, is the dominant regime. The prediction is a sagittal GRF vector, so the horizontal force must come from the friction law itself, not from imposed horizontal kinematics.

### 1.2 Static vs kinetic friction and rate dependence

Rubber friction on rigid, rough surfaces has two main components, adhesion and viscoelastic hysteresis. Both depend on sliding speed and temperature through the rubber's viscoelastic spectrum (Grosch 1963; Persson 2001), and they generally depend on the nominal contact pressure (the coefficient usually falls as pressure rises). Footwear slip-resistance testing likewise reports that the measured coefficient depends on normal load, sliding speed, contaminants and wear (ISO 13287; ASTM F2913). Four conclusions follow:

- **Static and kinetic coefficients can differ** (`mu_s >= mu_k`), and the breakaway force can depend on dwell time. A law with `mu_s > mu_k`, or one that falls with slip rate (Stribeck-like), is non-monotone: it destabilizes steady sliding and admits stick–slip instabilities. For distributed contact it can be ill-posed without additional regularization (Martins, Oden & Simões 1990). It should be introduced only if independent tests show a difference that matters at running slip speeds.
- **A single effective coefficient is defensible as an initial model** only if independent tests show that, over the pressure and slip-speed ranges the shoe actually experiences, its variation lies within the measurement uncertainty. Otherwise `mu(p)` or `mu(v_slip)` would need separate approval. The plan in Section 6 is designed to decide this.
- **Separate conditions are needed for** the surface (treadmill belt, track, concrete), wet versus dry, outsole compound and wear state, and possibly temperature. Overground and treadmill trials need **separate coefficients**, because the belt is a different surface.
- Coulomb's law with a large coefficient can lose uniqueness, or existence, of quasi-static solutions (Klarbring 1990). The expected outsole values (`mu` roughly 0.5–1.2) are high enough that this must be watched. The benchmarks here showed no non-uniqueness, but they do not prove its absence.

### 1.3 Kinematics, signs, traction measure and energy (conventions proposed for approval)

These conventions extend the approved Section 27 and Section 30 conventions; they do not change them.

- **Slip.** Use the approved belt-relative slip rate `v_slip = (v - v_g)·t` (Section 27). The time-discrete slip is the **increment of the belt-material coordinate** over a step:

      Delta s_k = s_k(t_{n+1}) - s_k(t_n) = (u_k,n+1 - u_k,n)·t - (v_g·t) dt.

  It is Galilean invariant. Stick means `Delta s_k = 0`: the node keeps its belt-material position, and on a treadmill its lab velocity is `v_g`, not zero (Section 6).
- **Reactions.** Use consistent nodal ground-on-shoe forces, as in the approved exact normal contact (Section 26): `f_k = lambda_n,k n + lambda_t,k t` with `lambda_n >= 0`. The shoe-on-ground force is `-f_k`. Moments follow Section 30, about the lab origin, the attachment origin and a caller-declared point. A tangential force at ground level contributes `-(P_y - y_ground) F_x` to the moment about an elevated point `P` such as the whole-system COM. This is the main way friction changes the sagittal moment.
- **Friction bound.** For P1 elements with a constant coefficient, the nodal cone `|lambda_t,k| <= mu lambda_n,k` is the lumped (nodal-quadrature) form of the pointwise cone. The ratio is independent of the area measure: the nominal (reference, `b_c dS_0`) and Cauchy (current) tractions differ by the same scalar in the normal and tangential directions. **The surface measure therefore matters only if `mu` depends on pressure.** Pressure would then have to be the nominal pressure `lambda_n/(b_c dS_0)`, and the contact width `b_c(X)`, which is never equated to `b(X)`, would start to affect the displacement solution. This is one reason not to adopt `mu(p)` without evidence.
- **Unilaterality.** The bound uses the current normal reaction from the exact Signorini condition. Friction cannot make `lambda_n` tensile, and an open node carries `lambda_t = 0`.
- **Power and dissipation.** The frictional power on the shoe in the belt frame is `lambda_t v_slip`. The dissipation is `D_f = -lambda_t v_slip >= 0` (Section 27). Over a step it is `-lambda_t Delta s - Delta E_t`, where `E_t` is the stored tangential penalty energy (candidate C only). The lab-frame contact power is `P_rel + P_ground`, and the treadmill drive work `int lambda_t (v_g·t) dt` is reported separately. `D_f` is reported separately from:
  - viscous dissipation;
  - normal contact work and impact loss;
  - penalty stored energy;
  - algorithmic dissipation `D_alg`.

## 2. Candidate formulations

All three candidates keep the approved exact normal contact (Section 26), integration with generalized-alpha `rho_inf = 0.8` (Section 29), and reactions at the alpha level conjugate to `u_{n+1}` (FE-10). They are solved monolithically with `u_{n+1}` by semismooth Newton with the Alart–Curnier complementarity functions. With `xi = lambda_n - r g` and augmentation `r > 0`:

    C_n = lambda_n - max(0, xi)                                                  (exact Signorini)
    A  Coulomb:            C_t = lambda_t - proj_[-mu max(0,xi), mu max(0,xi)](lambda_t - r Delta s)
    B  regularized:        C_t = lambda_t + mu max(0, xi) phi(Delta s / (dt eps_v))
    C  tangential penalty: C_t = lambda_t - proj_[-mu max(0,xi), mu max(0,xi)](lambda_t,n - k_t Delta s)

| | A: Coulomb (exact stick/slip) | B: regularized rate-dependent | C: tangential penalty (elastoplastic) |
|---|---|---|---|
| Law | `abs(lambda_t) <= mu lambda_n`; `Delta s = 0` if inside the cone; `lambda_t = -mu lambda_n sign(Delta s)` on slip | `lambda_t = -mu lambda_n phi(v_slip/eps_v)`, with `phi = w/sqrt(1+w^2)` or `tanh w` | Elastic stick with stiffness `k_t` [N/m per node], return mapping onto the cone |
| Parameters | `mu` (physical) | `mu`, `eps_v` [m/s] (numerical) | `mu`, `k_t` (numerical) |
| Differentiability | Set-valued; semismooth | Smooth in `v_slip`; still semismooth through the exact normal contact | Piecewise linear; semismooth |
| Stick | Exact (`Delta s = 0` to round-off) | No true stick: a sub-threshold load creeps at `eps_v phi^-1(q)` for all time | Elastic: bounded displacement `F/k_t`, reversible |
| Slip | Exact bound | Bound reached only for `abs(v_slip) >> eps_v` (deficit `~ eps_v^2/(2 v^2)` for the algebraic shape, `~ 2 exp(-2v/eps_v)` for tanh) | Exact bound |
| Dissipation | `-lambda_t Delta s = mu lambda_n abs(Delta s) >= 0` per step | `mu lambda_n phi(w) w eps_v dt >= 0` per step | Plastic part only; backward-Euler return map adds `k_t Delta s^2/2 >= 0` numerically while elastic |
| Conditioning | Exact per active set; tangent nonsymmetric when slipping | Tangent slope `mu lambda_n/(eps_v dt)`: stiffens as `eps_v -> 0`; Newton fails for `eps_v <= 1e-5 m/s` here | Slope `k_t`; must be resolved like a penalty (`omega dt <~ 0.5`) |
| Consistency with approved choices | Same complementarity machinery as the approved Signorini contact (Section 26 gate 3 anticipated it) | Rate-dependent creep has no approved physical basis; `eps_v` must be justified and convergence in `eps_v` shown | Adds a tangential compliance that is not a measured property; `k_t` dependence must be shown, as for the normal penalty (Section 25.3) |

The augmentation `r` and the Newton globalization are solver parameters. The complementarity functions vanish exactly when the contact law holds, for every `r > 0`, so the converged solution does not depend on them. The default is `r = max|diag(A_step)|`. For the piecewise-linear laws on a linear system, a repeated stick/slip/open set is an exact Newton cycle. It occurred at large `r`, and on the 41- and 81-node soles. The solver then restarts the step with a backtracking line search on `||C||_2`, first at `r` and then at `r/10^j`. All reported runs converged except the `eps_v <= 1e-5` cases. Unconverged steps are flagged and stop the run; they are never clipped or regularized.

## 3. Benchmarks and results

All benchmarks are synthetic. They run in `tests/unit/test_friction_candidates.py`, and `scripts/fe11_friction_study.py` prints the tables (numpy 2.4.6, Python 3.11.18, serial, dense linear algebra). Benchmark coefficient: `mu = 0.5`.

### 3.1 Benchmark coverage

| Issue requirement | Benchmark | Independent reference | Result |
|---|---|---|---|
| Pure sliding, prescribed normal load | Block decelerating from 1.234 m/s, `N = 30 N` | Closed form: stop at `m v0/(mu N)` | First-order convergence; `D_f = 1/2 m v0^2` to 1e-4 (stop inside a step); position frozen after the stop |
| | Block dragged at 0.2 m/s by a stiff spring–dashpot | `lambda_t = -mu N phi(V/eps_v)` | A, C exact to 1e-9; B matches the analytic deficit (1.25e-5) |
| Stick under a sub-threshold load | Ramp to `q = 0.9`, then hold | Exact stick | A: `u = 0` to 1e-15, `lambda_t` balances the load at `t_{n+1-af}`, `D_f = 0`. B: creep at the analytic rate to 1e-8 (0.75 mm/s at `q = 0.6`, `eps_v = 1 mm/s`). C: `u = F/k_t` |
| Stick → slip → stick, reversal | Spring–dashpot oscillator driven forward, then back, then held | Event-driven closed-form Coulomb solution (`friction_references.py`) | A converges at first order (displacement 6e-8 m at `dt = 6.25e-5`, impulse 1.6e-4 N s); `D_f` matches `mu N x slip` to 1e-6 |
| Belt motion, Galilean consistency | Same oscillator on a 3 m/s belt | Stationary solution plus `v_g t` | Identical stick/slip sets; displacements to 1e-11 m and reactions to 1e-6 N (Newton tolerance and round-off on a 4.8 m lab displacement); `D_f` identical to 1e-9; belt-drive work as predicted. A stuck block on the belt moves at `v_g` |
| Combined normal load and slip | `N(t) = N0 - beta t` with constant `F` | Closed form: slip at `mu N = F`, lift-off at `N = 0` | Displacement to 2e-6 m; `lambda_n >= 0`; open after lift-off, with `lambda_t = lambda_n = 0` |
| | Spring chain on the ground pulled at one end (partial slip) | Exact discrete recursion; continuum `delta = P^2/(2 EA mu p)` | Discrete solution exact to 1e-10; end displacement nodally exact for 11–161 nodes; slip front within one element |
| Dissipation and action–reaction | All candidates and benchmarks | — | `-lambda_t Delta s >= 0` per step for A and B; cumulative `D_f` nondecreasing; ground and shoe wrenches cancel about every point; the friction moment arm about an elevated point is `P_y F_x`; dynamic chain: `sum f_bar dt = Delta p` to 1e-9 |
| Frictionless limit | Synthetic sole, `mu = 0` | FE-08 `integrate()` with exact bounds (the frictionless contact used by FE-10) | Same displacements to 1e-12 m and normal force to 1e-7 relative |
| dt and mesh refinement | Synthetic heel-to-toe sole (Section 3.3) | Self-convergence | See Section 3.3 |

### 3.2 Oscillator: accuracy and conditioning

Stick–slip–stick–reverse–stick oscillator (`m = 1 kg`, `k = 1000 N/m`, `c = 4 N s/m`, `mu N = 5 N`). The reference dissipation is `D_f = 0.424443 J`.

| law | dt [s] | max displacement error [m] | max impulse error [N s] | `D_f` [J] | Newton mean/max |
|---|---|---|---|---|---|
| A Coulomb | 1e-3 | 2.0e-6 | 2.4e-3 | 0.424466 | 2.01/3 |
| A Coulomb | 2.5e-4 | 3.0e-7 | 5.8e-4 | 0.424446 | 2.00/3 |
| A Coulomb | 6.25e-5 | 6.3e-8 | 1.6e-4 | 0.424443 | 2.00/3 |
| B algebraic, `eps_v = 1e-3` | 6.25e-5 | 1.3e-4 | 1.7e-2 | 0.423977 | 2.01/4 |
| B tanh, `eps_v = 1e-3` | 6.25e-5 | 7.8e-5 | 2.1e-2 | 0.424245 | 2.01/4 |
| C penalty, `k_t = 1e5 N/m` | 6.25e-5 | 2.7e-4 | 1.8e-2 | 0.423775 | 2.00/3 |

B and C do not converge to the Coulomb reference as `dt -> 0`. Their errors are set by `eps_v` and `k_t`.

Regularization sweep for B (algebraic shape, `dt = 2.5e-4 s`):

| `eps_v` [m/s] | displacement error [m] | impulse error [N s] | Newton mean/max | restarts | outcome |
|---|---|---|---|---|---|
| 1e-1 | 3.5e-3 | 6.4e-1 | 2.00/3 | 0 | ok |
| 1e-2 | 7.8e-4 | 1.4e-1 | 2.02/3 | 0 | ok |
| 1e-3 | 1.3e-4 | 1.7e-2 | 2.05/4 | 0 | ok |
| 1e-4 | 2.1e-5 | 1.3e-3 | 2.15/58 | 11 | ok |
| 1e-5 | — | — | — | — | **failed** at t = 0.522 s |
| 1e-6 | — | — | — | — | **failed** at t = 0.522 s |

Candidate B converges to Coulomb roughly linearly in `eps_v`. Its Newton iteration becomes ill-conditioned as `eps_v` falls, and it fails for `eps_v <= 1e-5 m/s`, at a stick-to-slip transition. The regularization therefore cannot be made small enough to be negligible without losing robustness. It would have to be a modelled creep with an independently justified `eps_v`.

### 3.3 Representative loading path: synthetic heel-to-toe sole

The sole is a 0.25 m outsole node chain on an elastic foundation driven by a rigid attachment (`friction_systems.sole_system`):

- foundation: `k_n = 2e5 N/m`, `k_s = 6e4 N/m`, with dashpots;
- outsole chain: Kelvin–Voigt, `EA = 2e4 N`, time constant 0.2 ms;
- attachment motion: heel-first touchdown at 0.4 m/s forward, rolling to the toe, lift-off at −0.4 m/s after 0.2 s;
- peak normal force about 1.1 kN.

It is a numerical benchmark, not a shoe model. Impulses are the momentum-consistent step averages of Section 31, with mid-step moment arms.

| law | nodes | dt [s] | `I_x` [N s] | gross `abs(I_x)` | `I_y` [N s] | angular impulse about O / A [N m s] | `F_x` min/max [N] | `D_f` [J] | `D_alg` [J] | Newton mean/max |
|---|---|---|---|---|---|---|---|---|---|---|
| frictionless | 11 | 1e-4 | 0 | 0 | 54.692 | 8.128 / 0.004 | 0/0 | 0 | 3.4e-4 | 2.12/4 |
| A Coulomb | 11 | 2e-4 | −10.098 | 15.70 | 54.676 | 7.991 / −0.397 | −238/122 | 1.303 | −5.4e-4 | 2.20/55 |
| A Coulomb | 11 | 1e-4 | −10.021 | 15.66 | 54.692 | 7.995 / −0.394 | −237/123 | 1.311 | 3.3e-4 | 2.08/4 |
| A Coulomb | 11 | 5e-5 | −10.069 | 15.69 | 54.685 | 7.993 / −0.395 | −238/123 | 1.306 | 2.8e-4 | 2.04/4 |
| A Coulomb | 11 | 2.5e-5 | −10.077 | 15.69 | 54.681 | 7.992 / −0.396 | −238/123 | 1.305 | 2.0e-4 | 2.02/4 |
| A Coulomb | 21 | 2e-4 | −10.123 | 15.55 | 54.278 | 7.935 / −0.398 | −239/122 | 1.244 | −9.4e-4 | 2.40/56 |
| A Coulomb | 41 | 2e-4 | −10.117 | 15.50 | 54.179 | 7.921 / −0.398 | −239/122 | 1.229 | −2.0e-3 | 2.68/54 |
| A Coulomb | 81 | 2e-4 | −10.125 | 15.50 | 54.155 | 7.918 / −0.398 | −239/122 | 1.225 | −4.9e-3 | 3.18/58 |
| B algebraic, `eps_v = 1e-3` | 41 | 2e-4 | −9.986 | 15.41 | 54.179 | 7.923 / −0.393 | −236/122 | 1.239 | −2.0e-3 | 5.13/63 |
| B algebraic, `eps_v = 1e-2` | 41 | 2e-4 | −8.903 | 14.60 | 54.179 | 7.936 / −0.351 | −219/123 | 1.320 | −2.0e-3 | 3.50/8 |
| C penalty, `k_t = 2e4 N/m` per node | 11 | 1e-4 | −7.655 | 13.23 | 54.692 | 8.024 / −0.301 | −192/103 | 1.386 | 3.4e-4 | 2.12/4 |
| C penalty, `k_t = 2e4 N/m` per node | 41 | 2e-4 | −9.457 | 14.79 | 54.179 | 7.929 / −0.372 | −226/113 | 1.257 | −2.0e-3 | 2.67/4 |

Observations:

- **Normal impulse and sagittal moment** converge under refinement: about 1e-4 relative in dt and about second order in the mesh. Friction changes the angular impulse about the attachment origin from 0.004 to −0.40 N m s; the sagittal moment cannot be predicted without it.
- **The tangential impulse** converges in the mesh (−10.12 N s at 21, 41 and 81 nodes). In dt it scatters by about ±0.05 N s, about 0.3 % of the gross tangential impulse, without a clean order. A finer `dt = 1.25e-5` run moved it to −9.95 N s. That run had one extra marginal stick episode of three heel nodes at about 70 ms, which locked in slightly different tangential pre-strain for the rest of stance (an offset of about 1.9 N, or 0.8 % of `F_x`).

  This is the history dependence of rate-independent Coulomb friction with near-threshold nodes, not a solver failure. A converged FE result for `F_x` must therefore be stated with a tolerance of about 1 % of the gross tangential impulse, and checked for each case.
- **Candidates B and C change the answer by 1–30 %** through their numerical parameters (`eps_v`, `k_t`). Candidate C is also mesh sensitive, because `k_t` per node is a mesh-dependent compliance.
- **Energy audit.** The algorithmic dissipation, computed with the momentum-consistent work `sum f_bar · Delta x` (Sections 30–31), is at most 0.5 % of the physical losses and falls with dt. The same audit with the alpha-level reactions does not converge. With exact normal contact, the alpha-level impact work is not consistent with the discrete momentum, and this is equally true without friction. Diagnostics should therefore use `f_bar`, as the FE-09 contract already does. The step-average friction dissipation `D_f(f_bar)` equals the alpha-level value to within 3e-4 J.
- **Treadmill:** the 3 m/s belt gives the same `I_x`, `I_y` and `D_f` as stationary ground to 1e-10.
- **Peak forces** (for example `F_y` 1135 N at `dt = 2.5e-5` against 1100 N otherwise) carry the impulsive step-average spikes of Section 29. Only impulses converge.

## 4. Recommendation (for approval)

1. **Production law: candidate A**, rate-independent Coulomb friction with **one effective coefficient `mu` per outsole–surface condition** (`mu_s = mu_k`), imposed exactly at the contact nodes on the slip increment `Delta s`. It is solved together with the approved Signorini condition by the Alart–Curnier semismooth Newton inside the generalized-alpha step. Use the restart-with-line-search fallback, and flag and stop on failure. Reasons:
   - It is the only candidate that recovers the analytic stick, slip, transition and partial-slip solutions as `dt -> 0`, with no numerical parameter entering the physics.
   - It reuses the active-set machinery of the approved exact normal contact.
   - It keeps the approved independence: `mu` is a measured property, never a tuning knob.
2. **Keep candidate B as a verification baseline and possible fallback**, analogous to the normal penalty (Section 26). Its smoothness may matter for gradient-based periodic shooting (Section 26 gate 2), which is not yet decided. Any use requires a stated `eps_v`, an `eps_v`-convergence study, and an explicit statement that its creep is numerical.
3. **Do not adopt candidate C for production.** Its tangential compliance is not a measured property and is mesh dependent. It could be revisited only if an independently measured tangential compliance of the outsole tread is added to the model and approved.
4. **No pressure, rate or temperature dependence initially** (`mu` constant). Revisit only if the tests in Section 6 show a variation larger than their uncertainty over the operating range. `mu_s > mu_k` is likewise not adopted without such evidence.
5. **Diagnostics and outputs for the production implementation** (post-approval):
   - the tangential and normal ground reactions separately (nodal and resultant), and the total GRF;
   - the sagittal moments per Section 30;
   - `D_f`, reported separately from the other energy terms;
   - the belt-drive work;
   - stick/slip/open counts;
   - Newton iterations, restarts and failures;
   - energy audits using `f_bar`.

   Keep `FrictionLaw.frictionless()` as the regression option.
6. **Reporting tolerance:** state the tangential impulse with its dt and mesh scatter (expected about 1 % of the gross tangential impulse) for each representative case.

## 5. Production implementation plan (only after approval)

1. Port the stick/slip/open complementarity rows into the FE-10 `ShoeFEBackend` Newton/KKT solve, which currently handles normal rows only. Add a UFL/DOLFINx-side nodal slip-increment operator. Nodal complementarity means the UFL part is assembly of the foam residual only, as for the exact normal contact.
2. Keep this module as the pure-Python reference, and verify the FE implementation against it on the same synthetic chains.
3. Re-run, with friction, the FE-10 benchmark acceptance tests:
   - frictionless regression to FE-10 outputs;
   - quasi-static comparison with the pure-Python reference;
   - momentum and angular-momentum closure;
   - action–reaction;
   - treadmill invariance;
   - dt and mesh convergence of `I_x`, `I_y` and the sagittal angular impulse on the heel-strike demonstration.
4. Document the Newton failure modes and their counts. The PETSc/SNES port remains the separate open gate of Section 31.

## 6. Independent parameter-identification plan

Friction parameters must come only from these component tests or from defensible published data for the same compound and surface. They are never fitted to running GRFs, moments, COP or force-derived events.

| Test | Purpose | Conditions to span | Records |
|---|---|---|---|
| **Coupon tribometry** (linear reciprocating or rotational): outsole rubber coupon cut from the shoe against each surface | `mu` versus nominal pressure and slip speed; `mu_s` (breakaway) versus `mu_k` (steady); dwell-time effect | Nominal pressure: the range the frictionless FE model predicts for the shoe (computed from the model and independent inputs, not from measured running forces), up to about 1 MPa. Slip speed about 1e-3 to 1 m/s, the range in which outsole slip occurs at touchdown and toe-off. Both slip directions | Temperature (surface and rubber), humidity, wet/dry, surface roughness profile, coupon wear state and preconditioning cycles, sliding distance |
| **Whole-shoe slip tester** (in the style of ISO 13287 / ASTM F2913: controlled normal load, heel or forefoot angle, sliding speed) on the same surfaces | Checks that the coupon `mu` transfers to the whole outsole geometry and tread at realistic contact patches | Normal loads, heel and forefoot contact angles, slip speeds as above | The same environmental records, plus shoe size, model and wear |
| **Treadmill belt** coupon and whole-shoe tests | A separate coefficient for treadmill trials | Belt material at the operating belt tension and temperature | Belt condition, lubrication (under-belt only), wear |
| **Repeatability** | Uncertainty for the model | At least 5 repeats per condition, at least 3 coupons or shoes, randomized order, before and after a run-in | Mean, standard deviation and confidence interval per condition; drift with wear |

Decision rule (proposed): adopt a single `mu` per surface condition if, over the operating pressure and speed range, `max |mu - mean(mu)|` is smaller than the 95 % repeatability band. Otherwise propose `mu(p)` or `mu(v)` for separate approval. Use `mu_s = mu_k` unless the breakaway-to-steady difference exceeds the same band at the relevant dwell times.

Until these data exist, all friction runs are **synthetic** and must be labelled as such (`FrictionLaw.provenance`).

## 7. Decisions requiring explicit approval

1. Production law: Coulomb (A), exact stick/slip/open on the slip increment, or an alternative.
2. A single coefficient per surface condition with `mu_s = mu_k`, and no pressure, rate or temperature dependence initially.
3. The conventions of Section 1.3: slip increment, nodal cone, sign and power conventions, and `D_f` reporting. These extend Section 27 and make the Section 27 dissipation requirement concrete.
4. Status of candidate B (verification baseline and fallback) and rejection of C.
5. The parameter-identification plan and decision rule of Section 6, including separate overground and treadmill coefficients.
6. The reporting tolerance for the tangential impulse (Section 4, item 6), and use of `f_bar` work in energy audits.

## 8. Limitations of this study

- Lumped-node linear systems only: no hyperfoam, plate or FE-10 assembly. The production port is gated on approval.
- 2D sagittal: there is no mediolateral friction, and no torsional or spin friction about the vertical axis.
- Level rigid ground; the ground velocity is constant and tangential.
- Dense serial linear algebra; the benchmark costs are not representative of FE costs.
- All coefficients are synthetic. In particular `mu = 0.5`, `eps_v` and `k_t` are not recommendations.
- Not executed here: any FEniCSx test (no FE code was changed); the full container FE benchmark suite.

## References

- Alart, P., Curnier, A. (1991). A mixed formulation for frictional contact problems prone to Newton like solution methods. *Computer Methods in Applied Mechanics and Engineering* 92, 353–375.
- Grosch, K. A. (1963). The relation between the friction and visco-elastic properties of rubber. *Proceedings of the Royal Society A* 274, 21–39.
- Klarbring, A. (1990). Examples of non-uniqueness and non-existence of solutions to quasistatic contact problems with friction. *Ingenieur-Archiv* 60, 529–541.
- Martins, J. A. C., Oden, J. T., Simões, F. M. F. (1990). A study of static and kinetic friction. *International Journal of Engineering Science* 28, 29–92.
- Persson, B. N. J. (2001). Theory of rubber friction and contact mechanics. *Journal of Chemical Physics* 115, 3840–3861.
- Wriggers, P. (2006). *Computational Contact Mechanics*, 2nd ed. Springer.
- ISO 13287: Personal protective equipment — Footwear — Test method for slip resistance.
- ASTM F2913: Standard test method for measuring the coefficient of friction for evaluation of slip performance of footwear and test surfaces/flooring using a whole shoe tester.
