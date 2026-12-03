# End-to-end shoe FE component model (FE-10)

**Status: decisions approved (spec Section 31, PR #38 review; issue #19).** The model assembles only components whose physics the researcher has approved (spec Sections 24–30). The numerical choices that the specification left to FE-10 (recommendations 1–6 below) were approved in the PR #38 review and are recorded in Section 31. Recommendation 7, on the serial backend versus the PETSc port, remains open.

The model maps a prescribed foot-interface motion (the FE-09 contract, `docs/shoe_component_interface.md`) to time-resolved ground forces and sagittal moments. It also returns deformation and contact states, and separate energy and momentum diagnostics. It is a standalone shoe component: there is no OpenSim or full-body coupling, no periodic solver, and no use of measured running GRFs.

| Module | Content | FEniCSx |
|---|---|---|
| `dynamics/fe_backend.py` | `ShoeFEBackend`, `FEBackendSettings`: the assembled dynamic model behind the FE-09 `ShoeComponentBackend` protocol | yes |
| `fe/plate_slot.py` | `find_slot_tie` (slot-face detection and matching beam nodes for the C2 tie), `plate_mass_matrix` | no |
| `dynamics/synthetic_shoe.py` | Illustrative geometry, materials and analytic heel-strike motion for the demonstration | no |
| `scripts/fe10_shoe_study.py` | Demonstration and verification study (tables below) | yes |
| `tests/benchmarks/test_shoe_fe_model.py`, `tests/benchmarks/shoe_fe_problems.py` | FE verification benchmarks | yes |
| `tests/unit/test_synthetic_shoe.py` | Geometry, motion, slot detection and plate-mass unit tests | no |
| `dynamics/energy_audit.py` | Energy ledger, `e = 0` impact-loss tools and exact semi-discrete reference (FE-13, Section 35; `docs/fe13_energy_audit.md`) | no |

## Usage

```python
from running_contact_validation.dynamics.fe_backend import ShoeFEBackend
from running_contact_validation.dynamics.shoe_component import simulate

response = simulate(definition, motion, ShoeFEBackend())   # ShoeResponse (FE-09)
response.ground_force, response.ground_moment_origin, response.center_of_pressure
```

Here `definition` is a `ShoeDefinition` and `motion` is an `AttachmentMotion` (both FE-09). The demonstration runs in the pinned container:

```bash
docker compose run --rm fe python3 scripts/fe10_shoe_study.py demo
```

## Model construction

All quantities are SI and in the lab frame `L` (`x` forward, `y` up, counterclockwise positive), as specified in Sections 3, 27 and 30.

### Components and the decisions they implement

| Component | Implementation | Spec |
|---|---|---|
| Foam kinematics | Total-Lagrangian plane strain (`F33 = 1`) on the reference mesh in the shoe frame `S`; P1 triangles | §§16, 22, 25.4 FE-01 |
| Variable width | `b(X_1)` multiplies every foam integrand (internal work, energy, dissipation, mass) exactly once; degree-4 quadrature | §§16.2, 17.2 |
| Elasticity | One-term compressible Ogden/Storakers hyperfoam, per region | §§21–24 |
| Viscosity | State-free Green–Lagrange strain-rate law `S = 2 eta E_dot`, per region | §25.2 |
| Foam regions | Perfectly bonded through shared nodes on one conforming mesh | §24.1, FE-04 |
| Plate | Whole-plate corotational Euler–Bernoulli beam (`EA`, `EI`, `mu` never multiplied by `b`) | §28 |
| Plate–foam bond | Exact rigid-section tie to the slot faces (C2), Lagrange multipliers, consistent constraint Hessian | §28 |
| Ground contact | Exact nodal Signorini contact on the candidate contact nodes (production). The penalty law is the baseline/fallback. Frictionless by default; exact Coulomb stick/slip/open with `ContactConfiguration(friction=FrictionLaw.coulomb(mu))` (exact contact only; frictional dissipation in `contact_dissipation`; tests in `tests/benchmarks/test_shoe_friction.py`). | §§25.3, 26, 32 |
| Moving belt | Tangential ground velocity; the normal response is independent of it | §27 |
| Time integration | Generalized-alpha `rho_inf = 0.8`, monolithic Newton, consistent tangent; exact contact on `u_{n+1}` | §29 |
| Foot interface | Rigid attachment nodes follow the prescribed pose exactly; their reactions are foot-on-shoe forces | §30 |
| Force reporting | Impulse-consistent step averages, mid-step moment arms | §§29, 30 |

The issue text names "regularized unilateral normal boundary contact". Section 26 (approved 2026-11-30) supersedes the penalty law as the production enforcement and keeps it as the verification baseline. The backend therefore uses exact contact by default and penalty contact when `ContactConfiguration(method="penalty")` is chosen.

### Unknowns and governing equations

Let `u = x - X` be the foam nodal displacements and `q = (u_x, u_y, theta)` the beam nodal unknowns, with `z = [u; q]`. Each time step solves the alpha-level balance

    M a_{n+1-am} + f(z_{n+1-af}, v_{n+1-af}) - M_t g + G(z_{n+1})^T lam_t = r_A + r_c
    g_tie(z_{n+1}) = 0                                           (C2 tie, Section 28)
    z_A,{n+1} = rigid attachment positions at t_{n+1}           (Section 30)
    0 <= r_c,k  _|_  Y_k + u_y,k - y_ground >= 0                (exact contact, Section 26)

together with the Newmark relations for `v_{n+1}` and `a_{n+1}`. The terms are:

- `f`: the foam internal force (DOLFINx assembly of `sum_r int b P_r(F, F_dot) : Grad w dA`, elastic plus viscous), plus the beam internal force, plus the penalty contact force when that method is selected;
- `M`: the foam consistent mass `int rho b N_a N_b dA` together with the plate mass (see below);
- `r_A`: the foot-on-shoe reaction at the attachment dofs;
- `r_c`: the ground-on-shoe reaction;
- `lam_t`: the tie multipliers, which are the interface forces.

Newton uses the consistent matrix `(1 - am)/(beta dt^2) M + (1 - af)(K + gamma/(beta dt) C) + H_tie`. The contact active set is updated by a primal-dual (semismooth) rule inside the iteration. The tie and the active contact rows enter a single KKT solve.

The convergence tests are those of Section 29: `||R||_inf <= 1e-10 F_ref + atol` on the free rows (beam moment rows divided by the shoe length), together with the increment and constraint tests and complementarity/feasibility. `atol` is raised automatically to the force round-off floor of the stiffest dof, `100 eps max|diag K| max(1 m, |x|)`, and the value used is reported. This floor matters because the axial stiffness of the whole plate is about 1e5 times that of the foam. An unconverged step stops the run, and nothing is clipped or regularized.

### Mass, gravity and momentum

- **Mass counted once.** The foam mesh excludes the plate volume (a slot). `find_slot_tie` rejects any mesh with foam nodes or cells inside the plate. The foam mass is therefore `sum_r int rho_r b dA` over the foam cells only, and the plate mass is `int mu dS`.
- **Plate inertia.** The plate translational mass is the consistent mass of the linearly interpolated mid-line, `int mu N_a N_b dS` per component, plus `int j N_a N_b dS` if a rotary inertia `j` is given.
  - This mass is exactly invariant under finite rotation (`m_ab I_2` form).
  - It carries exactly `int mu dS` and the plate COM, and it matches the FE-09 momentum diagnostics.
  - The Hermite (cubic) Euler–Bernoulli mass in `PlateBeam.mass_matrix` is defined in the reference element frames and is not invariant under finite rotation without extra corotational inertia terms. The two masses differ by an `O(h^2)` redistribution of plate inertia within an element.
- **Gravity** is the consistent body force `M_t g`, which is exact for a uniform `g`.
- **Diagnostics.** The backend reports `p = sum (M v)`, `L_O = sum x x (M v) + sum (M v)_theta` and the COM from the same mass operator.

### Step-average reactions

Under generalized-alpha, the reactions `F_{n+1}` belong to the alpha-level balance. With the default `force_averaging="momentum"`, each reaction channel (ground, attachment) goes through the same linear recursion that relates `M a` to the alpha-level forces:

    fhat_{n+1} = (F_{n+1} - am fhat_n)/(1 - am),   f_bar = (1 - gamma) fhat_n + gamma fhat_{n+1}

With this recursion, `sum f_bar + m g = (p_{n+1} - p_n)/dt` holds exactly at every step. The reported forces are therefore the approved `Delta P / dt` step averages of Section 29, and the linear momentum residual closes to the Newton tolerance.

The recursion has a decaying, sign-alternating memory (factor `-1/2` for `rho_inf = 0.8`). After a node releases, its `f_bar` can therefore be slightly tensile for a few steps. The driver flags such steps (`tensile_contact`); they are not corrected. In the demonstration the most tensile value is −0.01 N against a peak of 828 N.

`force_averaging="alpha_level"` reports `F_{n+1}` itself. Its momentum residual telescopes but does not vanish per step. The raw alpha-level contact reaction is always returned as `raw_contact_reaction`.

### Initial state

At `t_0` the shoe is placed rigidly at the prescribed pose with the rigid velocity field. It is stress free, the beam rotation equals `phi_0`, and the tie is satisfied exactly. The initial acceleration solves the constrained mass system with the attachment acceleration prescribed: the sampled acceleration if given, otherwise only its centripetal part. The contact must be open at `t_0`; otherwise an `InterfaceValidationError` is raised.

## Supplying independently measured shoe values

No component parameter may come from measured running GRFs, moments, COP or force-derived events (Section 1). The FE-09 input validation refuses such channels. Every quantity below is a field of `ShoeDefinition` (FE-09) and must come from independent geometry measurement or component and material testing, or from a documented literature source. Each must carry its provenance in the `source` fields.

| Quantity | How to supply it | Notes |
|---|---|---|
| Midsole/outsole sagittal geometry | `ReferenceMesh`: counterclockwise P1 triangles in the shoe frame `S` (`X_1` heel to toe, `X_2` outsole to upper); `contact_nodes` on the outsole boundary, `attachment_nodes` on the upper/last interface | Conforming at foam-region interfaces. The plate volume must be excluded as a slot, with nodes on the slot faces at the beam stations (matching meshes, Section 28). A mesh generator for the measured profile is still to be written; `synthetic_shoe.slot_mesh` shows the required structure. |
| Foam regions | `cell_regions` tags plus `FoamRegionMap`: density `rho_0`, hyperfoam `(mu, alpha, beta)` and `eta` per region | From the independent material-test programme (Section 18.4, Section 25.6 item 7). Every tag needs parameters and every parameter set must be used. |
| Effective midsole width `b(X_1)` | `PiecewiseLinearWidth.from_csv(path, "X_m", "b_m")` from measured midsole width stations | No extrapolation (Section 17.2). Put mesh grid lines at the stations for exact mass integration. |
| Contact width `b_c(X_1)` | An explicit `WidthProfile` in `ContactConfiguration` | Never defaulted to `b(X)` (Section 26). It affects nominal pressures and the penalty law, not the exact-contact displacement solution. |
| Plate | `PlateDefinition`: whole-plate `EA(S)`, `EI(S)`, `mu(S)` (and optionally `j(S)`) as `PlateSection` profiles of arc length; mid-line polyline; thickness `h` | Whole-plate values from bending/axial tests of the plate; never multiplied by width. Mid-line kinks become stress-free beam nodes. |
| Ground | `GroundMotion.stationary()` or `GroundMotion.treadmill(V_belt)` | Exact contact needs level ground. |
| Attachment origin `X_O` | Shoe-frame point whose lab position is the prescribed `r(t)` | Registration to the anatomical foot frame is still open (Section 25.6 item 8). |
| Shoe mass check | `shoe_mass_properties(definition)` against a weighed shoe | The backend mass operator equals it to round-off. The multibody body mass must exclude the shoe. |

## Verification

All benchmark parameters are illustrative (`dynamics/synthetic_shoe.py`). The demonstration shoe is a 0.27 m × 30 mm midsole with two foams (`E ~ 250 kPa`, `nu ~ 0.1`, `eta = 300 / 225 Pa s`) and a variable width of 65–90 mm. It carries a 1 mm carbon plate (`EI = 0.1 N m^2`, `EA = 4.8 MN`, `mu = 0.12 kg/m`) over `X_1 in [0.02, 0.25] m`. The motion is an analytic heel strike (`phi_0 = 0.12 rad`, heel speed 0.37 m/s, 1 mm initial clearance) that rolls to flat with 5 mm peak rigid interpenetration at 40 ms and lifts off at 80 ms, at a forward speed of 0.3 m/s.

Run with `docker compose run --rm fe python3 -m pytest tests/benchmarks/test_shoe_fe_model.py` (about 2 minutes).

### Demonstration (coarse mesh, `dt = 2e-4 s`)

The mesh has 196 nodes and 278 P1 triangles (392 foam dofs). The plate has 24 beam nodes and 48 slot-face nodes. There are 28 contact candidates and 28 attachment nodes. The run takes 400 generalized-alpha steps and 8 s (DOLFINx 0.11.0.post0, pinned container). `scripts/fe10_shoe_study.py demo` also writes the force and moment histories to `fe10_demo.csv`.

| quantity | value |
|---|---|
| foam mass `int rho b dA` / plate mass `int mu dS` / backend mass operator [kg] | 0.1198605 / 0.0276 / 0.1474605 (mismatch 1.9e-16) |
| vertical ground impulse [N s] | 33.69312803 |
| angular impulse about O [N m s] | 0.5176971762 |
| peak 4 ms window force / peak step-average force [N] | 827.715 / 828.654 |
| max stored (foam + plate) energy [J] | 2.184 |
| viscous dissipation [J] | 0.8540 |
| unattributed (exact-contact impact) loss [J] | 0.0058 |
| algorithmic dissipation `D_alg` [J] | −7.1e-5 |
| attachment work / gravity work [J] | 0.6472 / 0.0242 |
| max linear / angular momentum residual (relative to scale) | 3.2e-12 / 4.8e-5 |
| max attachment constraint residual / plate tie residual [m] | 1.4e-17 / 1.1e-17 |
| Newton iterations mean / max | 2.63 / 5 |
| steps flagged tensile (most tensile nodal `f_bar`) | 31 (−0.010 N, from the momentum-consistent averaging tail) |

| t [ms] | F_y ground [N] | M_O [N m] | M about attachment origin [N m] | COP x [mm] | F_y foot-on-shoe [N] | active nodes |
|---|---|---|---|---|---|---|
| 5 | 3.41 | −0.445 | −0.450 | −130.7 | 6.10 | 1 |
| 10 | 23.72 | −2.832 | −2.903 | −119.4 | −12.34 | 3 |
| 15 | 94.59 | −9.064 | −9.487 | −95.8 | −80.26 | 8 |
| 20 | 331.15 | −10.715 | −12.692 | −32.4 | −318.82 | 22 |
| 25 | 639.29 | 6.121 | 1.346 | 9.6 | −635.84 | 28 |
| 30 | 769.96 | 11.936 | 5.029 | 15.5 | −766.60 | 28 |
| 40 | 825.72 | 15.861 | 5.977 | 19.2 | −823.50 | 28 |
| 50 | 735.44 | 16.325 | 5.315 | 22.2 | −733.33 | 28 |
| 60 | 517.04 | 13.028 | 3.737 | 25.2 | −515.10 | 28 |
| 70 | 173.83 | 4.901 | 1.255 | 28.2 | −172.17 | 28 |

The test `test_documented_demo_reproduces_reference` reruns this case in the FE CI job and compares impulse, angular impulse, peak window force and viscous dissipation with the stored values (relative tolerance 1e-7).

### Force and moment resultants against independent references

Quasi-static compression with a quintic ramp over 50 ms, then a 20 ms hold, `dt = 5e-4 s`, no plate and no gravity. The comparison is the end-of-hold step against the FE-05 production static solver (`ExactNormalContact`, PETSc `SNESVINEWTONRSLS`). That solver uses the same mesh and foam forms with the attachment nodes as Dirichlet nodes, and it shares no solver, integrator or reaction code with the backend.

| phi [rad] | F_y reference [N] | rel. error F_y | M_O reference [N m] | rel. error M_O | COP error [mm] | active nodes (ref / FE-10) |
|---|---|---|---|---|---|---|
| 0 | 662.087532 | 1.1e-7 | 4.787143 | 1.8e-7 | 5.0e-7 | 28 / 28 |
| 0.03 | 157.092685 | 1.3e-7 | −14.128966 | 1.1e-7 | 2.2e-6 | 13 / 13 |

Other controlled cases (`tests/benchmarks/test_shoe_fe_model.py`):

- **Constant-velocity motion** (with and without the plate): the solution is exactly rigid. Stored energy is at round-off (`< 1e-12` of the kinetic energy), the reactions are below 1e-8 N, and the tie and attachment residuals are below 1e-13 m.
- **Prescribed free fall** (`r_ddot = g`, gravity on): the foot reaction is zero to 1e-8 of the weight, `Delta K` equals the gravity work to 1e-10, and the shoe stays stress free.
- **Constant spin** (10 rad/s): the step-average foot reaction equals the rigid-body centripetal force `-m omega^2 (x_G,mid - r)` to 1e-6. The angular momentum residual converges at second order.
- **Static equilibrium with the plate and gravity** (heel-down compression, `phi = 0.02`): ground + foot reaction + weight (from the closed-form `shoe_mass_properties`) balance in force and moment to `< 1e-5` of the ground force.

### Time-step convergence (n = 1 mesh, full stance)

| dt [s] | impulse [N s] | ang. impulse O [N m s] | peak 4 ms force [N] | mean F 20–24 ms [N] | D_visc [J] | contact loss [J] | D_alg [J] | max ang. resid. | Newton | runtime [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| 4e-4 | 33.6929859 | 0.5177093 | 827.6958 | 495.843 | 0.85036 | 1.04e-2 | −1.4e-4 | 1.7e-4 | 3.15 | 6 |
| 2e-4 | 33.6931280 | 0.5176972 | 827.7148 | 495.928 | 0.85404 | 5.79e-3 | −7.1e-5 | 4.8e-5 | 2.63 | 6 |
| 1e-4 | 33.6931931 | 0.5176918 | 827.7196 | 495.804 | 0.85692 | 2.51e-3 | 6.9e-5 | 1.4e-5 | 2.44 | 11 |
| 5e-5 | 33.6932006 | 0.5176918 | 827.7208 | 495.868 | 0.85771 | 1.68e-3 | 7.0e-5 | 4.1e-6 | 2.30 | 20 |
| 2.5e-5 | 33.6931994 | 0.5176916 | 827.7211 | 495.882 | 0.85831 | 1.05e-3 | 8.8e-5 | 1.7e-6 | 2.21 | 42 |

Impulse, angular impulse and the peak window force converge to six or more digits. The angular momentum residual falls at second order.

The 4 ms window mean during roll-in (20–24 ms) fluctuates at the 0.02 % level, because nodes enter contact one at a time and each nodal impact is resolved within a few steps. As Section 29 states, only impulses converge pointwise.

The impact loss of exact contact (contact loss) decreases with `dt` at roughly first order. The viscous dissipation converges more slowly (0.8504 → 0.8583 J over the table), because part of it is the viscous damping of the nodal impact transients and depends on how they are resolved. `D_alg` stays below 1e-4 of the viscous dissipation at every `dt`.

*Update (FE-13, Section 35):* the contact loss `L_c` is a **numerical** loss of exact nodal Signorini contact with a consistent mass, not a physical contact dissipation. Each landing node undergoes a perfectly inelastic (`e = 0`) impact, whose loss is O(h) and vanishes under mesh refinement. Generalized-alpha moves part of it into `W_visc` as `dt` shrinks, so only the total `W_visc + L_c + D_alg` is `dt`-converged (0.8594 J here, constant to 4e-4 over the table). Mesh convergence of `W_visc` and of this total is required per loading case, and `eta = 0` exact-contact runs are verification only. The analysis, ledger and diagnostics are in `docs/fe13_energy_audit.md`.

### Mesh convergence (`dt = 1e-4 s`, full stance)

| n | cell size dx x dy below/above [mm] | dofs | impulse [N s] | ang. impulse O [N m s] | peak 4 ms force [N] | D_visc [J] | Newton | runtime [s] |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 x 6/5.67 | 464 | 33.6931931 | 0.5176918 | 827.7196 | 0.85692 | 2.44 | 11 |
| 2 | 5 x 3/2.83 | 1461 | 33.6608375 | 0.5177716 | 826.9764 | 0.85684 | 2.49 | 22 |
| 4 | 2.5 x 1.5/1.42 | 5075 | 33.6457346 | 0.5177588 | 826.6149 | 0.85672 | 2.56 | 68 |
| 8 | 1.25 x 0.75/0.71 | 18783 | 33.6390914 | 0.5177174 | 826.4527 | 0.85663 | 2.64 | 312 |

The successive impulse differences (0.0324, 0.0151, 0.0066 N s) and peak-force differences (0.74, 0.36, 0.16 N) give an observed order of about 1.1–1.2. The Richardson-extrapolated impulse is about 33.634 N s, so the coarse demonstration mesh is within 0.18 % and n = 8 within 0.02 %. The angular impulse varies by less than 2e-4 relative.

### Open numerical options (n = 1, `dt = 1e-4 s`, full stance)

| option | status | impulse [N s] | peak 4 ms force [N] | max lin. resid. | max ang. resid. | tensile steps (most tensile `f_bar` [N]) |
|---|---|---|---|---|---|---|
| gen-alpha 0.8, `attachment_rates="integrator"`, momentum averages (default) | ok | 33.6931931 | 827.7196 | 7.4e-12 | 1.4e-5 | 62 (−5.7e-3) |
| gen-alpha 0.8, `attachment_rates="prescribed"` | ok | 33.6932002 | 827.7198 | 1.4e-5 | 4.7e-5 | 62 (−5.7e-3) |
| gen-alpha 0.8, `force_averaging="alpha_level"` | ok | 33.6931931 | 827.7183 | 5.1e-2 | 4.6e-2 | 0 |
| midpoint (`rho_inf = 1`) | Newton failed at step 203 | – | – | – | – | – |
| midpoint, no plate (`dt = 1e-4` / `5e-5`) | failed at step 184 / 354 | – | – | – | – | – |

### Penalty baseline against exact contact (quasi-static heel-down compression with the plate, `phi = 0.02`)

| method | F_y [N] | rel. difference | min gap [m] |
|---|---|---|---|
| exact | 244.864111 | – | 0 |
| penalty `k_n = 2e7 Pa/m` | 175.083599 | −2.85e-1 | −1.15e-3 |
| penalty `k_n = 2e8 Pa/m` | 235.146787 | −3.97e-2 | −1.50e-4 |
| penalty `k_n = 2e9 Pa/m` | 243.345519 | −6.20e-3 | −2.00e-5 |
| penalty `k_n = 2e10 Pa/m` | 244.412704 | −1.84e-3 | −5.48e-6 |

The penalty solution approaches exact contact: first like `1/k_n`, then like `k_n^{-1/2}` once the penetration reaches the fixed smoothing length `eps = 1e-5 m` (as documented for FE-05). A belt speed of 3 m/s leaves the frictionless ground force and moment histories bitwise unchanged, with zero belt-drive work.

## Decisions (approved: 1–6, spec Section 31; open: 7)

The decisions below are configurable options. The recommended defaults 1–6 were approved in the PR #38 review (spec Section 31). Item 7 is still open.

1. **Displacement element order (Section 28 gate 4, delegated to FE-10).** *Recommended: P1.*
   - With P1, exact nodal contact enforces nonpenetration along every facet (Section 26).
   - The FE-09 output arrays are vertex arrays.
   - The impulse converges at about first order (mesh table).
   - Alternative: P2. It gave 0.1–0.4 % plate-coupling errors in FE-07, against 1–2 % for P1. It would need the FE-09 contract extended to mid-side reactions, and it permits penetration between nodes. A mesh of about n = 4 (2.5 mm cells) keeps P1 within 0.05 % of the extrapolated impulse.
2. **Prescribed attachment acceleration in generalized-alpha (Section 30 gate 2).** *Recommended: `attachment_rates="integrator"`.*
   - Only the attachment positions are prescribed; the attachment velocities and accelerations follow the Newmark relations.
   - The linear momentum balance then closes to round-off (7e-12 against 1.4e-5), and sampled accelerations are not required.
   - The impulse differs from `"prescribed"` by 2e-7 relative.
   - Alternative: `"prescribed"`, which imposes the sampled velocity and acceleration exactly at the attachment dofs.
3. **Attribution of step averages under generalized-alpha (Section 29 reporting).** *Recommended: `force_averaging="momentum"`.*
   - This reports exactly `Delta P / dt` per step and channel.
   - Its cost is a short, flagged tensile tail after nodal release (at most 7e-6 of the peak force here).
   - Alternative: `"alpha_level"`, which reports the alpha-level reactions themselves. They are never tensile, but the per-step momentum residual reaches 5 % of the step scale. Totals agree to 1e-3.
4. **Plate inertia in the corotational dynamics (Section 29 gate 2).** *Recommended:* the rotation-invariant consistent mass of the linearly interpolated mid-line (plus `int j N N dS`). It carries `int mu dS` and the plate COM exactly. Alternative: the Hermite Euler–Bernoulli mass at the reference orientation, which is not invariant under the finite rotations of the shoe.
5. **Initial state.** *Recommended:* a stress-free rigid placement with the rigid velocity field, an open contact and a constrained consistent initial acceleration. Alternative: a quasi-static gravity pre-load before `t_0`. The shoe weight is 1.4 N against stance forces of order 1 kN.
6. **Force round-off floor in the Newton tolerance (Section 29).** *Recommended:* `atol_used = max(atol, 100 eps max|diag K| max(1 m, |x|))`, reported in every step message. It is about 1e-5 N here, set by the axial stiffness of the plate. Section 29 requires `atol` to stay above the round-off floor but gives no rule.
7. **Serial production backend.** The backend assembles the approved UFL forms with DOLFINx but solves serially with SciPy. The distributed PETSc/SNES port (Section 28 gate 1, Section 29 gate 1) is deferred. The researcher should confirm whether that port is required before Phase 1A is closed, or can follow as a separate issue. *Update (FE-12, issue #40):* the distributed port is `dynamics/fe_backend_petsc.py`, which solves the same problem and is verified against this backend in `docs/distributed_shoe_backend.md`. The researcher decided in the PR #45 review that this serial backend stays the default.

The demonstration sets the contact width equal to the midsole width. This is an explicit choice for the illustrative case only, not a model decision.

## Limitations

- **2D plane strain with an effective width.** The sagittal model assumes `F33 = 1`: there is no out-of-plane expansion, so the plane-strain out-of-plane stress is carried and the response is stiffer than a laterally free foam (Section 15.3 remains open). Medio-lateral width variation enters only through the scalar `b(X_1)`. Medio-lateral bending, torsion, roll, the upper and heel-counter structure, and a non-flat outsole cross-section are not represented.
  - Ground forces are sagittal (`F_x`, `F_y`, `M_z`) only.
  - The contact width affects pressures but not the exact-contact solution, and the contact line is a line, not a 3D patch.
  - The plate is a single beam through the full width: transverse curvature and medio-lateral bending of the plate are absent.
- **Exact-contact impact loss (Section 35).** Nodal Signorini contact with a consistent mass implies an O(h) inelastic impact loss per touchdown. It is accepted and controlled by mesh refinement; its split between `L_c`, `D_alg` and `W_visc` is not `dt`-converged. The backend reports the FE-13 energy diagnostics (`FEBackendSettings.energy_diagnostics`, `ShoeResponse.extra["diagnostics"]`).
- **Contact.** Frictionless (Section 25.6 item 1), level rigid ground only (exact contact), nodal enforcement (exact along facets for P1). The step-average nodal forces have a short tensile tail after release (see above). The per-step peak of the raw reaction grows like `1/dt`; only impulses converge (Section 29).
- **Discretization.**
  - P1 triangles only. Section 28 found 1–2 % errors for P1 in the plate–foam benchmark at practical meshes.
  - The mesh study below shows first-order convergence of the impulse, and the demonstration mesh is coarse.
  - Serial assembly into SciPy matrices with a direct solver: the distributed PETSc/SNES port of the integrator, tie and contact solver (Section 29 gate 1, Section 28 gate 1) is **not** part of this work. FE-12 adds that port, including Coulomb friction, as a separate opt-in backend (`docs/distributed_shoe_backend.md`). This serial backend stays the default.
  - Fixed time step, no adaptive stepping.
- **Midpoint verification scheme.** The implicit midpoint rule (`rho_inf = 1`) fails on the rolling heel-strike case, with and without the plate (see the options table). With exact contact, a node that has impacted keeps its Newmark velocity (alternating in sign), and its Newmark acceleration grows linearly with the number of steps (`a_{n+1} + a_n = -4 v_n/dt`). The growth is undamped for `rho_inf = 1`. It couples into the neighbouring nodes through the consistent mass until the predictor leaves the admissible set. Generalized-alpha `rho_inf = 0.8` damps the same start-up error by a factor 0.8 per step. This is the contact-node issue of Section 29 (option (a)). The midpoint rule remains usable for the contact-free verification cases.
- **Initial state.** The shoe starts stress free under gravity and inertia, with no pre-load.
- **Motion.** Only the `"sampled"` kinematics policy (FE-09); the foot is rigid and registered to the shoe frame by `X_O` only.
- **Data.** All demonstration values are illustrative, and there is no experimental validation (later phases). The measured-geometry mesh generator and identified material parameters do not exist yet.
