# running-contact-validation

Predicts running ground-reaction forces from prescribed joint kinematics and independently characterized shoe mechanics. See `docs/scientific_specification.md` (authoritative modeling decisions) and `docs/AGENTS.md` (contributor/agent rules).

## Development workflow

Development is issue-driven: each independently reviewable task is tracked as one GitHub issue, implemented on one feature branch, and submitted as one pull request targeting `main`.

- **Eligibility.** Issues labeled `agent-ready` by a maintainer are eligible for automated implementation by a coding agent. Issues without this label are not picked up automatically.
- **Feature branches.** Coding agents start from the latest `main` and work on a dedicated feature branch for the issue. They never push directly to `main`; the pull request references the issue (e.g. `Closes #<issue-number>`) and records the verification evidence and known limitations.
- **Continuous integration.** GitHub Actions (`.github/workflows/tests.yml`) runs on every pull request to `main`: the `Python tests` job runs Ruff and the unit tests, and the `FEniCSx tests` job runs the FE benchmarks in the pinned FEniCSx container (see below).
- **Human approval.** Scientific decisions (changes to approved physical models, equations, assumptions, verification tolerances, or selection of methods the specification marks unresolved) require explicit approval from the human researcher. Agents may propose such changes in a pull request but must not treat them as approved. Pull requests are reviewed and merged only by a human; agents do not merge.

Agent conventions and scientific boundaries are defined in `docs/AGENTS.md` and `CLAUDE.md`; approved physics is defined in `docs/scientific_specification.md`.

## Quick checks (no FEniCSx required)

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --locked
uv run ruff check .
uv run pytest
```

`uv run pytest` runs the unit tests. The FEniCSx benchmarks in `tests/benchmarks/` are not collected when DOLFINx is not installed; these commands do **not** exercise FE code.

## FEniCSx environment (Docker)

FE code and benchmarks run in a container built from a digest-pinned `dolfinx/dolfinx` image (see `Dockerfile`). The repository is bind-mounted at `/workspace`, and `src/` is on `PYTHONPATH`.

Build the image:

```bash
docker compose build fe
```

Print the installed FEniCSx/PETSc versions:

```bash
docker compose run --rm fe python3 scripts/report_fe_versions.py
```

Run the FE benchmarks:

```bash
docker compose run --rm fe python3 -m pytest tests/benchmarks -v
```

Open an interactive shell in the container:

```bash
docker compose run --rm fe
```

Inside the container `RCV_REQUIRE_FENICSX=1` is set, so the benchmarks fail rather than skip if DOLFINx cannot be imported.

GitHub Actions (`.github/workflows/tests.yml`) runs the same build, version report and benchmark commands in the `FEniCSx tests` job, and the quick checks in the `Python tests` job.

## Pinned FE environment

| Component | Version |
|---|---|
| Base image | `dolfinx/dolfinx:stable@sha256:2ae4bfbc0d9077268880faf04c72750528bee986c94ab223a2c159969bd56fa8` |
| Python (container) | 3.12.3 |
| DOLFINx | 0.11.0.post0 |
| UFL | 2026.1.0 |
| Basix | 0.11.0 |
| FFCx | 0.11.0 |
| PETSc / petsc4py | 3.25.1 / 3.25.1 (real, float64; `PETSC_ARCH=linux-gnu-real64-32`) |
| mpi4py / MPI | 4.1.2 / MPICH 5.0.1 |
| NumPy (container) | 2.4.6 |

These are the versions printed by `scripts/report_fe_versions.py`, which the "Report FE versions" CI step also runs. To change the image, update the digest in `Dockerfile`, re-run the FE tests, and update this table.

## FE constitutive model: one-term hyperfoam (FE-02)

`fe/hyperfoam.py` (NumPy reference, no FEniCSx) and `fe/hyperfoam_ufl.py` (UFL) implement the approved one-term compressible Ogden/Storakers hyperfoam of `docs/scientific_specification.md` Section 24.2 (Abaqus convention, full principal stretches):

    W = (2 mu/alpha^2) [ l1^alpha + l2^alpha + l3^alpha - 3 + (J^(-alpha beta) - 1)/beta ],   J > 0

- Units: `mu` [Pa] (initial shear modulus), `alpha` [-], `beta` [-]; `W` in J/m^3 of reference volume. Small-strain bulk modulus `K0 = 2 mu (beta + 1/3)`, `lambda0 = 2 mu beta`, `nu0 = beta/(1 + 2 beta)`.
- Admissible parameters (checked by `HyperfoamParameters`): finite, `mu > 0`, `alpha != 0`, `beta > -1/3`. These are necessary small-strain conditions only; check stability over the strain range reached for each identified parameter set. For `beta < 0`, `W >= 0` is not guaranteed at finite strain.
- `beta = 0` is evaluated through the continuous limit `-alpha ln J`.
- Plane strain: the full 3D energy is evaluated on the embedded `F` with `F33 = 1`, so the transverse stress `P33` is retained (generally nonzero). The UFL functions require this block structure.
- `P = dW/dF` and the tangent come from UFL automatic differentiation; the residual and Jacobian are derivatives of `Pi = sum_r int b(X) W_r dA` (`stored_energy`), with parameters per foam-region cell tag (`FoamMaterialMap`).
- Repeated in-plane stretches (e.g. `F = I`): two numerically equivalent evaluations, selected by `method=`.
  - `"divided_difference"` (**default, production**): no series and no threshold. It builds the stress and tangent explicitly from cancellation-free divided differences (Kahan's `ln(u)/(u-1)` and `(w-1)/ln(w)`, since UFL lacks `log1p`/`expm1`). FE components must use `internal_virtual_work` and `tangent_form`, **not** `ufl.derivative` of the energy.
  - `"series"` (verification reference): an exact even series in `D/s^2` below `1e-3` plus UFL AD.
  - The volumetric `beta -> 0` handling (`BETA_SERIES_THRESHOLD`) is separate, shared by both methods, and unrelated to this choice.
- Floating-point assumption: the Kahan identities need IEEE-754 double arithmetic with no `-ffast-math` or reassociation. The pinned FFCx JIT flags (`-O2`) are checked by a benchmark, and a regression benchmark compares the UFL coefficients with the NumPy `log1p`/`expm1` evaluation.
- Supported domain: `J > 0`, with `|alpha ln lambda_i| <= ~700` and `|alpha beta ln J| <= ~700` (no double overflow). Benchmarks cover in-plane principal stretches in `[0.1, 3]`, i.e. eigenvalue ratios `q-/q+ >= 1.1e-3`, and `|alpha| <= 20`, including fractional and negative non-integer values.
- Conditioning: as the in-plane stretches become strongly unequal, the smaller eigenvalue `q- = s - sqrt(D)` carries a relative rounding error of about `eps/(1 - t)`, with `t = sqrt(D)/s`. This is intrinsic to the deformation, for both methods.
- Outside the supported domain, results fail clearly instead of being returned: NumPy raises `NonFiniteConstitutiveError`. In FE code, call `check_finite_response(u, materials, width, cell_tags)` after `check_admissible_deformation` on each iterate.
- Call `check_admissible_deformation(u, degree)` before assembling: `J <= 0` raises `InadmissibleDeformationError`.

The viscous contribution is a separate component (FE-03, below). Coefficients in tests are synthetic and illustrative.

## FE constitutive model: state-free strain-rate viscosity (FE-03)

`fe/viscosity.py` (NumPy reference) and `fe/viscosity_ufl.py` (UFL) implement the approved Section 25.2 Green–Lagrange strain-rate (Kelvin–Voigt type) viscosity, one `eta >= 0` [Pa·s] per foam region (`ViscosityParameters`, `FoamViscosityMap`):

    F_dot = Grad_X(u_dot),  E_dot = (F_dot^T F + F^T F_dot)/2,  S_visc = 2 eta E_dot,  P_visc = F S_visc,  D_visc = S_visc : E_dot >= 0

- Inputs: displacement `u` [m] and displacement velocity `u_dot` [m/s] on the undeformed reference mesh (total Lagrangian; `u_dot` may be a UFL expression supplied by a time integrator). No constitutive history variables.
- Outputs: viscous internal virtual work `viscous_virtual_work` (`sum_r int b P_visc : Grad v dA`), dissipation rate `dissipation_rate` [W], and the consistent Jacobian contributions `deformation_tangent_form` (`dR/du` at fixed `u_dot`) and `rate_tangent_form` (`dR/du_dot`). `tangent_form(..., rate_factor=c)` returns `K_u + c K_v`, where `c = d u_dot/d u` comes from the time integrator (not selected here; FE-08).
- `fe/foam_ufl.py` adds the elastic and viscous parts in the same first Piola–Kirchhoff measure (`P = dW/dF + F S_visc`) and requires identical region ids in both maps. With `eta = 0` the FE-02 residual and tangent are recovered.
- The width `b(X)` appears once in each integrand; `eta` and `rate_factor` enter as runtime `fem.Constant`s.
- Limitations: no stress relaxation or fading memory (the viscous stress vanishes as soon as the strain is held), an impulsive response to step strains, energy loss per cycle proportional to frequency at fixed amplitude, and a fixed coupling of volumetric and shear dissipation through a single scalar `eta`.


## FE multi-material foam: perfectly bonded regions (FE-04)

`fe/foam_regions.py` (pure Python) and `fe/foam_regions_ufl.py` (FEniCSx) represent the shoe's distinct foams as cell-tagged subdomains of one reference mesh (spec D22, Section 18.3) with the approved perfect bond of Section 24.1.

- Region data: `FoamRegion(density, elastic, viscous, name, source)` holds the reference density `rho_0` [kg/m^3], the hyperfoam `(mu, alpha, beta)` and `eta` [Pa·s] of one foam; `FoamRegionMap` keys them by non-negative integer region id (cell tag) and exposes `materials`, `viscosities` and `densities` with identical keys. Values are never shared implicitly between regions. `name`/`source` record the specimen/batch provenance and do not enter any computation.
- Cell → region mapping: `tag_cells(domain, classify)` evaluates `classify` at the reference cell midpoints, so owned and ghost copies get the same tag. Interfaces must lie on element boundaries. Every cell must carry a tag with parameters; untagged cells or tags without parameters raise an error.
- Bond enforcement: all regions share **one continuous Lagrange displacement/velocity space** on a conforming mesh (`check_conforming_space` rejects DG). Inter-region facets share degrees of freedom, so `[[u]] = [[u_dot]] = 0` holds identically. There is no tie, penalty or mortar parameter, and the weak form `R = sum_r int_r b P_r : Grad v dA` has no interface term. Traction continuity holds weakly. Nonconforming meshes and tie/mortar constraints are **not implemented**; their algorithm needs approval (Section 24.1).
- Mechanics: `internal_virtual_work`, `tangent_form`, `stored_energy`, `dissipation_rate` and `region_dissipation_rates` pass the per-region FE-02/FE-03 parameters through unchanged.
- Mass: `region_masses`, `total_mass` and the consistent `mass_form` integrate `rho_r b(X)` once per region at the width-field quadrature points.
- Carbon plate: the foam mesh must not contain plate-occupied cells. Plate mass belongs to the whole-plate beam (FE-07), so it is never counted twice. A plate cell tagged without foam parameters raises an error instead of being counted as foam.
- Interface diagnostics on `Gamma_ab`:
  - `interface_facets`, `interface_measure`;
  - `interface_jump_norm` (opening/slip);
  - `interface_traction_forces` (facet-integrated `b P_r N_r` from each side plus the pointwise imbalance);
  - `region_interface_force` (variationally consistent nodal force transmitted to one region).
- Limitations: conforming meshes only; bond only between foams (plate–foam coupling is FE-07). Facet tractions are post-processed from the discrete stress, so they balance only in the mesh limit. The nodal interface forces balance to solver tolerance.

## FE ground contact: regularized penalty normal contact (FE-05)

`contact/normal_penalty.py` (NumPy reference) and `contact/normal_penalty_ufl.py` (FEniCSx) implement the approved Section 25.3 regularized unilateral penalty **normal** contact between the shoe's exterior boundary and a stationary rigid plane. No tangential friction is included.

    g_n = (X + u - x_p) . n,   d = -g_n,   delta = max(0, -g_n),   p_n = k_n s(d) >= 0,   t_ground-on-shoe = p_n n

- Plane: `RigidPlane(point, normal)`; `normal` points from the ground into the admissible half-space (`(0, 1)` for level ground). The outward shoe normal at a closed contact is `-n`. `g_n > 0` is separation.
- Units: `k_n` [Pa/m] penalty stiffness, `eps` [m] smoothing length, `p_n` [Pa], `b_c` [m], forces [N], moments [N·m].
- `p_n` is a **nominal** traction: per unit *reference* boundary area `b_c(X) dS_0`. The contact residual `R_c = -int b_c p_n (n . v) dS_0` is the exact first variation of the penalty potential `Pi_c = int b_c k_n phi(d) dS_0` (`phi' = s`), so the tangent `int b_c k_n s'(d) (n . du)(n . v) dS_0` is symmetric positive semi-definite. The diagnostics report the boundary stretch `lambda_s = |F T_0|`; the Cauchy pressure is `p_n / lambda_s`.
- Contact width: `ContactBoundary(domain, facet_tags, tag, contact_width, quadrature_degree)` needs an explicit `WidthProfile` `b_c(X)` and rejects the midsole `WidthField`. Equal contact and midsole widths have to be passed explicitly. The boundary quadrature degree is also an explicit input.
- `k_n` is a numerical enforcement parameter, kept apart from the foam parameters. `penalty_stiffness_from_scale(kappa, E_ref, h) = kappa E_ref / h` only documents a candidate scaling.
- Candidate `s(d)` (all `>= 0`, nondecreasing, `0 <= s' <= 1`):

  | name | formula | smoothness | in separation | `s - max(d,0)` |
  |---|---|---|---|---|
  | `ramp` | `max(d, 0)` | C0 | exactly 0 | 0 |
  | `quadratic` | `0`; `d^2/(2 eps)` for `0<d<eps`; `d - eps/2` | C1 | exactly 0 | `[-eps/2, 0]` |
  | `softplus` | `eps ln(1 + e^{d/eps})` | C∞ | `~ eps e^{-g/eps}` | `[0, eps ln 2]` |
  | `hyperbolic` | `(d + sqrt(d^2+eps^2))/2` | C∞ | `~ eps^2/(4 g)`, potential diverges | `[0, eps/2]` |

- Diagnostics (`contact_diagnostics`): ground-on-shoe force, normal and tangential components, `M_z` about a stated world point using current contact-point positions (counterclockwise positive), centre of pressure on the plane, closed-contact area and length, force carried by separated points (regularization tail), tensile integral (must be 0), nodal maximum penetration, minimum gap and pressure range, mean penetration, boundary-stretch range, and penalty energy (none for `softplus`).
- Study: `docker compose run --rm fe python3 scripts/fe05_contact_study.py` prints the regularization, penalty, smoothing-length, mesh and quadrature tables.
- **Open (approval required):** the production smoothing function, `eps`, the `k_n` selection rule, the contact quadrature rule and the acceptable penetration tolerance (Section 25.6 item 2). All values in tests are synthetic.
- Limitations: stationary rigid plane only (moving-belt kinematics: FE-06 below); no friction; no contact damping; the nodal penetration maximum is exact only for degree-1 displacement; with a fixed `eps` the quadratic law's penetration falls only like `k_n^{-1/2}` once `p/k_n < eps/2`.

### Production: exact unilateral normal contact (Section 26)

The researcher approved exact enforcement in the PR #23 review (spec Section 26). `contact/exact_normal_ufl.py` (`ExactNormalContact`) is now the production normal-contact method; the penalty implementation above is kept as the verification baseline and fallback.

    g_k = Y_k + u_y,k - y_p >= 0,   lambda_k = (R_int - R_ext)_{k,y} >= 0,   lambda_k g_k = 0

- Applied at every displacement node of the candidate contact boundary. Contact is frictionless and the plane is level (normal `(0, 1)`).
- Solved as a bound-constrained variational inequality (`u_y,k >= y_p - Y_k`) with PETSc `SNESVINEWTONRSLS` (semismooth Newton, full LU by default). Runs in parallel.
- No penalty stiffness, smoothing length or contact quadrature. For degree-1 displacement there is zero penetration along every facet.
- Usage: `ExactNormalContact(R, J, u, contact_facets, bcs)`, then `solve()` and `diagnostics(reference_point)`. `R` and `J` are the foam residual and Jacobian **without** a contact term.
  - `diagnostics` returns the force, `M_z` about a world point (current positions), COP, active nodes, span of closed contact, minimum gap, minimum reaction, maximum reaction on separated nodes, and a complementarity residual.
  - `nodal_pressure(b_c)` converts nodal reactions to nominal pressure with an explicit contact width (lumped boundary mass).
- Verification reference: `contact/active_set_ufl.py` is an independent primal-dual active-set solver, after the complementarity solver of `running-shoe-kinematics`. It is serial only.
- Study: `docker compose run --rm fe python3 scripts/fe05_exact_contact_study.py`. Tests: `tests/benchmarks/test_exact_contact.py`.
- Open gates: behaviour in implicit dynamics (FE-08), non-differentiability at active-set changes for periodic shooting, friction, and inclined ground.

## FE ground contact: moving-belt contact kinematics (FE-06)

`contact/ground_motion.py` (NumPy) and `contact/ground_motion_ufl.py` (FEniCSx) describe a flat rigid ground that may translate in the laboratory frame (treadmill belt). They supply the ground-relative contact-point velocity that a future tangential friction module needs. **No friction law is selected or implemented** (spec Section 25.6 item 1 is still open).

Frames and conventions (SI units), approved by the researcher in the PR #24 review and recorded in spec Section 27:

- **Laboratory frame `L`**: the inertial world frame of spec Section 3 (`x` forward, `y` up, counterclockwise positive). For treadmill trials it is fixed to the treadmill housing and force plate. All inputs and outputs are lab-frame components unless stated otherwise.
- **Ground (belt) frame `G`**: translates with the ground surface material at constant lab velocity `v_g`. Overground running is `v_g = 0`, so `G = L`.
- **Boosted frame `W`**: any frame moving at constant velocity `w`, coincident with `L` at `t = 0`: `x_W = x - w t`, `v_W = v - w`, `v_g,W = v_g - w` (`GroundMotion.boosted`, `to_frame`). `w = v_g` gives the belt frame.
- **Ground surface**: normal `n` points from the ground into the admissible half-space, tangent `t = (n_y, -n_x)` (forward `+x` on level ground), and the reference point moves with the surface: `p(t) = p_0 + v_g t`.
- **Treadmill sign** (`GroundMotion.treadmill(V_belt)`): the runner faces `+t` and the upper belt surface moves backward, so `v_g = -V_belt t` with `V_belt >= 0` [m/s]. `V_belt = 0` is the stationary-ground limit (`GroundMotion.stationary`).

Contact-point kinematics, for a shoe point at lab position `x = X + u` with lab velocity `v = u_dot` (total Lagrangian, lab-fixed reference mesh):

    g_n     = (x - p(t)) . n      normal gap [m] (> 0 separated)
    v_rel   = v - v_g             ground-relative velocity [m/s] (Galilean invariant)
    g_n_dot = v_rel . n           normal gap rate [m/s] (> 0 opening)
    v_slip  = v_rel . t           tangential slip rate [m/s]
    s       = (x - p(t)) . t      belt-material tangential coordinate [m]; ds/dt = v_slip

- **Normal vs tangential separation**: the FE-05 normal-contact solvers (`ExactNormalContact`, penalty forms) receive only the geometric snapshot `GroundMotion.plane_at(t)` and never see `v_g`. Because `t . n = 0`, translating the belt along its own plane leaves the gap and the frictionless normal response unchanged.
- **Interface for friction**: `contact_kinematics(ground, x, v, t)` returns a `ContactKinematics` with the gap, gap rate, slip rate, `v_rel` and belt coordinate. `BoundaryNodes(V, facets).kinematics(ground, u, u_dot, t)` evaluates it at the owned contact-boundary nodes, in the node order of `ExactNormalContact.reactions()`. `GroundMotionField` provides the same quantities as UFL expressions, with a runtime time constant (`set_time` does not recompile forms).
- **Forces, power, work**: contact forces are ground-on-shoe and frame invariant. Power depends on the frame:
  - `P_lab = F . v`, `P_rel = F . v_rel = F_n g_n_dot + F_t v_slip`, `P_ground = F . v_g`, and `P_lab = P_rel + P_ground`.
  - The functions are `contact_power` (point/nodal forces), `nodal_contact_power` (MPI-collective) and `contact_power_forms` (nominal tractions, `int b_c t . v dS_0`).
  - On a tangential belt `P_ground = F_t (v_g . t)`, so frictionless contact does no work on the belt.
  - Lab-frame and belt-frame work differ by the treadmill drive work `int P_ground dt`. A future friction law dissipates `-F_t v_slip`; showing that it is nonnegative is that law's job.
- Tests: `tests/unit/test_ground_motion.py` (NumPy) and `tests/benchmarks/test_moving_belt.py` (FEniCSx). They cover the stationary limit, belt translation of exact and penalty normal contact (bitwise identical solutions), rigid translation of the whole configuration, boosted-frame invariance and finite-difference checks of `v_rel`, UFL vs nodal kinematics, and the power split.
- Limitations:
  - Rigid, flat, non-rotating ground at **constant** velocity. A varying belt speed makes the belt frame non-inertial and is not represented.
  - Exact contact still needs level ground (FE-05).
  - No friction or treadmill periodicity (Section 7).
  - Lab-frame shoe velocities must be supplied by the caller; the foot-frame reference motion is FE-09.
  - Velocity fields in the tests are prescribed analytically, because no time integrator has been selected (FE-08).

## FE carbon plate: whole-plate beam and bonded beam–foam coupling (FE-07, benchmark only)

**Status: decision approved (spec Section 28, PR #25 review).**

- The production choice is the **corotational Euler–Bernoulli** beam (finite rotation required) with the **exact rigid-section slot tie (C2)**.
- Reissner/Timoshenko is a verification alternative only; it would need the unapproved `GA_s`.
- The modules below are the verified benchmark prototypes (serial NumPy/SciPy). Porting them to the PETSc/DOLFINx assembly is a separate gate.

- Whole-plate sections: `fe/plate_section.py` (`PlateSection`).
  - `EA(S)` [N], `EI(S)` [N m^2] and `mu(S)` [kg/m] are functions of the reference arc length `S` and are **never multiplied by the foam width `b(X)`**. No beam or coupling function accepts a width.
  - Two optional properties are outside the approved parameter set: the shear rigidity `GA_s = kappa G A` [N] (needed only by Timoshenko/Reissner beams) and the rotary inertia `j(S)` [kg m].
- Beam candidates: `fe/beam.py` (`PlateBeam`, NumPy). Nodal DOFs are `(u_x, u_y, theta)`. The reference mid-line is a polyline, so curvature is represented by element orientations.
  - `linear_euler_bernoulli`: Hermite bending, small rotation.
  - `corotational_euler_bernoulli`: element-independent corotational, exact rigid-body invariance.
  - `reissner`: geometrically exact Simo–Reissner (Timoshenko) beam, linear elements, one-point integration.
  - `linear_timoshenko`: linearization of `reissner`.
  - Each formulation provides energy, internal force, consistent tangent, section resultants, a consistent mass matrix and a distributed load vector.
- Coupling candidates: `fe/beam_solid_coupling.py`. Each is a constraint `g(u_s, q) = 0` enforced with Lagrange multipliers. Interface forces are `f_plate->solid = -G_s^T lambda` and `f_solid->plate = -G_b^T lambda`, so interface power vanishes for every admissible velocity.
  - `RigidSectionTie` (pointwise MPC; exact or linearized): slave nodes follow the rigid plate cross-section, `x_s = x_i + R(theta_i) d_s`.
    - **C2 slot tie**: the plate volume is removed from the foam mesh, and the foam slot faces are tied at offsets `±h/2`.
    - **C1 centreline tie**: translation only on the mid-line. The foam overlaps the plate.
  - `MortarTie` (**C3**, linear only): weak rigid-section tie on straight slot faces, using piecewise-linear multipliers on the beam mesh. Beam and foam meshes need not match.
  - `solve_linear_coupled`: saddle-point solve with SciPy.
- Tests:
  - `tests/unit/test_plate_beam.py` and `tests/unit/test_beam_solid_coupling.py` run without FEniCSx. The foam stand-in is the test-only CST solid `tests/unit/cst_solid.py`.
  - `tests/benchmarks/test_plate_coupling.py` (FEniCSx, serial) uses the problems in `tests/benchmarks/plate_problems.py`. The independent reference meshes the plate as a bonded orthotropic continuum layer.
- Study: `docker compose run --rm fe python3 scripts/fe07_plate_study.py [synthetic|realistic|all]` prints the comparison tables. It takes about 2 min for `synthetic` and 5 min for `realistic`.
  - `realistic` uses the researcher-supplied approximate values from the PR #25 review: foam `E = 250 kPa`, `nu = 0.1`; plate `EI = 0.1 N m^2`, `h = 1 mm`; shoe length 0.30 m.
  - Values it assumes because they were not supplied (see `realistic_scenario`): constant width 0.09 m, midsole thickness 30 mm, plate 12 mm above the ground, and `G13`, which is swept.
- Limitations:
  - The coupling prototypes are serial NumPy/SciPy, not PETSc.
  - The pointwise tie needs matching meshes.
  - The mortar prototype is linear, needs a straight plate and P1 faces, and with an Euler–Bernoulli beam it fails the uniform-strain patch test at O(h^2) next to the plate ends.
  - No dynamics.
  - All parameters are synthetic.

## FE dynamics: candidate implicit time integrators (FE-08, benchmark only)

**Status: decision approved (spec Section 29, PR #36 review).** The production integrator is **generalized-alpha with `rho_inf = 0.8`**, with exact contact and contact-node treatment option (a), which keeps the consistent mass and requires nonzero foam viscosity. The implicit midpoint rule is the verification reference. The modules below are the verified serial benchmark prototypes; porting them to PETSc/DOLFINx is a separate gate.

- Integrators: `solvers/implicit_dynamics.py` (NumPy/SciPy, no FEniCSx).
  - Semi-discrete system `M a + f(u, v, t) = f_ext(t) + lambda`, where `f` holds the hyperfoam, state-free viscosity and optional penalty-contact forces, and `lambda >= 0` is an optional exact nodal unilateral reaction (`u_d >= u_lb,d`, Section 26).
  - Generalized-alpha family (Chung–Hulbert) with weights `x_{n+1-a} = (1 - a) x_{n+1} + a x_n`. `Scheme` constructors:
    - trapezoidal Newmark;
    - first-order damped Newmark (`gamma > 1/2`);
    - HHT-alpha (`alpha` in `[0, 1/3]`);
    - generalized-alpha (`rho_inf` in `[0, 1]`);
    - implicit midpoint (= generalized-alpha with `rho_inf = 1`).
  - Consistent Newton with tangent `(1 - am)/(beta dt^2) M + (1 - af)(K + gamma/(beta dt) C)`, optional backtracking line search, and scale-aware tolerances (`NewtonOptions`).
  - Exact bounds are solved by a primal-dual active-set (semismooth Newton) update inside the Newton loop.
  - Non-converged steps raise `StepFailure`, or return a truncated trajectory with `failed=True`. Nothing is clipped.
  - Diagnostics:
    - kinetic and stored energy;
    - mean-state quadrature of the constitutive dissipation `int D dt`;
    - external and exact-contact work;
    - algorithmic dissipation `D_alg = W_ext + W_c - int D dt - (E - E_0)` (positive means numerical damping);
    - linear and angular momentum;
    - Newton iterations and active-set switches.
  - `amplification_matrix` and `spectral_properties` give the closed-form linear analysis: spectral radius, algorithmic damping ratio and period error.
- FEniCSx adapter: `solvers/foam_system_ufl.py` (`FoamSystem`).
  - Wraps the approved FE-02 to FE-04 UFL forms (consistent mass `int rho b N N dA`, `rate_factor = c_v/c_u`) and the FE-05 penalty forms in the integrator protocol.
  - Serial only, because it assembles SciPy matrices.
- Tests:
  - `tests/unit/test_implicit_dynamics.py` runs without FEniCSx, using the test-only `tests/unit/dynamics_systems.py` (linear systems and an objective spring/dashpot network). It checks:
    - exact agreement with the amplification matrix;
    - convergence order and numerical damping against the analysis;
    - momentum and energy laws and the viscous energy audit;
    - penalty and exact contact, failure flagging and repeatability.
  - `tests/benchmarks/test_time_integration.py` (FEniCSx, serial) uses the synthetic two-region block in `tests/benchmarks/dynamics_problems.py`: 0.10 x 0.03 m, linear width 0.08 to 0.10 m, P1 16x6, 238 dofs.
- Study: `docker compose run --rm fe python3 scripts/fe08_time_integration_study.py [spectral|vibration|free|viscous|impact]` prints all tables in about 6 min.

Findings on the synthetic benchmarks (details and tables in the FE-08 pull request):

- **Free vibration.** The lowest-mode frequency error of every scheme matches the linear amplification analysis to 3 digits and converges at second order. For example, trapezoidal Newmark gives `-8.10e-3` at 20 steps per period and `-5.13e-4` at 80. First-order damped Newmark (`gamma = 0.6`) has the same phase error, but its amplitude decay is first order.
- **Energy without viscosity or contact.** On a large-amplitude free flight (1 rad rigid rotation plus a 1.5 mm modal deformation), trapezoidal Newmark and midpoint both have O(dt^2) energy errors (`3.0e-4` and `1.5e-4` at 80 steps/T1).
  - HHT and generalized-alpha `rho_inf = 0.5` dissipate numerically, with `D_alg/E_0` from `+1.3e-2` (20 steps/T1) to `+4.8e-4` (80 steps/T1).
  - Damped Newmark dissipates 4–12 %, comparable to the physical viscous loss of the viscous case (18 %). It would masquerade as material dissipation, so it is not recommended.
- **Momentum.** Linear momentum is conserved to round-off (`< 1e-13`) by every scheme.
  - Angular momentum is conserved exactly only by the implicit midpoint rule (`< 1e-13`).
  - The other schemes drift at O(dt^2): trapezoidal `7.5e-5`, generalized-alpha 0.8 `5.7e-6` at 80 steps/T1.
- **Viscous energy audit.** With `eta = 40 Pa s`, the energy loss equals `int int b D dA dt` to O(dt^2). For midpoint, `|D_alg|/(E_0 - E)` falls from `2.5e-3` at 20 steps/T1 to `1.8e-4` at 80, and for generalized-alpha 0.8 from `1.6e-3` to `1.6e-4`. Damped Newmark adds 10–31 % numerical loss on top of the physical loss. For a linear system with trapezoidal Newmark or midpoint, the mean-state dissipation quadrature closes the audit to round-off.
- **Contact impact** (1 m/s onto the rigid plane, no gravity):
  - **Penalty contact** is energy-stable only when the penalty frequency `omega_c = sqrt(k_n b_c h / m_node)` is resolved (`omega_c dt <~ 0.5`). At `kappa = 100–1000` and `dt >= 1e-5 s`, every non-dissipative scheme gains energy (`E_end/E_0` up to 5) and chatters.
  - **Exact contact with trapezoidal Newmark or HHT** is unacceptable: energy gains up to `E_end/E_0 = 10` (trapezoidal) and `3.1` (HHT), many contact episodes, and an unphysical rebound `> 1`.
  - **Exact contact with midpoint or generalized-alpha** (`rho_inf = 0.8, 0.5`) never gains energy. With midpoint the audit closes exactly (`D_alg/E_0 = 0.000`), so the whole extra loss is the constraint work `W_c`. The rebound converges with dt in the viscous case (`0.5145–0.5153` for dt = 1e-5 to 5e-6 s), and the penalty solutions approach it as `kappa` grows: 0.551, 0.527, 0.519.
  - In the purely elastic case the exact-contact rebound and energy loss keep drifting as dt decreases (rebound 0.85 to 0.84), because repeated nodal micro-impacts at the consistent-mass contact nodes dissipate energy. The semi-discrete Signorini problem with mass on the contact nodes has no impact law.
  - The exact-contact **peak nodal force grows like 1/dt** (334 to 1374 N for dt = 4e-5 to 5e-6 s, viscous midpoint). Only the impulse converges.
- **Cost and robustness.** Newton takes 2–5 iterations per step, with no failed step in any run. It costs about 1–2 ms per step at 238 dofs (serial SciPy).

Recommendation, **approved in the PR #36 review** (spec Section 29):

- Production candidate: **generalized-alpha with `rho_inf` about 0.8**, monolithic Newton with the exact contact of Section 26.
- Verification reference: **implicit midpoint** (exact angular momentum, no numerical damping).
- Do not use trapezoidal Newmark or HHT with exact contact, or damped Newmark at all.
- Contact-node impact: option (a), consistent mass with `eta > 0` required. Ground forces are reported as impulse-consistent step averages. The time-step rule and Newton tolerances are those of spec Section 29.

Limitations:

- Serial SciPy prototype; a PETSc/SNES production port is needed.
- Single synthetic block, P1 only.
- No gravity, beam or foot coupling.
- No adaptive time stepping.
- The impact study is short (1.5 ms).
- All parameters are synthetic.

## Shoe-component interface: foot input and ground-wrench output contract (FE-09)

**Status: decision approved (spec Section 30, PR #37 review).** The frame, moment-reference, moment-arm and kinematics-policy choices are recorded there. Full conventions: `docs/shoe_component_interface.md`.

- Modules (pure NumPy, no FEniCSx):
  - `dynamics/shoe_interface.py`: inputs and validation (`AttachmentMotion`, `ShoeDefinition`, `ReferenceMesh`, `PlateDefinition`, `ContactConfiguration`), rigid attachment kinematics and mass accounting.
  - `dynamics/ground_wrench.py`: nodal and boundary-traction wrench resultants, moment transfer and centre of pressure.
  - `dynamics/shoe_component.py`: the `ShoeComponentBackend` protocol, the step contract and `simulate`, which returns a `ShoeResponse`.
- Inputs: the lab-frame pose `(r, phi)` of the shoe-frame point `X_O`, with velocities (and optionally accelerations) at every grid time (`"sampled"` policy: no interpolation).
  - Every channel declares its unit, and anything other than SI is rejected.
  - Rates must integrate to the pose (`check_kinematic_consistency`).
  - The shoe definition maps every mesh region to independent foam parameters. Plate and contact configuration are explicit.
  - Measured GRF, moment, COP and force-derived event channels are refused (`ProhibitedInputError`, spec Section 1).
- Outputs (lab frame, SI):
  - impulse-consistent step-average ground force and moment (ground-on-shoe) about the lab origin, the attachment origin and an optional declared point `P(t)` (e.g. the whole-system COM);
  - centre of pressure, contact status, displacement and velocity fields;
  - kinetic and stored energy, viscous and contact dissipation, attachment, ground, belt-drive and gravity work, and algorithmic dissipation;
  - foot-on-shoe reaction and its action–reaction negative;
  - linear and angular momentum residuals, attachment-constraint and interface-power checks;
  - mass accounting (shoe mass counted once);
  - solver status. Unconverged steps stop and flag the run.
- Tests: `tests/unit/test_shoe_interface.py`, with the test-only rigid mock in `tests/unit/shoe_mocks.py`. They cover the validation rules, rigid-body kinematics against finite differences, closed-form traction resultants and mass, and agreement of a mock rigid shoe with an independently integrated six-state COM model (overground and treadmill).
- Limitations: no friction; fixed time grid; all test values are synthetic. The FE backend is FE-10 (below).

## End-to-end shoe FE component model (FE-10)

**Status: decisions approved (spec Section 31, PR #38 review).** It assembles only approved components. The numerical choices delegated to FE-10 (element order, prescribed-acceleration treatment, step-average attribution, plate inertia, initial state, Newton round-off floor) are recorded in Section 31. Whether the PETSc/SNES port must precede closing Phase 1A remains open. Full description, verification tables and limitations: `docs/shoe_fe_model.md`.

- Modules:
  - `dynamics/fe_backend.py` (FEniCSx): `ShoeFEBackend` implements the FE-09 backend protocol. Its components are:
    - plane-strain variable-width hyperfoam with state-free viscosity on bonded regions (DOLFINx forms);
    - the corotational whole-plate beam tied to the slot faces (exact C2 tie);
    - exact nodal contact (penalty as baseline);
    - generalized-alpha `rho_inf = 0.8` with a monolithic Newton/active-set iteration;
    - rigid prescribed attachment nodes.
  - `fe/plate_slot.py`: slot-face detection with matching beam nodes, and the rotation-invariant plate mass.
  - `dynamics/synthetic_shoe.py`: illustrative shoe and analytic heel-strike motion.
- Demonstration: `docker compose run --rm fe python3 scripts/fe10_shoe_study.py demo`.
- Verification: `tests/benchmarks/test_shoe_fe_model.py` (FE container) and `tests/unit/test_synthetic_shoe.py`. They cover:
  - quasi-static force, moment and COP against the independent FE-05 SNES-VI solution (agreement to about `1e-7`);
  - closed-form rigid-body cases;
  - static equilibrium with the shoe weight;
  - mass counted once;
  - linear momentum closing to round-off, and the `O(dt^2)` angular momentum residual;
  - energy terms reported separately;
  - time-step and mesh convergence;
  - penalty-to-exact convergence;
  - treadmill invariance;
  - failure flagging;
  - a stored demonstration reference.
- Limitations: 2D plane strain with an effective width; level ground (frictionless by default, Coulomb optional, Section 32); P1 only; serial (the distributed port is `dynamics/fe_backend_petsc.py`, FE-12, below); illustrative parameters only.

## Distributed PETSc shoe backend (FE-12)

**Status: implementation for review (issue #40, PR #45).** `dynamics/fe_backend_petsc.py` provides `DistributedShoeFEBackend`, an MPI-parallel port of the FE-10 backend, including the FE-11 exact Coulomb friction (Section 32 gate 3). It solves the same discrete problem with the same Newton/active-set iteration, with distributed DOLFINx/PETSc assembly and a parallel direct solver (MUMPS). The FE-09 outputs are replicated and do not depend on the partition. Per the researcher's decision in the PR #45 review, the serial `ShoeFEBackend` remains the default backend and the regression reference; the distributed backend is opt-in. Full description, audit, results and limitations: `docs/distributed_shoe_backend.md`.

- Run: `docker compose run --rm fe mpirun -n 3 python3 scripts/fe12_distributed_study.py regress demo_full x_stripes demo.npz`.
- Verification: `tests/benchmarks/test_shoe_fe_petsc.py` (FE container; it starts `mpirun -n 2/3` subprocesses). It covers:
  - one rank and 2–3 ranks against the serial backend, frictionless and with Coulomb friction, under three partitions that cross the material interface, slot faces, contact and attachment boundaries;
  - the FE-10 demonstration reference values on 1 and 3 ranks;
  - the FE-10 balance tolerances;
  - collective failure handling.

## Tangential friction: candidate laws and model selection (FE-11)

**Status: approved (spec Section 32, PR #43 review; issue #39).** Exact Coulomb friction is available in the shoe component: `ContactConfiguration(..., friction=FrictionLaw.coulomb(mu))`, which requires exact normal contact. Frictionless remains the default. No coefficient value is approved; `mu` must come from independent tribology tests (`docs/friction_model_selection.md` Section 6) and carry its provenance. The comparison report and identification plan are in `docs/friction_model_selection.md`. FE verification is in `tests/benchmarks/test_shoe_friction.py` (FE container).

- Pure-Python reference: `contact/friction_candidates.py` (NumPy; the FE-10 backend implements its Coulomb law). It contains three candidates, each with the exact Signorini normal condition and generalized-alpha `rho_inf = 0.8` on lumped-node linear systems, solved by Alart–Curnier semismooth Newton:
  - exact Coulomb stick/slip/open on the belt-relative slip increment;
  - a regularized rate-dependent law (`w/sqrt(1+w^2)` or `tanh`);
  - an elastoplastic tangential penalty.
- Study: `uv run python scripts/fe11_friction_study.py`.
- Verification: `tests/unit/test_friction_candidates.py`, against the independent references in `tests/unit/friction_references.py`. It covers:
  - sliding and stopping;
  - stick and creep;
  - an event-driven stick–slip–reversal oscillator;
  - partial slip of a pulled chain;
  - normal unloading and lift-off;
  - treadmill Galilean consistency;
  - dissipation and action–reaction;
  - the frictionless limit against the FE-08 exact-contact integrator;
  - dt and mesh refinement on a synthetic heel-to-toe sole.
- All coefficients are synthetic and carry `FrictionLaw.provenance`.

## Subject scaling of the full-body template (BIO-02)

**Status: implementation for review (issue #29).** `biomechanics/scaling.py` scales the approved Rajagopal 2016 template (spec Section 33.1) to a subject, without OpenSim. It uses the measured body mass with the S3(i) mass distribution. It reproduces OpenSim 4.6's scaling of COMs, joint frames, translation functions and markers, verified against committed offline OpenSim output. Inertias use the approved affine-stretch rule (spec Section 36), which is identical to OpenSim's for equal factors. The result is a typed set of segment masses, COMs and inertias, a scaled `.osim`, S5 checks and a provenance report. The geometric scale factors come from the approved S2(i) marker-pair method (spec Section 36, `biomechanics/marker_scaling.py`), which reproduces OpenSim's ScaleTool. Details: `docs/bio02_scaling.md`.

## Marker-based inverse kinematics (BIO-03)

**Status: implementation for review (issue #30).** `biomechanics/inverse_kinematics.py` maps experimental marker labels to model markers and solves per-frame weighted marker least squares on the template or on a BIO-02 scaled model. This is OpenSim's IK marker objective, reimplemented without OpenSim and verified against committed OpenSim 4.6 output.

It returns the generalized coordinates, residuals per marker and per frame, the solver status and coordinate-range diagnostics. Its inputs are marker positions only. The coordinate locking and bounds are approved (spec §37); the marker table follows the approved P1 rule but is a per-dataset input. `backend="opensim"` runs OpenSim 4.6 (a dependency since §37) for comparison; the runtime comparison is in `docs/bio03_inverse_kinematics.md` §8.

## Experimental data: private Git LFS repository (DATA-00)

**Status: implementation for review (issue #56).** Raw C3D files and the real trial manifest live only in the private Git LFS repository `jeremy-mcculloch/running-contact-validation-data`, never in this repository. `running_contact_validation.datasets` provides:
- the versioned manifest schema (`rcv-dataset-manifest/1`, with SHA-256 = LFS OID) and the JSON sidecar schema;
- selective, verified retrieval of named trials into `.cache/rcv-data/` (`scripts/fetch_dataset.py list|fetch|verify`);
- a read-only C3D inventory and a guarded upload workflow that only the researcher runs (`scripts/ingest_dataset.py inventory|stage|push|verify-remote`).

Tests and CI use synthetic data and local `file://` remotes only. Rules, credentials, quota controls and recovery are covered in `docs/data_handling.md`.
