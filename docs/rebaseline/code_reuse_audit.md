# REBASE-01 — Code-reuse audit for the simplified 2D quasi-static shoe model

**Issue:** #60 (REBASE-01). **Type:** analysis only. This report does not change production code, tests, CI, dependencies, the scientific specification or issue content.
**Audited revision:** `main` at `b07f642` (DATA-01, #59).
**Companion issue:** #61 (REBASE-02), the draft revised specification and roadmap. This audit is one of its inputs.

> **Status of the target baseline.** The baseline below is quoted from issue #60. It has **not yet been recorded** in `docs/scientific_specification.md`, which still approves a dynamic, viscous, full-body model (Section 9 of this report). This report uses the baseline only as the *reference against which code is assessed*. It approves no scientific decision and does not supersede any section of the specification. Superseding text belongs to REBASE-02 and needs explicit researcher approval under `CLAUDE.md` §4.

Target baseline (from #60):

- 2D sagittal-plane finite-element shoe model.
- Rate-independent nonlinear hyperelastic foam, with the strain-energy function **not yet selected**.
- Linear elastic carbon plate.
- No damping, viscoelasticity or material-history variables.
- Quasi-static equilibrium.
- Unilateral frictionless ground contact initially; friction is a later extension.
- One rigid foot body with prescribed planar translation and rotation.
- Deferred: MTP articulation, two-region foot attachment, 3D-to-2D projection, full 3D biomechanics.

---

## Contents

0. [How this audit was done, and what was and was not executed](#0-method-and-execution-evidence)
1. [Executive summary and recommended initial architecture](#1-executive-summary-and-recommended-initial-architecture)
2. [Reuse matrix](#2-reuse-matrix)
3. [Component-by-component mathematical and numerical assessment](#3-component-by-component-assessment)
4. [Existing test coverage and missing verification evidence](#4-test-coverage-and-missing-verification)
5. [Dependency map](#5-dependency-map)
6. [Risk register](#6-risk-register)
7. [Prioritized follow-up issues with proposed acceptance criteria](#7-prioritized-follow-up-issues)
8. [Code that should remain untouched until a later phase](#8-code-to-leave-untouched-until-a-later-phase)
9. [Specification, agent instructions, roadmap, dependencies and CI](#9-specification-agent-instructions-roadmap-dependencies-and-ci)

---

## 0. Method and execution evidence

**Method**
- I read every module in `src/running_contact_validation/`, the unit and benchmark tests, the `scripts/`, `docs/`, `pyproject.toml`, `uv.lock`, CI, `Dockerfile` and `compose.yaml`.
- I read the text of the scientific specification (Draft 1.9, 1242 lines).
- I ran short, read-only NumPy probes for specific claims. Those claims are marked "(probe)" below.
- Reading was split across several parallel review passes, one per subsystem, and the key claims were then spot-checked against the source. Spot-checked items: `ground_wrench.center_of_pressure` default threshold and its call site, the hard-coded `Fx = 0` in `ExactNormalContact.diagnostics`, the `fe/plate_slot.py → dynamics` import, the `f_ref` definition, the serial-only `FoamSystem`, the module-level `import opensim`, the `D24`/`D25` ID collisions, and the generalized-α production scheme.

**Checks executed in this environment** (Python 3.11 venv from `uv sync --locked`):

| Command | Result |
|---|---|
| `uv run ruff check .` | All checks passed (exit 0) |
| `uv run pytest tests/unit -q` | **1581 passed**, 0 failed, 0 skipped, in 1457 s (CPU shared with the review passes) |

OpenSim 4.6, ezc3d and git-lfs were installed, so the OpenSim cross-check unit tests and the git-lfs tests also ran.

**Checks NOT executed**
- **None of `tests/benchmarks/` ran.** DOLFINx/FEniCSx is not installed in this environment, and the Docker client has no daemon (`docker ps`: socket not found). `tests/benchmarks/conftest.py:22` sets `collect_ignore_glob = ["test_*.py"]` when DOLFINx is missing, so `uv run pytest` silently skips every benchmark.
- Every statement below about a benchmark result therefore comes from **reading the test code** or from numbers the specification or docs report. The CI `FEniCSx tests` job on this documentation-only PR is the evidence that they currently pass.
- I did not confirm that `tests/unit/test_data00_public_repo_guard.py` exercised its `git ls-files` branch in this checkout (it passed).

**Terminology used for test evidence**
- **Unit:** checks input validation, structure or bookkeeping.
- **Analytical verification:** compares against a closed-form or high-precision reference solution.
- **Numerical benchmark:** convergence, self-consistency or cross-solver agreement without a closed form.
- **Regression:** a snapshot of a previous output; this is not verification.
- **Experimental validation:** **none exists anywhere in the repository.** Every material, plate and shoe parameter is labelled synthetic or illustrative.

---

## 1. Executive summary and recommended initial architecture

### 1.1 Findings

1. **The verified mechanics building blocks are mostly reusable, but the assembled shoe model is not.** The current shoe model (`dynamics/fe_backend.py`, `dynamics/fe_backend_petsc.py`) is a generalized-α dynamic solver with viscosity, friction, belt motion and momentum-averaged reactions. There is **no quasi-static solve path in `src/`**.
   - The "quasi-static" shoe benchmarks run the *dynamic* integrator with η = 300 Pa·s over a slow ramp (`tests/benchmarks/test_shoe_fe_model.py::test_quasi_static_compression_matches_snes_vi_reference`, `::test_plate_quasi_static_equilibrium_with_weight`).
   - The only genuinely static coupled solves are test helpers: `tests/benchmarks/shoe_fe_problems.py::static_reference` (foam + exact contact, no plate, no gravity) and `tests/benchmarks/plate_problems.py::nonlinear_cantilever` (foam + corotational beam + exact tie, no contact).
2. **Directly reusable, low-risk pieces:**
   - kinematics (`fe/kinematics.py`, `fe/plane_strain.py`);
   - width integration (`fe/width.py`, `fe/variable_width.py`, `fe/regions.py`);
   - plate section and corotational Euler–Bernoulli beam (`fe/plate_section.py`, `fe/beam.py`);
   - exact rigid-section tie (`fe/beam_solid_coupling.py::RigidSectionTie`);
   - planar wrench algebra (`dynamics/ground_wrench.py`);
   - rigid-point map and mesh container (`dynamics/shoe_interface.py::rigid_point_kinematics`, `::ReferenceMesh`);
   - the whole data layer (`datasets/`, `validation/force_data.py`).
3. **Reusable after adaptation:**
   - The hyperfoam law (`fe/hyperfoam*.py`) is excellent and heavily verified, but it is **hard-wired** into the assembly through `FoamMaterialMap`. There is no hyperelastic interface behind which Neo-Hookean or Mooney–Rivlin could be plugged.
   - The multi-region foam API (`fe/foam_regions*.py`, `fe/foam_ufl.py`) forces every caller to supply viscosity parameters and a velocity field.
   - The exact static contact solver (`contact/exact_normal_ufl.py`) fits the frictionless baseline well. It needs a few hardening fixes (§3.9).
4. **Must be written new:**
   - Geometry import and meshing. **No measured outline import, gmsh, or mesh-quality check exists.** The only mesher is a synthetic structured rectangle, `dynamics/synthetic_shoe.py::slot_mesh`.
   - A quasi-static monolithic solver with load stepping, line search or cut-back, and scale-aware convergence.
   - A pose-only rigid-foot input.
   - End-of-step reaction and wrench extraction.
   - A static energy/work check.
5. **Defer intact (do not delete, do not adapt):**
   - dynamics (generalized-α, impact energy audit);
   - viscosity;
   - friction;
   - moving belt;
   - the distributed PETSc backend;
   - all of `biomechanics/` except the force-data boundary;
   - two-region attachment (spec §39 is *proposed, unapproved*).
6. **Specification conflict.** The specification currently *approves* items the baseline removes:
   - dynamic deformation (D04/D19);
   - state-free viscosity (§19, §25.2);
   - the specific one-term Ogden hyperfoam (§24.2);
   - generalized-α (§29);
   - Coulomb friction (§32);
   - the full-body OpenSim model (§33–38).

   REBASE-02 must supersede these explicitly. Until then, an implementation of the baseline would conflict with approved text (risk R1).

### 1.2 Recommended initial software architecture (proposal; not approved)

The guiding principle is a **static core** that knows nothing about time, mass, velocity, history, OpenSim or 3D. The existing dynamic code stays where it is, frozen, and is not on the import path of the static core.

```
running_contact_validation/
├── geometry/                 NEW  outline import → region/slot-aware mesh → quality report
│     (reuses dynamics/shoe_interface.ReferenceMesh validation; mesher choice = dependency decision)
├── fe/
│   ├── kinematics.py, plane_strain.py      REUSE  F, C, E, J (drop *_rate from the static path)
│   ├── stress.py                           NEW    law-agnostic S↔P↔σ transforms (extracted from hyperfoam.py)
│   ├── hyperelastic.py                     NEW    HyperelasticLaw protocol: W(F) [UFL] + NumPy reference W, P, A
│   ├── materials/hyperfoam*.py             ADAPT  current Ogden/Storakers law as ONE implementation
│   ├── materials/<other candidates>        NEW    candidate laws, added only after the strain energy is selected (not selected here)
│   ├── width.py, variable_width.py, regions.py   REUSE
│   ├── foam_assembly.py                    NEW    Σ_r ∫ b P_r(F):∇v, tangent; region → law map (replaces foam_ufl/FoamRegion on the static path)
│   ├── plate_section.py, beam.py           REUSE  corotational EB (production), linear EB (verification)
│   └── beam_solid_coupling.py              REUSE  RigidSectionTie (exact) ; others → verification
├── contact/
│   ├── plane.py                            NEW    RigidPlane extracted from normal_penalty.py
│   ├── exact_normal_ufl.py                 ADAPT  static frictionless production contact
│   └── normal_penalty*.py                  REUSE  verification baseline (ramp/quadratic only)
├── statics/                                NEW    the quasi-static shoe model
│   ├── foot.py        pose-only rigid foot (r, φ) per load step; Dirichlet map via rigid_point_kinematics
│   ├── system.py      monolithic R(u, q, λ_tie; pose), K; contact as a bound (SNES-VI) or active set
│   ├── solve.py       load stepping, line search / cut-back, scale-aware convergence, failure flags
│   └── report.py      end-of-step reactions → ground_wrench → GRF, moment, COP (thresholded); work/energy check
├── dynamics/ground_wrench.py               REUSE  (or move to statics/ later)
├── datasets/, validation/                  REUSE  unchanged
└── (frozen, off the static import path) dynamics/fe_backend*.py, shoe_component.py, energy_audit.py,
    solvers/, contact/{friction_candidates, ground_motion*, active_set_ufl}, fe/viscosity*, biomechanics/*
```

**Design rules for the static core**
1. The **hyperelastic interface** takes the embedded 3×3 plane-strain `F` (`F33 = 1`) and returns `W` (UFL). Optionally it also returns an explicit `P` and stress increment, for laws such as the hyperfoam divided-difference path that must not be autodifferentiated.
   - Plane strain is then a kinematic convention, not law-specific code.
   - The solver and assembly never import a specific law.
   - The choice of W, its parameters and its volumetric form stay **unresolved**, as #60 requires.
2. The static solver takes **only a pose** `(r, φ)` per load step. Velocities and accelerations do not appear anywhere.
3. Reactions are reported at the **converged end-of-step configuration**: nodal residual reactions times end-of-step positions. Step-averaged forces and mid-step arms are not used.
4. Friction, a dynamic solver or a second foot region will each later be added **on top of** the static system. The static residual should be reusable as the stiffness part of a future dynamic residual.
5. Core tests run without OpenSim. FE tests stay in the pinned container.

---

## 2. Reuse matrix

Legend: **R** = Reuse directly · **RV** = Reuse after verification/adaptation · **D** = Defer · **X** = Retire/redesign. "Verified" means that a cited test checks the stated mathematical property. "(BM)" marks a DOLFINx benchmark that was **not executed here**.

| # | Component | Files / symbols | Rec. | Basis (tests) | Key action |
|---|---|---|---|---|---|
| 1 | Geometry import, outline, meshing | none (only `dynamics/synthetic_shoe.py::slot_mesh`, `dolfinx.mesh.create_rectangle` in tests) | **X** (new) | `test_synthetic_shoe.py` checks tags and mass only | Write a measured-outline → mesh pipeline. Keep `slot_mesh` as a fixture. |
| 2 | Mesh container and validity | `dynamics/shoe_interface.py::ReferenceMesh` | **R** | Signed area, CCW, orphan and index checks in `__post_init__`; covered by `test_shoe_interface.py` | Add quality metrics (minimum angle, aspect ratio). |
| 3 | F, C, E, J | `fe/kinematics.py`, `fe/plane_strain.py` | **R** | `test_kinematics.py` (analytic, about 1e-13); (BM) `test_plane_strain_kinematics.py` | Leave the `*_rate` functions off the static path. |
| 4 | Stress transforms S/P/σ | inside `fe/hyperfoam.py` (`first_piola_kirchhoff_stress`, `cauchy_stress`) | **RV** | `test_frame_indifference_and_isotropy`, `test_simple_shear_analytic` | Extract into a law-agnostic `fe/stress.py`; add UFL σ. |
| 5 | Plane-strain reduction | embedding plus Ogden-internal blocks in `fe/hyperfoam_ufl.py` (`_rest_energy`, `_DividedDifference`, `_embed`) | **X** (as code) / keep convention | `test_plane_strain_uniaxial_analytic`; (BM) `test_newton_uniaxial_plane_strain_lateral_free` | Make plane strain an interface convention (`F33 = 1`); keep the analytic tests as contract tests. |
| 6 | Hyperfoam law (NumPy + UFL) | `fe/hyperfoam.py`, `fe/hyperfoam_ufl.py` | **RV** | Unit: P = ∂W/∂F by FD (about 1e-6), analytic uniaxial/hydrostatic/shear, objectivity, β→0 limit. (BM): A = ∂P/∂F by FD, assembled R/K vs FD of Π | Wrap it as one `HyperelasticLaw` implementation. Add a NumPy tangent check to the CI unit job. |
| 7 | Hyperelastic interface | none | **X** (new) | none | Define the protocol and contract tests. Candidate laws are added only after selection. |
| 8 | Viscosity | `fe/viscosity.py`, `fe/viscosity_ufl.py` | **D** | `test_viscosity.py`; (BM) `test_viscosity.py` | Freeze; remove from the static import path. |
| 9 | Variable width | `fe/width.py`, `fe/variable_width.py`, `fe/regions.py` | **R** | `test_width.py`; (BM) `test_variable_width.py` (exact mass, sampled at quadrature points, applied once) | Add the missing variable-area elastic strip benchmark (spec §16.4). |
| 10 | Multi-region bonded foam | `fe/foam_regions.py`, `fe/foam_regions_ufl.py`, `fe/foam_ufl.py` | **RV** (tagging, diagnostics) / **X** (`FoamRegion`, `foam_ufl`) | (BM) `test_bonded_bilayer_confined_compression_exact`, split-label tests, `test_bonded_bilayer_mesh_convergence` | Replace with a region → law map; drop `u_dot`, η and density from the static path. |
| 11 | Foam assembly adapter | `solvers/foam_system_ufl.py::FoamSystem` | **X** | Indirect only, through FE-08 benchmarks | Dynamic, serial-only (`:107`), SciPy; self-described as a "benchmark adapter". |
| 12 | Plate section | `fe/plate_section.py::PlateSection` | **R** | `test_section_profiles_and_validation`, `test_homogeneous_layer_properties` | Make `mu` optional for the static model (optional). |
| 13 | Corotational EB beam | `fe/beam.py::PlateBeam(..., "corotational_euler_bernoulli")` | **RV** | `test_plate_beam.py`: finite rigid rotation stress-free, elastica vs Mattiasson (abs 2e-4), roll-up circle, f_int and K vs FD (1e-6), uniform-strain patch | Add curved-reference and variable-EI analytic benchmarks. Confirm the "linear elastic" reading (R3). |
| 14 | Other beam formulations | `fe/beam.py` (`linear_euler_bernoulli`, `reissner`, `linear_timoshenko`), `PlateBeam.mass_matrix` | **D** (verification only) | `test_plate_beam.py` | Keep linear EB as a verification aid. Reissner and Timoshenko need the unapproved `GA_s`. |
| 15 | Exact rigid-section tie | `fe/beam_solid_coupling.py::RigidSectionTie(linearized=False)` | **R** | `test_rigid_section_jacobian_and_hessian_match_finite_differences`, `test_exact_tie_satisfied_by_finite_rigid_motion`, `test_interface_force_moment_and_power_balance`; (BM) `test_rigid_section_slot_tie_matches_continuum_plate`, `test_exact_tie_and_finite_rotation_beam_are_objective` | Port a static saddle-point Newton into `src/`. Check end-face geometry. |
| 16 | Linearized tie, `MortarTie`, `solve_linear_coupled` | `fe/beam_solid_coupling.py` | **D** (verification only) | `test_beam_solid_coupling.py` | Spec §28 forbids them in production. |
| 17 | Slot detection | `fe/plate_slot.py::find_slot_tie` | **RV** | `test_find_slot_tie_*` (straight plates only) | Decouple from `dynamics.shoe_interface.ShoeDefinition`; test a curved or kinked midline. |
| 18 | Plate mass | `fe/plate_slot.py::plate_mass_matrix` | **D** | `test_plate_mass_matrix_carries_plate_mass_com_and_is_rotation_invariant` | Not needed quasi-statically. |
| 19 | Internal force and tangent assembly (shoe) | `dynamics/fe_backend.py` (`_build`, `_internal`, `_tangent`, `_tie_parts`, `_stored`) | **RV** (extract) | (BM) `test_shoe_fe_model.py` | Extract the stiffness-only assembly into `statics/system.py`. |
| 20 | Nonlinear dynamic Newton / generalized-α | `ShoeFEBackend.step` / `initialize` (`fe_backend.py:847-1138`), `fe_backend_petsc.py:1201-1527` | **D** | (BM) `test_shoe_fe_model.py`, `test_shoe_fe_petsc.py` | Freeze. Do not carry it into the static solver. |
| 21 | Quasi-static solver, line search, convergence, diagnostics | none in `src/` (static SNES-VI in `exact_normal_ufl.py`; test helpers) | **X** (new) | none | New solver with load stepping, line search or cut-back, and a scale-aware `F_ref`. |
| 22 | Rigid-foot prescription (pose) | `dynamics/shoe_interface.py::rotation`, `::rigid_point_kinematics`; Dirichlet elimination in `fe_backend.py:909,967,1006-1012,1084` | **R** (map) / **RV** (BC code) | `test_rigid_point_kinematics_matches_finite_differences`; (BM) `test_constant_velocity_motion_is_exactly_rigid` | Pose-only input type, exact finite rotation. |
| 23 | Dynamic attachment contract | `AttachmentMotion`, `check_kinematic_consistency`, `ShoeStepResult`, `shoe_component.simulate` | **D** (adapt later) | `test_shoe_interface.py` (with a rigid Hunt–Crossley mock) | Rates are mandatory; outputs require momentum and kinetic energy. |
| 24 | Two-region attachment | `dynamics/foot_sole_attachment.py` | **D** | `test_bio06_foot_sole_attachment.py` | Spec §39 is unapproved; no backend uses it. |
| 25 | Exact frictionless contact (static) | `contact/exact_normal_ufl.py::ExactNormalContact` | **RV** | (BM) `test_homogeneous_compression_exact`, `test_matches_independent_active_set_solver`, `test_penalty_converges_to_exact_solution` | Assert P1; report the x-residual instead of `force=(0.0, Fy)` (`:272`); add a COP load threshold; add curved-heel and rotated-foot tests. |
| 26 | Penalty contact | `contact/normal_penalty.py`, `contact/normal_penalty_ufl.py` | **R** (ramp/quadratic) as a verification baseline | `test_normal_penalty.py`; (BM) `test_homogeneous_compression_balances_known_load`, `test_penalty_convergence_and_conditioning` | Do not use softplus or hyperbolic, which give force at open gaps (probe). |
| 27 | Independent active-set solver | `contact/active_set_ufl.py` | **D** (verification reference) | (BM) `test_matches_independent_active_set_solver` | Keep only as a cross-check. |
| 28 | Inline contact copies | `fe_backend.py:958-1059`, `fe_backend_petsc.py:~1325`, `solvers/implicit_dynamics.py` (bound constraints) | **D** (with dynamics) | (BM) | Do not carry forward; the static core uses #25. |
| 29 | Moving belt / ground motion | `contact/ground_motion.py`, `contact/ground_motion_ufl.py` | **D** | `test_ground_motion.py`; (BM) `test_moving_belt.py` | Static core needs only a stationary `RigidPlane`. |
| 30 | Friction | `contact/friction_candidates.py`; Alart–Curnier blocks in both backends | **D** | `test_friction_candidates.py` (incl. quasi-static bar analytic tests); (BM) `test_shoe_friction.py` | Later: keep Coulomb plus the quasi-static bar tests; decouple from `Scheme`. |
| 31 | GRF / moment / COP | `dynamics/ground_wrench.py` (`nodal_wrench`, `Wrench2D.about`, `traction_wrench`, `center_of_pressure`) | **R** | `test_uniform_and_linear_traction_resultants_are_exact`, `test_moment_transfer_and_action_reaction`, `test_center_of_pressure` | Add a scale-aware COP threshold and an in-support flag (risk R7). |
| 32 | Energy accounting | `dynamics/energy_audit.py` | **D** (impact tools); **X** for a static ledger | `test_energy_audit.py` (dynamic/impact) | Write a static work–energy check with a trapezoidal work rule. |
| 33 | Force/moment balance | `shoe_component.simulate` residuals `r_p`, `r_L` | **RV** | (BM) `test_plate_quasi_static_equilibrium_with_weight`; unit `test_mock_rigid_shoe_agrees_with_six_state_com_model` | Static balance with end-of-step arms. |
| 34 | Mesh convergence | (BM) `test_shoe_fe_model.py::test_mesh_convergence` (dynamic impulse), `test_bonded_bilayer_mesh_convergence`, contact self-convergence | **X** (static study missing) | as listed | Add a static h-convergence study of force, COP and stored energy. |
| 35 | C3D reader and mocap schema | `biomechanics/mocap_adapters.py::read_c3d` (lazy ezc3d), `biomechanics/mocap.py` | **D** (reuse at the experimental stage) | `test_mocap_c3d.py`, `test_mocap_schema.py`, `test_mocap_boundary.py` | Keep the force-channel refusal. |
| 36 | Dataset inventory, LFS retrieval, safeguards | `datasets/*`, `scripts/fetch_dataset.py`, `scripts/ingest_dataset.py`, `validation/force_data.py` | **R** | `test_data00_*`, `test_data01_ssh_remotes.py`, `test_data00_public_repo_guard.py`, `test_prediction_packages_never_import_validation_package` | No change. |
| 37 | Full-body biomechanics | `biomechanics/{osim_kinematics, scaling, marker_scaling, inverse_kinematics, opensim_ik, segment_kinematics, trajectory_fitting, foot_kinematics, foot_projection, foot_registration}.py` | **D** | `test_bio0*` (strong analytic and OpenSim cross-checks) | Freeze. Move `opensim` to an optional extra later (dependency decision). |
| 38 | Scripts | `scripts/fe0*`, `fe1*` (study evidence), `bio*` (deferred), `data*` (reuse) | **D** / archive | none (study generators) | `fe05_*`, `fe07`, `fe11` import test fixtures through `sys.path`. |
| 39 | Spec, AGENTS.md, README | `docs/scientific_specification.md`, `docs/AGENTS.md`, `README.md` | **X** (by REBASE-02, with approval) | n/a | See §9. |
| 40 | CI, Docker, dependency layout | `.github/workflows/tests.yml`, `Dockerfile`, `compose.yaml`, `pyproject.toml` | **R** (CI/Docker) / **RV** (deps) | n/a | Make `opensim` optional (needs approval). |

---

## 3. Component-by-component assessment

### 3.1 Geometry import, outline representation, meshing, mesh quality

- **What exists**
  - **No measured shoe-geometry import of any kind.** There is no gmsh, meshio, STL, STEP, DXF or outline reader in `src/`, `tests/` or `scripts/`. `docs/shoe_fe_model.md:109` says the measured-profile mesh generator is "still to be written". Spec §31 gate 2 says the same.
  - The only measured-data reader is `fe/width.py::PiecewiseLinearWidth.from_csv`. It reads width stations `b(X)`, not the sagittal outline.
  - Mesh sources:
    - `dolfinx.mesh.create_rectangle` in the foam benchmarks (for example `tests/benchmarks/test_hyperfoam.py:315`);
    - `dynamics/synthetic_shoe.py::slot_mesh(shoe, n)` (`:142-184`): a structured alternating-diagonal triangulation of `[0, L]×[0, H]` (illustrative 0.27 m × 0.03 m) with the plate slot removed and grid lines forced onto slot faces and width stations (`SyntheticShoe.__post_init__`, `:109-117`);
    - `tests/unit/cst_solid.py`: a test-only structured mesh with a NumPy CST solid.
- **Quality checks**
  - Only `dynamics/shoe_interface.py::ReferenceMesh.__post_init__` (about `:529-560`) checks anything: signed area > 1e-14·scale (CCW orientation), index validity, no orphan nodes, and disjoint contact and attachment sets.
  - There are **no** minimum-angle, aspect-ratio or Jacobian-distortion metrics.
- **Assumptions and conventions:** `X` is heel→toe and `Y` is up, in metres. The attachment set is all nodes at `Y = H` (`synthetic_shoe.py:177`). The contact set is the nodes at `Y = 0`.
- **Assessment**
  - `ReferenceMesh` is geometry-agnostic, validated, and a good container to keep.
  - The meshing pipeline itself is missing. It interacts with plate slot matching (`find_slot_tie` needs slot-face nodes at matching stations) and with region interfaces (`tag_cells` assumes conforming meshes; see §3.6).
  - **Choosing a mesher (for example gmsh) is a dependency decision** that needs approval under `CLAUDE.md` §3–4.
- **Recommendation:**
  - **Retire/redesign (new work).** Keep `slot_mesh` and `create_rectangle` as benchmark fixtures only.

### 3.2 2D continuum kinematics and element formulation

- **Files:** `fe/kinematics.py` (NumPy) and its UFL twin `fe/plane_strain.py`.
  - Functions: `plane_strain_deformation_gradient(grad_u)`, `right_cauchy_green`, `green_lagrange_strain`, `jacobian`, plus `*_rate` functions used only by viscosity.
- **Math**
  - Total Lagrangian: `F = [[1+u_x,X, u_x,Y, 0], [u_y,X, 1+u_y,Y, 0], [0, 0, 1]]` (`kinematics.py:66-71`, `plane_strain.py:46-52`).
  - `C = FᵀF`, `E = (C−I)/2`, `J = det F`.
- **Element formulation**
  - Lagrange P1/P2 triangles through DOLFINx function spaces. The production backend builds its spaces in `dynamics/fe_backend.py::_build`.
  - The element degree is chosen by the caller. Exact contact assumes P1 (§3.9), and the slot-tie benchmark reports results with P2 foam (spec §28).
- **Tests**
  - `tests/unit/test_kinematics.py` (analytic: zero deformation, uniform extension, simple shear, rigid rotation strain-free, superposed rotation).
  - (BM) `tests/benchmarks/test_plane_strain_kinematics.py`: affine fields exact; a nonhomogeneous P2 field matches the NumPy twin at quadrature points.
- **Gap:** no `J > 0` check in the kinematics layer. It exists only as `hyperfoam_ufl.check_admissible_deformation`, which is law-independent and should move down a layer.
- **Recommendation:** **Reuse directly.**

### 3.3 Stress measures and transformations

- **What exists:** law-specific functions only.
  - `fe/hyperfoam.py`: `second_piola_kirchhoff_stress` (`S = (2μ/α)[C^((α−2)/2) − J^(−αβ) C⁻¹]`, `:268-283`), `first_piola_kirchhoff_stress` (`P = F S`, `:286-293`) and `cauchy_stress` (`σ = P Fᵀ / J`, `:296-301`).
  - UFL: only `P` and `A = ∂P/∂F` (`hyperfoam_ufl.first_piola_kirchhoff_stress` `:262`, `material_tangent` `:303`, `stress_increment` `:276`).
- **Missing:** generic push-forward and pull-back helpers, Kirchhoff stress, spatial tangent, and UFL Cauchy stress (needed for stress post-processing).
- **Tests:** `test_frame_indifference_and_isotropy` (`P(QF) = Q P(F)`, `σ(QF) = Q σ Qᵀ`, about 1e-9·μ), `test_simple_shear_analytic` and `test_cauchy_stress_symmetric`, all in `tests/unit/test_hyperfoam.py`.
- **Recommendation:**
  - **Reuse after adaptation.** Extract the transformations into a law-agnostic module.

### 3.4 Hyperelastic material laws and consistent tangents

- **Files**
  - `fe/hyperfoam.py` (NumPy reference): `HyperfoamParameters(mu, alpha, beta)` with μ > 0, α ≠ 0, β > −1/3; `FoamMaterialMap`; `strain_energy_density`; the stresses above.
  - `fe/hyperfoam_ufl.py` (UFL + DOLFINx): `strain_energy_density`, `first_piola_kirchhoff_stress`, `stress_increment`, `material_tangent`, `stored_energy`, `internal_virtual_work`, `tangent_form`, `check_admissible_deformation`, `check_finite_response`.
- **Math (spec §24.2):**
  - `W = (2μ/α²)[λ₁^α + λ₂^α + λ₃^α − 3 + (J^(−αβ) − 1)/β]` over the full principal stretches.
  - The UFL default `method="divided_difference"` evaluates the in-plane symmetric stretch sum with Kahan-style divided differences, explicit stress and explicit tangent (`_DividedDifference`, `:365-433`). On this path **W must not be autodifferentiated** (`:465-468`).
  - `method="series"` uses an even series plus autodiff.
  - Probe: `α = 2, β = 0` reduces to `μ/2(I₁−3) − μ ln J`, a compressible Neo-Hookean with ν₀ = 0. A general Neo-Hookean (ν₀ ≠ 0) or Mooney–Rivlin law is **not** reachable with this one-term law.
- **Tests**
  - Unit (CI, NumPy), in `tests/unit/test_hyperfoam.py` and `test_hyperfoam_divided_difference.py`:
    - `test_stress_matches_finite_difference_of_energy` and `test_random_states_energy_stress_consistency` (P vs central FD of W, h = 1e-6, about 1e-6 relative);
    - analytic uniaxial, hydrostatic and simple-shear cases;
    - small-strain limit, β→0 continuity, objectivity, inadmissible-state rejection;
    - divided-difference coefficients vs an 80-digit reference.
  - (BM), not run here:
    - `test_ufl_tangent_matches_fd_of_stress` (A vs FD of P, `1e-6·max(|A|, μ)`, major symmetry 1e-10);
    - `test_residual_energy_and_stress_forms_agree_and_match_fd` (assembled R vs FD of Π at 1e-7; K·w vs FD of R at 1e-6);
    - repeated-stretch robustness (`test_hyperfoam_repeated_stretch.py`);
    - `test_strong_ellipticity_over_documented_range`, which covers only the synthetic `foam_a` parameter set.
- **Verification gap:** **no elastic tangent is checked in the CI unit job.** Tangent consistency is verified only in the DOLFINx job.
- **Coupling**
  - The law is cleanly separate from viscosity: no rate terms appear in either hyperfoam module.
  - It is **not behind an interface**:
    - `FoamMaterialMap` type-checks `HyperfoamParameters` (`hyperfoam.py:189-192`);
    - the assembly forms call the module's Ogden functions directly (`hyperfoam_ufl.py:470-529`);
    - the parameters are compiled into the forms as Python floats (`:108-109`).
- **Documentation drift:** `README.md:86` says that P and the tangent come from UFL automatic differentiation of Π. Per the module's own docstring (`hyperfoam_ufl.py:460-468`), that is true only for `method="series"`, not for the default.
- **Recommendation**
  - **Reuse after adaptation**, as *one* implementation behind a new `HyperelasticLaw` interface.
  - Add an interface-level contract test that every candidate W must pass:
    - `W(I) = 0`, `P(I) = 0`;
    - `P = ∂W/∂F` (FD), `A = ∂P/∂F` (FD), with a NumPy variant that runs in the unit job;
    - objectivity and isotropy;
    - small-strain moduli;
    - the plane-strain uniaxial and `P33` analytic cases.
  - Choosing which candidate laws to implement, and their parameters, stays unresolved.

### 3.5 Variable-width integration

- **Files**
  - `fe/width.py`: `WidthProfile`, `ConstantWidth`, `LinearWidth`, `PiecewiseLinearWidth(X, b).from_csv`, `check_width_values`. No extrapolation.
  - `fe/variable_width.py`: `WidthField` samples `b` at reference quadrature points into a quadrature-element function; also `width_measure`, `assemble_total`.
  - `fe/regions.py::region_measures`: checks collectively that every cell is tagged.
- **Math:** `G = ∫_Ω₀ b(X_q) g dA`, with the width applied exactly once (spec §16.2).
- **Tests**
  - `tests/unit/test_width.py` (14 tests).
  - (BM) `tests/benchmarks/test_variable_width.py`: exact mass for constant, linear and quadratic `b`; `test_width_is_sampled_at_quadrature_points_not_interpolated`; `test_doubling_width_doubles_mass_and_is_applied_once`; unaligned-mesh convergence.
- **Gap:** no foam-side stiffness benchmark with variable area, such as a strip with `δ = ∫F/(E·b(X)·t) dX` (spec §16.4 gate). The width tests are mostly mass integrals.
- **Recommendation:**
  - **Reuse directly.** Add the variable-area elastic strip benchmark through the new interface in its small-strain limit.

### 3.6 Multi-region bonded foam

- **Files**
  - `fe/foam_regions.py::FoamRegion(density, elastic: HyperfoamParameters, viscous: ViscosityParameters, ...)`: both types are hard type-checked (`:199-206`).
  - `fe/foam_regions_ufl.py`: `tag_cells`, `check_conforming_space`, `internal_virtual_work(u, u_dot, v, ...)`, `tangent_form(..., rate_factor)`, mass forms, interface diagnostics.
  - `fe/foam_ufl.py`: `P = ∂W/∂F + F S_visc`; `check_region_keys` forces identical region sets for elastic and viscous maps (`:61`).
- **Math:** perfect bonding comes from a single H¹-conforming space with shared interface DOFs and no interface term (spec §24.1). This is sound and law-independent.
- **Tests (BM):**
  - `test_bonded_bilayer_confined_compression_exact` (closed form via `brentq`, about 1e-10);
  - split-label invariance (`test_split_label_forms_reproduce_one_region`, `test_split_label_solution_reproduces_one_region`);
  - `test_region_parameters_applied_on_correct_subdomains`;
  - `test_bonded_bilayer_mesh_convergence`.

  These tests are quasi-static, but they pass a zero `u_dot` through the viscous forms.
- **Recommendation**
  - **Reuse after adaptation:** `tag_cells`, `check_conforming_space`, the interface diagnostics, and the bilayer and split-label benchmarks.
  - **Retire/redesign:** `FoamRegion` and `foam_ufl.py` on the static path, replaced by a region → `HyperelasticLaw` map. Density stays optional, for gravity only.

### 3.7 Linear elastic plate mechanics

- **Files**
  - `fe/plate_section.py::PlateSection(EA, EI, mu, GA_s=None, j=None, source)`: whole-plate properties as functions of the reference arc length `S`, never multiplied by the foam width (spec §16.3, §17.3). `mu` is mandatory.
  - `fe/beam.py::PlateBeam(nodes, section, formulation)`.
- **Production formulation:** `corotational_euler_bernoulli` (`_corotational`, `:268-301`), a Crisfield element-independent corotational element.
  - Axial stretch: `u_l = (l² − L²)/(l + L)`.
  - Local rotations: `θ_i − wrap(β − β0)`.
  - Linear local energy: `½k_a u_l² + ½θ_lᵀ K_b θ_l`, with cubic Hermite bending integrated by 3-point Gauss (`:159-171`).
  - Consistent tangent with geometric terms (`:296-301`).
  - DOFs are node-major `(u_x, u_y, θ)`, θ CCW. Reference curvature comes from the polyline element orientations.
- **Interpretation for the baseline:** this is a **linear elastic constitutive law with finite-rotation kinematics.** Spec §28 *requires* finite rotation and forbids small-rotation beams in production. `linear_euler_bernoulli` (= `K_corot(0)`, `:150-151`) is also available. Whether "linear elastic carbon plate" in #60 means this, or a small-rotation linear beam, must be confirmed (risk R3).
- **Tests (CI unit job, NumPy; `tests/unit/test_plate_beam.py`)**
  - Axial exact; variable EA converges at order ≥ 1.9.
  - EB cantilever and uniform load exact at nodes. These cover the *linear* EB only, which equals `K_corot(0)`.
  - `test_exactly_three_rigid_modes`; `test_finite_rigid_rotation_is_stress_free` (to 2.5π).
  - `test_end_moment_rolls_cantilever_into_circle` (≥ 1.8 order); `test_elastica_tip_load_matches_mattiasson` (abs 2e-4).
  - `test_internal_force_and_tangent_match_finite_differences` (1e-6, straight and arc references).
  - Probe: a mass-free static Newton solve of the corotational cantilever converges (v/L = −0.571 at PL²/EI = 2.645).
- **Gaps:** no analytic test of a **curved reference beam** (arc geometry appears only in the rigid-mode and FD tests); no variable-EI bending analytic check; no polyline-vs-smooth-curvature convergence check.
- **Mass and stiffness are separate:** `PlateBeam.mass_matrix` and `plate_slot.plate_mass_matrix` are two different masses (Hermite, not rotation-invariant, vs linear, invariant; they agree in total to within about 9e-5 entry-wise per probe). Stiffness never touches either.
- **Recommendations**
  - `PlateSection`: **Reuse directly.**
  - Corotational EB: **Reuse after verification.**
  - The other formulations and both mass matrices: **Defer** (verification-only).

### 3.8 Plate/foam coupling

- **File:** `fe/beam_solid_coupling.py::RigidSectionTie(..., linearized=False)` (`:202-261`).
- **Constraint:** `g_s = u_s − u_i − (R(θ_i) − I) d_s`, enforced with **Lagrange multipliers**.
  - `G_s` is a constant selection matrix; `G_b(θ)` depends on θ.
  - The Hessian has θθ terms only.
  - Interface forces: `f_p→s = −G_sᵀλ`, `f_s→p = −G_bᵀλ`.
  - It is state-free: no mass, velocity or time.
- **Tests**
  - Unit (CI): `test_rigid_section_jacobian_and_hessian_match_finite_differences` (1e-8/1e-7 at θ ≈ 0.8), `test_exact_tie_satisfied_by_finite_rigid_motion` (1e-15), `test_bonded_assembly_has_exactly_three_rigid_modes`, `test_interface_force_moment_and_power_balance` (1e-10 to 1e-12), `test_whole_plate_properties_not_scaled_by_foam_width`.
  - **Every *solved* unit problem uses linear beams with the linearized tie.** The exact tie is checked only through FD and rigid motion in the unit job.
  - (BM): `test_rigid_section_slot_tie_matches_continuum_plate` (< 1 %; the spec reports 0.1–0.4 % with P2 foam), `test_exact_tie_and_finite_rotation_beam_are_objective` (0.5 and 1 rad, 1e-10), `test_nonlinear_energy_balance_and_interface_balance` (1e-5), `test_plate_fully_bonded_no_opening_or_slip`. These are the only coupled *nonlinear quasi-static* solves. Their Newton driver lives in test code (`plate_problems.py::nonlinear_cantilever`).
- **Slot detection:** `fe/plate_slot.py::find_slot_tie`.
  - It projects nodes onto the midline and selects slave nodes at |offset| = h/2 plus end faces. It rejects foam inside the plate volume.
  - It is tested only with **straight** plates (`test_find_slot_tie_on_an_inclined_polyline_plate` uses a rotated two-point midline).
  - `_check_matching` skips end nodes (`beam_solid_coupling.py:195`).
  - **Layering inversion:** it imports `dynamics.shoe_interface.ShoeDefinition` (`plate_slot.py:32`).
  - The benchmarks route the quasi-static foam through the viscous API (`ViscosityParameters(0.0)` plus `u_dot`, `plate_problems.py:653-685`).
- **Recommendations**
  - `RigidSectionTie` (exact) and `interface_wrench`: **Reuse directly.**
  - `find_slot_tie`: **Reuse after adaptation** (decouple; curved or kinked midline test).
  - Linearized tie, `MortarTie`, `solve_linear_coupled`: **Defer** as verification aids. Spec §28 forbids the linearized tie in production.

### 3.9 Internal force and tangent assembly

- **Shoe-level assembly** lives inside `dynamics/fe_backend.py`: `_build`, `_internal(z, v)`, `_tangent(z, v, c_u, c_v)`, `_tie_parts`, `_stored`.
  - Static residual: `_internal(z, 0) − f_grav`.
  - Static tangent: `_tangent(z, ·, 1, 0)`.
  - Mass enters only additively as `c_m M` (`:946`).
  - Viscosity enters only through `v` and η (`fe/foam_regions_ufl.py:153-193`).

  The parts are separable in principle, but they sit interleaved in one roughly 290-line `step` method (predictor, `f_ref`, momentum averaging, initial acceleration), and that method is **duplicated** in `fe_backend_petsc.py`. About 46 % of the serial backend's non-blank lines appear verbatim in the PETSc file. `test_one_rank_petsc_matches_serial` exists to police drift between the two.
- **`solvers/foam_system_ufl.py::FoamSystem`** is a dynamic `SemiDiscreteSystem` adapter (mass, rate factor, SciPy CSR). It is serial-only (`:107`) and self-described as "Benchmark adapter, not a production solver" (`:18-21`).
- **Recommendations**
  - Extract the stiffness-only assembly into a new `statics/system.py` (**Reuse after verification**).
  - **Retire** `FoamSystem` from the static path.
  - Keep the backends frozen.

### 3.10 Nonlinear quasi-static solver, line search, convergence criteria, diagnostics

- **Existing solvers**
  1. **Production (dynamic):** a hand-rolled monolithic Newton with a primal-dual active set inside generalized-α (`_PRODUCTION_SCHEME = Scheme.generalized_alpha(0.8)`, `fe_backend.py:248`).
     - **No line search** in either backend; full Newton steps.
     - Convergence requires all of: `it > 1`; unchanged active and stick/slip sets; primal and dual feasibility; `max|R_free·row_scale| ≤ rtol·F_ref + atol_used`; tie residual; increment.
     - Defaults: `rtol = 1e-10`, `atol = 1e-12`, `utol = 1e-12`, `max_iter = 30` (`FEBackendSettings`, `:252-312`).
     - Rotation rows are scaled by `L_ref`.
  2. **Static frictionless contact:** `contact/exact_normal_ufl.py` uses PETSc `SNESVINEWTONRSLS`. `snes_atol = 1e-10 N` is absolute, not scaled to the problem.
  3. **FE-08 prototype:** `solvers/implicit_dynamics.py::integrate` has an Armijo backtracking line search on `‖R‖₂` (`:540-558`), but only without bounds.
- **Scale-awareness defect for quasi-static reuse**
  - `F_ref = max(|M a0|, |M v0|/dt, |f(z0, v0)|, |f_grav|, 1e-300)` (`fe_backend.py:894-900`) is built mostly from inertia terms.
  - In a mass-free static solve that starts from the stress-free state with zero gravity, `F_ref` falls to `1e-300`, and the relative test collapses to the round-off floor `atol_used`.
  - A static solver needs a load-based or reaction-based force reference.
- **Failure handling is good:** non-convergence returns `converged=False` with a message and the state is not advanced. `shoe_component.simulate` records `RunStatus(failed_step=…)` (`shoe_component.py:556-571`).

  Missing: per-iteration residual history, load-step cut-back, and a line-search fallback.
- **Recommendation**
  - **Retire/redesign (new).** Build a quasi-static solver with load stepping, a line search or cut-back, scale-aware tolerances and an iteration history.
  - The static contact bound can reuse SNES-VI (`exact_normal_ufl.py`), or a new active-set step may be built after the PDAS logic in the backend.
  - Which of those two methods becomes the production contact algorithm is an engineering choice within spec §26, which approves exact contact, the SNES-VI implementation and the PDAS cross-check. Line-search and load-step tolerances fall under the spec's "contact smoothing/penalty tolerances" and solver tolerances, which are **not authorized for autonomous selection** (`docs/AGENTS.md` "Decisions that are NOT yet authorized"). They must be proposed and approved.

### 3.11 Boundary conditions and rigid-foot prescription

- **Rigid map:** `dynamics/shoe_interface.py::rigid_point_kinematics` (`:195-230`) computes `x_k = r + R(φ)(X_k − X_O)` with true cos and sin, i.e. **exact finite rotation**, as spec §30 requires. Unit test: `test_rigid_point_kinematics_matches_finite_differences`.
- **Imposition:** **exact Dirichlet elimination** of the attachment DOFs, with no multipliers or penalty.
  - The DOFs are set in the predictor (`fe_backend.py:909`), moved into the fixed set (`:967`), and their increments are moved to the RHS (`:1006-1012`).
  - The reaction is the residual at those rows (`:1084-1085`).
  - PETSc uses symmetric row replacement (`fe_backend_petsc.py:42-48`).
  - Only the plate tie uses multipliers.
- **Attachment boundary:** `ReferenceMesh.attachment_nodes`. In the synthetic shoe this is the whole flat top surface (`synthetic_shoe.py:177`).
- **Sign conventions (spec §30)**
  - The attachment force is foot-on-shoe; the ground force is ground-on-shoe.
  - `shoe_on_foot_force = −attachment_force`.
  - Moments are about the lab origin, the attachment origin, or an optional point.
- **Dynamic-only features to drop for the baseline**
  - `AttachmentMotion` (`:233-396`) *requires* velocity and angular velocity.
  - `check_kinematic_consistency` (`:398`) rejects poses whose rates do not integrate, and `simulate` always calls it (`shoe_component.py:449`).
  - Reactions are generalized-α momentum averages (`fe_backend.py:1103-1110`).
  - Moment arms use mid-step positions (`shoe_component.py:574`). For load stepping this mis-states the moment by O(Δx·F), so a static model must use end-of-step forces and end-of-step arms.
- **Two-region attachment:** `dynamics/foot_sole_attachment.py` is pure NumPy, is **consumed by no backend** (docstring `:6-9`; `TwoRegionAttachmentMotion` "Not consumed by any backend yet", `:369-383`), and belongs to spec §39, which is **proposed, not approved**. It is fully separable from the single-body path.
- **Recommendations**
  - Rigid map and Dirichlet strategy: **Reuse.**
  - Write a new pose-only input type.
  - **Defer** `AttachmentMotion`, `check_kinematic_consistency` and the two-region attachment.

### 3.12 Unilateral normal contact and contact reaction extraction

- **`contact/exact_normal_ufl.py::ExactNormalContact(R, J, u, contact_facets, bcs, plane, petsc_options, gap_tol)`**
  - Formulation: a nodal bound `u_y,k ≥ y_p − Y_k` from reference coordinates (`:181`), solved as a variational inequality with `SNESVINEWTONRSLS`. For a level plane, the reference-coordinate bound equals the current gap.
  - Reactions: `λ_k = (R_int − R_ext)` at the contact y-DOFs (`:206-208`). This is the **consistent discrete reaction**, so force balance against it is close to tautological.
  - Restrictions and defects:
    - Only `normal == (0, 1)` is accepted (`:137`).
    - P1 is required for no penetration anywhere, but this is not enforced.
    - `diagnostics()` hard-codes `force=(0.0, Fy)` (`:272`), so the contact-node x-residual is never reported or checked.
    - `F_scale` is clamped to 1e-300 at zero load (`:265`).
  - It has no velocity, time or belt dependence, so it **matches the frictionless quasi-static baseline**.
  - (BM) tests:
    - `test_homogeneous_compression_exact` (zero penetration, displacement 1e-10, force 1e-12, nodal pressure 1e-9);
    - `test_eccentric_load_complementarity_and_balance`;
    - `test_matches_independent_active_set_solver` (1e-9);
    - `test_penalty_converges_to_exact_solution` (O(1/k_n));
    - `test_mesh_convergence` (self-convergence only).
- **Penalty contact:** `contact/normal_penalty.py` (NumPy) and `contact/normal_penalty_ufl.py`.
  - `p_n = k_n s(−g_n)` on the current gap `(x − point)·n`, as nominal pressure per reference area times the width `b_c`.
  - It has a potential, so the tangent is symmetric positive semi-definite.
  - Probe: the softplus and hyperbolic regularizations give **2.49 kPa at a 1 mm open gap** (hyperbolic, `k_n = 1e9`, `eps = 1e-4`), so only ramp and quadratic are suitable.
  - The UFL diagnostic `tensile_integral` is identically zero by construction and cannot detect anything. The real non-tensile check is the nodal-force check in (BM) `test_normal_traction_never_tensile`.
  - Spec §26 retains penalty as a verification baseline.
- **Active set:** `contact/active_set_ufl.py` is a serial PDAS used only as an independent cross-check.
- **Five Signorini implementations exist:** `exact_normal_ufl.py`, `active_set_ufl.py`, `solvers/implicit_dynamics.py` (bounds), `fe_backend.py:958-1059` (inline) and `fe_backend_petsc.py` (replicated). **The production shoe backend does not use `ExactNormalContact`.**
- **Missing verification across all contact code**
  - No curved-indenter or Hertz/Johnson line-contact comparison; every geometry is a flat block.
  - No contact test driven by a rotated and translated rigid foot.
  - Mesh convergence is self-convergence only, with no reference solution.
- **Recommendations**
  - `ExactNormalContact`: **Reuse after verification.**
  - Penalty (ramp and quadratic): **Reuse** as a verification baseline.
  - Active set: **Defer** as a verification reference.
  - Inline copies: **Defer** with dynamics.
  - Spec §6 still says "Hunt–Crossley-type" contact, but §25.3/§26 supersede it. REBASE-02 should clean this up.

### 3.13 Ground reaction force, moment and COP

- **File:** `dynamics/ground_wrench.py` (NumPy).
  - Functions: `cross2`, `Wrench2D(force, moment, point).about(Q)` (`M_Q = M_P + (P − Q) × F`), `nodal_wrench(positions, forces, point)`, `traction_wrench(...)` (Gauss quadrature on the deformed boundary) and `center_of_pressure(wrench, surface_point, normal, min_normal_force=0.0)`.
  - COP: `p + s t` with `s = M_p/(t × F)`. This is valid on tilted ground, and it returns NaN unless `F·n > min_normal_force`.
- **Tests (CI unit):** `test_uniform_and_linear_traction_resultants_are_exact` (1e-13), `test_consistent_nodal_loads_reproduce_traction_resultant_on_deformed_boundary`, `test_moment_transfer_and_action_reaction`, `test_center_of_pressure` (tilted plane and unloaded case).
- **Defect:**
  - `min_normal_force` defaults to 0, and `shoe_component.py:594` calls `center_of_pressure` with that default.
  - Probe: round-off nodal forces (+1e-12, −0.999e-12) give a COP at x ≈ −300 m.
  - One tensile node gives a COP outside the contact support, and nothing flags it.
  - Touchdown and toe-off COPs are therefore unprotected.
- **Recommendation**
  - **Reuse directly.** Add a scale-aware load threshold and an in-support/tensile flag at the call site in the static reporter.
  - The existing `ExactNormalContact.diagnostics` COP and the UFL penalty COP duplicate this logic. Use one source.

### 3.14 Energy accounting, force/moment balance and mesh convergence

- **Energy:** `dynamics/energy_audit.py::energy_ledger` (`:196-271`).
  - Terms: ΔK, ΔV, `W_attach`, `W_grav`, `W_ground`, `W_drive`, ΔE_c, `W_visc`, `D_c`, `L_c`, and `D_alg` as the residual.
  - Also contains impact tools (`impact_compliance`, `inelastic_impact_loss`, `event_driven_signorini`, `:389`) and per-step backend diagnostics (`fe_backend.py:618-660`). The PETSc backend computes none of the per-step diagnostics.
  - For a static model, the meaningful identity is `W_attach + W_grav = ΔV + L_c`, with `L_c → 0` for frictionless contact except at contact transitions.
  - Work is integrated as `Σ f̄·Δx` with one step-averaged force per interval (`shoe_component.py:651-653`). With end-of-step static forces this becomes a first-order rectangle rule, so a trapezoidal rule is needed.
  - The ledger has **never been tested on a quasi-static path**.
- **Force/moment balance:** `simulate` computes `r_p` and `r_L` (`shoe_component.py:612-620`). In a hold with p = L = 0 they reduce to static balance.
  - Tested in (BM) `test_plate_quasi_static_equilibrium_with_weight` (1e-5·|F|) and with a rigid mock in the unit test `test_mock_rigid_shoe_agrees_with_six_state_com_model`.
  - The FE-04 bilayer benchmark has `test_bonded_bilayer_quasistatic_energy_balance`.
- **Mesh convergence**
  - (BM) `test_shoe_fe_model.py::test_mesh_convergence` uses the *dynamic* heel-strike impulse (n = 1, 2, 4; `e2 < 0.75 e1`).
  - Foam-only: `test_bonded_bilayer_mesh_convergence`.
  - Contact: self-convergence ratios.
  - **No static shoe-level h-convergence of force, COP or stored energy exists.**
- **Recommendation**
  - **Retire/redesign** a static work–energy and balance check (new, small).
  - **Defer** the impact-energy tooling untouched.

### 3.15 C3D reader, dataset inventory, private Git LFS retrieval, experimental-data safeguards

- **C3D:** `biomechanics/mocap_adapters.py::read_c3d` (ezc3d imported lazily, `:360`) routes point and analog type groups as spec §34 requires.
  - `marker_trial_from_export` never touches analog channels.
  - `biomechanics/mocap.py` provides the versioned schema, exact unit conversion, and `looks_like_force_channel` / `ProhibitedChannelError`.
  - Tests: `test_mocap_c3d.py`, `test_mocap_schema.py`, `test_mocap_boundary.py`.
- **Datasets:** `datasets/manifest.py`, `datasets/lfs.py`, `datasets/fetch.py` (pointer-only clone, `git lfs fetch --include` of exact paths, SHA-256 and size verification, read-only cache, access log), `datasets/inventory.py`, `datasets/ingest.py` (refuses public remotes) and `datasets/cli.py`.
  - Tests: `test_data00_*` and `test_data01_ssh_remotes.py`.
  - Policy: `docs/data_handling.md`.
- **Safeguards**
  - `validation/force_data.py::ValidationForceRecord.read(label, purpose=...)`.
  - AST guard `test_mocap_boundary.py::test_prediction_packages_never_import_validation_package` covers `biomechanics`, `contact`, `dynamics`, `fe` and `solvers`.
  - `dynamics/shoe_interface.py:124` `PROHIBITED_INPUT_TOKENS`.
  - `test_data00_public_repo_guard.py`.
- **Assessment:** the data layer is independent of physics, OpenSim and time integration.
- **Recommendation:**
  - **Reuse directly.**
  - Extend the AST guard to the new `statics/` and `geometry/` packages when they are created.

---

## 4. Test coverage and missing verification

### 4.1 What existing tests establish

| Area | Analytical verification | Numerical benchmark | Unit-only | Where it runs |
|---|---|---|---|---|
| Kinematics | yes (affine, rotation) | P2 vs NumPy (BM) | – | unit + BM |
| Hyperfoam stress | yes (uniaxial, hydrostatic, shear; FD of W) | – | – | unit |
| Hyperfoam tangent | FD of P | assembled K vs FD of R | – | **BM only** |
| Plane strain | uniaxial `P33` closed form; SNES lateral-free BVP (BM) | – | – | unit + BM |
| Variable width | exact mass (BM) | unaligned convergence (BM) | profile I/O | unit + BM |
| Bonded regions | bilayer closed form (BM) | mesh convergence (BM) | key validation | BM |
| Beam (corotational) | elastica, roll-up circle, cantilever (linear) | FD tangent, patch | – | unit |
| Exact tie | FD Jacobian/Hessian, rigid-motion admissibility | continuum-plate reference (BM, < 1 %) | – | unit + BM |
| Exact contact | homogeneous compression (BM) | vs active set, penalty limit (BM) | – | BM |
| Penalty contact | homogeneous compression plus analytic sink (BM) | O(1/k) convergence (BM) | law properties | unit + BM |
| Wrench / COP | polynomial traction resultants | – | COP cases | unit |
| Shoe assembly | rigid motion stays rigid (BM) | static vs SNES-VI (BM, `rel 1e-5`); dynamic dt/h convergence | – | BM |
| Energy | Delassus, e = 0 loss | FE ledger closure (BM, dynamic) | – | unit + BM |
| Data / safeguards | – | – | extensive | unit |
| Biomechanics | strong (IK recovery, FK vs OpenSim, spline rates) | – | – | unit |

Two notes on the shoe-level tests:
- `test_quasi_static_compression_matches_snes_vi_reference` compares against `static_reference`, which shares the foam UFL forms. It is therefore solver-independent but **not constitutive-independent**.
- `test_documented_demo_reproduces_reference` is a **regression snapshot**, not verification.

### 4.2 Verification evidence missing for the baseline

Ordered by impact on the baseline:

1. **A quasi-static shoe solve of any kind in `src/`**, and with it every static shoe-level test: static balance with end-of-step arms, static h-convergence of GRF, COP and stored energy, and load-step independence.
2. **A pluggable hyperelastic contract test**, plus the NumPy tangent check in the CI unit job. Today no elastic tangent is checked in CI unit tests.
3. **Coupled static foam + corotational beam + exact tie + exact contact + gravity** against an independent reference. `static_reference` excludes the plate and gravity. `nonlinear_cantilever` excludes contact.
4. **Curved geometry:** a curved-reference beam analytic check, a kinked or curved slot tie, and a curved heel vs a Hertz/Johnson line-contact reference in the small-strain limit.
5. **A rigid-foot pose with large φ in static mode**, including a stress-free rigid pose at large φ and contact under a rotated foot.
6. **A variable-area elastic strip** (spec §16.4 gate).
7. **COP robustness** at near-zero load and with tensile nodes.
8. **A static work–energy identity** with trapezoidal work.
9. **Geometry and mesh quality** for the measured outline (no code exists yet).
10. **Benchmark execution:** none of the DOLFINx benchmarks were run during this audit. CI is the only execution evidence.

---

## 5. Dependency map

Dependencies are on the import path at module level unless marked "lazy". Legend: ✔ independent; ✘ depends.

| Module (group) | OpenSim | Time integration / velocities | Viscous state | Articulated / two-region foot | 3D kinematics | DOLFINx |
|---|---|---|---|---|---|---|
| `fe/kinematics.py`, `fe/width.py`, `fe/plate_section.py`, `fe/beam.py`, `fe/hyperfoam.py` | ✔ | ✔ (mass methods exist but are optional) | ✔ | ✔ | ✔ | ✔ (NumPy) |
| `fe/plane_strain.py`, `fe/hyperfoam_ufl.py`, `fe/variable_width.py`, `fe/regions.py` | ✔ | ✔ (`*_rate` helpers only in plane_strain) | ✔ | ✔ | ✔ | ✘ |
| `fe/beam_solid_coupling.py` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ (NumPy/SciPy) |
| `fe/plate_slot.py` | ✔ | ✘ via `dynamics.shoe_interface` import (layering) | ✔ | ✔ | ✔ | ✔ |
| `fe/foam_regions*.py`, `fe/foam_ufl.py` | ✔ | **✘** (`u_dot`, `rate_factor`, mass forms) | **✘** (`ViscosityParameters` mandatory) | ✔ | ✔ | ✘ |
| `fe/viscosity*.py` | ✔ | ✘ | ✘ | ✔ | ✔ | ✘ (UFL twin) |
| `contact/normal_penalty.py`, `contact/exact_normal_ufl.py` | ✔ | ✔ | ✔ | ✔ | ✔ | NumPy / ✘ |
| `contact/ground_motion*.py` | ✔ | ✘ (velocities, belt) | ✔ | ✔ | ✔ | NumPy / ✘ |
| `contact/friction_candidates.py` | ✔ | **✘** (imports `solvers.implicit_dynamics.Scheme`, `:134`) | ✔ | ✔ | ✔ | ✔ |
| `dynamics/ground_wrench.py` | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| `dynamics/shoe_interface.py` | ✔ | ✘ (`AttachmentMotion` rates; imports `GroundMotion`, `FrictionLaw`, `:71-73`) | ✘ (`FoamRegionMap`) | ✔ | ✔ | ✔ |
| `dynamics/fe_backend*.py`, `shoe_component.py`, `energy_audit.py` | ✔ | **✘** | **✘** | ✔ | ✔ | ✘ |
| `dynamics/foot_sole_attachment.py` | ✔ | ✘ (rates) | ✔ | **✘** | ✔ | ✔ |
| `solvers/*` | ✔ | **✘** | ✘ (FoamSystem) | ✔ | ✔ | mixed |
| `biomechanics/opensim_ik.py` | **✘** (`import opensim`, `:30`; module reached lazily from `inverse_kinematics.py:552`) | – | – | – | ✘ | ✔ |
| `biomechanics/{osim_kinematics, scaling, marker_scaling, inverse_kinematics, segment_kinematics}.py` | ✔ at import (XML parsing); cross-check tests need OpenSim | ✘ (segment kinematics) | ✔ | – | **✘** | ✔ |
| `biomechanics/foot_{kinematics, projection, registration}.py` | ✔ | ✘ | ✔ | **✘** (MTP, Procrustes) | **✘** | ✔ |
| `biomechanics/mocap*.py`, `datasets/*`, `validation/*` | ✔ (ezc3d lazy) | ✔ | ✔ | ✔ | marker data are 3D, no kinematics | ✔ |

**Packaging:** `pyproject.toml` lists `opensim>=4.6` and `ezc3d>=1.7.2` as **hard runtime dependencies**. Every `uv sync` and every CI unit job installs OpenSim (PyPI wheels in `uv.lock`), even though only `biomechanics/opensim_ik.py` imports it. Making them optional extras is a dependency change that requires approval (`CLAUDE.md` §3–4). This audit does not make that change.

**Modules that can form the static baseline without OpenSim, time integration, viscous state or articulated feet:**
- `fe/{kinematics, plane_strain, width, variable_width, regions, plate_section, beam, beam_solid_coupling, hyperfoam, hyperfoam_ufl}`;
- `contact/{normal_penalty, exact_normal_ufl}`;
- `dynamics/ground_wrench`;
- `shoe_interface.{rotation, rigid_point_kinematics, ReferenceMesh}`. These are extractable, but the module as a whole imports friction and belt types.
- `fe/plate_slot` after decoupling.

---

## 6. Risk register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | **The baseline is not yet in the specification.** The spec still *approves* dynamic deformation (D04/D19), viscosity (§19/§25.2), a specific Ogden hyperfoam (§24.2), generalized-α (§29), friction (§32) and the full-body model (§33–38). An implementation of the baseline before REBASE-02 is approved would contradict approved text. | High | High | Land REBASE-02 (#61) with explicit researcher approval before any baseline implementation issue. |
| R2 | **Decision-ID collisions in the spec:** `D24` means both "beam plate" (§11, §13, §14.1) and "state-free viscosity" (§19.1, `:485`). `D25` means both "existing FE framework" (§11) and "hyperfoam family" (§20, `:533`). Supersession by ID is ambiguous. | Certain | Medium | REBASE-02 should renumber or qualify the IDs. |
| R3 | **"Linear elastic carbon plate" is ambiguous:** a linear material with corotational finite-rotation kinematics (spec §28, implemented), or a small-rotation linear beam (forbidden by §28, which shows O(θ²) spurious strain in `test_linear_beam_spurious_force_under_finite_rotation`). | Medium | High | Researcher to confirm in REBASE-02. This audit recommends the corotational reading. |
| R4 | **Plane-strain choice vs a new W.** The spec approves plane strain (D28/§22). The hyperfoam keeps `P33 ≠ 0`. D28 (§22.1) requires "independent sensitivity checks" of plane strain, because real foam can expand laterally. No such sensitivity check exists, and the candidate laws differ in volumetric response. | Medium | Medium | Carry plane strain as an interface convention; REBASE-02 should schedule the D28 sensitivity check. |
| R5 | **No measured geometry pipeline.** Slot matching (`find_slot_tie`) and region conformity (`tag_cells`) impose requirements on the mesher that have only been exercised on straight, structured meshes. | High | High | Treat geometry and meshing as a dedicated issue; choosing a mesher is a dependency decision. |
| R6 | **Benchmark evidence was not re-executed here.** The tangent, assembly, contact and tie checks all live in the DOLFINx job. | Medium | Medium | Rely on CI for this PR; each follow-up issue re-runs its benchmarks in the container. |
| R7 | **COP and contact diagnostics are unprotected near zero load** (default `min_normal_force = 0`; `F_scale` clamp; `force=(0.0, Fy)` hard-coded). | High at touchdown | Medium | Hardening issue (§7, F-06). |
| R8 | **Scale-awareness in a static solver:** `F_ref` from inertia collapses without mass; `snes_atol` is absolute. | High if reused as-is | Medium | New static convergence criteria (needs approval as tolerances). |
| R9 | **Extracting assembly from the duplicated backends** may silently diverge from the verified dynamic path. | Medium | Medium | Extract once, then cross-check the static solution against the frozen dynamic backend in a slow hold (existing benchmark pattern). |
| R10 | **Strong ellipticity and stability** of the hyperfoam are checked only for one synthetic parameter set (`foam_a`). Candidate laws with fitted parameters may lose ellipticity under the heel. | Medium | High | Contract test plus a material-stability check over the parameter range, once parameters exist. |
| R11 | **Hard runtime OpenSim dependency** slows CI and drags in a 3D toolchain the baseline does not use. | Certain | Low | Optional extra (dependency approval required). |
| R12 | **Scripts import test fixtures** (`fe05_*`, `fe07`, `fe11`, `data00_make_synthetic_dataset.py`, plus `tests/unit` importing `scripts/bio00_*`). Moving or retiring either side breaks the other. | Certain | Low | Leave in place; archive together. |
| R13 | **Exact contact uses a reference-coordinate bound** (`exact_normal_ufl.py:181`) valid only for level ground and P1 nodal enforcement. Higher-order elements could penetrate between nodes. | Low (level ground) | Medium | Assert P1 and level plane; document. |
| R14 | **Constitutive-independence of shoe-level references:** the static reference shares the foam UFL forms with the solver under test. | Medium | Medium | Include at least one closed-form shoe-level or sub-assembly check per constitutive path. |

---

## 7. Prioritized follow-up issues

These are proposals for REBASE-02 to sequence. Each one depends on REBASE-02 approval of the baseline (R1), and none selects a strain-energy function or parameters.

**F-01 — Hyperelastic law interface and contract tests.**
- *Scope:* a `HyperelasticLaw` protocol (UFL `W(F)` on the embedded plane-strain `F`, with optional explicit `P` and `dP`, plus a NumPy reference). The existing hyperfoam is wrapped as the first implementation. Static-path assembly takes a region → law map.
- *Acceptance criteria:*
  1. The contract test suite (`W(I) = 0`, `P(I) = 0`, `P = ∂W/∂F` and `A = ∂P/∂F` by FD, objectivity, small-strain moduli, the plane-strain uniaxial and `P33` analytic cases) passes for the hyperfoam in both the NumPy unit job and the DOLFINx job.
  2. A toy second law used only in tests (not a selected model) proves pluggability without solver changes.
  3. The existing hyperfoam benchmarks pass unchanged.
  4. No viscosity import appears on the static path.

**F-02 — Static foam assembly without viscous or mass coupling.**
- *Scope:* a region-tagged, width-weighted residual and tangent built from F-01, reusing `regions.py`, `variable_width.py` and the `tag_cells` and interface diagnostics.
- *Acceptance criteria:*
  1. The FE-04 bilayer closed-form, split-label and mesh-convergence benchmarks are reproduced through the new assembly with no `u_dot` or η.
  2. The variable-area elastic strip matches `∫F/(E·b(X)·t) dX` with a demonstrated convergence order.

**F-03 — Quasi-static solver.**
- *Scope:* monolithic Newton or SNES with load stepping, a line search or cut-back, a scale-aware force reference from load or reactions, an iteration history and failure flags. Numerical tolerances are proposed for approval, not selected autonomously.
- *Acceptance criteria:*
  1. Uniaxial plane-strain and bilayer analytic cases reproduced.
  2. Results independent of load-step count to within a stated tolerance.
  3. An unconverged step is flagged and not accepted.
  4. No mass, velocity or time arguments.

**F-04 — Plate in the static model.**
- *Scope:* move the saddle-point `[u, q, λ]` system from `plate_problems.py::nonlinear_cantilever` into `src/`, using `PlateBeam(corotational_euler_bernoulli)` and `RigidSectionTie(linearized=False)`. Decouple `find_slot_tie` from `ShoeDefinition`.
- *Acceptance criteria:*
  1. Slot-tie continuum reference and objectivity benchmarks reproduced in static mode.
  2. A curved-reference beam analytic case (for example a circular-arc cantilever by Castigliano) converges.
  3. Variable-EI bending analytic case passes.
  4. A kinked or curved midline slot tie passes the patch and rigid-mode tests.

**F-05 — Pose-only rigid foot and static reactions.**
- *Scope:* an input type with `(r, φ)` per load step and no rates; Dirichlet elimination through `rigid_point_kinematics`; reactions at the converged state; wrench through `ground_wrench` with end-of-step arms.
- *Acceptance criteria:*
  1. A stress-free rigid pose at large φ (for example 1 rad) gives zero reaction to round-off.
  2. Static force and moment balance (ground + foot + weight = 0) holds to a stated relative tolerance with end-of-step arms.
  3. Action–reaction between foot and shoe holds.
  4. The GRF-channel refusal is kept.

**F-06 — Exact frictionless contact hardening.**
- *Scope:* `ExactNormalContact` as the static production contact, with P1 and level-plane assertions, the x-residual reported, a scale-aware COP threshold with in-support and tensile flags, and one COP implementation (`ground_wrench`).
- *Acceptance criteria:*
  1. The existing exact-contact benchmarks pass.
  2. Zero and near-zero load returns a flagged, undefined COP rather than a number.
  3. A curved-heel strip agrees with a Hertz/Johnson line-contact reference in the small-strain limit, with convergence under refinement.
  4. Contact under a rotated and translated rigid foot (via F-05) satisfies complementarity and balance.

**F-07 — Geometry import and meshing.**
- *Scope:* measured sagittal outline → region- and slot-conforming triangulation → quality report. Choosing a mesher requires dependency approval.
- *Acceptance criteria:*
  1. Round-trip of a synthetic outline.
  2. Slot faces conform to `find_slot_tie`.
  3. Region interfaces conform (`check_conforming_space`).
  4. Minimum angle, aspect ratio and orientation are reported, with thresholds proposed for approval.
  5. `ReferenceMesh` validation passes.
  6. No proprietary geometry is committed without approval.

**F-08 — Static work–energy and balance audit.**
- *Scope:* trapezoidal external work vs stored energy for load stepping.
- *Acceptance criteria:*
  1. `W_attach + W_grav − ΔV` converges to zero at second order in load-step size for frictionless contact without transitions.
  2. The contact-transition contribution is reported and not hidden.

**F-09 — Static shoe-level verification study.**
- *Scope:* the synthetic shoe (`slot_mesh` with η = 0) under prescribed poses.
- *Acceptance criteria:*
  1. h-convergence of GRF, COP and stored energy, with observed orders reported.
  2. Agreement with the frozen dynamic backend in a slow hold, within a stated tolerance (cross-check R9).
  3. All results labelled synthetic.

**F-10 — Packaging hygiene (dependency approval required).**
- *Scope:* make `opensim` (and possibly `ezc3d`) optional extras; keep the core unit tests OpenSim-free; extend the AST validation guard to the new packages.
- *Acceptance criteria:*
  1. `uv sync` without extras runs the core unit tests.
  2. The biomechanics tests run under an extra or group.
  3. CI updated accordingly.

**F-11 — Documentation rebaseline (part of or after REBASE-02).**
- *Scope:* README and AGENTS.md sections aligned with the approved baseline; record that the dynamic, friction and biomechanics code is frozen.
- *Acceptance criteria:* no stale instruction in AGENTS.md conflicts with the approved specification.

Suggested order: REBASE-02 → F-01 → F-02 → F-03 → F-05 → F-06 → F-04 → F-08 → F-09, with F-07 in parallel once a mesher is approved, and F-10 and F-11 at any time after approval.

---

## 8. Code to leave untouched until a later phase

Do not refactor, delete or move these during the baseline work. Keep their tests running in CI as they are.

| Later phase | Code | Tests to keep |
|---|---|---|
| Dynamics / time integration | `solvers/implicit_dynamics.py`, `solvers/foam_system_ufl.py`, `dynamics/fe_backend.py` (`step`, `initialize`, energy diagnostics), `dynamics/shoe_component.py`, `dynamics/energy_audit.py`, `scripts/fe08_*`, `fe10_*`, `fe13_*` | `test_implicit_dynamics.py`, `test_energy_audit.py`, (BM) `test_time_integration.py`, `test_shoe_fe_model.py`, `test_shoe_energy_audit.py` |
| Distributed solver | `dynamics/fe_backend_petsc.py`, `scripts/fe12_*` | (BM) `test_shoe_fe_petsc.py` |
| Viscosity | `fe/viscosity.py`, `fe/viscosity_ufl.py`, `fe/foam_ufl.py` (viscous path) | `test_viscosity.py` (unit and BM) |
| Friction | `contact/friction_candidates.py`, Alart–Curnier blocks in both backends (`fe_backend.py:922-1001`), `scripts/fe11_*`, `docs/friction_model_selection.md` | `test_friction_candidates.py`, (BM) `test_shoe_friction.py` |
| Treadmill | `contact/ground_motion.py`, `contact/ground_motion_ufl.py` | `test_ground_motion.py`, (BM) `test_moving_belt.py` |
| Two-region foot / MTP | `dynamics/foot_sole_attachment.py`, `biomechanics/foot_kinematics.py`, `foot_projection.py`, `foot_registration.py` | `test_bio06_*` |
| Full-body biomechanics | `biomechanics/{osim_kinematics, scaling, marker_scaling, inverse_kinematics, opensim_ik, segment_kinematics, trajectory_fitting}.py`, `data/models/*`, `scripts/bio*` | `test_bio0*` |
| Verification-only alternatives | `fe/beam.py` (`reissner`, `linear_timoshenko`, `mass_matrix`), `fe/beam_solid_coupling.py` (`MortarTie`, linearized tie, `solve_linear_coupled`), `contact/active_set_ufl.py` | `test_plate_beam.py`, `test_beam_solid_coupling.py`, (BM) `test_exact_contact.py` |

Open issues #26, #34 and #35 (Phase 1B, BIO-07, BIO-08) concern this deferred code. #60 forbids modifying them, and this audit does not.

---

## 9. Specification, agent instructions, roadmap, dependencies and CI

### 9.1 `docs/scientific_specification.md` (Draft 1.9, 1242 lines)

- **Structure:** §1–13 is the base specification and decision register. §14–25 are successive FE decision updates, many marked *provisional*, *superseded* or *historical*; there is no §23. §26–40 are approved updates v1.5–v2.8, citing PR review IDs. §39 is *proposed, not approved*.
- **Still consistent with the baseline:**
  - §1 independence of prediction from GRF/moment/COP;
  - §3 frames, units and signs (x forward, y up, CCW positive);
  - D01 2D sagittal;
  - D03 rigid foot attachment;
  - D23 continuum foam;
  - D25 (§11) open-source FE framework, i.e. FEniCSx/PETSc (§25.1);
  - §16–17 variable width and whole-plate EA/EI;
  - §24.1 perfect foam–foam bond;
  - §26 exact frictionless contact (its gates refer to dynamic runs);
  - §28 corotational beam and exact slot tie (subject to R3);
  - the §30 frame, pose and wrench sign conventions.
- **In conflict with the baseline** (must be explicitly superseded in REBASE-02):
  - §4–5, §7, D06: six-state COM dynamics and periodic shooting;
  - D04/D19: dynamic deformation;
  - §19.1 "D24", §22, §25.1–25.2: viscosity;
  - §21, §22, §24.2: the approved specific Ogden hyperfoam, which can remain *one candidate*;
  - §27: belt (defer);
  - §29: generalized-α;
  - §30–31: dynamic contract fields;
  - §32: Coulomb friction (defer);
  - §33–38 and §40: full-body OpenSim, IK, scaling, trajectory fitting, projection (defer);
  - §6: still says Hunt–Crossley, already superseded by §26.

### 9.2 `docs/AGENTS.md`

These lines conflict with the baseline:
- line 21: full-body OpenSim model;
- line 23: COM momentum;
- line 24: dynamic FE;
- line 25: one-term Ogden;
- line 26: viscosity;
- line 27: *penalty* contact, already stale vs §26;
- line 28: belt;
- line 30: periodic shooting;
- the verification principles at lines 82–88;
- the "Initial issue sequence" at lines 90–99.

Line 49 ("keep core tests runnable without OpenSim or FEniCSx") remains valid and supports F-10.

### 9.3 Roadmap

- **Closed:** FE-00…FE-13, BIO-00…BIO-06, DATA-00/01.
- **Open:**
  - #26 (Phase 1B parent): deferred.
  - #34 (BIO-07): deferred. Its "OpenSim-free typed API behind adapters" principle is worth keeping.
  - #35 (BIO-08): deferred. Its force-channel invariance check is reusable later.
  - #61 (REBASE-02): next.

### 9.4 Dependencies and CI

- `pyproject.toml`:
  - hard dependencies on `opensim>=4.6` and `ezc3d>=1.7.2`;
  - a placeholder `[project.scripts]` entry and project description.
- `.github/workflows/tests.yml`:
  - `python-tests`: uv on Python 3.11, `ruff check .`, `pytest tests/unit`. Slow, dominated by the bio04 trajectory-fitting tests and the friction tests.
  - `fe-tests`: digest-pinned DOLFINx 0.11 container, version report, `pytest tests/benchmarks`.
- `Dockerfile` and `compose.yaml`: reusable as they are.
- Recommendation:
  - Keep the two-job structure.
  - Any change to dependencies needs approval (F-10).
