# Shoe-component interface contract (FE-09)

**Status: approved (spec Section 30, PR #37 review; issue #18).** This document defines the input/output contract of the standalone shoe FE component: prescribed foot–shoe attachment motion goes in, shoe deformation and ground-contact wrench histories come out. It is a shoe-component API, not the human multibody–FE coupling.

The lab frame, the ground/belt frames, the sign conventions and the impulse-consistent force reporting come from `docs/scientific_specification.md` (Sections 3, 26, 27 and 29). The conventions listed under [Approved decisions](#approved-decisions) were proposed here and approved in the PR #37 review (spec Section 30).

Code (pure NumPy, no FEniCSx):

| Module | Content |
|---|---|
| `dynamics/shoe_interface.py` | Inputs: `AttachmentMotion`, `ShoeDefinition` (`ReferenceMesh`, `FoamRegionMap`, width, `PlateDefinition`, `ContactConfiguration`), validation, rigid attachment kinematics, mass accounting |
| `dynamics/ground_wrench.py` | `Wrench2D`, nodal and boundary-traction resultants, moment transfer, centre of pressure |
| `dynamics/shoe_component.py` | Backend protocol `ShoeComponentBackend`, step contract `ShoeStepResult`, driver `simulate`, outputs `ShoeResponse` |

Tests: `tests/unit/test_shoe_interface.py`, with the test-only rigid mock backend and six-state reference in `tests/unit/shoe_mocks.py` and in the test file.

## Frames and conventions

All quantities are SI (m, s, rad, kg, N, N m, J, W). The model is sagittal, and positive rotation is counterclockwise (`+z = x cross y`, out of the plane).

| Frame | Definition | Source |
|---|---|---|
| Lab `L` | Inertial, `x` forward, `y` up. **Every input and output time history is in `L`.** | Spec Sections 3 and 27 (approved) |
| Ground / belt `G` | Translates with the ground surface at constant `v_g`. `v_g = -V_belt t` on a treadmill and `v_g = 0` overground. | Spec Section 27 (approved) |
| Shoe reference `S` | The frame of the undeformed FE geometry `X`. `X_1` is the heel-to-toe coordinate used by `b(X)` and `b_c(X)`, and `X_2` points from the outsole to the upper. Body-fixed to the foot. | Spec Section 30 (approved) |
| Attachment `A` | Rigidly fixed to the anatomical foot and coincident with `S`. Its origin is the shoe-frame point `X_O` (`ShoeDefinition.attachment_origin`). | Spec Section 30 (approved) |

The prescribed motion gives the lab position `r(t)` of `X_O` and the angle `phi(t)` from the `L` `x` axis to the `S` `X_1` axis. Under the approved rigid foot–shoe attachment (spec Section 6), every attachment node `k` follows the foot exactly (`rigid_point_kinematics`):

    x_k = r + R(phi) (X_k - X_O)
    v_k = r_dot + omega k x (x_k - r)
    a_k = r_ddot + alpha k x (x_k - r) - omega^2 (x_k - r)

Force senses:

- Ground forces are **ground-on-shoe**.
- Attachment forces are **foot-on-shoe**.
- The reaction on the foot is the exact negative (`ShoeResponse.shoe_on_foot_force`).

A moment about a point `P` is `M_P = sum_k (x_k - P) x f_k`, with `a x b = a_x b_y - a_y b_x`. Transfer between points uses `M_Q = M_P + (P - Q) x F` (`Wrench2D.about`).

## Inputs

### `AttachmentMotion` (prescribed foot–shoe attachment history)

| Field | Shape | Unit | Notes |
|---|---|---|---|
| `time` | (N,) | `s` | Strictly increasing, finite, `N >= 2` |
| `position` | (N, 2) | `m` | `r(t_i)`, lab frame |
| `angle` | (N,) | `rad` | `phi(t_i)`, counterclockwise, unwrapped (`|Delta phi| <= pi` per sample) |
| `velocity` | (N, 2) | `m/s` | `r_dot(t_i)` |
| `angular_velocity` | (N,) | `rad/s` | `phi_dot(t_i)` |
| `acceleration` (optional) | (N, 2) | `m/s^2` | `r_ddot(t_i)`; supply both accelerations or neither |
| `angular_acceleration` (optional) | (N,) | `rad/s^2` | `phi_ddot(t_i)` |
| `units` | mapping | — | Declared unit of every supplied channel. Must equal the SI unit above. No conversion is applied. |
| `frame` | — | — | Must be `"lab"` |
| `policy` | — | — | Must be `"sampled"` (see below) |

Validation (`InterfaceValidationError`, with the subclasses `UnitError` and `ProhibitedInputError`) rejects:

- non-SI or missing unit declarations, and units declared for channels that were not supplied;
- non-monotone, repeated or non-finite times;
- incompatible array shapes;
- non-finite values;
- unpaired accelerations;
- wrapped angles;
- frames other than `"lab"`;
- unknown policies.

`AttachmentMotion.from_mapping` also rejects unknown channels.

**Kinematics policy `"sampled"` (approved, Section 30).** The caller supplies pose and velocity at every grid time, and the solver steps exactly between consecutive grid times. Nothing is interpolated or numerically differentiated. `check_kinematic_consistency` is run by `simulate` before any backend call. It rejects rates that do not integrate to the pose history, which catches unit, sign and time-alignment errors such as a velocity in mm/s next to a position in m. Its test is the trapezoidal rule `Delta q - h/2 (q_dot_i + q_dot_{i+1})`, with the end correction `+ h^2/12 (q_ddot_{i+1} - q_ddot_i)` when accelerations are given. With accelerations, `Delta q_dot` is checked the same way. The comparison is relative to the largest interval increment of the channel. The default `rtol = 1e-3` is a data-integrity threshold, not a scientific tolerance.

**No measured GRF input (spec Section 1).** No input field can carry measured ground reaction forces, moments, COP or force-derived events. `from_mapping` refuses channels whose names contain `grf`, `force`, `moment`, `torque`, `cop`, `pressure`, `reaction`, `wrench`, `impulse`, `event`, `touchdown`, `takeoff`, `toe_off` or `heel_strike`, and it raises `ProhibitedInputError`. The backend step input (`PrescribedAttachment`) contains only prescribed kinematics.

### `ShoeDefinition`

| Field | Content | Validation |
|---|---|---|
| `mesh: ReferenceMesh` | Reference nodes `X` (n, 2), counterclockwise triangles (m, 3), foam-region tag per triangle, `contact_nodes` (outsole candidates) and `attachment_nodes` (upper), all in frame `S`. The plate slot is excluded (spec Section 28). | Rejected: inverted or degenerate cells, out-of-range or repeated indices, orphan nodes, empty node sets, nodes that are both contact and attachment nodes |
| `foam: FoamRegionMap` | Independent `rho_0`, hyperfoam `(mu, alpha, beta)` and `eta` per region (FE-02 to FE-04) | Every mesh tag must have parameters, and every parameter set must be used |
| `width: WidthProfile` | Midsole effective width `b(X)` | Must cover the mesh `X_1` range (no extrapolation) |
| `contact: ContactConfiguration` | `GroundMotion`, explicit contact width `b_c(X)`, `method` = `"exact"` (production, Section 26) or `"penalty"` (baseline, Section 25.3, with `NormalPenaltyParameters`) | `exact` requires level ground. `penalty` requires its parameters. `friction` must be `None`, because no friction law is approved. The ground velocity must be tangential. `b_c` must cover the contact nodes. |
| `plate: PlateDefinition \| None` | Whole-plate `PlateSection` (`EA`, `EI`, `mu`), reference mid-line polyline and slot thickness `h` | Never width-weighted (Sections 16.3 and 28) |
| `attachment_origin` | `X_O` [m], frame `S` | Finite 2-vector |
| `gravity` | Lab gravity [m/s^2], default `(0, -9.80665)` | Finite 2-vector |

The displacement element order, mesh refinement, integrator settings and tolerances are backend settings. They are recorded verbatim from `backend.describe()` in `ShoeResponse.backend`.

## Backend step contract

`simulate(definition, motion, backend, moment_reference=None, ...)` calls `backend.initialize(definition, PrescribedAttachment at t_0)` once. It then calls `backend.step(t_n, PrescribedAttachment at t_{n+1})` for each grid interval. `PrescribedAttachment` holds the attachment pose and rates, together with the rigid positions, velocities and (if given) accelerations of the attachment nodes.

Each `ShoeStepResult` contains:

- end-of-step fields: nodal displacement `u` and velocity `u_dot`, (n, 2);
- **impulse-consistent step-average** nodal forces `f_bar_k = (1/dt) int f_k dt` (spec Section 29): ground-on-shoe at the contact nodes, and foot-on-shoe at the attachment nodes;
- kinetic energy and recoverable elastic (foam + plate) energy at the step end;
- the penalty contact potential (`0` for exact contact);
- the step viscous dissipation (`>= 0`) and the step dissipation of any separately modeled contact damping (`>= 0`);
- shoe linear momentum, angular momentum about the lab origin, lab COM and backend total mass;
- Newton iterations, active-set changes and a message;
- optionally the raw end-of-step nodal reaction, as a diagnostic (its peak scales like `1/dt` for exact contact).

The driver checks shapes, finiteness and the signs of the dissipations, and checks that the mass is constant. A violation raises `BackendContractError`. A step with `converged = False`, or one that raises `ValueError`/`ArithmeticError`, stops the run. The response is then truncated and `status.failed_step` names the step, or `RuntimeError` is raised with `raise_on_failure=True`. Nothing is clipped, regularized or retried.

## Outputs (`ShoeResponse`)

Grid quantities have one value per grid time. Step quantities have one value per step `[step_start, step_end]`.

| Output | Definition |
|---|---|
| `ground_force` (K, 2) | `F_bar = sum_k f_bar_k`, ground-on-shoe [N]; `ground_impulse = F_bar dt` |
| `ground_moment_origin`, `ground_moment_attachment`, `ground_moment_reference` | `M_bar_P = sum_k (x_mid,k - P_mid) x f_bar_k` about the lab origin, the attachment origin `r_mid`, and the declared point `P(t)` (`moment_reference`, a fixed lab point or one per grid time, e.g. the whole-system COM). `x_mid = (x_n + x_{n+1})/2`. |
| `attachment_force`, `attachment_moment_*` | Same definitions for the foot-on-shoe reaction. `shoe_on_foot_force` and `shoe_on_foot_moment_attachment` are their negatives. |
| `center_of_pressure` (K, 2) | Point on the ground line at `t_mid` about which the ground wrench has zero moment. `nan` when `F . n <= 0`. |
| Contact status | `active_contact` (nodal `f . n > 0`), `n_active_contact`, `contact_span` (reference `X_1` range of active nodes), `min_gap` at the step end, `min_normal_force`, and `tensile_contact` (flag set when `min f . n < -1e-10 max |f|`; the force is not corrected) |
| Fields | `displacement`, `velocity` (K+1, n, 2), unless `store_fields=False` |
| Energy (cumulative) | `kinetic_energy`, `stored_energy`, `contact_stored_energy`; `viscous_dissipation`, `contact_dissipation`; `attachment_work = sum f_bar_A . Delta x`; `ground_work = sum f_bar_g . Delta x` (lab frame); `ground_drive_work = sum F_bar . v_g dt`; `gravity_work = sum m g . Delta x_G` |
| `algorithmic_dissipation` | `W_attach + W_ground + W_grav - W_visc - (E - E_0)`, with `E` = kinetic + stored. Positive means numerical damping. |
| `unattributed_contact_loss` | `-(W_ground - W_drive + Delta E_c + D_c)`: the contact energy not explained by the penalty potential or the modeled contact damping. For exact contact it is the impact constraint work (Section 29). |
| Linear momentum balance | `linear_momentum_residual = p_{n+1} - p_n - dt (F_bar_g + F_bar_A + m g)`, with `momentum_scale` |
| Angular momentum balance | `angular_momentum_residual = L_{n+1} - L_n - dt (M_bar_g,O + M_bar_A,O + x_G,mid x m g)`, with `angular_momentum_scale` |
| `attachment_constraint_residual` | `max |x_k - x_k,prescribed|` over the attachment nodes [m] |
| `interface_power`, `interface_power_rigid` | `sum f_bar_A,k . v_k` and `F_bar_A . r_dot + M_bar_A,r omega` at `t_{n+1}`. They are equal when the attachment is rigid. |
| Mass | `mass: MassProperties` (per-region foam mass `int rho b dA`, plate mass `int mu dS`, total, COM and polar inertia in frame `S`), `backend_mass`, `mass_mismatch`. `MassProperties.total_with(m_body)` returns the whole-system mass, where `m_body` must **exclude** the shoe (no double counting). |
| Solver | `status` (completed, steps, failed step, message), `newton_iterations`, `active_set_changes`, `backend` description |

## Verification (unit tests, no FEniCSx)

`uv run pytest tests/unit/test_shoe_interface.py`:

- **Input validation:**
  - SI unit enforcement;
  - non-monotone, repeated and non-finite time grids;
  - shape mismatches;
  - wrapped angles;
  - lab frame only;
  - missing or unused material mappings and width ranges;
  - mesh consistency;
  - contact-configuration gates;
  - refusal of 13 representative GRF, COP, moment and event channel names;
  - rate/pose consistency, including the detection of mm/s data, sign flips, degree data and time shifts.
- **Rigid attachment kinematics:** velocities and accelerations match finite differences, distances are preserved, and the origin maps to `r(t)`.
- **Wrench resultants:**
  - uniform and linear tractions with a linear width match closed-form integrals to round-off;
  - consistent nodal loads reproduce the traction force on a deformed boundary;
  - the traction moment matches the closed-form element integrals;
  - moment transfer and action–reaction are exact;
  - the centre of pressure is correct on level and inclined ground and undefined without load.
- **Mass accounting:** two-region linear-width mass, COM and inertia match closed form to `1e-13`; the plate mass `int mu dS` is counted once and is independent of the foam width.
- **Prescribed rigid-body motion (rigid mock):**
  - the attachment nodes and fields reproduce the prescribed kinematics to `1e-15`;
  - the foot-on-shoe reaction equals `m Delta v_G/dt - m g` to `1e-9` (relative);
  - the moment about `G` equals `I_G Delta omega/dt` to O(dt^2) (the mid-step arm rule);
  - the momentum residuals are at round-off;
  - the interface power identity holds;
  - the work balance converges at second order (`D_alg` = 2.4e-6, 6.0e-7, 1.5e-7 J for 50, 100, 200 steps).
- **Six-state COM agreement:** a rigid foot + shoe body with a heel-first landing on a mock Hunt–Crossley ground, integrated independently with DOP853 as `z = [x, y, v_x, v_y, phi, H]`, overground and on a 3 m/s treadmill.
  - The API ground impulses match the six-state impulses to 6e-5 of the peak. The residual is the mock's Gauss quadrature on touchdown steps.
  - `Delta H_COM` matches `dt M_bar_COM` to 7e-5, using the whole-system COM as the declared reference point.
  - The shoe-on-foot reaction drives the foot's Newton equation.
  - The whole-system mass `m_foot + m_shoe` closes the balance. Counting the shoe twice creates a drift of exactly `m_shoe g T`.
  - The contact dissipation is nonnegative, the contact energy closes to `1.3e-5 D_c`, there is no belt work for frictionless contact, and the belt speed leaves the ground response bit-for-bit unchanged.
- **Failure handling:** non-convergence truncates and flags the run, tensile forces are flagged and not corrected, contract violations raise, and inconsistent motion is rejected before any backend call.

## Approved decisions

1. **Attachment frame.** `A` coincides with the shoe reference frame `S`, has a user-chosen origin `X_O`, and the pose `(r, phi)` is that of `S` in `L`. The alternative is a separate foot-segment frame with a constant foot-to-shoe registration transform, which would be needed once the OpenSim foot frame is registered (spec Section 25.6 item 8).
2. **Moment reference points.** Moments are reported about the lab origin, the attachment origin and an optional caller-declared point `P(t)`. Spec Section 3 requires moments about the whole-system COM, which a standalone shoe cannot know, so the multibody side must pass it as `P(t)`. Alternatives: require `P(t)` always, or report only about the lab origin together with the transfer rule.
3. **Step-average moment arms.** `M_bar = sum (x_mid - P_mid) x f_bar` with mid-step positions. This is second order and consistent with the trapezoidal work `f_bar . Delta x`. Alternatives: end-of-step arms, which match where exact contact is imposed but are first order for moving points, or a backend-supplied angular impulse.
4. **Kinematics policy.** `"sampled"` only: no interpolation, velocities required, accelerations optional, and solver steps equal to the grid intervals. Candidates for later approval: cubic Hermite (C1, from pose and velocity), quintic Hermite (with accelerations), or the smooth periodic fit of spec Section 4. How the production integrator imposes the prescribed attachment acceleration in generalized-alpha (FE-10) is also open.
5. **Data-consistency threshold.** `rtol = 1e-3` relative to the largest increment of each channel. Fast contact transients with a kink in the acceleration need a fine grid, or must be supplied without accelerations.
6. **Output time base.** Step quantities are attributed to intervals `[t_n, t_{n+1}]`, and fields to the grid times.

## Limitations

- These are the contract, validation, resultants and diagnostics only. The tests here use a test-only rigid mock. The DOLFINx FE backend is `dynamics/fe_backend.py` (FE-10, `docs/shoe_fe_model.md`).
- The step contract assumes a fixed grid with no adaptive stepping, which is consistent with Section 29.
- 2D sagittal only. There is no friction, as required by Section 25.6 item 1. Exact contact still needs level ground.
- The angular momentum and interface diagnostics assume a planar mass operator of the form `m_ab I_2` (consistent or lumped Lagrange mass). The backend reports `p`, `L_O` and `x_G` itself.
- `contact_span` is reported in reference `X_1` coordinates.
- The mass properties integrate `b(X)` with a degree-4 rule per triangle. This is exact for piecewise-linear `b` that is linear inside each cell. Width kinks inside a cell are integrated approximately.
- All values in the tests are synthetic.
