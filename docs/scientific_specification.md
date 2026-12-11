# Scientific Specification: Running Contact Validation

**Status:** Draft 1.9 — FEniCSx/DOLFINx, Green–Lagrange-rate state-free viscosity, exact unilateral normal contact (Section 26; the regularized penalty of Section 25.3 is retained as verification baseline), moving-belt laboratory/belt frame kinematics (Section 27), a corotational Euler–Bernoulli whole-plate beam with an exact rigid-section slot bond (Section 28), generalized-alpha time integration (Section 29), the shoe-component foot-interface/ground-wrench contract (Section 30), the FE-10 numerical choices (Section 31), exact Coulomb shoe–ground friction (Section 32), the full-body OpenSim body model with its generic scaling template (Section 33), the motion-capture data sources (static force-plate body weighing and C3D import via ezc3d, Section 34), the interpretation and reporting of the exact-contact impact loss in the shoe energy audit (Section 35), the marker-pair scale factors and inertia rule (Section 36), the marker-based inverse-kinematics configuration with OpenSim as a dependency (Section 37), and the joint-trajectory processing choices D13 Q1–Q6 (Section 38) approved for the initial implementation. Friction coefficients (to be measured), treadmill periodicity, and full-system periodic solving remain open.
**Purpose:** Predict ground reaction forces (GRFs) from measured internal human kinematics and an independently parameterized shoe–ground model, then validate against withheld force-plate measurements.

## 1. Scientific objective and independence

The prediction pipeline uses prescribed joint kinematics, body inertial properties, running speed, ground geometry, and independently established shoe parameters. Ground reaction force and moment measurements are **not** used for prediction, parameter tuning, initialization, gait-event enforcement, or periodic-shooting optimization on held-out validation trials. Measured GRFs, moments and center of pressure (COP) are used only for evaluation. Experimental kinematics may be used to initialize a separately reported short-horizon diagnostic, but not as force input.

Two validation modes are planned: (A) periodic-orbit prediction with unknown global initial state estimated from periodicity and speed; (B) short-horizon forward prediction initialized from independently measured kinematics. Report both predicted forces and disagreement between predicted and measured global motion.

## 2. Scope and staged fidelity

- **Approved:** Begin with 2D sagittal-plane mechanics and design interfaces for a later 3D extension. The 2D model cannot validate mediolateral forces or 3D contact moments.
- Rigid anatomical segments with prescribed joint-angle trajectories; no muscle activation, metabolic, or internal biological dissipation model.
- Begin with a synthetic body and Hunt–Crossley-like unilateral compliant contact; replace with the independently parameterized carbon-plated shoe model.
- **Approved:** Use a full-body rigid-segment representation including both legs, trunk, head, and arms; retain subject-specific mass and inertia bookkeeping.
- **Approved:** Support both stationary overground and treadmill trials. Begin with flat stationary-ground verification, then add a moving-belt ground boundary condition. Specify lab-frame versus belt-frame speed, forces, contact velocity, and periodicity for each experiment.

## 3. Frames, units and sign conventions

Use SI units. World x is forward, world y is upward, and positive sagittal rotation is counterclockwise. Gravity is **g** = (0, -9.80665) m/s² unless site-specific values are justified. Define the body COM over all included body and shoe masses **exactly once**. All forces are external ground-on-system forces; all moments are taken about the instantaneous whole-system COM. Clearly distinguish anatomical foot, shoe upper interface, deformable shoe, and outsole-ground contact.

## 4. State and prescribed kinematics

For a planar model without shoe internal states, use

z = [x_COM, y_COM, v_x, v_y, phi, H_COM].

Joint angles theta(t) and angular velocities theta_dot(t) are prescribed from a smooth, periodic fit to mocap. Do not require joint angular accelerations in the global state equations. **Approved:** The final shoe model is a finite-element model with distributed dynamic deformation. Augment the state with its independent deformation coordinates and velocities (and any viscoelastic internal variables); impose appropriate periodicity on physical shoe states, accounting for foot exchange and translation symmetry. Do not assume a single low-dimensional state vector will suffice. Inertial body configuration, effective moment of inertia I_eff(theta), and shape angular momentum h(theta,theta_dot) come from a consistent rigid multibody model.

H_COM = I_eff(theta) * phi_dot + h(theta, theta_dot)

so phi_dot = (H_COM - h)/I_eff. COM-relative pelvis and foot transforms are recomputed from theta and phi at each solver evaluation. Foot contact-point velocities must include v_COM, phi_dot, and theta_dot. Do not impose instantaneous COM position corrections.

## 5. Global dynamics

x_dot = v_x; y_dot = v_y

v_x_dot = F_ground,x / m

v_y_dot = F_ground,y / m - g

phi_dot = (H_COM - h(theta,theta_dot)) / I_eff(theta)

H_COM_dot = M_ground,COM

Here m is the total mass of the modeled system and ground contact moments include lever arms and any actual contact couples. All contact forces are generated by the shoe model. Prescribed joint motion may require actuator work; no joint-work or internal dissipation constraint is imposed. Report physically implausible inferred joint torques as a later diagnostic, not as a prediction input.

**Critical mechanics requirement (approved FE scope; implementation unresolved):** The six-state COM/angular-momentum equations are exact only when COM and H refer to the entire modeled moving system and all relevant internal momentum is included. Distributed shoe deformation can carry mass and angular momentum. Decide whether the final solver (a) couples a full-body floating-base multibody model to shoe deformation DOFs, (b) uses a rigorously derived reduced-order partition with shoe momentum terms, or (c) justifies neglecting these terms by convergence/sensitivity tests. Do not simply append shoe states to the six-state equations without deriving consistent total momentum and interface reactions.

## 6. Contact model

The baseline uses unilateral compliant normal contact with a Hunt–Crossley-type law, smooth only where justified for optimization. Normal force must not become tensile. Tangential contact requires a defined friction/slip law and consistent treatment of sticking, sliding, and separation. The final shoe model replaces the baseline without changing the body-dynamics interface. Do not enforce zero velocity for all outsole points: only material points currently sticking to a stationary ground surface have zero relative tangential velocity. Normal nonpenetration and tangential friction are separate conditions.

**Approved:** The final shoe is a finite-element (FE) model with distributed dynamic deformation, not merely an algebraic force–displacement law. Initially assume a rigid anatomical foot–shoe attachment. The coupling interface must exchange foot attachment pose/velocity and interface reaction wrenches; return ground forces/moments and shoe deformation states or their residual equations, plus energy/contact diagnostics. The coupled system must account for shoe inertia, constraints, and foot–shoe reaction forces consistently. Solid foam elements and beam plate elements are approved; their constitutive laws, discretization details, mesh resolution, contact algorithm, friction law, time integration, and coupling strategy remain **unresolved**. FE formulation should admit mass and internal damping, distinguish recoverable strain energy from dissipation, and define contact with the ground separately from the rigid anatomical foot attachment.

## 7. Periodic-orbit formulation

**Approved:** Use a scaled least-squares periodicity objective and report individual residuals rather than enforcing a perfect orbit at any cost. For a full stride duration T at independently measured mean forward speed V, require approximately:

x(T)-x(0) = V*T

y(T)-y(0) = 0

v_x(T)-v_x(0) = 0

v_y(T)-v_y(0) = 0

phi(T)-phi(0) = 0 modulo a prescribed net rotation (zero for normal steady running)

H(T)-H(0) = 0

and appropriate periodicity of independent shoe deformation and internal states, including correct left/right labeling, material-point mapping, and any stride-to-stride translation symmetry. Fix x(0)=0 because horizontal translation is a gauge freedom on homogeneous flat ground. **Treadmill caveat:** establish a consistent belt/laboratory frame. For steady treadmill running, lab-frame COM displacement over a stride is approximately zero, not V*T; belt speed enters the contact law and speed constraint. Do not reuse overground periodic boundary conditions unchanged. The five rigid-body initial unknowns are y0, vx0, vy0, phi0 and H0. Six global residual conditions generally form an overdetermined problem when speed is prescribed. Minimize scaled residuals, report each component and its units, and do not force agreement by modifying shoe parameters or injecting unexplained forces. Existence and uniqueness are not guaranteed. Test multiple initial guesses and, if needed, multiple shooting or collocation.

The joint trajectory itself must be periodic and sufficiently differentiable; a complete stride is preferable to a single step unless bilateral symmetry is explicitly imposed. Report distortion introduced by smoothing and periodic fitting.

## 8. Numerical verification

Develop in increasing complexity: (1) ballistic COM and angular momentum conservation in flight; (2) rigid-body and internal-shape angular momentum benchmarks; (3) isolated Hunt–Crossley contact and passive energy tests; (4) multiple contact points and moments; (5) coupled integration and time-step/tolerance convergence; (6) synthetic periodic orbit with known solution; (7) real joint trajectories; (8) detailed shoe mechanics and convergence. Numerical failure must be distinguishable from physically incompatible prescribed gait.

Do not add force clipping, acceleration clipping, position projection, arbitrary stabilization, or hidden regularization that changes the model without documented scientific approval.

## 9. Data requirements

**Development:** synthetic kinematics and generic body/shoe parameters; optional public running mocap.

**Final validation:** both overground and treadmill protocols, full-body bilateral mocap (including pelvis and arms/trunk), subject mass/height and scaling data, synchronized force plates with 3D forces and moments, running speed and full-stride timing, shoe identity/size/geometry/mass, shoe material characterization, ground properties, foot-to-shoe registration, and experimental metadata. Retain force-plate data in a separate validation-only data path. Prefer multiple subjects, speeds, and held-out trials. Measure pelvis orientation and global motion even if not prescribed, to test predicted global kinematics.

## 10. Validation outputs

Report horizontal/vertical GRF waveforms, peaks, impulses, loading rates, contact timing, ground-contact moments, COP where identifiable, pelvis orientation, COM trajectory, periodicity residuals, and sensitivity to model parameters, kinematic smoothing and numerical resolution. For multi-contact trials, distinguish net force from per-foot force; net COM acceleration alone cannot uniquely separate bilateral contacts. Pre-register filtering, alignment, metrics, and held-out datasets before inspecting validation outcomes.

## 11. Decision register: approved and unresolved

### Approved on 2026-11-04 (user selections)

| ID | Decision | Status |
|---|---|---|
| D01 | Start with 2D sagittal-plane model, extend to 3D later | Approved |
| D02 | Full-body anatomical representation, including arms/trunk | Approved |
| D03 | Rigid anatomical foot-to-shoe attachment for initial implementation | Approved for initial implementation; revisit if data demand |
| D04 | Final first-principles shoe uses distributed **dynamic** deformation | Approved |
| D05 | Support both overground and treadmill running | Approved |
| D06 | Minimize scaled periodicity residuals using least squares and report nonzero residuals | Approved |
| D19 | Final shoe mechanics represented by a finite-element model with distributed dynamic deformation | Approved |
| D23 | Foam represented by continuum solid finite elements | Approved |
| D24 | Carbon plate represented initially by beam finite elements in 2D | Approved |
| D25 | Select an existing open-source FE framework for a new implementation; do not write a general FE engine from scratch | Approved interpretation; confirm if "new" meant something else |
| D21a | Effective-width sagittal foam reduction | Approved |
| D21c | Longitudinally varying effective width b(X) | Approved; numerical function and measurement protocol open |
| D21d | Carbon beam uses whole-plate EA, EI, and mass per length | Approved |

### FE coupling architecture (provisional recommendation, not approved)

Use a **partitioned software architecture** with three interfaces: (i) full-body rigid multibody kinematics and inertia, (ii) FE shoe deformation and foot attachment, and (iii) unilateral ground contact and friction. The first production FE coupling may be monolithic (one nonlinear residual solve) or strongly coupled partitioned (iterated subsolves); this choice requires benchmarks. Do not assume one-way coupling from body to shoe, since shoe reaction forces must update body motion. An explicit weakly coupled staggered scheme is a verification baseline only unless stability and momentum/energy errors are demonstrated acceptable.

For FE nodal displacements u and velocities u_dot, a generic semidiscrete shoe balance is

M_FE(u) u_ddot + f_int(u, u_dot, a) + f_damp(u, u_dot, a) = f_contact(u, u_dot) + f_attach(u, body_state, theta),

with additional material internal variables a as needed. This is schematic: the actual form depends on the choice of material formulation, finite-strain kinematics, attachment constraints, and contact enforcement. Attachment reactions must be equal and opposite on the body and shoe. The overall translational and angular momentum balances must include both rigid anatomical segments and all deformable FE mass. A body-only COM is not a substitute for the total-system COM.

A safe initial implementation sequence is: a single deformable bar/beam with known modes; a small FE pad pressed against rigid ground; a prescribed-motion rigid attachment; coupled rigid-body/FE bouncing; then bilateral shoe contact and periodic running. Use mesh, time-step, momentum, and energy convergence tests before incorporating the carbon-plate shoe geometry.

### Remaining decisions (priority ordered)

1. **D07 — Shoe mass and total-system momentum (critical):** FE shoe mass and inertia should normally be retained. Decide whether the global state is a total-system COM/angular-momentum representation with exact FE momentum terms, or a floating-base rigid-body formulation coupled to FE nodal coordinates. Both must give identical physical conservation laws.
2. **D08 — Detailed FE mechanics:** Select the specific open-source FE framework; 2D plane strain/stress or generalized plane strain for the first prototype; foam finite-strain constitutive and viscoelastic laws; beam kinematics and attachment to foam; outsole representation; mesh; mass matrix; damping; and explicit/implicit time integration.
3. **D09 — Contact algorithm and friction:** Choose FE surface-to-ground normal contact/nonpenetration treatment, tangential friction and stick–slip handling, and ground geometry. Specify how belt velocity enters treadmill contact; distinguish contact-regularization parameters from physical foam stiffness.
4. **D10 — Treadmill boundary conditions:** Choose inertial frame, define belt speed and mean subject speed, and write separate relative-periodicity equations for overground versus steady treadmill running.
5. **D11 — Body model and joint coordinates:** Select OpenSim model, segment inertial scaling, full-body marker set, joint coordinate conventions, and which rotations are prescribed versus dynamically reconstructed.
6. **D12 — Shoe/foot registration:** Define shoe reference geometry, attachment transform, shoe size, outsole contact geometry, and how anatomical foot motion drives the deformable structure.
7. **D13 — Joint trajectory processing:** Define stride boundaries, left/right labeling, periodic smoothing method, allowable fitting error, and treatment of noisy joint velocities.
8. **D14 — Initial-state and shoe-state estimation:** Decide how initial distributed deformation/velocity fields are initialized, what initial states are optimized, and whether multiple shooting or collocation is needed for stiffness.
9. **D15 — Validation priorities:** Choose primary endpoints (net GRF, per-foot GRF, loading transients, COP, moments, pelvis orientation) and acceptable tolerances; determine what can be measured in each experimental setup.
10. **D16 — Parameter provenance:** Decide which shoe properties will be independently measured, taken from literature, or estimated with uncertainty; prevent held-out force data from tuning parameters.
11. **D17 — Numerical and physical acceptance:** Set momentum/energy balance tolerances, convergence criteria, passivity tests, periodic residual scales, and criteria for identifying infeasible trajectories.
12. **D18 — Foot–shoe interface refinement:** Rigid initially (approved); decide what evidence would trigger adding compliant attachment, in-shoe slip, or foot soft-tissue deformation.
13. **D20 — FE–multibody coupling:** Choose monolithic versus strongly coupled partitioned solves; select interface constraint enforcement, Jacobian strategy, integration tolerances, and tests of action–reaction balance.
14. **D21 — FE geometry and dimensional reduction:** Decide whether the 2D shoe is a physical plane-strain slice, an effective-width 2D model, or a reduced model derived from 3D geometry; specify how force units and out-of-plane width are handled.
15. **D22 — FE verification and experimental characterization:** Select material/component experiments for foam and plate, FE benchmarks, and numerical convergence targets before running GRF validation.

### Explicit assumptions to verify

- Rigid anatomical segments adequately represent full-body mass distribution; soft-tissue artifact affects kinematic estimates but is not directly simulated.
- Joint trajectories are prescribed and are not corrected in response to simulated contact loads; muscles provide whatever joint torques are required, subject to post hoc plausibility checks.
- A complete stride can be approximated as periodic; individual stride variability and bilateral asymmetry are reported rather than silently removed.
- Ground is initially flat; overground ground velocity is zero, while treadmill ground velocity is nonzero in the laboratory frame.
- Contact forces are generated by independently parameterized shoe mechanics, not force plates, force-derived gait events, or hidden stabilizers.
- Rigid foot–shoe attachment is an initial simplification, not a claim that all real shoe/foot relative motion is negligible.
- The baseline Hunt–Crossley model is a software benchmark, not a physically validated carbon-plated shoe model.
- For distributed shoe dynamics, treating the whole-body rigid-segment COM as the total COM is only valid after accounting for or bounding the shoe's deformable mass and momentum.
- Model predictions may fail to satisfy all periodic constraints; residuals are scientific outputs and must not be hidden.

## 12. Decision protocol

This scientific specification is the sole authoritative source for approved scientific and modeling decisions.

- Record substantive modeling decisions directly in this document, including their rationale, assumptions, verification requirements, and approval status.
- Use Git commits and pull requests to preserve the history of changes. Do not maintain a separate `docs/decisions.md`.
- Later explicitly approved decisions supersede earlier provisional recommendations.
- Coding agents may propose changes through pull requests but must obtain explicit human approval before treating proposed scientific decisions as approved.
- Unresolved scientific choices must remain clearly identified rather than silently resolved during implementation.
- If two approved decisions conflict, request clarification before implementing the affected functionality.

## 13. Approval status

**PARTIALLY APPROVED.** D01–D06, D19, D23 and D24 are approved. D25 records the working interpretation of the user's choice of new FE software. Repository scaffolding, full-body kinematic adapters, analytic free-flight benchmarks, and isolated Hunt–Crossley tests may proceed. Before implementing the final coupled deformable-shoe dynamics, resolve D07–D10 and D20–D21, especially total-system momentum accounting, FE coupling, 2D force scaling, and treadmill reference frame. Keep all unresolved decisions visible to coding agents.


## 14. FE architecture decision update (draft 0.4)

### 14.1 Confirmed design intent

- **D23 APPROVED:** Foam is a continuum solid, represented by finite elements with distributed mass and deformation.
- **D24 APPROVED:** Carbon plate is initially a 2D beam discretization, coupled mechanically to the foam. A 3D plate/shell formulation is a later design decision, not yet approved.
- **D25 WORKING INTERPRETATION:** "New" FE software means build a new project around a suitable existing open-source FE framework, rather than use an already-developed proprietary shoe model or implement a general FE engine from scratch. Confirm this interpretation before committing to a solver.

### 14.2 Recommended software stack (PROVISIONAL; not approved)

- **First candidate: FEniCSx + PETSc** for nonlinear solid mechanics, variational residuals, sparse Jacobians, and implicit solution of the foam FE equations. This is a *candidate*, not a verified drop-in solution for frictional contact or mixed-dimensional beam-to-solid coupling. Those features may require custom variational terms, specialized libraries, or additional implementation work.
- **Beam module:** implement/test a small 2D geometrically appropriate beam formulation, or integrate a compatible beam package after a prototype confirms coupling and boundary conditions. Verify axial/bending modes, interface force transfer, and finite-rotation assumptions. Do not assume a generic solid FE library directly supports the desired beam coupling.
- **Biomechanics:** OpenSim for anatomical kinematics and rigid-body mass/inertia extraction, wrapped behind an interface; avoid making the FE solver depend on OpenSim at every nonlinear residual evaluation if quantities can be cached or evaluated efficiently.
- **Orchestration:** Python with NumPy/SciPy and pytest; PETSc-backed nonlinear/linear solvers where appropriate. Pin versions and keep core analytic tests independent of OpenSim/FEniCSx.
- **Alternative candidate:** SfePy or another open-source FE library if a short proof-of-concept demonstrates substantially simpler implementation of the necessary solid/beam/contact combination. Make the final choice based on a benchmark, not popularity alone.

### 14.3 Coupled equations and mass accounting (REQUIRED)

A schematic coupled generalized-coordinate system is

    M(q,u) [q_ddot; u_ddot] + r_internal(q,u,q_dot,u_dot,a)
      + G(q,u)^T lambda_attach
      = f_gravity + f_ground + f_prescribed_motion,

where q represents independent floating-body coordinates, u represents FE deformation coordinates after removal of redundant rigid motions, a represents constitutive internal variables, and lambda_attach represents attachment reactions when constraints are enforced with multipliers. This is schematic only: prescribed joint coordinates must be eliminated or consistently constrained, and signs/constraint terms must be derived for the chosen discretization. Ground contact adds unilateral/frictional conditions or a documented regularization.

**Do not integrate the original six-state COM system independently of FE mass** and then append shoe dynamics. Two mathematically consistent implementation routes are permissible: (A) floating-base rigid multibody plus FE coordinates, with whole-system COM and H computed diagnostically; (B) a rigorously derived total-system COM/angular-momentum formulation with internal FE momentum and shape contributions. Route A is the **provisional recommendation** for the first fully coupled implementation because interface forces and constraints can be represented explicitly. Verify whole-system linear and angular momentum balances in either case.

### 14.4 Contact and integration (PROVISIONAL)

- Initially use a stationary rigid flat plane; later set the ground's tangential velocity to the treadmill belt speed in the laboratory frame.
- Model normal unilateral contact and tangential friction at outsole surface quadrature points or contact nodes. A regularized penalty law is acceptable for early verification; the final normal-contact algorithm (penalty, augmented Lagrangian, or complementarity) and friction law require independent approval and convergence tests.
- Start with implicit Newmark or generalized-alpha integration for the FE/rigid coupled system, with consistent interface constraints and nonlinear iterations. Verify numerical damping does not masquerade as shoe material dissipation. Explicit integration remains an alternative if stability limits and cost are favorable.
- Favor a monolithic nonlinear residual or a strongly coupled partitioned scheme with interface iterations. One-pass force exchange is not accepted for final results without demonstrated stability and conservation.
- A material-point sticking condition means zero **relative tangential velocity** to the ground; do not enforce zero velocity on the anatomical foot or all outsole points.

### 14.5 2D interpretation (SUPERSEDED BY SECTION 15)

A 2D solid continuum generally predicts forces **per unit out-of-plane thickness**. Before using its output as whole-shoe force, choose plane strain, plane stress, or a reduced effective-width approximation, and specify the physical width/integration rule. The foam's 2D solid model and plate's 2D beam model must use consistent thickness, mass, and force units. A sagittal slice is not automatically a quantitatively accurate model of a 3D shoe.

### 14.6 FE implementation gates for coding agents

1. **FE environment proof-of-concept:** install pinned framework; solve a linear elastic bar/rectangle with known displacement and force; verify mesh refinement.
2. **Dynamic solid:** free vibration of a small elastic body; verify modal frequency, total momentum and energy behavior under time refinement.
3. **Nonlinear foam:** finite-strain compression/unloading of a block; verify constitutive consistency, tangent/Jacobian, and positive material dissipation.
4. **Carbon beam:** static cantilever deflection and free vibration; verify beam mass and bending stiffness.
5. **Solid–beam coupling:** impose known displacements; verify interface continuity and equal-and-opposite reactions, including torque balance.
6. **Ground contact:** compression, release, stick/slip and moving belt; verify contact inequalities, frictional dissipation and convergence.
7. **Floating body–shoe coupling:** drop/bounce a rigid mass attached to FE shoe; verify total-system momentum, energy balance and interface work.
8. **Full prescribed-kinematics runner:** introduce full-body OpenSim adapter and bilateral FE shoes; test gait periodicity, computational cost, and sensitivity before force-plate validation.

The FE model may be reduced for initial periodic-orbit discovery, but the final reported GRFs must be computed from the approved full model or from a separately validated reduced model with quantified error. Keep measured GRFs inaccessible to the prediction/optimization modules.

### 14.7 Remaining decisions to approve before final FE coupling

**Critical, next review:**

1. **D07:** Choose floating-base-plus-FE coordinates (recommended) versus exact total-COM coordinates; define shoe mass inclusion and attachment reaction accounting.
2. **D08/D25:** Confirm the FE framework selection after a small benchmark and clarify the interpretation of "new".
3. **D21:** Effective-width 2D modeling is approved; choose plane strain versus plane stress (or justified generalized reduction), determine width independently, and enforce consistent beam/solid units (see Section 15).
4. **D08:** Choose foam constitutive family (e.g., finite-strain hyperelastic + rate-dependent viscoelasticity) and independent characterization tests.
5. **D09:** Choose outsole representation and friction/contact law, including whether outsole is a separate FE layer.
6. **D20:** Choose monolithic versus strongly coupled partitioned integration and interface constraint enforcement.

**Can follow after proof-of-concept:** precise OpenSim full-body model, anatomical foot/shoe registration, beam-to-foam bond representation, plate stiffness characterization, experimental sampling/filtering, treadmill speed convention, periodic shoe-state initialization, and predefined validation tolerances.

### 14.8 Decision status and scope control

Only the user-selected physical modeling choices are approved. All framework, constitutive, discretization, solver, and coupling recommendations above remain **PROVISIONAL**. Coding agents may implement independent benchmarks and interfaces now, but must not silently elevate a recommendation to a validated physical assumption.


## 15. Effective-width sagittal FE model — decision update (draft 0.5)

### 15.1 Approved decision and its limits

**APPROVED by user:** The initial continuum foam FE model is a two-dimensional sagittal section with an **effective out-of-plane width**, followed by eventual 3D extension. This is a dimensional-reduction strategy, **not** approval of a particular plane-stress/plane-strain constitutive assumption, numerical width, or calibration method. The final FE architecture remains distributed dynamic solid foam plus a 2D beam carbon plate; both treadmill and overground running remain in scope.

### 15.2 Mathematical convention (historical constant-width benchmark; superseded for final model by Section 16)

Let `f_2D` and `m_2D` denote the integrated in-plane force and sagittal moment **per unit out-of-plane width**, respectively, for a 2D continuum formulation. For a constant independently specified effective width `b_eff` in meters:

    F_total = b_eff * f_2D
    M_total = b_eff * m_2D
    M_foam_total = b_eff * M_foam_per_width
    K_foam_total = b_eff * K_foam_per_width

Apply the same width to continuum mass, inertia, internal forces, damping, external loading, and contact traction integration. If the FE package accepts a thickness parameter, **use that thickness once**; do not multiply assembled outputs by `b_eff` again. Track units explicitly in tests: N/m times m gives N; kg/m times m gives kg; N (moment per width) times m gives N·m.

A uniform `b_eff` is retained ONLY as a numerical benchmark. The approved production 2D model uses longitudinally varying `b_eff(X)` in the reference configuration, with consistent mass, stiffness, and load integration as defined in Section 16. Do not fit width to held-out GRFs. Establish it from independent geometry or mechanical characterization, or propagate a prespecified uncertainty range.

The carbon plate's 2D beam is a separate one-dimensional structural representation. Specify whether its section properties (`EA`, `EI`, mass per length) describe the **whole plate** or are **per unit width**. If whole-plate properties are used, **do not multiply by foam effective width**. Its bond to the foam must transmit equal-and-opposite forces and moments without double-counting mass or stiffness.

### 15.3 Out-of-plane material assumption (UNRESOLVED)

- **Plane strain:** epsilon_zz = 0; can overconstrain lateral foam expansion and increase apparent stiffness.
- **Plane stress:** sigma_zz = 0; requires an appropriate finite-strain constitutive reduction and may permit lateral expansion but does not recover full 3D stress fields.
- **Generalized plane strain / calibrated reduction:** possible alternative if independent tests or a small 3D benchmark justify it.

The effective width does **not** decide among these. For initial verification, implement a linear-elastic plane-stress and plane-strain rectangle as separate reference benchmarks; choose the nonlinear foam reduction only after material/geometry review. A 2D model cannot predict medial-lateral COP, shoe torsion, or transverse plate bending.

### 15.4 Contact, ground motion, and coupling implications

The outsole-to-ground contact integration must use the same out-of-plane scaling convention as the continuum. Frictional tractions and normal contact tractions should be integrated consistently to total forces and sagittal moments. For treadmill simulations, compute slip relative to the belt velocity, not relative to the laboratory frame. For a stationary floor, belt velocity is zero.

Shoe FE inertia must be included exactly once in whole-system momentum. The provisional preferred fully coupled implementation remains floating-base multibody coordinates plus independent FE coordinates with explicit foot–shoe attachment constraints, not a six-state human-only COM integrator with shoe mass appended afterward. Revisit the exact total-COM formulation only after a consistent reduction is derived.

### 15.5 Required verification tests

1. **Width scaling:** For a linear elastic benchmark under prescribed displacement, doubling `b_eff` doubles total reaction, mass, and assembled stiffness while leaving displacement unchanged (when no competing fixed total loads are imposed).
2. **Unit bookkeeping:** Verify per-width and total force, moment, mass, and inertia conversion; test that the solver thickness is applied exactly once.
3. **Beam coupling:** Verify whole-plate `EI` is not multiplied by `b_eff`, and that the interface conserves force, moment, and work.
4. **Material reduction:** Compare plane-stress and plane-strain compression predictions against analytical small-strain solutions and independent material tests.
5. **Contact:** Verify outsole normal and tangential force integration, including belt-relative slip and frictional dissipation.
6. **Mesh/time convergence:** Verify force waveforms and deformation energy under mesh refinement and time-step reduction; quantify 2D reduction error with a small 3D benchmark when feasible.
7. **Parameter sensitivity:** Sweep independently justified `b_eff` and constitutive parameters, keeping measured validation GRFs out of optimization.

### 15.6 Decision register update (historical status; Section 16 supersedes D21c/D21d)

| ID | Decision | Status | Next action |
|---|---|---|---|
| D21a | Initial sagittal solid uses effective-width 2D reduction | **APPROVED** | Implement dimensional convention and unit tests |
| D21b | Plane stress vs plane strain vs generalized reduction | **OPEN** | Compare foam lateral expansion and independent compression tests |
| D21c | Numerical effective width / longitudinal width variation | **OPEN** | Define geometry-based or independent-test procedure |
| D21d | Carbon beam properties represent whole plate or per-width plate | **OPEN** | Establish measured section and mass convention |
| D08 | FE framework and nonlinear foam constitutive law | **PROVISIONAL** | Small benchmark and independent material characterization |
| D09 | Outsole FE/contact/friction formulation | **OPEN** | Define outsole layer and contact regularization |
| D20 | Monolithic vs iterated partitioned coupling | **PROVISIONAL** | Benchmark stability, energy and computational cost |
| D07 | Fully coupled floating-base vs exact total-COM coordinates | **PROVISIONAL** | Derive consistent mass and momentum accounting |

**Approval gate:** Coding agents may implement the effective-width interfaces and isolated linear benchmarks, but must not select a foam plane condition, fit effective width to GRFs, or treat 2D outputs as quantitatively validated whole-shoe predictions without explicit approval and independent checks.


## 16. Variable-width foam and whole-plate beam — decision update (draft 0.6)

### 16.1 Approved and unresolved decisions

| ID | Choice | Status |
|---|---|---|
| D21a | Effective-width sagittal 2D continuum foam | **APPROVED** |
| D21b | Plane stress versus plane strain versus another justified reduction | **OPEN**; no default for final nonlinear foam |
| D21c | Longitudinally varying effective width `b(X)` | **APPROVED**; numerical values and provenance remain open |
| D21d | Whole-plate carbon beam sectional properties (`EA`, `EI`, mass per length) | **APPROVED**; numerical values and beam theory remain open |

This section supersedes the constant-width production assumption and the D21c/D21d statuses in Section 15. Constant-width models remain permitted as isolated unit-test benchmarks.

### 16.2 Variable-width continuum equations and numerical convention

Let `X` denote the **reference-configuration** heel-to-toe coordinate and `b(X) > 0` an independently specified effective out-of-plane width in meters. Let `Omega_0` be the reference sagittal cross-section, `rho_0` reference volumetric density, `u` the in-plane displacement field, `F` the deformation gradient, and `Psi(F, alpha)` the stored energy density per reference volume (with material internal variables `alpha`). Under the chosen and separately documented 2D constitutive reduction:

    U_foam = integral_Omega0 b(X) Psi(F, alpha) dA
    T_foam = 1/2 integral_Omega0 rho_0 b(X) |u_dot|^2 dA
    M_ij = integral_Omega0 rho_0 b(X) N_i N_j dA
    f_int,i = integral_Omega0 b(X) [B_i : P] dA

`P` and `B_i` must be defined consistently with the finite-strain weak form. The above expressions are schematic and do not by themselves choose a plane-stress or plane-strain constitutive model. Viscous and internal-variable contributions require the same width weighting. At each element quadrature point, evaluate `b(X_q)` in reference coordinates; never multiply already width-integrated total forces or masses by width again. Specify whether the selected FE framework treats a 2D problem as unit-thickness or allows variable thickness, and validate its actual assembly behavior.

For outsole boundary tractions, the physically correct reduced contact integral requires a separately justified *contact-width* convention. It may be approximated by `b(X)` initially, but the foam effective width and actual ground-contact width are not automatically identical. Contact forces, tangential friction, and contact moments must use one consistent total-force convention. Include the moving-belt velocity in treadmill slip kinematics.

**Physical caveat:** `b(X)` is a reduced-model weighting, not a complete representation of lateral foam bulging, edge effects, three-dimensional Poisson coupling, torsion, or spatially varying pressure across shoe width. Geometric outsole/foam width is a starting estimate, not proof of mechanical equivalence. A rapidly varying `b(X)` may require finer longitudinal mesh resolution; continuity or smooth interpolation must be documented.

### 16.3 Whole-plate beam convention

The beam represents the **entire carbon plate**, with sectional axial rigidity `EA(X)` in N, flexural rigidity `EI(X)` in N m^2, and line mass `mu(X)` in kg/m. These may vary along the plate and must be measured or independently inferred. Do **not** multiply these whole-plate properties by `b(X)`. If a library expects per-unit-width beam properties, convert exactly once and document the transformation. Beam-to-foam coupling must conserve equal-and-opposite interface forces and moments and must not double-count the plate mass. The beam theory (Euler–Bernoulli versus shear-deformable Timoshenko), finite rotation formulation, plate curvature, and bond/embedding formulation remain **OPEN**.

### 16.4 Required verification gates

1. **Constant-width recovery:** Setting `b(X)=b0` must recover the Section 15 constant-width benchmark for mass, stiffness, forces, and moments.
2. **Variable-width analytic check:** For a small-strain axial strip with known variable area, compare FE extension against `delta = integral F/[E A(X)] dX` with a clearly specified plane reduction and boundary conditions.
3. **Quadrature/mesh convergence:** Confirm that variable width is integrated at quadrature points and that reaction, total mass, strain energy, and displacement converge with mesh refinement.
4. **Unit consistency:** Verify `rho_0 b(X) dA` produces kg, internal-force assembly produces N, and external moment assembly produces N m; verify no duplicate thickness multiplier.
5. **Whole-plate beam check:** Recover analytic beam bending and axial benchmarks using whole-plate `EI`, `EA`, and line mass independent of foam width.
6. **Interface action–reaction:** Test force, moment, work, and momentum transfer between beam, foam, foot attachment, and ground.
7. **Independent geometry check:** Compare the integrated reduced foam mass `integral rho_0 b(X) dA` with measured shoe-component mass, while excluding plate/outsole masses counted elsewhere.
8. **Constitutive sensitivity:** Keep both plane-stress and plane-strain small-strain verification models available. Do not select the final nonlinear reduction by fitting held-out GRFs.

### 16.5 Next decisions, ordered by impact

- **N1 — Width definition and measurement:** Is `b(X)` based on outsole width, midsole width, foam volume divided by sagittal area, or a mechanically equivalent width? How is it measured/interpolated, and is contact width modeled separately?
- **N2 — Out-of-plane foam response:** Which nonlinear plane-stress/plane-strain/generalized reduction is supported by independent material tests and 3D comparison?
- **N3 — Foam constitutive law and experiments:** Select compressible finite-strain hyperelasticity, rate-dependent viscoelasticity, material tests, density, and temperature/rate range.
- **N4 — Carbon beam:** Choose Euler–Bernoulli versus Timoshenko, whole-plate `EI(X)`/`EA(X)`/`mu(X)`, and foam bonding or embedding treatment.
- **N5 — FE framework and coupling:** Benchmark candidate open-source solvers for variable-thickness nonlinear solid dynamics, embedded beams, unilateral frictional contact, and implicit time integration; then choose monolithic or strongly coupled partitioned integration.
- **N6 — Outsole contact:** Decide whether outsole is a separate deformable material, a boundary layer, or an effective contact law; specify contact-width weighting and ground friction characterization.
- **N7 — Whole-system inertia:** Confirm floating-base multibody plus FE state formulation, shoe mass accounting, and consistency with total COM and angular momentum.
- **N8 — Periodicity with FE states:** Decide how to initialize and periodically constrain large FE displacement, velocity, and viscoelastic internal-variable fields without fitting held-out GRFs.

### 16.6 Approval and coding-agent scope

Coding agents **may** implement variable-width FE quadrature, linear-elastic plane-stress and plane-strain benchmarks, whole-plate linear beam benchmarks, and the associated dimensional and conservation tests. They **must not** silently choose a production nonlinear constitutive reduction, infer effective width from held-out GRFs, change whole-plate properties into per-width values, or claim the 2D model captures lateral mechanics. Record future scientific decisions in accordance with the decision protocol in Section 12.


## 17. Measured midsole width and bonded plate–foam interface — decision update (draft 0.7)

### 17.1 Decisions confirmed by user

| ID | Decision | Status |
|---|---|---|
| D21e | Define the longitudinally varying effective width `b(X)` initially from **measured midsole width** | **APPROVED** |
| D08f | Foam constitutive behavior, including plane stress versus plane strain and viscoelastic law | **OPEN — explicitly undecided** |
| D22 | Assume **perfect bonding** between the carbon-plate beam and foam in the initial model | **APPROVED for initial model** |

This section supersedes the corresponding open entries in Sections 14–16. Other approved choices remain unchanged: 2D first, full body, initially rigid foot–shoe attachment, dynamic solid FE foam, whole-plate beam stiffness and mass, both running surfaces, and least-squares periodicity with residual reporting.

### 17.2 Midsole geometry measurement and dimensional reduction

- Define `X` along the unloaded/reference heel-to-toe direction. Record longitudinal station positions, measured midsole widths `b_measured(X_i)`, measurement method, measurement uncertainty, and whether each width includes flanges or non-load-bearing features.
- Construct a documented positive, sufficiently smooth interpolant `b(X)`; do not extrapolate beyond measured geometry without a stated rule. Preserve reference-coordinate evaluation at quadrature points and verify the total foam mass against an independently measured shoe-component mass when possible.
- **Approved geometry convention is not proof of mechanical equivalence.** A measured geometric width may not capture transverse bulging or effective load-bearing width. Do not tune `b(X)` using held-out force-plate GRFs. Use independent component tests or 3D benchmark simulations to assess the reduction.
- Define a separate outsole/ground *contact width* `b_contact(X)` when contact traction is reduced to 2D. Equality `b_contact(X)=b(X)` is an **unapproved provisional simplification**, not a physical identity.
- The choice between plane stress, plane strain, generalized plane strain, or another justified reduction remains open; a variable width does not resolve it.

### 17.3 Perfectly bonded carbon plate

- Initial physical assumption: no plate–foam interfacial slip, opening, or debonding. Adhesive-layer compliance and failure are outside the initial scope.
- Use the **whole-plate** sectional properties `EA(X)`, `EI(X)`, and `mu(X)` without multiplying them again by foam width.
- The numerical coupling must transmit equal-and-opposite interface forces and bending moments and maintain kinematic compatibility. Translational node tying alone may not correctly constrain beam rotations or bending; select and verify an embedded-beam or equivalent consistent coupling formulation.
- Avoid double counting plate volume/mass in the foam solid mesh. If plate volume displaces foam, document the excluded foam region and its mass.
- Beam theory (Euler–Bernoulli vs Timoshenko), finite rotations, bond discretization (embedded constraints, mortar, Lagrange multipliers, etc.), and how to handle plate termination remain **OPEN numerical decisions**.

### 17.4 Verification tests newly required

1. **Geometry interpolation:** Reproduce measured widths at stations; verify positivity, units, endpoints, and mesh-independent width integration.
2. **Mass accounting:** Compare assembled foam and plate mass against geometry/density integrals; check that plate mass and volume are not double counted.
3. **Bond patch test:** Under compatible rigid motion and uniform strain, demonstrate no spurious interface forces and correct constraint satisfaction.
4. **Bond force and moment balance:** Verify equal-and-opposite interface reactions and convergence of beam bending transfer to foam.
5. **Width sensitivity:** Vary geometry within independently specified measurement uncertainty without fitting held-out GRFs.
6. **Material-law neutrality:** Keep both plane-stress and plane-strain linear benchmarks until the production nonlinear foam law is approved.

### 17.5 Next unresolved choices (ordered for review)

1. **Foam experimental characterization:** Which compression, unloading, shear, and strain-rate data can be obtained? Are there multiple foam regions/materials? This should inform the nonlinear constitutive law and plane reduction.
2. **Outsole representation:** Explicit deformable outsole layer versus foam boundary with an effective contact law; separately define contact width and friction law.
3. **Plate–foam bond implementation:** Choose beam theory and a verified coupling method, including rotations, plate endpoints, and any material overlap.
4. **FE library and integration:** Benchmark candidate open-source frameworks on nonlinear solid, beam, bond, and unilateral frictional contact tests; select implicit/explicit time stepping based on convergence and cost.
5. **System inertia and coupling:** Define whether the global COM is total runner-plus-shoe COM, and derive a fully consistent rigid-body/FE momentum balance without double counting shoe inertia.
6. **Periodic FE state handling:** Define periodic deformation and internal-variable states and left/right stride symmetry; evaluate multiple shooting or model reduction if full FE shooting is too expensive.
7. **Experimental geometry and registration:** Specify foot-to-shoe attachment coordinates, midsole width measurement protocol, treadmill belt-frame conventions, and independent validation metrics.

**Agent approval gate:** Coding agents may implement measured-width data structures, geometry interpolation, isolated solid and beam benchmarks, and ideal-bond patch tests. They must not silently select a production foam constitutive law, assume the outsole contact width equals midsole width, or treat a particular beam–solid constraint method as approved without review.

## 18. Outsole boundary, multiple foams, and advanced material testing — decision update (draft 0.8)

### 18.1 Approved choices (user selections, 2026-11-04)

| ID | Decision | Status | Scope |
|---|---|---|---|
| D09a | Represent outsole–ground interaction as a contact law applied at the exterior foam/shoe boundary, without a separate deformable outsole FE layer in the initial model | **APPROVED** | An effective boundary law may represent surface traction, friction, and any omitted outsole response, but its physical parameters and validity remain to be specified. |
| D22 | The shoe has multiple distinct foam materials or regions | **APPROVED** | Mesh/material-region labels and independent parameter sets are required; number, geometry, and interfaces remain open. |
| D23 | Advanced independent material characterization is feasible: compression, shear, and multiple strain rates | **APPROVED as testing capability** | This does **not** mean data already exist or select a constitutive law. Include unloading/reloading, cyclic response, and temperature where practical. |

These selections supersede older open-status statements for outsole representation, number of foam regions, and testing capability in Sections 11, 14, 16, and 17. All other approved choices remain in force: 2D first then 3D; full-body prescribed joint motion; initially rigid foot–shoe attachment; distributed dynamic FE shoe; solid foam elements; whole-plate beam elements; perfect plate–foam bond; measured longitudinally variable midsole width; both overground and treadmill; least-squares periodicity with explicit residual reporting; measured GRFs reserved for validation.

### 18.2 Boundary-contact interpretation and caveats

- Apply normal contact traction and tangential friction to the exterior boundary of the shoe continuum. Do not create a separate outsole FE volume in the initial model. The surface geometry and contact reference offset must be defined independently of force-plate measurements.
- A *boundary contact law* is not a decision to omit outsole friction, surface compliance, or energy dissipation. Specify which effects are included in the effective boundary law and which are explicitly excluded. Any outsole mass omitted from FE solids must be included consistently in system mass/inertia if material to accuracy.
- Use a separate contact-width function `b_contact(X)` or justified contact quadrature weighting. Do **not** silently equate it to measured midsole width `b(X)`. Boundary forces and moments must be integrated into the total external wrench exactly once.
- For stationary ground use zero surface velocity; for treadmill ground use belt-relative contact velocity and consistent laboratory-frame/ground-frame work accounting.
- Keep normal unilateral contact, tangential friction, stick/slip transition, and loss/reestablishment of contact as separately testable mechanisms. Final friction regularization and normal contact enforcement remain OPEN.

### 18.3 Multiple foam regions

- Assign each solid element an explicit material-region identifier and independently sourced material parameters. Record reference geometry, density, temperature, manufacturing orientation if relevant, and inter-region boundaries.
- Unless independently approved, do not assume distinct foams share a constitutive law or parameter values. Inter-foam bonding is **OPEN** (perfectly bonded may be an initial *provisional* benchmark only).
- Plate material and plate-occupied volume must not be double-counted as foam; similarly avoid double counting any omitted outsole mass.
- Preserve a reproducible mapping from tested specimens and batch identifiers to FE material regions.

### 18.4 Independent material-test program (planned; not yet completed)

For each distinct foam region/material, seek specimens and test: (a) quasi-static compression over relevant strains with loading/unloading, (b) cyclic compression and hysteresis, (c) shear under relevant strains, (d) multiple deformation rates covering the expected gait/contact range, and (e) repeatability across specimens. Record specimen dimensions, orientation, preconditioning, temperature, loading history, and raw force/displacement or stress/strain histories. Where possible include relaxation/creep tests to distinguish rate dependence and time dependence. Test protocols and acceptance criteria require approval before data collection.

Use these *independent* material tests to compare candidate finite-strain constitutive laws and choose between plane-stress, plane-strain, generalized-plane-strain, or other reduction. Do not infer a production foam law solely from one monotonic compression curve. Never fit material/contact parameters to held-out running force-plate GRFs.

### 18.5 Additional verification and validation gates

1. **Boundary-only contact:** Contact loads vanish in separation, normal reaction is non-tensile, and contact forces/moments equal integrated boundary tractions in both overground and moving-belt cases.
2. **Contact-width scaling:** Confirm traction integration, mass/inertia bookkeeping, and mesh convergence with nonuniform `b(X)` and independently specified `b_contact(X)`.
3. **Multiple materials:** Patch tests with equal properties across region labels; piecewise-property layered benchmarks; correct density and mass assembly; interface force balance.
4. **Material identification:** Parameter recovery from synthetic compression/shear/rate data; held-out *material* test prediction; thermodynamic admissibility/nonnegative dissipation for passive laws.
5. **Coupled dynamics:** Verify total runner-plus-shoe linear and angular momentum balances and action–reaction at rigid foot attachment and plate–foam interfaces.
6. **No validation leakage:** Programmatic checks that force-plate channels cannot enter shoe parameter fitting, contact-state determination, periodic initial-state estimation, or trajectory tracking for held-out trials.

### 18.6 Remaining decisions, prioritized

**R1 — Foam-region definition.** How many distinct foams are present, how are their geometries and interfaces identified, and are foam–foam interfaces perfectly bonded? (Geometry and bonding are independent decisions.)

**R2 — Material-test protocol and constitutive selection.** Which exact compression/shear/cyclic/relaxation tests, strain and strain-rate ranges, temperatures, sample orientations, and replication counts will be used? Which candidate finite-strain constitutive/viscoelastic laws and admissibility criteria will be compared? Plane stress vs plane strain remains OPEN.

**R3 — Ground-contact boundary physics.** What is the actual contacting surface geometry, `b_contact(X)`, normal enforcement method (penalty/augmented Lagrangian/complementarity), friction law (static/kinetic/velocity dependence), and surface dissipation? How are contact parameters measured independently?

**R4 — FE software choice.** Benchmark candidate maintained open-source libraries for 2D nonlinear finite-strain multi-material solids, embedded/attached beams, transient dynamics, and frictional boundary contact. The specific library is NOT yet approved.

**R5 — Numerical coupling and inertia.** Select monolithic vs partitioned rigid-body/FE coupling, time integration, mesh/time-step tolerances, and a consistent total-system COM/momentum treatment. The original six-state rigid-body formulation is a benchmark, not automatically the final coupled equation set.

**R6 — Plate–foam implementation.** Choose beam theory, finite-rotation treatment, embedding/bond constraints, and plate termination behavior; perfect physical bonding is approved but a numerical constraint implementation is not.

**R7 — Periodic FE states.** Determine periodic conditions for FE displacement, velocity, and material internal variables; left/right shoe state matching; and whether full-state shooting is feasible or requires multiple shooting/reduction.

**R8 — Experimental registration and validation protocol.** Specify anatomical foot–shoe registration, measured midsole and contact geometry, subject-specific inertial inputs, treadmill belt speed/frame conventions, preprocessing, withheld force-plate channels, and prespecified validation metrics/tolerances.

### 18.7 Agent implementation boundary

**Approved to implement now:** multi-region mesh/data structures, region-specific material interfaces, independent linear-elastic layered benchmarks, boundary-only unilateral contact and friction *test implementations* with explicitly provisional parameters, material-test data ingestion and synthetic parameter-recovery tests, and existing COM/Hunt–Crossley benchmarks.

**Requires further approval:** final foam constitutive law, foam–foam interface physics, outsole contact/friction law, FE framework, beam–solid numerical coupling, full FE/multibody integrator, and production periodic FE shooting. No coding agent should infer these from convenience or fit them using held-out GRFs.

**Document status:** Draft 0.8 — approved choices recorded; unresolved physical and numerical decisions remain open. Earlier sections are retained as historical rationale; Section 18 takes precedence where statuses conflict.


## 19. Initial state-free foam dissipation — decision update (draft 0.9)

### 19.1 Approved choice (2026-11-04)

**D24 — APPROVED:** Begin with a state-free, rate-dependent viscous stress contribution to the foam's elastic stress, rather than fractional viscoelasticity or generalized Maxwell/Prony branches. Motivation: limited independent data for identifying many viscous parameters and the desire to avoid additional constitutive memory states in periodic shooting. This is an **initial implementation decision**, not evidence that state-free viscosity reproduces the shoe's complete relaxation, hysteresis, or metabolic effects.

**Still OPEN:** the nonlinear elastic strain-energy function, objective finite-strain viscous stress law, number and sharing of viscosity parameters across distinct foam regions, plane-stress/plane-strain reduction, and final parameter values. Multiple foam materials remain approved; one common damping parameter is a possible low-parameter *candidate*, not an approved assumption.

### 19.2 Provisional candidate constitutive law (not yet approved)

In reference variables, define `F = I + Grad_X(u)`, `C = F.T @ F`, `E = (C-I)/2`, and `E_dot = (F_dot.T @ F + F.T @ F_dot)/2`. A simple objective, nonnegative-dissipation example is

```
P = dPsi(F, material_region)/dF + F @ S_visc
S_visc = 2 * eta * E_dot,   eta >= 0
D_visc = S_visc : E_dot = 2 * eta * (E_dot : E_dot) >= 0
```

Here `P` is first Piola–Kirchhoff stress and `S_visc` is second Piola–Kirchhoff stress. This is a **benchmark candidate**, not a universal foam law; large-compression behavior, volumetric viscosity, dimensional reduction, and material frame conventions must be checked. A scalar `eta` is only an initial parsimonious option. A more appropriate positive-semidefinite tensor viscosity may be necessary after independent shear/compression tests. Do not substitute Rayleigh/global numerical damping for physical material dissipation without a separate justification.

### 19.3 Consequences for FE states and shooting

- State-free viscosity requires current deformation and deformation rate, so it adds **no independent constitutive-history variables** at integration points.
- The dynamic FE model **still** contains nodal displacements and velocities, plus global floating-body states; these remain part of the periodic boundary-value problem. State-free viscosity does not make full FE shooting low-dimensional.
- A passive shoe can dissipate energy while returning to periodic FE displacement and velocity fields. Track `int P_visc : F_dot dV dt` consistently with the adopted reference formulation and report it separately from contact friction losses.
- Prescribed joint trajectories can supply mechanical work. Do not impose zero net joint work or equate shoe energy return directly to metabolic cost.
- Constitutive choice must not be tuned using held-out human force-plate GRFs.

### 19.4 Implementation and verification gates

1. Implement a purely elastic reference material and verify rigid-motion objectivity, zero stress for rigid rotations where appropriate, patch tests, and elastic energy conservation.
2. Add the viscous contribution as a separate, swappable constitutive component; test zero viscous stress at zero strain rate and frame invariance under superposed rigid rotations.
3. Verify nonnegative integrated viscous dissipation under synthetic cyclic compression and shear, and zero dissipation when `eta=0`.
4. Verify stress units, consistent 2D variable-width scaling, force/tangent derivatives, mesh and time-step convergence, and solver stability.
5. Fit a minimal number of viscosity parameters using independent material tests, then evaluate cyclic hysteresis and rate dependence on held-out *material* tests. Report uncertainty and failure to capture relaxation or long-memory effects.
6. Retain fractional and relaxation-branch laws as future alternatives only if independent measurements show systematic inadequacy of the state-free law.

### 19.5 Remaining decisions for the next review

- **M1:** Choose an initial elastic model for compressible foam (and specify which material tests can identify it).
- **M2:** Choose the viscous formulation: scalar objective finite-strain viscosity versus separate volumetric/deviatoric terms; decide whether parameters are per foam region or shared initially.
- **M3:** Choose plane stress, plane strain, or an alternative reduction based on independent material evidence.
- **M4:** Define material test conditions, fitting/held-out splits, and tolerances for hysteresis-loop area, force curves, and rate dependence.
- **M5:** Resolve foam–foam interface bonding, FE framework, beam–solid numerical coupling, boundary friction, and the coupled FE/multibody time integrator as previously listed in Section 18.

**Agent approval gate:** Agents may implement an isolated state-free viscous constitutive benchmark and its thermodynamic tests. They may not select a production elastic energy, assume a final viscosity parameterization, or use force-plate GRFs to identify material parameters without explicit scientific approval.

**Document status:** Draft 0.9. Section 19 supersedes earlier statements that the initial dissipative foam law is wholly undecided; the precise elastic and viscous constitutive formulas remain provisional.


## 20. Decision update: hyperfoam elastic constitutive family (v1.0)

**D25 — APPROVED:** Use a **compressible hyperfoam-type finite-strain strain-energy potential** as the initial elastic constitutive family for each solid foam region, combined with the previously approved **state-free objective viscous stress** (D24). The hyperfoam family is approved; **no specific potential, parameter count, volumetric form, or coefficients have yet been approved**. This section supersedes earlier statements that the initial elastic *family* is undecided, but does not supersede open questions about plane stress versus plane strain, parameter identification, or numerical implementation.

### 20.1 Candidate mathematical form — provisional, not approved

A common compressible Ogden-type hyperfoam family is written in terms of the principal stretches `lambda_i` and volume ratio `J = lambda_1 lambda_2 lambda_3`:

`W = sum_{p=1}^N (2 mu_p / alpha_p^2) [lambda_1^alpha_p + lambda_2^alpha_p + lambda_3^alpha_p - 3 + (J^(-alpha_p beta_p) - 1)/beta_p]`.

This is an **illustrative parameterization only**; different FE packages use different hyperfoam definitions and parameter conventions. The limiting case `beta_p -> 0` requires a mathematically consistent evaluation. Before coding, choose one published/solver-specific form, derive or verify its stress and consistent tangent, and document units, stability constraints, and the mapping between its parameters and independent test data. The volumetric penalty must be consistent with foam compressibility and lateral deformation. The model must support multiple foam regions with independent parameter sets.

### 20.2 Dimensional reduction and width

The approved measured longitudinal midsole width `b(X)` multiplies the **reference-volume** energy, inertia, and weak-form contributions at quadrature points. The 2D model still requires an explicit out-of-plane closure. **Plane stress, plane strain, or another reduction remains OPEN.** In particular, plane stress for a compressible hyperfoam requires solving for the out-of-plane stretch so that the transverse stress vanishes; it is not obtained merely by deleting the transverse stretch term. The 2D effective-width approximation must be tested against independent mechanical measurements and eventually 3D benchmarks. Do not double-count width in whole-plate beam stiffness `EI` or mass per length.

### 20.3 Dissipation and energy

The elastic hyperfoam component derives from stored energy `W(F)` and must contribute **zero irreversible dissipation**. The separately implemented viscous component must be objective and have nonnegative dissipation under the adopted stress/strain-rate pairing. No additional material-memory variables are introduced initially. FE nodal displacements and velocities remain dynamic states and must still satisfy periodicity (or a documented approximate periodic residual). State-free viscosity may fail to reproduce relaxation and delayed recovery; assess that limitation on held-out material tests.

### 20.4 Verification and material identification

1. Implement the hyperfoam material as a standalone constitutive module before coupling to contact or OpenSim.
2. Test undeformed zero stress, rigid-body rotation objectivity, principal-stretch responses, compressive/tensile/shear paths, and consistent tangent against numerical differentiation.
3. Verify energy-stress consistency (`P = dW/dF`), finite-strain stability in the expected deformation range, and positive Jacobian `J` throughout valid simulations.
4. Compare one-term versus higher-order candidate potentials using independent compression, lateral strain/volume change, and shear measurements. Select model complexity based on held-out material data, not running GRFs.
5. Verify width-weighted force, mass, and energy assembly, and perfectly bonded beam–foam patch tests.
6. With state-free damping enabled, test passive cyclic energy loss, rate sensitivity, and convergence of time integration.

### 20.5 Remaining decisions and approval gates

- **H1 — Hyperfoam parameterization:** Which exact published/FE-solver strain-energy form and how many terms (`N`)? Provisional recommendation: start with one term, escalate only if independent material data require it.
- **H2 — Out-of-plane closure:** Plane stress, plane strain, or generalized reduction? Still open.
- **H3 — Material data:** For each foam region, what compression, lateral strain/volumetric response, and shear tests are available, and over what strains and rates?
- **H4 — Viscous law:** Select objective stress/rate pairing and minimal parameterization, including whether viscosity is shared across foam regions.
- **H5 — Stability:** Establish parameter admissibility, locking/near-incompressibility treatment if relevant, and allowable deformation ranges.
- **H6 — Implementation:** Select FE framework based on nonlinear hyperfoam support, consistent tangents, mixed beam/solid coupling, contact, and dynamic integration.

**Agent approval gate:** Coding agents may implement and verify an isolated *candidate* one-term hyperfoam constitutive module behind a swappable interface, with parameters labeled illustrative. They must not treat a particular hyperfoam potential, number of terms, out-of-plane reduction, or fitted coefficients as approved; nor use held-out running GRFs for material identification.

**Document status:** Draft 1.0. D25 approves the hyperfoam elastic **family** and retains D24's initial state-free viscous damping choice. All unresolved decisions above remain provisional.


## 21. Decision update: one-term hyperfoam initial model (v1.1)

**D26 — APPROVED:** Implement **one term (`N = 1`)** of a compressible hyperfoam elastic strain-energy model for each foam material region in the initial finite-element implementation. Retain the previously approved state-free, objective viscous damping contribution (D24). The material interface may support more terms in a future version, but the initial production candidate must have one term. This decision supersedes the open term-count item H1 in Section 20 and earlier statements that the number of terms is undecided.

### 21.1 Approved versus provisional

| Item | Status | Implementation implication |
|---|---|---|
| Compressible hyperfoam elastic family | **APPROVED (D25)** | Nonlinear finite-strain stored energy for foam solids. |
| One hyperfoam term initially | **APPROVED (D26)** | Set `N = 1` for initial constitutive implementation; do not silently add terms. |
| State-free viscous damping | **APPROVED (D24)** | No additional constitutive-history states; nodal FE displacement/velocity states still required. |
| Multiple foam regions | **APPROVED (D22)** | Independent parameter sets for each foam material. |
| Exact one-term hyperfoam energy expression and parameter convention | **OPEN** | Choose and document a specific published form, units, and volumetric behavior before production coding. |
| Plane-stress versus plane-strain versus alternative 2D closure | **OPEN** | Both verification cases may be implemented; do not assume one is physically validated. |
| Viscous stress formula and coefficients | **PROVISIONAL / OPEN** | Require objectivity, nonnegative dissipation, and independent characterization. |
| Foam–foam interfaces | **OPEN** | Perfect bonding is not yet an approved assumption for interfaces between different foam regions. |
| FE framework, integrator, contact law and coupling | **OPEN** | Benchmark before final selection. |

### 21.2 Constitutive definition and safeguards

At each foam integration point use the additive stress split

`P(F,F_dot) = dW_hyperfoam^(N=1)(F; parameters)/dF + P_viscous(F,F_dot; parameters)`.

This expression defines the *architecture*, not the exact hyperfoam potential. One-term hyperfoam is not synonymous with incompressible one-term Ogden elasticity. In particular, choose a **compressible hyperfoam** definition with an explicit volumetric response and verify its behavior under large compression and lateral deformation. The chosen FE library's hyperfoam conventions must be checked against the published potential before transferring parameters. Do not invent a bulk modulus or Poisson ratio by assuming incompressibility.

Use the independently measured longitudinal midsole width `b(X)` consistently in foam reference-volume quadrature, inertia and contact loads. Whole-plate beam `EI`, `EA`, and line mass are whole-plate quantities and must not be multiplied by `b(X)` again. The plate remains perfectly bonded to the foam in the initial model; the outsole remains a boundary contact law. These earlier approvals are unchanged.

### 21.3 Required independent verification

1. **Zero-deformation reference:** Confirm stress-free reference configuration if specified by the chosen potential, and verify units and parameter admissibility.
2. **Energy/stress consistency:** Compare analytic or automatic-differentiation stress against finite differences of the one-term stored energy.
3. **Consistent tangent:** Check constitutive Jacobian against finite differences or automatic differentiation at large compression and shear.
4. **Objectivity:** Verify elastic and viscous stress transform correctly under superposed rigid rotations.
5. **Compression and lateral response:** Verify compressibility and out-of-plane closure using prescribed homogeneous deformation tests; include near-singular compression guards.
6. **Zero-viscosity limit:** Recover purely elastic, reversible cycles and zero viscous dissipation.
7. **Viscous passivity:** Demonstrate nonnegative dissipation under cyclic compression and shear for the chosen stress-rate pairing.
8. **Independent data holdout:** Fit constitutive parameters only on material tests, then evaluate withheld loading amplitudes, rates and shear/compression paths; report force error and energy-loss error.
9. **Width scaling and multi-material tests:** Confirm variable-width quadrature and independent material regions reproduce analytically tractable benchmark results.

### 21.4 Next scientific decisions, ordered by implementation impact

**C1 — Exact one-term hyperfoam definition.** Choose a published compressible hyperfoam potential and parameter conventions (including volumetric compressibility and admissible parameter ranges). This is the next decision required before a production constitutive implementation.

**C2 — Two-dimensional out-of-plane closure.** Choose plane stress, plane strain, or another reduction using independent tests and 3D reference calculations. For plane stress, explicitly solve for the out-of-plane stretch at each integration point.

**C3 — State-free viscous law.** Approve the precise objective stress-rate formulation, minimal coefficient set, and whether different foam regions have independent viscous parameters. Avoid introducing unidentifiable parameters.

**C4 — Foam–foam bonding.** Decide whether interfaces between different foam materials are perfectly bonded or require an interface model; distinguish this from the already approved plate–foam perfect bond.

**C5 — Material identification protocol.** Define sample orientations, compression/shear ranges, strain rates, preconditioning, temperature, repeats, and held-out tests; document which parameters are identifiable.

**C6 — FE framework and nonlinear solution.** Benchmark candidate open-source frameworks on one-term hyperfoam, variable-width integration, embedded beam coupling, unilateral frictional contact, and implicit transient dynamics.

**C7 — Periodic FE initialization.** Specify whether to use repeated-cycle convergence, reduced-order states, multiple shooting, or another approach to enforce periodicity of FE displacement and velocity without treating every FE degree of freedom as a free outer shooting variable.

**Agent approval gate:** Agents may implement a one-term candidate hyperfoam material behind a swappable interface and test it with clearly labeled illustrative coefficients. They may not silently select the final energy function, 2D closure, damping law, material parameters, or FE framework. They must not fit or adjust parameters using held-out running GRFs.

**Document status:** Draft 1.1. D26 resolves the initial term count only; all remaining choices listed above require review before the corresponding production implementation.


## 22. Decision update: Ogden-type hyperfoam, plane strain, and simple viscosity (v1.2)

**This section supersedes conflicting OPEN or provisional statuses in Sections 20–21.** Earlier sections are retained as a chronological decision record, not as current instructions when superseded here.

### 22.1 Newly approved decisions

- **D27 — APPROVED: Ogden-type hyperfoam.** Use a published **compressible Ogden-type hyperfoam** strain-energy family, with **one term** (D26), for the initial elastic model. This approves the family, **not** a specific coefficient normalization, volumetric expression, or numerical values. Before production implementation, record the exact source and formula and derive/test stresses and tangents from that same expression. A candidate published convention is the expression in Section 20.1, pending explicit approval and verification of its parameter definitions and limiting cases.
- **D28 — APPROVED: Plane strain.** Use a sagittal-plane **plane-strain** foam formulation initially: the out-of-plane displacement gradient components are zero and `F_33 = 1`, with nonzero transverse stress allowed. Do not set transverse stress to zero. Record that this is a 2D approximation requiring independent sensitivity checks because real foam can expand laterally. The measured longitudinal midsole width `b(X)` still weights reference-volume integrals and consistent inertia/contact calculations; plane strain does not make that width unnecessary.
- **D29 — APPROVED: Simple state-free viscosity parameterization.** Use **one independently identified, nonnegative viscosity coefficient per distinct foam material** in the initial implementation. The viscous stress depends on instantaneous deformation and deformation rate, with no additional constitutive history states. The **precise objective, dissipative finite-strain viscous stress law remains to be approved**. Do not silently introduce separate bulk/shear viscosities or relaxation branches.

### 22.2 Current constitutive architecture

At a material integration point, the initial stress is

`P(F,F_dot) = dW_Ogden-hyperfoam,N=1(F; mu, alpha, beta)/dF + P_viscous(F,F_dot; eta)`.

The symbols `(mu, alpha, beta)` denote *candidate* one-term parameter names, not a frozen convention or fitted values. The reference-state energy and stress must be normalized consistently, with `J = det(F) > 0`. Under plane strain, evaluate the full 3D constitutive potential on the embedded deformation gradient, including `F_33 = 1`, before reducing the in-plane residual and tangent. Transverse stress is generally nonzero. For multiple foam regions, use separate elastic parameters and one viscosity coefficient for each material. The variable geometric width `b(X)` is taken from measured midsole width, and the whole-plate beam properties remain whole-plate quantities (no second width multiplication).

**Energy requirement:** elastic stress derives from a potential and has no irreversible dissipation; the selected viscous law must be objective and satisfy nonnegative viscous power for all admissible deformations and rates. Its zero-viscosity limit must recover the purely hyperelastic model. A state-free viscous law need not reproduce stress relaxation at constant strain; this limitation must be assessed using independent tests rather than concealed by running-GRF fitting.

### 22.3 Verification tests now required

1. **Plane-strain homogeneous patch tests:** impose uniform axial compression, extension, and shear with `F_33 = 1`; compare FE forces against derivatives of the chosen 3D potential, including nonzero transverse stress.
2. **Energy, stress, tangent:** verify stress by finite differences of stored energy and the algorithmic tangent by independent differentiation across large compressions and shear, avoiding `J <= 0`.
3. **Objectivity and passivity:** apply superposed rigid rotations and closed cyclic deformation paths; verify elastic frame indifference and nonnegative viscous dissipation.
4. **One-viscosity identifiability:** test rate sensitivity on independent compression and shear histories and report systematic misfit rather than adding parameters without approval.
5. **Variable-width consistency:** verify force, mass, kinetic energy, and contact quadrature scaling under constant and varying `b(X)`; prevent double scaling of the plate.
6. **Material interfaces:** verify independent material properties per region; foam–foam bonding remains undecided, while plate–foam bonding is approved.
7. **Sensitivity to 2D closure:** compare plane-strain predictions with plane-stress or 3D benchmarks and independent lateral-strain measurements before claiming quantitative shoe-force accuracy.

### 22.4 Remaining decisions, prioritized

- **R1 — Exact Ogden hyperfoam potential:** approve a specific published strain-energy formula, coefficient definitions, reference normalization, parameter admissibility, and implementation of limiting cases. This blocks the production constitutive module, but not a labeled candidate implementation.
- **R2 — Exact viscous stress law:** select the objective strain-rate measure, stress measure, units of the single coefficient, and discretely dissipative time integration. One coefficient per material is approved; the law itself is not.
- **R3 — Foam–foam interfaces:** decide perfect bonding versus explicit cohesive/sliding interface between distinct foam regions.
- **R4 — FE framework:** benchmark available open-source FE frameworks for finite-strain Ogden hyperfoam, plane-strain variable-width quadrature, beam–solid bonding, dynamic frictional contact, and implicit integration.
- **R5 — Contact and friction:** specify normal impenetrability/penalty or augmented-Lagrangian approach, tangential stick–slip regularization, and independent friction testing for stationary ground and moving belts.
- **R6 — Dynamic FE/multibody coupling:** select monolithic or partitioned coupling with exact action–reaction, consistent shoe inertia, and momentum/energy diagnostics.
- **R7 — Periodic FE initialization:** choose how nodal displacements and velocities are brought to periodic steady state (cycle convergence, reduced order, multiple shooting, etc.), while retaining nonzero residuals as model diagnostics.
- **R8 — Material testing and geometry:** fix loading rates, amplitudes, preconditioning, temperature, repeat counts, holdout splits, and midsole-width interpolation; establish independent parameter provenance.

**Agent implementation gate:** It is now permissible to build an isolated candidate **one-term Ogden-type plane-strain** element and test one-coefficient state-free damping with illustrative coefficients. The exact published hyperfoam potential and viscous law must be explicitly selected and documented before either is treated as the approved production implementation. Do not use force-plate GRFs to fit these parameters.

**Document status:** Draft 1.2. Decisions D27–D29 approved; R1–R8 remain unresolved.

## 24. Decision update — published hyperfoam and bonded foam interfaces (v1.3, 2026-11-04)

### 24.1 Approved decisions

- **Published hyperfoam potential:** use the one-term compressible Ogden/Storakers-type **hyperfoam** energy, not the conventional nearly incompressible Ogden rubber model. Adopt the Abaqus-style parameter convention below as the proposed *exact documented reference expression*; coefficient values remain to be identified from independent material tests.
- **Foam–foam interfaces:** perfect bonding in the initial model. Adjacent foam regions share compatible displacement/velocity fields; the interface transmits traction and does not permit separation or tangential slip. If meshes are conforming, use shared nodes/continuous displacement fields. If nonconforming, use a verified tie or mortar constraint. Preserve distinct material properties on either side.
- Retain earlier approvals: 2D plane strain, variable midsole width b(X), multiple foam materials, bonded carbon-plate beam, boundary ground contact, state-free viscous dissipation, and independent GRF validation.

### 24.2 Published one-term hyperfoam energy and conventions

Use reference-volume energy density (J > 0):

    W(F) = (2*mu/alpha**2) * [lambda1**alpha + lambda2**alpha
            + lambda3**alpha - 3 + (J**(-alpha*beta)-1)/beta]
    J = det(F) = lambda1*lambda2*lambda3

where lambda1, lambda2, lambda3 are the **full principal stretches** (not isochoric stretches); mu [Pa] is the initial shear modulus in this normalization, alpha [-] is the nonlinear exponent, and beta [-] controls compressibility. The beta -> 0 limit must be evaluated continuously as -alpha*ln(J). For plane strain set F33=1 and out-of-plane shear components to zero; retain the three-dimensional constitutive energy before restricting kinematics. The out-of-plane stress generally need not vanish.

This convention is documented by the Abaqus hyperfoam material fitting reference (https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-fithyperconst.htm) and matches the one-term form in the cited published literature. **Do not interchange** coefficients with the alternative ANSYS normalization without an explicit conversion. For this convention the small-strain bulk modulus is K = 2*mu*(beta + 1/3); physical small-strain stability requires mu > 0 and beta > -1/3, with further admissibility/stability checks across the actual strain range. Check the parameter interpretation against the reference source before coding.

For spatially variable midsole width, integrate b(X)*W(F) over the reference sagittal domain; use the same width convention for mass, inertia, viscous internal forces, and boundary contact. Whole-plate EI and EA are total sectional properties and must not be multiplied by b(X) again.

### 24.3 Recommended (not approved) state-free viscous stress

A candidate objective, passive finite-strain Kelvin–Voigt contribution is:

    C = F.T @ F
    E = 0.5*(C - I)
    E_dot = 0.5*(F_dot.T @ F + F.T @ F_dot)
    S_visc = 2*eta*E_dot
    P_visc = F @ S_visc
    D = S_visc : E_dot = 2*eta*(E_dot : E_dot) >= 0  for eta >= 0.

Here eta has units Pa*s. This is a **candidate**, not an approved constitutive equation. It is frame indifferent under superposed rigid rotations and uses no history states beyond nodal displacement and velocity. Its large-strain behavior and implied volumetric/shear dissipation coupling must be tested against compression and shear data; one eta per foam material is approved for the initial model. Avoid interpreting a state-free rate law as a general stress-relaxation model.

### 24.4 Recommended (not approved) FE software architecture

- **First framework to benchmark:** FEniCSx/DOLFINx with UFL automatic differentiation and PETSc nonlinear solvers; Python orchestration. This is not yet a final software selection.
- **Benchmarks before commitment:** (1) plane-strain hyperfoam patch test, (2) tangent-vs-finite-difference test, (3) objective viscous dissipation test, (4) two-region bonded-material interface test, (5) variable-width force/mass scaling, (6) beam-to-solid force and moment transfer, (7) unilateral boundary contact and friction, (8) dynamic implicit step with momentum and energy audits.
- **Major risks:** embedded beam coupling, contact/friction algorithms, high-dimensional FE periodicity, and nonlinear time integration are not turnkey just because a library supports hyperelasticity. Assess development cost and solver convergence before final commitment. Keep core multibody and contact interfaces independent of FE framework.
- **Provisional integrator:** implicit generalized-alpha or Newmark-type method, with consistent tangent and contact-event checks. Solver tolerances and timestep convergence must be established empirically.

### 24.5 Verification and identification gates

1. Verify W(I)=0, P_elastic(I)=0, material frame indifference, stress from energy differentiation, and tangent consistency.
2. Verify plane strain retains nonzero sigma33 where appropriate; do not substitute plane stress accidentally.
3. Verify each material region's parameters and interface tractions separately; perfect bonding must not force material parameters to be equal.
4. Verify zero viscous stress at zero strain rate, nonnegative viscous dissipation, and zero viscous response under superposed rigid rotation.
5. Fit mu, alpha, beta and eta only to independent foam characterization data. With limited data, report identifiability and uncertainty; do not fit held-out human GRFs.
6. Check compression stability, near-collapse behavior, mesh convergence, and sensitivity to the plane-strain approximation before proceeding to running simulations.

### 24.6 Remaining decisions, ordered by priority

1. **FE framework:** confirm FEniCSx/PETSc after the benchmark suite, or select an alternative if embedded-beam/contact implementation proves disproportionate.
2. **Viscous stress law:** approve or revise the Green–Lagrange-rate formulation above after large-compression/shear tests.
3. **Contact:** specify normal enforcement (penalty/augmented Lagrangian/complementarity), friction regularization, and stationary/moving ground treatment.
4. **Beam-to-solid bond:** select a finite-rotation-consistent embedded beam formulation and verify moments and energy transfer.
5. **Dynamic coupling:** monolithic versus partitioned body–FE solve, integration scheme, and stability/convergence criteria.
6. **Periodic FE states:** shooting versus multiple shooting or reduced-order initialization; FE displacement/velocity states must be treated consistently even without constitutive history states.
7. **Material characterization:** select specimen tests, preconditioning, strain-rate range, and identification/holdout protocol for each foam region.
8. **Geometric/inertial bookkeeping:** measured b(X), contact-boundary location, shoe mass, beam mass, and foot-to-shoe registration.
9. **Model limits:** decide when to test plane stress or 3D effects; document failure criteria for plane strain.

**Implementation gate:** agents may implement isolated hyperfoam and bonding benchmarks using the documented published convention. They must not silently finalize the FE framework, viscosity law, contact algorithm, or coupling strategy.


## 25. Decision update — FE framework, viscous law, and normal contact (v1.4, 2026-11-04)

**Decision authority:** User-approved initial implementation choices. This section supersedes conflicting *status labels* in Sections 14–24; earlier material remains as decision history. No measured running GRFs may be used for parameter fitting or periodic-state estimation in held-out trials.

### 25.1 Newly approved

| Topic | Approved initial choice | Scope / caveat |
| --- | --- | --- |
| FE framework | FEniCSx (DOLFINx/UFL) with PETSc | Approved implementation platform, not a guarantee of turnkey contact or embedded-beam features. Pin tested versions and containerize environment. |
| State-free viscosity | Green–Lagrange strain-rate Kelvin–Voigt-type contribution | One nonnegative viscosity coefficient per foam material; no extra constitutive memory variables. |
| Normal ground contact | Regularized penalty formulation | Nonpenetration enforced approximately; quantify penetration and penalty-stiffness dependence. Do not fit penalty stiffness to held-out GRFs. |

All prior approvals remain: 2D sagittal first, full-body prescribed internal kinematics, rigid foot–shoe attachment initially, distributed dynamic FE shoe, variable midsole-width b(X), plane strain, multiple perfectly bonded foam regions, one-term published compressible Ogden/Storakers hyperfoam, whole-plate EI beam perfectly bonded to foam, outsole represented through boundary contact, both stationary overground and moving-belt treadmill conditions, least-squares periodicity with residuals reported, and advanced independent material tests.

### 25.2 Approved viscous stress equation and verification

For deformation gradient F, right Cauchy–Green tensor C=F^T F, and Green–Lagrange strain E=(C-I)/2, define E_dot=(F_dot^T F+F^T F_dot)/2. For each material region with eta >= 0:

    S_visc = 2 eta E_dot
    P_visc = F S_visc
    D_visc = S_visc:E_dot = 2 eta (E_dot:E_dot) >= 0

Here S_visc is second Piola–Kirchhoff stress, P_visc is first Piola–Kirchhoff stress, eta is in Pa*s, and the dot denotes a material time derivative. Implement in a consistent total-Lagrangian formulation; verify zero response to superposed rigid rotation and positive dissipation in compression and shear. The law is an **initial approximation**, not an assertion that it captures foam relaxation or broad-frequency behavior. Finite-strain hyperfoam stress and viscous stress must be added using consistent stress measures. Verify large-compression stability.

### 25.3 Approved normal-contact architecture and caveats

At the shoe-ground boundary use a gap g_n (positive when separated), penetration delta=max(0,-g_n), and a smooth, nonnegative penalty traction. A candidate baseline is t_n=k_n * smooth_positive(-g_n), with smooth_positive chosen to approach zero in separation; an optional dissipative normal-rate contribution must be separately justified and must not generate tensile traction. The contact law must be integrated along the actual contact boundary with appropriate width factors; use ground-relative velocity for treadmill cases. **The specific smoothing function, penalty stiffness selection, contact quadrature, and tangential friction law remain provisional.** Record the numerical penetration error and sensitivity to k_n, smoothing length, and mesh/time step. The numerical penalty stiffness is a constraint-enforcement parameter, distinct from the physical hyperfoam stiffness; never use it to compensate for errors in the foam law.

### 25.4 FE coding-agent benchmark sequence (small pull requests)

Each task must include a documented equation, independent reference calculation, automated pytest tests, convergence evidence, and a short completion report. Do not merge if the physics tests fail.

**FE-00 — Reproducible FEniCSx environment.** Pin a tested DOLFINx/UFL/PETSc container image, create a minimal package import/smoke test, add a separate CI job for FE tests, and document how to reproduce locally. Acceptance: identical smoke-test output in CI and container; core NumPy/SciPy tests remain runnable without FEniCSx.

**FE-01 — Plane-strain kinematics and variable width.** Implement F=I+Grad(u), F33=1, J>0 checks, b(X) from measured-width station interpolation, and total-Lagrangian weighted integration. Acceptance: affine-displacement patch test; exact area/mass integration for constant and linear b(X); rigid-translation invariance; reject inverted elements. No nonlinear material needed yet.

**FE-02 — One-term published hyperfoam energy.** Implement the exact published potential and its documented parameter convention; derive P and consistent tangent by UFL differentiation. Acceptance: W(I)=0 and P(I)=0, frame indifference, stress/tangent finite-difference comparisons, homogeneous compression/shear reference tests, and finite output for admissible deformations. Document admissible parameter ranges and units; test plane-strain nonzero out-of-plane stress.

**FE-03 — State-free viscous material.** Add approved S_visc and P_visc using nodal velocity and F_dot. Acceptance: zero viscosity recovers FE-02, zero strain rate gives zero viscous stress, pure rigid rotation gives zero viscous stress, nonnegative dissipation in compression and shear, finite-difference Jacobian check for the velocity-dependent residual.

**FE-04 — Bonded multi-material continuum.** Introduce two foam subdomains with separate hyperfoam and eta parameters but continuous displacement at their shared interface. Acceptance: uniform-material limit matches one-domain solution; traction balance across interface; no artificial interface slip or energy generation; mesh convergence.

**FE-05 — Penalty normal contact against stationary plane.** Implement gap, regularization, outward normal, boundary traction, and contact diagnostics. Acceptance: zero/negligible traction in separation, no tensile normal traction, monotonic response to increasing penetration in a controlled benchmark, equilibrium against known load, decreasing penetration with penalty stiffness, and refinement studies. Distinguish regularization artifacts from physical compression.

**FE-06 — Moving-belt contact kinematics.** Implement ground-relative contact velocity and treadmill reference frames without yet committing to a tangential friction law. Acceptance: Galilean/frame consistency, correct stationary versus moving surface velocity, and identical normal response under pure horizontal translation when geometry is unchanged.

**FE-07 — Whole-plate beam and perfect bond.** Implement a 2D beam with whole-plate EA, EI and mass per length, and a documented beam-to-solid constraint or embedded formulation. Acceptance: cantilever bending/axial analytic tests, exact rigid-body modes, no width double-counting, correct action–reaction and moment transfer, and patch tests for bonded motion. This is a separate high-risk integration gate.

**FE-08 — Implicit dynamic step and energy audit.** Add a provisional implicit time integrator for the shoe continuum with contact. Acceptance: elastic free vibration convergence, damped vibration energy loss matching viscous dissipation, no spurious momentum creation in force-free cases, contact impact time-step/penalty sensitivity, and repeatability. Selection of Newmark versus generalized-alpha is still open.

**FE-09 — Multibody–FE interface contract (design and mock tests only).** Define transforms, interface nodal kinematics, reactions, moments about the total COM, and mass bookkeeping. Acceptance: a mock rigid-shoe case agrees with the established six-state COM model; no double-counted shoe mass; interface power and action–reaction balance. Full coupling implementation requires separate approval.

### 25.5 Required test evidence and agent guardrails

- Every FE benchmark reports solver version, mesh, boundary conditions, parameter values, units, tolerances, and runtime.
- Include finite-difference/automatic-differentiation tangent checks and at least one mesh/time-step refinement where applicable.
- Keep benchmark parameters synthetic and explicitly labeled; do not infer shoe properties from held-out human force-plate measurements.
- CI should distinguish quick unit tests from slower nonlinear FE benchmarks; store reference numerical results with tolerances, not fragile image-only comparisons.
- Never add artificial force caps, hidden stabilization, or contact corrections merely to make tests pass. If stabilization is necessary, document its mathematical effect and verify convergence as it is reduced.

### 25.6 Remaining decisions requiring review

1. **Tangential contact/friction:** regularized Coulomb versus stick-slip return mapping, independently measured coefficients, and velocity dependence; treadmill contact must use belt-relative slip.
2. **Penalty specifics:** gap smoothing, contact penalty scaling with mesh and material tangent, admissible penetration threshold, and handling impact damping without double-counting foam dissipation.
3. **Beam–solid numerical coupling:** exact finite-rotation beam kinematics, embedding constraints, force/moment and power consistency.
4. **Dynamic integration:** Newmark versus generalized-alpha, monolithic versus partitioned coupling, nonlinear tolerances, and stability under contact transitions.
5. **Full-system momentum bookkeeping:** definition of total human-plus-FE-shoe COM, body–shoe reaction transfer, and appropriate state representation; do not reuse the six-state body-only equations unchanged.
6. **High-dimensional periodicity:** FE nodal displacement/velocity initialization, single versus multiple shooting or reduced-order initialization, symmetry and phase conditions, and infeasibility reporting.
7. **Material identification:** independently measured hyperfoam parameters and eta for each region, preconditioning, compression/shear rate ranges, and uncertainty; assess plane-strain error.
8. **Geometry and experiment:** foot-to-shoe registration, outsole boundary geometry and effective width, shoe mass and beam inertia, and separate overground/treadmill protocols.

**Implementation authorization:** FE-00 through FE-06 may begin under these decisions. FE-07 and FE-08 may proceed as isolated benchmarks with provisional algorithms and explicit review gates. Full multibody–FE coupling and experimental GRF prediction remain gated on the outstanding decisions.

## 26. Decision update — exact unilateral normal contact (v1.5, 2026-11-30)

**Decision authority:** Approved by the researcher in the review of PR #23 (FE-05), following the cost/accuracy comparison posted there. This section supersedes Section 25.3 *as the production normal-contact enforcement*. Section 25.3 remains in force for the penalty implementation, which is retained as a verification baseline and fallback.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Normal ground contact (production) | Exact nodal unilateral (Signorini) contact: `g_k >= 0`, `lambda_k >= 0`, `lambda_k g_k = 0` at every displacement node of the candidate contact boundary, solved as a bound-constrained variational inequality with PETSc `SNESVINEWTONRSLS` | Level rigid plane; frictionless; `lambda_k` is the consistent nodal ground reaction (assembled foam residual without a contact term). For degree-1 displacement there is zero penetration along the whole contact boundary. |
| Penalty formulation (Section 25.3) | Retained as verification baseline and fallback | Must converge to the exact solution as `k_n -> infinity`. Its smoothing, penalty and tolerance choices (Section 25.6 item 2) are no longer needed for production. |
| Contact width `b_c(X)` | Explicit input, used to convert nodal reactions to pressures | It does not affect the exact displacement solution. It is still never silently equated to midsole width. |

Evidence (PR #23): exact solutions match the analytic homogeneous compression, balance applied force and moment to round-off, agree with an independent primal-dual active-set solver to 1e-9, and are the `k_n -> infinity` limit of the penalty solutions (O(1/k_n)). On the synthetic benchmarks, exact enforcement costs +0–30 % in full contact and is 1.5–2x cheaper than penalty (`kappa = 100`) in partial contact.

Remaining gates (unchanged or newly explicit):
1. **Dynamics (FE-08):** demonstrate that exact contact behaves acceptably in implicit time integration (impact, contact chatter, energy accounting). Until then the penalty law remains available for dynamic studies.
2. **Periodic shooting:** the solution is continuous but not differentiable at active-set changes; assess the effect on least-squares periodic shooting before final adoption there.
3. **Friction (Section 25.6 item 1):** still open; an exact Coulomb law would need a stick/slip/open semismooth Newton.
4. **Geometry:** inclined or curved ground needs rotated-dof or multiplier constraints (not implemented).

## 27. Decision update — moving-belt contact kinematics and frames (v1.6, 2026-12-01)

**Decision authority:** Approved by the researcher in the review of PR #24 (FE-06, issue #15), which proposed these conventions. This section partially resolves D10 (Section 11) and R8 (Section 18.6) for the **frame and contact-kinematics definitions only**; the treadmill periodicity equations, mean-subject-speed definition and experimental protocol remain open. All earlier approvals, including Section 26, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Laboratory frame `L` | The inertial world frame of Section 3 (`x` forward, `y` upward, counterclockwise positive). For treadmill trials it is fixed to the treadmill housing and force plate. | All positions, velocities and force components are reported in `L` unless another frame is stated. |
| Ground (belt) frame `G` | Translates with the ground-surface material at constant lab velocity `v_g`; overground running is `v_g = 0` (`G = L`). | Constant `v_g` only, so `G` is inertial. A time-varying belt speed is not represented. |
| Ground surface | Flat, rigid, non-rotating; unit normal `n` from the ground into the admissible half-space, tangent `t = (n_y, -n_x)` (forward on level ground), surface point `p(t) = p_0 + v_g t`. | Exact normal contact (Section 26) still requires level ground. |
| Treadmill sign convention | The runner faces `+t` (forward `+x`); the upper belt surface moves backward: `v_g = -V_belt t`, belt speed `V_belt >= 0` [m/s]. `V_belt = 0` is the stationary-ground limit. | |
| Contact-point kinematics | For a shoe point at lab position `x` with lab velocity `v`: `g_n = (x - p(t)).n`, `v_rel = v - v_g`, `g_n_dot = v_rel.n`, `v_slip = v_rel.t`, belt-material coordinate `s = (x - p(t)).t` with `ds/dt = v_slip`. | `v_rel` is Galilean invariant. Treadmill slip is belt-relative (Sections 15.4, 25.3, 25.6 item 1). |
| Normal / tangential separation | Normal contact uses only the stationary geometric snapshot of the surface at time `t`. Because `t.n = 0`, a tangential belt translation leaves the gap and the frictionless normal response unchanged. `v_rel` enters only tangential (friction) and energy kinematics. | No friction law is selected (Section 25.6 item 1 remains open). |
| Forces, power and work | Contact forces are ground-on-shoe and frame invariant. Power is reported in a stated frame: `P_lab = F.v`, `P_rel = F.v_rel = F_n g_n_dot + F_t v_slip`, `P_ground = F.v_g`, with `P_lab = P_rel + P_ground`. `P_ground` is the treadmill drive power. Lab-frame and belt-frame work differ by `int P_ground dt`. | Frictionless contact exchanges no work with a tangential belt. A future friction law must show that its dissipation `-F_t v_slip` is nonnegative. |

Evidence (PR #24):
- With zero belt speed, the stationary-ground plane and relative velocity are recovered exactly.
- With belt speeds up to 6 m/s and belt displacements up to 12 m, the exact and penalty normal responses are bitwise identical to the stationary solution (serial runs).
- Rigidly translating the whole configuration leaves displacements and reactions unchanged to 1e-10 relative, and shifts the centre of pressure by the translation.
- Relative velocities are invariant under Galilean boosts and match finite differences of belt-frame positions.
- UFL boundary and nodal kinematics agree.
- The power split holds to round-off.

Remaining gates (unchanged or newly explicit):
1. **Friction (Section 25.6 item 1):** law, coefficients and stick/slip treatment still open. The law must use `v_slip` defined above.
2. **Treadmill periodicity (Section 7, D10):** separate relative-periodicity equations for overground and steady treadmill running, the definition of mean subject speed relative to the belt, and treatment of belt-speed fluctuation.
3. **Foot-frame kinematics (FE-09):** the shoe interface must supply lab-frame contact-point positions and velocities when the shoe reference configuration moves with the foot.
4. **Moving ground with a normal velocity component** (e.g. a vibrating plate) is not supported by the normal-contact solvers and is not needed for treadmills.

## 28. Decision update — carbon-plate beam theory and perfect plate–foam bond (v1.7, 2026-12-01)

**Decision authority:** Approved by the researcher in the review of PR #25 (FE-07, issue #16), following the benchmark comparison and the realistic-parameter rerun requested there. This section resolves, for the initial model, the beam-theory, finite-rotation and bond-discretization items left open in Sections 16.3, 17.3 and 25.6 item 3. It does not change the approved whole-plate convention (Sections 16.3, 17.3) or the perfect bond (D22). All earlier approvals, including Sections 26 and 27, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Beam theory | **Corotational (element-independent) Euler–Bernoulli beam** on the plate mid-line: the current chord frame removes rigid motion exactly; local axial stretch `u_l = (l^2 - L^2)/(l + L)` and local end rotations `theta_il = theta_i - (beta - beta_0)` carry the linear element energy `U = 1/2 k_a u_l^2 + 1/2 theta_l^T K_b theta_l`, with `k_a = (1/L^2) int EA dS` and Hermite bending stiffness `K_b = int EI N''^T N'' dS`. Nodal DOFs `(u_x, u_y, theta)`, theta counterclockwise positive. | Uses only the approved whole-plate `EA(S)`, `EI(S)`, `mu(S)`, never multiplied by `b(X)`. No shear deformation. Reference plate curvature is represented by element orientations (stress-free kinks). |
| Finite rotation | **Required.** Beam and bond must be exactly invariant under superposed finite rigid motion. Small-rotation (linear) beams and linearized ties are **not** permitted in the production model. | The foam is finite-strain total-Lagrangian and the shoe reference rotates with the foot. |
| Shear-deformable alternative | The geometrically exact Simo–Reissner (Timoshenko) beam is retained as a **verification alternative only**. | It would require the shear rigidity `GA_s`, which is not added to the approved parameter set. Revisit only if independent data show a plate transverse shear modulus `G13 <~ 0.25 GPa`, or a much thicker plate (shear parameter `phi = 12 EI/(GA_s lambda^2) >~ 0.1` on the foam-foundation length `lambda = (4 EI/k)^(1/4)`). |
| Plate–foam bond | **Exact (nonlinear) rigid-section multipoint tie to slot faces (C2):** the plate volume is excluded from the foam mesh as a slot of thickness `h`. Every foam node on the slot faces, including the slot end faces at the plate terminations, follows the rigid cross-section of its master beam node: `x_s = x_i + R(theta_i) d_s`, with `d_s = X_s - X_i` the reference offset. | Matching meshes are required: a beam node at every slot-face node station. Interface tractions: `f_plate->solid = -G_s^T lambda`, `f_solid->plate = -G_b^T lambda`. |
| Constraint enforcement | Lagrange multipliers in a monolithic Newton on `[u_s, q, lambda]`, with consistent constraint Hessian. | The multipliers are the interface forces. Static condensation of the slave DOFs is an acceptable equivalent implementation if it is verified against the multiplier form. |
| Mass / volume | Plate mass is carried only by `int mu dS`. The foam mesh excludes the plate volume, so there is no double counting. | — |
| Rejected candidates | Centreline translation-only tie (C1): does not converge to the bonded-plate solution and double-counts foam in the plate volume. Mortar tie (C3): retained as a documented fallback if non-matching meshes become necessary. | — |

Evidence (PR #25; `scripts/fe07_plate_study.py`, `tests/unit/test_plate_beam.py`, `tests/unit/test_beam_solid_coupling.py`, `tests/benchmarks/test_plate_coupling.py`):

- **Analytic beam benchmarks:**
  - axial and cantilever-bending solutions are recovered (EB exact at nodes);
  - an end moment rolls the beam into the exact circle;
  - Mattiasson elastica values are matched to 2e-4.
- **Rigid modes and patch tests:**
  - exactly three rigid modes for beams and bonded assemblies;
  - finite rigid rotation is stress-free;
  - the exact tie is satisfied by finite rigid motion to 1e-15;
  - uniform-strain patch tests pass to round-off.
- **Interface balance:** equal and opposite interface force and moment, in the deformed configuration for the nonlinear case. Interface power is zero for every admissible velocity, and there is no slip or opening.
- **Accuracy against a bonded continuum-plate reference:** C2 converges to within the reference resolution, about 0.1–0.4 % (P2 foam).
- **Realistic approximate values supplied by the researcher** (foam `E = 250 kPa`, `nu = 0.1`; plate `EI = 0.1 N m^2`, `h = 1 mm`; shoe length 0.30 m):
  - Timoshenko changes deflection and plate moment by < 0.1 % for `G13 >= 1 GPa`, and by 0.4 % at 0.25 GPa;
  - corotational EB and Reissner agree to 4e-5 in the nonlinear hyperfoam case.
- **Objectivity of the exact formulations:** both are objective under a 1 rad rigid rotation to round-off.
  - Small-rotation beams err by 34–50 % in the realistic case, and by up to 130 % at 1 rad in the synthetic case.
  - A linearized tie errs by up to 3 %.

The realistic rerun used assumed values that were **not** supplied and are **not** approved: plate width 0.09 m, midsole thickness 30 mm, plate 12 mm above the ground, `E2 = 8 GPa`, and `G13` swept from 0.25 to 10 GPa.

Remaining gates (unchanged or newly explicit):
1. **Production implementation:** port the corotational beam residual, its tangent and the exact tie into the PETSc/DOLFINx assembly, and verify it against the FE-07 benchmarks, which are kept as regression tests. The FE-07 prototypes are serial NumPy/SciPy.
2. **Dynamics (FE-08):** beam consistent mass and interface power accounting in implicit time integration.
3. **Plate properties:** independently characterized whole-plate `EA(S)`, `EI(S)`, `mu(S)` and mid-line geometry, including curvature and termination positions.
4. **Foam discretization:** P1 foam gave 1–2 % errors at practical meshes, against 0.1–0.4 % for P2. The element order is selected separately (FE-10).
5. **Adhesive compliance and debonding** remain outside the initial model (D22).


## 29. Decision update — implicit time integration for the shoe FE dynamics (v1.8, 2026-12-01)

**Decision authority:** Approved by the researcher in the review of PR #36 (FE-08, issue #17), following the benchmark comparison posted there. The approval covers the recommended `rho_inf = 0.8`, option (a) for the contact-node impact treatment with nonzero viscosity assumed, and all other recommendations of that pull request. This section resolves Section 25.6 item 4 (dynamic integration) for the initial model, together with the FE-08 gate of Section 25.4 and gate 1 of Section 26. All earlier approvals, including Sections 26–28, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Production integrator | **Generalized-alpha (Chung–Hulbert 1993) with high-frequency spectral radius `rho_inf = 0.8`**: `alpha_m = (2 rho_inf - 1)/(rho_inf + 1) = 1/3`, `alpha_f = rho_inf/(rho_inf + 1) = 4/9`, `gamma = 1/2 - alpha_m + alpha_f = 11/18`, `beta = (1 - alpha_m + alpha_f)^2/4 = 25/81`, weights `x_{n+1-a} = (1 - a) x_{n+1} + a x_n`. | Second order and unconditionally stable for linear problems, with negligible damping of resolved modes (algorithmic damping ratio `6.8e-7` at `omega dt = 0.1`). The algorithmic dissipation `D_alg = W_ext + W_c - int D dt - Delta E` is reported separately from the constitutive viscous dissipation in every dynamic run. |
| Nonlinear solution | Monolithic Newton on `u_{n+1}` with the consistent tangent `(1 - alpha_m)/(beta dt^2) M + (1 - alpha_f)(K + gamma/(beta dt) C)`. Exact nodal unilateral contact (Section 26) is imposed on `u_{n+1}` inside the Newton iteration, and its reaction enters the alpha-level balance. | Unconverged steps are flagged and stop the run; they are never accepted, clipped or regularized. |
| Verification reference | **Implicit midpoint rule** (generalized-alpha with `rho_inf = 1`). | Used for verification only. It conserves angular momentum exactly, has no numerical damping, and closes the energy audit with exact contact. It is not the production scheme because it has no high-frequency dissipation and becomes energy-unstable with an unresolved stiff penalty. |
| Rejected schemes | Trapezoidal Newmark and HHT-alpha **with exact contact** (energy gains of up to 10x and 3.1x at impact; unphysical rebound). First-order damped Newmark (`gamma > 1/2`) **in any setting** (numerical dissipation comparable to the physical viscous loss). | Trapezoidal Newmark remains acceptable for no-contact verification only. |
| Contact-node impact treatment | **Option (a):** keep the consistent mass on the contact nodes and assume **nonzero foam viscosity (`eta > 0`)**. With `eta > 0` the impact response converged in dt on the benchmarks. | Without viscosity, exact contact with consistent mass is dt-dependent: repeated nodal micro-impacts are perfectly inelastic. Purely elastic (`eta = 0`) dynamic contact runs are therefore not admissible production results. dt-convergence must still be demonstrated for each representative loading case. Mass redistribution and contact-stabilized Newmark are not adopted. |
| Penalty contact in dynamics (fallback, Section 25.3) | Only with a resolved penalty frequency, `omega_c dt <~ 0.5`, where `omega_c = sqrt(k_n b_c h / m_node)`, and with the `k_n` sensitivity reported. | Unresolved stiff penalties gained up to 5x energy with non-dissipative schemes. |
| Ground-force reporting | The per-step consistent nodal reaction is impulsive: its peak grows like `1/dt`, and only the impulse converges. Ground forces and moments are reported as **impulse-consistent step averages** (`Delta P / dt` per step, or impulses), and any additional filter is documented. | Applies to the FE-09 output contract. The raw nodal reactions remain available as diagnostics. |
| Time step and tolerances | `dt` must resolve the contact transient, and dt-convergence of impulse, rebound and energy accounting is demonstrated per case. `dt <= 1e-5 s` was converged on the FE-08 viscous benchmarks. Newton tolerance: `||R||_inf <= 1e-10 F_ref + atol`, with `F_ref = max(||M a_n||, ||M v_n||/dt, ||f(u_n, v_n)||, ||f_ext||)`, plus the increment test `||du||_inf <= utol + 1e-10 max(1 m, ||u||_inf)`. `atol` must stay above the force round-off floor. | Adaptive time stepping is not implemented. |

Evidence (PR #36; `scripts/fe08_time_integration_study.py`, `tests/unit/test_implicit_dynamics.py`, `tests/benchmarks/test_time_integration.py`). The benchmark is a synthetic two-region hyperfoam block with variable width, P1, 238 dofs.

- **Free vibration:** the lowest-mode frequency error matches the closed-form amplification analysis to about 3 digits and converges at second order.
- **Momentum:** linear momentum is conserved to round-off by every scheme. Generalized-alpha 0.8 has an O(dt^2) angular-momentum drift, `5.7e-6` at 80 steps per period.
- **Viscous energy audit:** with generalized-alpha 0.8, the energy loss equals the constitutive dissipation integral to `|D_alg|/(E_0 - E) = 1.6e-4` at 80 steps per period, with second-order convergence.
- **Exact-contact impact (`eta = 40 Pa s`):** no energy gain (`W_c <= 0`), and the rebound converged in dt (`0.5145–0.5147` for `dt = 1e-5` to `5e-6 s`). The penalty solutions approach it as `k_n` grows.
- **Cost:** Newton takes 2–5 iterations per step, with no failed step.

Remaining gates (unchanged or newly explicit):
1. **Production port:** port the integrator to PETSc/DOLFINx assembly (SNES, with the Section 26 exact-contact solver inside the step) for parallel runs, and verify it against the FE-08 benchmarks, which are kept as regression tests. The FE-08 prototypes are serial NumPy/SciPy.
2. **Coupled dynamics:** beam consistent mass and interface power with the FE-07 plate (Section 28 gate 2), prescribed foot-interface motion (FE-09) and gravity.
3. **Periodic shooting:** the effect of the time-discrete, non-smooth contact on least-squares periodic shooting (Section 26 gate 2).
4. **Mesh refinement** of the dynamic response for representative loading cases (FE-10).

## 30. Decision update — shoe-component foot-interface and ground-wrench contract (v1.9, 2026-12-02)

**Decision authority:** Approved by the researcher in the review of PR #37 (FE-09, issue #18), which proposed these conventions, and confirmed directly to the coding agent. This section fixes the input/output contract of the standalone shoe FE component (Sections 6 and 25.4 FE-09). It does not select the multibody–FE coupling route (Section 14.3, Section 25.6 item 5), the friction law or the periodic-solver treatment. All earlier approvals, including Sections 26–29, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Frames | All input and output time histories are in the lab frame `L` (Sections 3, 27). The reference FE geometry `X` is given in the shoe frame `S` (`X_1` heel-to-toe, the coordinate of `b(X)` and `b_c(X)`; `X_2` from outsole to upper). The **attachment frame `A` coincides with `S`**, with origin at a declared shoe-frame point `X_O`. | A separate anatomical foot-segment frame with a constant foot-to-shoe registration transform is deferred until foot-to-shoe registration is defined (Section 25.6 item 8). |
| Prescribed attachment motion | Lab position `r(t)` of `X_O` and angle `phi(t)` of `S` relative to `L` (counterclockwise, unwrapped), with `r_dot`, `phi_dot` and optionally `r_ddot`, `phi_ddot`. Rigid attachment nodes follow `x_k = r + R(phi)(X_k - X_O)`, `v_k = r_dot + omega k x (x_k - r)`, `a_k = r_ddot + alpha k x (x_k - r) - omega^2 (x_k - r)`. | Rigid foot–shoe attachment (Section 6). Every channel declares its SI unit; non-SI input is rejected, never converted. |
| Kinematics policy | **`"sampled"`**: pose and velocity are supplied at every grid time, solver steps coincide with grid intervals, and nothing is interpolated or numerically differentiated. A data-integrity check rejects rates that do not integrate to the pose (trapezoidal residual, with the `h^2/12` end correction when accelerations are given), with default `rtol = 1e-3` relative to the largest interval increment of each channel. | The threshold is a data-integrity check, not a scientific tolerance. Interpolation policies (cubic/quintic Hermite, the smooth periodic fit of Section 4) and how generalized-alpha imposes the prescribed attachment acceleration remain open (FE-10). |
| Predictive-input boundary | No input field accepts measured GRFs, moments, COP or force-derived events; channels named as such are refused (Section 1). | — |
| Ground-wrench reporting | Impulse-consistent step averages (Section 29): `F_bar = sum_k f_bar_k`, `M_bar_P = sum_k (x_mid,k - P_mid) x f_bar_k`, with **mid-step moment arms** `x_mid = (x_n + x_{n+1})/2`. Ground forces are ground-on-shoe; attachment forces are foot-on-shoe, and the reaction on the foot is their negative. | Mid-step arms are second order and consistent with the trapezoidal work `f_bar . Delta x`. Step quantities belong to intervals `[t_n, t_{n+1}]`; fields to grid times. |
| Moment reference points | Moments are reported about the **lab origin** (primary), the attachment origin, and an optional caller-declared lab point `P(t)`. When coupled to the multibody model, `P(t)` is the instantaneous whole-system COM (Section 3). The COP is the zero-moment point on the ground line. | The standalone shoe cannot know the whole-system COM; the multibody side supplies it. |
| Diagnostics | Shoe linear and angular momentum residuals; attachment-constraint residual; interface power (nodal vs rigid-body form); kinetic and stored energy, viscous and contact dissipation, attachment, ground (lab), belt-drive and gravity work, algorithmic dissipation and unattributed contact loss, reported separately; shoe mass counted once (`int rho b dA + int mu dS`) and compared with the backend mass operator, with the body mass required to exclude the shoe. Unconverged steps stop and flag the run; tensile forces are flagged, not corrected (Section 29). | — |

Evidence (PR #37; `src/running_contact_validation/dynamics/`, `tests/unit/test_shoe_interface.py`, `docs/shoe_component_interface.md`):
- Input validation rejects non-SI units, non-monotone grids, incompatible shapes, missing or unused material mappings, inconsistent geometry, inconsistent rates and GRF-like channels.
- Rigid attachment kinematics match finite differences, and prescribed rigid motion is reproduced to 1e-15 m through the driver with a rigid mock backend.
- Traction and nodal wrench resultants and the mass properties match closed-form integrals to round-off.
- A rigid mock shoe agrees with an independently integrated six-state COM model (overground and 3 m/s treadmill): ground impulse to 6e-5 of the peak and `Delta H_COM` to 7e-5, with action–reaction and whole-system mass closing the foot and total balances; double counting the shoe mass is detected. The free-flight work balance converges at second order.

Remaining gates (unchanged or newly explicit):
1. **FE backend (FE-10):** implement the contract with the production DOLFINx components (exact contact, generalized-alpha, plate tie, prescribed attachment dofs) and verify it against the FE-09 mock benchmarks.
2. **Interpolation policy and prescribed acceleration** in the integrator (see the kinematics-policy row).
3. **Foot-to-shoe registration** and the anatomical foot frame (Section 25.6 item 8).
4. **Coupling route** (Section 14.3, Section 25.6 item 5) and periodic treatment of the FE states (Section 25.6 item 6).

## 31. Decision update — end-to-end shoe FE component model (v2.0, 2026-12-02)

**Decision authority:** Approved by the researcher in the review of PR #38 (FE-10, issue #19), review 6156119522: "Can you approve the recommended changes to the scientific specification". This approves recommendations 1–6 of that pull request. The question in recommendation 7 (serial backend versus the distributed PETSc port) contained no recommendation. It remains an open gate below. This section fixes the numerical choices that Sections 28–30 delegated to FE-10. It does not change any physical model. All earlier approvals, including Sections 26–30, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Displacement element order (Section 28 gate 4) | **P1** Lagrange triangles | Exact nodal contact is then nonpenetrating along every facet (Section 26), and the FE-09 nodal arrays are vertex arrays. The impulse converges at about first order under refinement. Mesh convergence must be shown per case. P2 would need mid-side reactions in the FE-09 contract. |
| Prescribed attachment acceleration in generalized-alpha (Section 30 gate 2) | **`attachment_rates = "integrator"`**: only the attachment positions `z_A,{n+1}` are prescribed; attachment velocities and accelerations follow the Newmark relations | The linear momentum balance then closes to the Newton tolerance, and sampled accelerations are not required. Start-up errors decay by `rho_inf` per step. The `"prescribed"` option (sampled `v_A`, `a_A` imposed) is kept for comparison. |
| Step-average reactions under generalized-alpha (Section 29 reporting) | **`force_averaging = "momentum"`**: per reaction channel, `fhat_{n+1} = (F_{n+1} - am fhat_n)/(1 - am)`, `fhat_0 = F_0`, `f_bar = (1 - gamma) fhat_n + gamma fhat_{n+1}` | This gives exactly `sum f_bar + m g = Delta p / dt` per step. The recursion leaves a short, sign-alternating tail after nodal release, so nodal `f_bar` may be slightly tensile. These values are flagged and never corrected. The alpha-level reactions are always available as diagnostics. |
| Plate inertia (Section 29 gate 2) | Consistent mass of the **linearly interpolated plate mid-line**, `int mu N_a N_b dS` per translation component, plus `int j N_a N_b dS` | Invariant under finite rotation (`m_ab I_2` form). It carries exactly `int mu dS` and the plate COM, and is never width-weighted. The Hermite mass at the reference orientation is not used in the corotational dynamics. |
| Initial state | Stress-free rigid placement at the first prescribed pose with the rigid velocity field; beam rotation `phi_0`; contact open; constrained consistent initial acceleration with the attachment acceleration prescribed (centripetal part only if no sampled acceleration) | No gravity pre-load. A penetrating initial placement is rejected. |
| Newton force round-off floor (Section 29) | `atol_used = max(atol, 100 eps max|diag K| max(1 m, |x|_max))`, reported per step | Implements Section 29's requirement that `atol` stay above the force round-off floor of the stiffest dof (about 1e-5 N with the illustrative plate). |

Evidence (PR #38; `src/running_contact_validation/dynamics/fe_backend.py`, `tests/benchmarks/test_shoe_fe_model.py`, `scripts/fe10_shoe_study.py`, `docs/shoe_fe_model.md`), on illustrative parameters:

- Quasi-static force, moment and COP agree with the independent FE-05 SNES-VI static solution to about 1e-7.
- Closed-form rigid-body cases (constant velocity, free fall, constant spin) are reproduced.
- Static equilibrium with the plate and the shoe weight holds to < 1e-5.
- The backend mass equals `int rho b dA + int mu dS` to 2e-16.
- Linear momentum closes to about 3e-12. The angular momentum residual converges as `O(dt^2)`.
- The time-step and mesh convergence of impulses is documented.
- The penalty solution converges to exact contact, and the treadmill response is invariant.
- The implicit midpoint rule fails on rolling contact: stuck contact nodes accumulate Newmark acceleration when `rho_inf = 1`. This supports `rho_inf = 0.8`.

Remaining gates (unchanged or newly explicit):
1. **Distributed production solver:** the FE-10 backend assembles the approved forms with DOLFINx but solves serially (SciPy direct solve). Whether the PETSc/SNES port (Section 28 gate 1, Section 29 gate 1) must precede closing Phase 1A is not decided.
2. **Measured inputs:** a mesh generator for the measured sagittal geometry, and identified foam, plate and width data (Section 25.6 items 7–8).
3. **Interpolation policies** other than `"sampled"` (Section 30 gate 2) and foot-to-shoe registration (Section 25.6 item 8).
4. **Plane-strain error** of the effective-width model (Section 15.3), friction (Section 25.6 item 1), and periodic treatment of the FE states (Section 25.6 item 6).

## 32. Decision update — tangential shoe–ground friction (v2.1, 2026-12-02)

**Decision authority:** Approved by the researcher in the review of PR #43 (issue #39; review 6159361036: "Please approve coulomb friction in the scientific specification and implement it"), and confirmed directly to the coding agent: "I approve all of the changes to the scientific specification". This approves recommendations 1–6 of `docs/friction_model_selection.md` Section 7. This section resolves Section 25.6 item 1, Section 26 gate 3 and Section 27 gate 1 for the initial model. It selects **no coefficient value**. All earlier approvals, including Sections 26–31, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Friction law (production) | **Rate-independent Coulomb friction, imposed exactly** at the exact-contact nodes: open `lambda_t = 0`; stick `Delta s_k = 0` with `abs(lambda_t,k) <= mu lambda_n,k`; slip `lambda_t,k = -mu sigma_k lambda_n,k` with `sigma_k Delta s_k >= 0`. Solved with the Signorini condition (Section 26) inside the generalized-alpha Newton step (Section 29) by the Alart–Curnier stick/slip/open semismooth rule. | Requires the exact normal contact (level ground). Unconverged steps are flagged and stop the run; nothing is clipped or regularized. |
| Coefficient | **One effective `mu` per outsole–surface condition**, with `mu_s = mu_k`. No pressure, rate or temperature dependence initially. Overground and treadmill surfaces have separate coefficients. | `mu` must come from the independent tests of `docs/friction_model_selection.md` Section 6, or from a documented source for the same compound and surface. It is never fitted to running GRFs, moments, COP or force-derived events (Section 1). Every value used before such data exist is synthetic and labelled (`FrictionLaw.provenance`). `mu(p)`, `mu(v)` or `mu_s > mu_k` require new approval, based on the decision rule of that section. |
| Kinematics and conventions | Slip is the increment of the belt-material coordinate, `Delta s_k = (u_k,n+1 - u_k,n)·t - (v_g·t) dt` (Section 27). A sticking node moves with the belt. The cone is imposed on the consistent nodal ground-on-shoe reactions (`f_k = lambda_n n + lambda_t t`, `lambda_n >= 0`). The shoe-on-ground force is `-f_k`. | For constant `mu` the nodal cone is the nodal-quadrature form of the pointwise cone and does not depend on the area measure. `b_c(X)` would matter only for a pressure-dependent `mu`. |
| Energy | Frictional dissipation `D_f = sum_slip mu lambda_n abs(Delta s) >= 0` per step (alpha-level reactions), reported as the step's `contact_dissipation`. It is reported separately from viscous dissipation, penalty energy, unattributed impact loss, belt-drive work and the algorithmic dissipation. Energy audits use the momentum-consistent work `sum f_bar · Delta x` (Sections 30–31). | `D_alg` computed with the alpha-level impact work does not converge with exact contact, with or without friction. |
| Frictionless option | `friction=None` or `FrictionLaw.frictionless()` (or `mu = 0`) runs exactly the frictionless code path. | It is kept for regression and controlled comparisons. |
| Other candidates | The regularized rate-dependent law is kept **only as a verification baseline** (`contact/friction_candidates.py`), with a stated `eps_v` and an `eps_v`-convergence study. The tangential penalty is **not adopted**. The shoe component refuses both. | Revisit the penalty only if an independently measured tangential tread compliance is added. |
| Reporting tolerance | The tangential impulse is reported with its dt and mesh scatter, expected to be about 1 % of the gross tangential impulse, for each representative case. | Near-threshold stick events lock in slightly different tangential pre-strain at different dt (history dependence of Coulomb friction). |

Evidence:

- **Pure-Python benchmarks** (PR #43; `contact/friction_candidates.py`, `tests/unit/test_friction_candidates.py`):
  - exact stick to 1e-15;
  - stick–slip–reversal converging at first order to an independent event-driven solution;
  - dissipation equal to `mu N` × slip to 1e-6;
  - exact discrete partial slip;
  - normal unloading and lift-off;
  - belt Galilean consistency;
  - the frictionless limit equal to the FE-08 integrator to 1e-12 m.
- **FE backend** (`dynamics/fe_backend.py`, `tests/benchmarks/test_shoe_friction.py`):
  - the frictionless options reproduce FE-10 bitwise;
  - gross sliding gives `f_x = -mu f_y` at every slipping node (1e-12) and `F_x = -mu F_y` in total (1e-6);
  - a sub-threshold shear keeps every node stuck to 1e-15 m;
  - on the heel strike (`mu = 0.6`, synthetic), every alpha-level nodal reaction is within the cone, friction opposes slip, `D_f` is nondecreasing, the linear and angular momentum tolerances of FE-10 hold, and `abs(D_alg) < 1e-3 (W_visc + D_f)`;
  - a 2 m/s belt reproduces the stationary forces to 1e-7;
  - the tangential, normal and angular impulses converge under dt refinement (tangential to about 1e-4 of the gross impulse) and under mesh refinement (ratio about 0.4);
  - Newton takes at most 6 iterations per step.

Remaining gates (unchanged or newly explicit):
1. **Coefficients:** carry out the identification plan; until then all friction runs are synthetic.
2. **Geometry and dimension:** inclined or curved ground (Section 26 gate 4); mediolateral and spin friction in a later 3D model.
3. **Distributed solver:** the friction rows must be ported with the PETSc/SNES port (Section 31 gate 1).
4. **Periodic shooting:** the non-smooth stick/slip transitions add to Section 26 gate 2.

## 33. Decision update — full-body OpenSim body model (v2.2, 2026-12-02)

**Decision authority:** Approved by the researcher in the review of PR #44 (BIO-00, issue #27), review 6159980065: "Please approve the saggital stingel model". This section partially resolves D11 (Section 11) for the **choice of model and its sagittal coordinate configuration only**. Section 33.1 then adopts the generic scaling template and the mass/inertia scaling rules. The MTP coordinate, the marker set, the geometric scale factors and foot–shoe registration (D12) remain open, and are listed below. All earlier approvals, including Sections 26–32, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Body model | The Stingel et al. (2026) model `strong_mk15_rv1_dgf_kneedampremoved.osim` from `stingjp/ExotendonPredictions@ca92116` (SHA-256 `efa4a7b4…99f4f`, CC0), stored verbatim in `data/models/stingel2026/`. It has 22 rigid bodies, with head and neck lumped into the torso; this is the full-body representation of D02. | Only its skeleton and inertial properties are used. Its muscles, coordinate actuators, passive coordinate forces, MTP springs and foot–ground contact spheres are not part of the Phase 1B model. The distributed inertial values are subject-scaled (73.48 kg); subjects are scaled from the generic template of Section 33.1. |
| Sagittal configuration | The 16 sagittal independent coordinates: `pelvis_tilt` (= φ of Section 4), `pelvis_tx` and `pelvis_ty` (recovered from the COM-relative pelvis transform), `lumbar_extension`, and per side `hip_flexion`, `knee_angle`, `ankle_angle`, `mtp_angle`, `arm_flex` and `elbow_flex`. `pelvis_list`, `pelvis_rotation`, `lumbar_bending` and `lumbar_rotation` are held at 0. | The dependent `knee_angle_beta` coordinates and the walker-knee and patella spline functions are evaluated from the file, never prescribed independently. |
| Joint definitions | Used as distributed: **no planarization** of the oblique knee, ankle, MTP and elbow axes was approved. Sagittal quantities (`H_COM,z = I_eff φ̇ + h`, x–y positions and velocities) are taken from the exact chain. | The foot moves out of the plane by 21–40 mm under synthetic sagittal motion. The rule for projecting this motion onto the 2D shoe is part of D12. Out-of-plane momentum H_x and H_y is outside the 2D model (D01). |
| Mass accounting | Every Phase 1B COM, momentum and inertia is **human-body only**. | The total human-plus-shoe quantities must add the shoe mass and deformation momentum exactly once (Sections 3 and 5, D07). |

Evidence (PR #44; `scripts/bio00_osim_tools.py`, `tests/unit/test_bio00_opensim_model.py`, `docs/bio00_model_selection.md`):
- An independent NumPy evaluator reproduces the following OpenSim 4.6 results at 7 synthetic states, to round-off: poses (≤ 1e-12), angular velocities (≤ 1e-11 rad/s), COM and COM velocity, central angular momentum (≤ 1e-10 kg m²/s) and `I_eff`.
- `H_z = I_eff φ̇ + h` holds exactly. `I_eff` equals the parallel-axis sum. The quantities are invariant under root translation and rotation about ground z, and velocities match finite differences.
- Total mass is 73.48 kg, with every body counted once and all inertias symmetric positive definite.

### 33.1 Generic scaling template and mass/inertia scaling (review 6160118386)

**Decision authority:** Approved by the researcher in the review of PR #44, review 6160118386: "Please adopt the changes recommended in the previous comment (S1b, S3i, etc), and then implement all steps necessary to satisfy BIO-00". This adopts the recommendations S1(b), S3(i), S4(ii) and S5, and option (d) for the `toes_l`/`torso` COM anomalies, as given in `docs/bio00_model_selection.md` §9.1–9.2. Review 6161244208 then chose option (a) for S6, the template's knee range (§9.3). S2 carried no recommendation and remains open. No scaling is implemented here: that is BIO-02.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Generic template (S1(b)) | **Rajagopal 2016**, `opensim-models@d9b05d4` `Models/Rajagopal/Rajagopal2016.osim` (SHA-256 `3f5c5f23…6bf4`, 75.337 kg). It is held in the approved Stingel sagittal configuration (the 16 coordinates above) by fixing: `pelvis_tz`, `hip_adduction`, `hip_rotation`, `subtalar_angle`, `arm_add`, `arm_rot`, `wrist_flex` and `wrist_dev` = 0; `pro_sup` = 1.48353 rad (the Stingel forearm weld); and the four out-of-plane coordinates = 0 (`scripts/bio00_template.py`, `STINGEL_CONFIGURATION`). | Committed verbatim as `data/models/rajagopal2016/Rajagopal2016.osim`, pinned by SHA-256. License: MIT, as stated by the researcher in review 6162194960; the source repository itself has no LICENSE file. The Stingel file remains the scaled reference example. |
| Mass and inertia scaling (S3(i)) | Preserve the template's mass distribution: `m_i = m_subject · m_i,template / m_template`, where `m_subject` is the independently measured body mass. Inertias scale with the mass factor and the squared segment dimension factors, as in OpenSim. Each segment's COM and inertia stay with its own body. | Regression-based segment parameters (e.g. de Leva) may be reported only as a sensitivity analysis. |
| Scaling tool (S4(ii)) | An in-project reimplementation of the scaling operations: frame offsets, marker locations, `MultiplierFunction` scales, COMs, masses and inertias. It is verified against OpenSim outputs generated offline and committed. | OpenSim is not a runtime or test dependency. |
| Scaled-model acceptance checks (S5) | The summed mass equals the measured mass. Every inertia is symmetric positive definite and satisfies the triangle inequality. Left/right mirror symmetry holds unless an asymmetry is deliberately recorded. Static-trial marker residuals are reported. The default-pose `I_eff` is compared with anthropometric norms. | No GRF, moment, COP or force-derived data may enter scaling (Section 1). Numerical thresholds are set in BIO-02. |
| Standardized identifiers (review 6162194960: "Please mark the proposal as approved") | The segment and coordinate identifiers in `data/models/stingel2026/name_mapping.json` (e.g. `root.phi` = `pelvis_tilt`, `theta.knee_flexion_r` = `knee_angle_r`), with model-to-project sign +1 and the documented sagittal-view signs. | The same identifiers apply to the configured template, which has the same body and coordinate names (its root joint is named `ground_pelvis`). |
| `toes_l` and `torso` COM anomalies | Resolved by the template (option (d)): Rajagopal 2016 is exactly mirror-symmetric, and its torso COM z is 0. | The distributed Stingel file is unchanged; its anomalies remain documented. |
| Template knee and coordinate ranges (S6, review 6161244208: "Let's choose option (a)") | **Option (a): Rajagopal 2016 unchanged.** Its knee and patella functions are used only as defined (13-knot `SimmSpline`s on 0–120°), with its own coordinate ranges. Nothing is transplanted from the Stingel file or any other model. | Prescribed frames outside a template range, including knee flexion > 120° (where `SimmSpline` extrapolates linearly), hip extension beyond −30° and MTP beyond ±30°, are **flagged and counted, never clamped or regularized** (BIO-04/05 diagnostics). RajagopalLaiUhlrich2023 (native 0–140° knee) is a possible future alternative if such frames prove common or influential; it is not approved. |

Evidence (PR #44; `scripts/bio00_template.py`, `tests/unit/test_bio00_template.py`, `data/models/rajagopal2016/`):
- **Joint-by-joint equivalence.** The configured template has the same 22 bodies, the same parent/child tree and the same 16 independent coordinates as the approved Stingel configuration.
- **Rotations.** Every body's rotation in ground matches the Stingel model to ≤ 2.1e-5° over synthetic sagittal poses. The exception is the welded forearm (radius and hand): Rajagopal's pro/sup axis is oblique to Stingel's weld rotation axis, which leaves a 4.37° orientation residual at `pro_sup` = 1.48353 rad (the best fit is 1.48194 rad, with the same residual).
- **Masses.** Every Stingel body mass equals the template mass × 0.975351 (= 73.48/75.337) to 1e-16. The Stingel file was therefore produced by exactly the approved S3(i) mass scaling. Its offsets carry non-uniform per-segment, per-axis factors (e.g. foot y factor 1.66).
- **OpenSim agreement.** The NumPy evaluator reproduces the following OpenSim 4.6 results for the configured template and the full 39-coordinate model (UniversalJoint wrists, 3-DOF hips and shoulders) to round-off: poses ≤ 1e-12, ω ≤ 1e-11 rad/s, central momentum ≤ 1e-10 kg m²/s, `I_eff`, and foot-marker station kinematics.

Remaining gates (D11 and D12):
1. **S2, geometric scale factors (BIO-02).** Marker-pair distances from a static trial, or anthropometric measurements, plus a rule for the medio-lateral factors.
2. **Out-of-range diagnostics (S6(a)):** BIO-04/05 must report the number and timing of frames outside the template coordinate ranges; whether any later action is needed depends on those counts.
3. **MTP coordinate:** no marker lies on the toes. Whether `mtp_angle` is prescribed, fixed, or tied to the shoe forefoot is open (D11/D13).
4. **Marker set and mapping** for the intended datasets (D11).
5. **Foot–shoe registration (D12):** the attachment body or bodies, the transform, and the out-of-plane projection rule.

## 34. Decision update — motion-capture data sources (v2.3, 2026-12-03)

**Decision authority:** The researcher approved both items. They first asked for them in the PR #46 review (BIO-01, issue #28), review 6175788768: "Can you approve force plates as a source of body weight, allow ezc3d as a dependency and support C3D reading". They then confirmed directly: "please approve both of these requests". This section resolves open questions Q1 and Q2 of `docs/mocap_input_schema.md` §7. All earlier approvals, including Section 1 and Section 33.1 (S3(i), S5), are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Body-mass source | Static standing force-plate weighing may supply the measured `m_subject` of Section 33.1 S3(i), as `m = W / g`. `W` is the static vertical force and `g` = 9.80665 m/s² (Section 3). Anthropometry source label: `force_plate_static`. | Masses only; the label is rejected for heights and lengths. It applies only to a static standing weighing. Ground reactions, moments, COP and events from running trials remain validation-only (Section 1). They must never enter scaling, IK, initialization or periodic fitting. |
| C3D import | Lab data may be read directly from C3D with the `ezc3d` package (`ezc3d>=1.7.2`, from PyPI wheels, pinned in `uv.lock`). Its use is limited to the reader `read_c3d` in `biomechanics/mocap_adapters.py`, which produces the neutral `LabExport`. | The C3D reader follows the routing rules listed after this table. TRC import remains supported. |

The C3D reader must:
- Import only marker points into the prediction input.
- Give points from the `FORCES`, `MOMENTS`, `ANGLES`, `POWERS`, `SCALARS` and `REACTIONS` type groups non-marker kinds.
- Class unlisted points whose labels look force-like as force channels, which never reach the prediction side.
- Treat negative-residual and NaN samples as missing.
- Copy analog (force-plate) channels only to the validation-only record.
- Never read the `EVENT` section.

## 35. Decision update — exact-contact impact loss and the shoe energy audit (v2.4, 2026-12-03)

**Decision authority:** Approved by the researcher in the review of PR #47 (FE-13, issue #41), review 6177153404: "For P1 and P2, adopt the recommended approaches. For P3, allow the O(h) loss and rely on h->0". This approves recommendations P1 and P2 of `docs/fe13_energy_audit.md` Section 4 and settles P3 by accepting the loss under mesh refinement. It changes no physical model, equation or parameter. All earlier approvals, including Sections 26, 29 and 31, are unchanged; in particular the Section 29 assumption of nonzero foam viscosity for exact-contact production runs stays in force.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Interpretation of the unattributed contact loss `L_c = -(W_ground - W_drive + Delta E_c + D_c)` | A **numerical** loss of exact nodal Signorini contact with a consistent mass, not a physical contact dissipation. The semi-discrete constraint implies a perfectly inelastic (`e = 0`) impact of each landing node, `1/2 v^T W^{-1} v` with the Delassus operator `W`; the total scales like `rho b L h_y v^2` (O(h)). Generalized-alpha adds a time-discrete redistribution (Newmark velocity `~ -(gamma/beta - 1) v^-` of a landed node) that moves this energy among `L_c`, `D_alg` and, with `eta > 0`, `W_visc`. | `L_c` is frictionless constraint work. Friction dissipation is reported separately as `D_c` (Section 32). No physical impact law, restitution coefficient or contact damping is part of the model. |
| Energy reporting (P1) | Every dynamic run reports, separately and cumulatively in the lab frame with the signs of `docs/fe13_energy_audit.md` §1.1: `Delta K`, `Delta V` (foam and plate split), `W_attach`, `W_grav`, `W_ground`, `W_drive`, `Delta E_c`, `W_visc`, `D_c`, `L_c`, `D_alg`, the identity `W_attach + W_grav + W_drive = Delta K + Delta V + Delta E_c + W_visc + D_c + L_c + D_alg`, and the backend energy diagnostics: secant-velocity viscous integral, ground work by contact transition, `e = 0` impact-loss estimate, impact and re-impact counts, largest spurious Newmark normal velocity of a node in contact. | With `eta > 0`, only the total `W_visc + L_c + D_alg` is `dt`-converged; its split is not and must not be interpreted physically. `D_alg` with exact contact is not a clean integrator diagnostic. |
| Convergence acceptance (P1) | For each representative loading case, mesh convergence of the impulse **and** of `W_visc` and of the total loss `W_visc + L_c + D_alg` is demonstrated, together with the Section 29 `dt` convergence. | Applies to exact-contact production runs. |
| Zero viscosity (P2) | Exact-contact dynamic runs with `eta = 0` are **verification only**, never production results. | The loss is then discretization dependent (repeated micro-impacts, non-monotone in `dt`). |
| Removing the O(h) loss (P3) | **Not adopted.** The O(h) loss is accepted and controlled by mesh refinement (`h -> 0`). Mass redistribution, contact-stabilized Newmark and compliant normal contact are not implemented. | Revisit only if mesh refinement cannot bring the total loss within the acceptance tolerance of a case. |

Evidence (PR #47; `src/running_contact_validation/dynamics/energy_audit.py`, `tests/unit/test_energy_audit.py`, `tests/benchmarks/test_shoe_energy_audit.py`, `scripts/fe13_energy_audit.py`, `docs/fe13_energy_audit.md`), on illustrative parameters:
- **Exact semi-discrete reference (1D bar).** One `e = 0` impact with loss `1/2 m_eff V^2`, halving with `h` (2.89 / 1.44 / 0.72 % of `E_0`); the elastic rebound tends to the continuum value. Generalized-alpha 0.8 without viscosity chatters (3–9 impacts) and loses 1.5–2x more. With viscosity it reproduces the reference total loss and rebound to about 1e-3, while its `W_visc` exceeds the exact one by the `e = 0` loss.
- **Ledger (FE-10 demonstration).** No double counting: persistent frictionless contact does zero work, `W_visc = 0` exactly when `eta = 0`, the secant and Newmark viscous integrals agree to 2e-4, and rigid motion has no loss.
- **Convergence (`eta = 300 Pa s`).** `W_visc + L_c + D_alg` converges in `dt` (0.85976 → 0.85944 J) and mesh (0.85946 / 0.85931 / 0.85920 J for n = 1, 2, 4). The `e = 0` estimate is `dt`-converged and falls with the mesh (3.4e-4 / 1.0e-4 / 3.6e-5 J).
- **Controls.** Resolved penalty contact removes the loss (`L_c ~ 1e-5 J`); slow contact onset gives `L_c -> 0` linearly in `dt`; the loss grows roughly like `v^2` and is insensitive to the impact phase.

Remaining gates:
1. **Representative cases:** mesh convergence of `W_visc` and the total loss for measured-geometry cases once they exist (Section 31 gate 2).
2. **PETSc backend:** the energy diagnostics are implemented in the serial production backend; the distributed backend (FE-12) reports the ledger terms but not yet the extra diagnostics.
3. **Periodic shooting:** the non-smooth impact transients add to Section 26 gate 2.

## 36. Decision update — marker-pair scale factors and the inertia scaling rule (v2.5, 2026-12-03)

**Decision authority:** Approved by the researcher in the review of PR #50 (BIO-02, issue #29), review 6179401077: "Ok let's approve S1b and S2i". This resolves S2 of Section 33.1, which was gate 1 of the Section 33.1 remaining gates, with option (i). The same review's "S1b" was clarified in review 6179447034: "I meant in this pr's numbering, decision 1 option b (affine stretch)". Review 6179582349 confirmed it: "Yes I mean the affine inertia rule, please approve it". This approves the affine-stretch inertia rule for unequal factors. It supersedes the "as in OpenSim" wording of Section 33.1 S3(i) for that case only; the equal-factor case is unchanged. All other earlier approvals, including Sections 1, 33.1 (mass rule S3(i), S4(ii), S5) and 34, are unchanged.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Geometric scale factors (S2(i)) | **Marker-pair factors from a static trial**, as computed by OpenSim's ScaleTool (`ModelScaler`, `scaling_order = measurements`). For each measurement, the factor is the mean over its marker pairs of `d_exp / d_model`. `d_exp` is the mean, over the static-window frames in which both markers are present, of the per-frame marker distance. `d_model` is the distance between the same template markers in the unscaled template's default pose. The factor is assigned to the listed `(body, axis)` entries. Medio-lateral (z) factors come from marker pairs in the same way, for example marker widths. | The static trial is a prediction-side `MarkerTrial` in SI units. It contains markers only, so no force data can enter (Section 1). The marker-pair table depends on the dataset's marker set (D11, still open) and is an input with its own provenance. |
| No implicit defaults | Every template body axis gets a factor, either from a measurement or explicitly with a written reason. Each `(body, axis)` is set at most once. Missing samples are skipped and counted, never filled. | This differs from OpenSim, which leaves uncovered bodies at 1 without saying so. |
| Left/right | Factors are not symmetrized. Bilateral measurements, with pairs from both sides averaged into one factor applied to both sides, give mirror-symmetric factors. Per-side measurements need a declared asymmetry with a reason (S5). | — |
| Scaling tool (S4(ii)) | `biomechanics/marker_scaling.py`, with position-level template kinematics in `biomechanics/osim_kinematics.py`. OpenSim is used offline only. | — |
| Inertia scaling for unequal factors (decision 1, option (b); review 6179447034) | **Affine stretch.** With the template second-moment tensor about the COM, `J = tr(I_t)/2 · 1 − I_t`, and `S = diag(s_b)`: `J' = S J S` and `I_b = (m_b / m_b,t)(tr(J') 1 − J')`. Equal factors give `(m_b/m_b,t) s² I_t`, identical to OpenSim. The masses (S3(i)), COMs, joint frames, translation functions and markers are scaled as in OpenSim (Section 33.1). | Rationale: the rule is exact for the template mass distribution stretched by `S`, and continuous in the factors. OpenSim 4.6's cylinder rule discards the template's third diagonal moment and jumps at equal factors: torso `I_zz` +3%, pelvis `I_yy` +18% for a 1e-6 change in one factor. Scaled inertias therefore differ from OpenSim-scaled models whenever a body's factors are unequal. The OpenSim rule remains available as `scale_model(..., inertia_rule="opensim")`, for cross-checks only. |

Rationale for S2(i): it matches the scaling lineage of the approved Stingel model. Its factors are per segment and per axis, with medio-lateral factors different from 1, consistent with ScaleTool marker-pair scaling (PR #50 discussion). It is more subject-specific than anthropometric lengths.

Verification (PR #50; `tests/unit/test_bio02_marker_scaling.py`; references generated offline with OpenSim 4.6 by `scripts/bio02_opensim_marker_scaling_reference.py` and `scripts/bio02_opensim_scaling_reference.py`):
- **OpenSim ScaleTool agreement.** On a synthetic static trial (template scaled by known factors, 0.5 mm jitter, 21 frames) with an illustrative bilateral pair table, the factors match OpenSim 4.6 `ModelScaler::processModel` to ≤ 1e-14 relative.
- **Kinematics.** The template kinematics reproduce OpenSim marker positions (≤ 1e-13 m) for all five synthetic scaled models.
- **Analytic cases:**
  - Same-body pairs recover uniform segment factors exactly.
  - Global uniform scaling is recovered by cross-body pairs.
  - The factors do not depend on the lab frame.
- **Rules.** The handling of missing samples, the no-default and single-assignment rules, and the asymmetry rules are tested.
- **Inertia rule** (`tests/unit/test_bio02_scaling.py`):
  - The affine rule equals OpenSim for equal factors, and it is exact for a stretched solid cylinder.
  - It is continuous at equal factors.
  - Every scaled inertia is symmetric positive definite and satisfies the triangle inequality.
  - With `inertia_rule="opensim"`, the whole scaled model matches OpenSim 4.6 to round-off.
  - The `I_eff` difference between the two rules on the synthetic non-uniform cases is −0.26% to +0.75%.

Remaining gates:
1. **D11 marker set and its marker-pair table** for the intended datasets. Deferred by the researcher until the actual dataset is available (review 6179582349). The fixture table used in verification is not an approved table.
2. **Static-trial marker residuals (S5):** need marker placement and IK (BIO-03).
3. **Default-pose `I_eff` norm (S5):** the literature source for comparison is not yet chosen.

## 37. Decision update — marker-based inverse kinematics (v2.6, 2026-12-03)

**Decision authority:** Approved by the researcher in the review of PR #51 (BIO-03, issue #30), review 6180393804: "For decisions P1-P3 take the recommended course of action. For P4, let's add opensim as a dependency and compare the computational efficiency (runtime) of the opensim vs the least squares implementation". This approves the recommendations P1–P3 of `docs/bio03_inverse_kinematics.md` §7. For P4 it approves the `opensim` dependency and asks for a runtime comparison; the comparison is in `docs/bio03_inverse_kinematics.md` §8. Review 6206609597 then chose the production backend: "Please adopt least squares as the default". All earlier approvals are unchanged, including Section 1, Section 33 (the 16 sagittal coordinates and the configuration values), Section 33.1 S6(a) and Section 36.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| IK problem | Per-frame weighted marker least squares, `min_q Σ_i w_i ‖x_i(q) − y_ik‖²`, in the lab frame `L` = model ground. Locked coordinates are held fixed and coupled coordinates are evaluated from the model. This is the marker objective of OpenSim's IK. | The inputs are marker positions only (a `MarkerTrial`). No GRF, moment, COP or force-derived event enters the solve, its settings, its weights or its initial guess (Section 1). Failed frames are flagged, never regularized or filled. |
| Marker set, mapping and weights (P1) | The intended dataset's own marker protocol, mapped to the template's model markers by anatomical landmark. Model markers are added where the template lacks one. Weights are **uniform** initially. They may be revisited only with inverse marker-noise variances estimated from static trials. | The concrete table is deferred until the dataset is available (as in review 6179582349). Weights must never be tuned against GRFs or validation outcomes. Verification fixtures are not approved tables. |
| Coordinate locking (P2) | The 16 sagittal coordinates of Section 33 are free. Every other independent coordinate is locked at its Section 33.1 configuration value. `mtp_angle_r/l` is locked at 0 unless the marker set includes toe-segment markers. | Implemented as `inverse_kinematics.approved_sagittal_settings`. This ties to Section 33.1 gate 3 (MTP). |
| Coordinate bounds (P3) | `coordinate_bounds = "none"`: frames outside the template coordinate ranges are reported (frames below or above the range, and at a bound), never clamped (Section 33.1 S6(a)). | `"template_ranges"` (OpenSim's clamped behaviour) is kept for cross-checks only. |
| OpenSim dependency (P4) | `opensim>=4.6` (PyPI wheels for CPython 3.11–3.13; 4.6 pinned in `uv.lock`) is a project dependency. Its IK calls are isolated in `biomechanics/opensim_ik.py` and selected with `solve_inverse_kinematics(..., backend="opensim")`. That backend shares the mapping, settings and post-processing with the in-project least-squares backend. | The internal data/API layer does not import OpenSim. Tests of the OpenSim backend skip when it is absent. OpenSim (accuracy 1e-10) is a cross-check backend only; see the next row. |
| Production IK backend (review 6206609597) | **Least squares** (`backend="least_squares"`, the default of `solve_inverse_kinematics`). | Chosen after the runtime comparison of `docs/bio03_inverse_kinematics.md` §8: OpenSim is 1.2–1.4× faster at matched accuracy (1e-10) and gives the same results to 2e-7 rad; its default accuracy (1e-5) is not adequate here; and with a coordinate at a clamped bound it fails at 1e-10. |

Verification (PR #51; `tests/unit/test_bio03_inverse_kinematics.py`; the reference is generated by `scripts/bio03_opensim_ik_reference.py`; timings by `scripts/bio03_ik_runtime.py`):
- **Recovery:** noise-free synthetic configurations are recovered to ≤ 1e-9 rad or m.
- **Agreement:** OpenSim 4.6 and the least-squares backend agree to ≤ 5e-7 rad (observed ~2e-7) at OpenSim accuracy 1e-10.
- **Invariance and signs:** rigid-transformation, source-frame and sign-convention tests pass.
- **Force channels:** source files that also contain force channels give bit-identical IK.
- **Dropout:** missing samples are skipped, and segment dropout is reported as `underdetermined`.

Remaining gates:
1. **P1 table:** the concrete marker table for the dataset, deferred until the dataset is available.
2. **Static-trial marker residuals (S5 of Section 33.1):** these can now be computed with IK over the static window (`frames=`). Marker placement (ScaleTool-style) is not part of any approval.
3. **Real data:** a small real marker-only example needs approval of the source and the data handling (issue #30).

## 38. Decision update — joint-trajectory processing (D13 Q1–Q6) (v2.7, 2026-12-06)

**Decision authority:** Approved by the researcher in the review of PR #52 (BIO-04, issue #31), review 6208631807: "Approve the recommendations for Q1-6. For Q7, can you describe in more detail how the choice to preserve every stride would fit into the broader project?" This approves the recommendations Q1–Q6 of `docs/bio04_trajectory_fitting.md` §7, as written at commit c45fdfc. It partially resolves D13 (Section 11). Q7 (which strides are prescribed) remains **open**. All earlier approvals are unchanged, including Section 1 (no force-derived events), Section 4 (θ, θ̇ prescribed from a smooth periodic fit), Section 7 (periodic, sufficiently differentiable trajectory; distortion reported), Section 33.1 S6(a) and Section 37.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Stride event and phase (Q1) | Strides are bounded by consecutive maxima of `hip_flexion_r` (late swing), with the right side as reference. Each maximum must dominate every valid sample within ±`min_separation_s` (half the stride duration, about 0.35 s for running), and is located by the vertex of the least-squares quadratic through the valid samples within ±0.1 s. Maxima of `hip_flexion_l` give the reported contralateral phase. Event source label: `coordinate_extremum`. | Coordinate data only: no GRF, moment, COP or force-derived event (Section 1). Peaks closer than `min_separation_s` to a record end are not events. The contralateral phase is reported, never imposed. Jointly estimating the stride period with the fit is the fallback if the event proves imprecise on real data (not approved, not implemented). |
| Smoothing family (Q2) | Periodic uniform quintic B-spline in the stride phase τ, with roughness penalty `λ ∫₀¹ (d³p/dτ³)² dτ` (m = 3). The fitted function is C⁴ everywhere, including the stride boundary. θ̇ and θ̈ are evaluated analytically from the same coefficients. | The representation is `q(t) = p(τ mod 1) + b (t − t0 − T/2)`, where `b` is non-zero only for drift coordinates (Q5). |
| Smoothing parameter and knots (Q3) | λ is chosen per coordinate and per stride by minimum generalized cross-validation over the pre-registered dimensionless grid `λ ∈ {10^(−16), 10^(−15.5), …, 10^(−6)}`. The number of intervals is `n = ceil(T / 10 ms)`. | The λ sensitivity sweep is reported for every prescribed coordinate. A GCV minimum on a grid end is flagged. The GRF sensitivity to λ at ±1 decade is required downstream (Section 10). A pooled per-trial λ or a noise-based discrepancy rule may replace GCV once real trials and static-trial noise estimates exist, but only with new approval. |
| Weighting (Q4) | **Uniform** weights over valid samples (converged IK frames, finite values). | Consistent with Section 37 P1. Inverse IK-covariance weights may be revisited with static-trial marker-noise estimates. Weights are never tuned against GRFs. |
| Drift terms (Q5) | `pelvis_tx` is fitted as periodic plus a linear drift, **both overground and on the treadmill**. All other coordinates, including `pelvis_ty`, `pelvis_tilt` and every joint angle, are strictly periodic. | The drift rate is reported. Overground it is compared with the independently measured speed V; on the treadmill it is a periodicity diagnostic (expected ≈ 0). It is never imposed. Root-coordinate fits are diagnostics and validation comparisons (and possible mode-B initial guesses), not prescribed inputs (Section 4). |
| Quality flags (Q6) | **Provisional reporting flags; flag, never fail or drop:** RMS residual > 2° (angles) or > 5 mm (translations); largest gap > 10 % of the stride; residual at either stride end > 3× the RMS residual; stride duration more than 3 % from the trial median; any fitted value outside the template coordinate range; family continuity order < 2; GCV minimum on a grid end. | The final acceptance thresholds belong to D13/D17 after the first real trials. |

Implementation: `biomechanics/trajectory_fitting.py`, with `approved_strides`, `approved_fit_settings`, `fit_stride_gcv` with `APPROVED_LAMBDA_GRID`, `fit_strides_approved` and `quality_flags`. Each carries the approval reference `APPROVAL_D13_Q1_Q6`.

Verification (PR #52; `tests/unit/test_bio04_trajectory_fitting.py`; `scripts/bio04_trajectory_fit_study.py`; all data synthetic):
- **Recovery.** Band-limited truths are recovered to ≤ 1e-11 rad and ≤ 1e-9 rad/s on regular, irregular and gappy time bases. The quintic spline converges at the theoretical rates, O(h⁶) for angles and O(h⁵) for velocities (observed order within 0.3).
- **Boundary continuity.** Derivatives of orders 0–4 are continuous at the stride boundary to round-off, and the 5th derivative jump is non-zero.
- **Bias/variance.** As λ increases, variance falls and bias rises monotonically, and the angle MSE has an interior optimum. GCV comes within 2–14 % of the oracle angle error in every benchmark case.
- **Events.** The refined events have no spurious or missed events at σ = 0.5–2°. The stride-duration RMS error is 1.3 ms (σ = 0.5°) and 5.1 ms (σ = 2°), against 14.5 and 29.2 ms for the 3-point vertex. A 5 ms duration error adds about 8 °/s velocity RMSE.
- **Force independence.** Force channels in the source file give bit-identical fits and events.
- **Flags.** Each approved flag triggers on its condition.

Remaining gates:
1. **Q7, which strides are prescribed:** open; see `docs/bio04_trajectory_fitting.md` §7.
2. **Real data:** the precision of the hip-flexion event and the flag thresholds must be checked on the first real trials (D13/D17).
3. **λ sensitivity of the predicted GRF:** to be reported once the coupled prediction exists (Section 10).

## 39. PROPOSED decision update — two-rigid-body foot and two-region sole attachment (BIO-06, issue #33)

**Status: PROPOSED, NOT APPROVED.** Issue #33 states that the researcher approved these choices in the BIO-06 design discussion. Under `CLAUDE.md` §4, issue text alone is not a recorded approval, and no approving GitHub comment was found when this was written. This section therefore takes effect only after the researcher explicitly confirms it on the BIO-06 pull request, and that comment is then cited here. Until then, Sections 6 and 30 (a single rigid foot–shoe attachment) remain the approved model. Details: `docs/bio06_foot_kinematics.md`.

| Topic | Proposed choice | Scope / caveat |
| --- | --- | --- |
| Anatomical foot | Two rigid bodies per side: proximal `calcn` (calcaneus, midfoot and metatarsals; project id `rearfoot_{r,l}`) and distal `toes` (phalanges), joined by the existing oblique MTP pin `mtp_angle_{r,l}` (`theta.mtp_{r,l}`). | No independent metatarsal articulation and no extra foot DOFs. The 3D OpenSim transforms are used unplanarized (Section 33). |
| Foot–sole boundary | The complete upper-facing sole boundary is partitioned exactly once into proximal rigid (`X_1 ≤ s_a`), transition and distal rigid (`X_1 ≥ s_b`) regions. The rigid regions follow the `calcn` and `toes` planar attachment motions exactly. In the transition, the displacement `u = (1 − w) u_p + w u_d` of the two rigid fields is blended at the same registered reference point, with the quintic smoothstep `w`. | This would supersede the single rigid attachment of Sections 6 and 30 once a backend implements it. It is an idealized kinematic boundary condition: no plantar contact, soft tissue, upper or insole, slip or separation. Outsole contact is unchanged. `s_a` and `s_b` are deferred to the static registration. The choice `s = X_1` is to be confirmed. |
| Reaction transfer (Phase 3) | Virtual work: `Q_k = Σ_j G_jkᵀ f_j`, which splits each transition-node force `(1 − w) : w`. Global force and moment balance hold exactly. | The lift to the 3D bodies depends on the D12 projection rule. |
| MTP status | MTP is `estimated` with toe-segment markers; otherwise it is `unobserved` and held at 0 for IK only (`fixed_for_IK`). An unobserved MTP is never prescribed as a physical trajectory; in Phase 3 it becomes a dynamic coordinate with a passive law that is still to be selected. | No GRF, moment, COP or event data are used. Anatomical MTP stiffness is kept separate from the FE shoe bending resistance. |

Open gates: the D12 3D-to-2D projection (options and a recommendation in `docs/bio06_foot_kinematics.md` §7); the numerical registration transforms and partition; MTP observability for the dataset markers; the passive MTP law (Phase 3).

## 40. Decision update — 3D-to-2D foot-attachment projection (D12 method) (v2.8, 2026-12-11)

**Decision authority:** Approved by the researcher on PR #55 (BIO-06, issue #33), in issue comment 7611634013, repeated verbatim as 7611635742: "I approve **Option C: planar Procrustes projection of the attachment-region landmarks** to obtain the 2D rigid pose for each anatomical attachment region." This resolves the projection-method choice of D12 (Section 33 "Joint definitions"; Section 33.1 gate 5). It does **not** approve any of the following:
- numerical foot-to-shoe transforms;
- landmark coordinates or weights, before registration measurements justify them;
- the transition width or location;
- the registration protocol as a whole;
- the passive MTP law or its parameters.

The proposed Section 39 is unaffected and remains proposed. All earlier approvals are unchanged; in particular Section 33 (no planarization) and Section 1.

| Topic | Approved choice | Scope / caveat |
| --- | --- | --- |
| Projection | For each anatomical attachment body, the weighted least-squares planar rigid map from the registered shoe-frame landmark references `A_i = (X_1, X_2)_i` to the sagittal projections `b_i = P x_i` of the full 3D OpenSim landmark positions. The pose is `φ = atan2(Σ w d×(b − b̄), Σ w d·(b − b̄))` with `d = A − Ā`, and `r = b̄ + R(φ)(X_O − Ā)`. | Full 3D kinematics with the approved oblique axes; the anatomical model is not planarized. Implemented in `biomechanics/foot_projection.py`, with no default landmark set. |
| Rates and Jacobians (requirement) | Derived analytically from the same map: `φ̇ = Σ w g·ḃ` with `g = [C (k×d) − S d]/(C² + S²)`, and `ṙ = b̄̇ + φ̇ k × R(φ)(X_O − Ā)`. The Jacobians follow from `ḃ = P J q̇`. The 3D `ω_z` is never substituted for `φ̇`. | Verified against finite differences. The virtual-work lift of attachment reactions (Section 39, if approved) uses the transpose of these Jacobians. |
| Landmarks and weights (requirement) | A fixed, documented, anatomically justified landmark set and weights per body, from independent static registration. | Coordinates and weights are **not** approved yet. The proposed set, uniform weights and a proposed leave-one-out conditioning criterion are in `docs/bio06_foot_kinematics.md` §7.2. They are never tuned against GRFs, moments, COP or validation outcomes. |
| Diagnostics (requirement) | Reported per sample: the in-plane landmark misfit (weighted RMS and maximum), the out-of-plane `z − X_3`, the dropped `ω_x` and `ω_y`, and a conditioning number. Sensitivity to landmark selection (leave-one-out) and to weighting (`±p`) is also reported. | The synthetic-stride report, with illustrative landmarks, finds a leave-one-out change of ≤ 6.5° for `calcn` but up to 216° for a `toes` subset with little longitudinal spread. This shows the landmark set itself needs a geometric acceptance criterion. |

Verification (PR #55; `tests/unit/test_bio06_foot_projection.py`; `scripts/bio06_out_of_plane_report.py`; all data synthetic):
- Exact planar rigid motion is reproduced to round-off and does not depend on the landmark subset or weights.
- The pose minimizes the weighted objective, checked by independent scalar minimization.
- The analytic `φ̇`, `ṙ` and Jacobian columns agree with finite differences on both sides and both bodies.
- `φ̇ − ω_z` reaches about 0.5 rad/s for `toes`.
- The projected history passes the FE-09 kinematic-consistency check.
- Landmark sets without a justification or provenance, or with force-derived provenance, are rejected.

Remaining gates: the landmark coordinates and weights (registration measurements), together with the acceptance threshold for the leave-one-out conditioning; the rest of D12 (transforms, partition) and Section 39.
