# Distributed PETSc/DOLFINx shoe backend (FE-12)

**Status: implementation for review (issue #40).** This document does not record a scientific decision. The port solves exactly the FE-10 discrete problem approved in spec Section 31, and adds no physics. Section 31 gate 1 asks whether the port must precede closing Phase 1A. That question is still the researcher's. Friction (Section 32 gate 3) is **not** ported (see *Open decisions*).

| Module | Content | FEniCSx |
|---|---|---|
| `dynamics/fe_backend_petsc.py` | `DistributedShoeFEBackend`, `DistributedFEBackendSettings`: MPI-parallel FE-09 backend | yes |
| `dynamics/fe_backend.py` | `ShoeFEBackend` (FE-10), kept unchanged as the serial regression reference | yes |
| `tests/benchmarks/test_shoe_fe_petsc.py`, `tests/benchmarks/distributed_problems.py` | Serial-vs-distributed regression, multi-rank runs, collective failure | yes |
| `scripts/fe12_distributed_study.py` | MPI driver: `regress`, `fault`, `scaling` | yes |

## Usage

The same script runs on every rank. All FE-09 outputs are replicated, so every rank gets identical results.

```python
from running_contact_validation.dynamics.fe_backend_petsc import (
    DistributedFEBackendSettings, DistributedShoeFEBackend)
from running_contact_validation.dynamics.shoe_component import simulate

response = simulate(definition, motion, DistributedShoeFEBackend())
```

```bash
docker compose run --rm fe mpirun -n 3 python3 my_script.py
docker compose run --rm fe mpirun -n 3 python3 scripts/fe12_distributed_study.py regress demo_full x_stripes demo.npz
```

`DistributedFEBackendSettings` contains every FE-10 setting with the same defaults (`rho_inf = 0.8`, `attachment_rates = "integrator"`, `force_averaging = "momentum"`, the Newton tolerances and the round-off floor). It adds two settings:

- `partitioner`: `"default"` is the DOLFINx graph partitioner. `"x_stripes"` and `"y_stripes"` are verification partitions that assign cells to ranks by equal stripes of the reference centroid `X_1` or `X_2`.
- `linear_solver`: `"mumps"` (default) or `"superlu_dist"`.
- `mumps_workspace_percent`: the initial MUMPS `ICNTL(14)`, default 100 (see *Linear solver*).

## What is distributed, and how

### Audit of the serial FE-10 backend

Every serial-only operation in FE-10, and how FE-12 replaces it:

| Serial FE-10 operation | FE-12 replacement |
|---|---|
| `MPI.COMM_WORLD.size != 1` rejected; mesh created on `COMM_SELF` | Mesh created on `COMM_WORLD` from rank 0's cell list with the selected partitioner |
| Reference node → dof map from a KD-tree over all dof coordinates | Map built from the DOLFINx mesh input indices (`geometry.input_global_indices`) of the owned dofs, gathered to all ranks, and verified against the dof coordinates (bijection and 1e-12 match) |
| `assemble_vector(...).array`, `assemble_matrix(...).to_scipy()` | `dolfinx.fem.petsc` assembly, with a ghost `ADD/REVERSE` update for vectors. The locally owned rows of the global tangent are read back with their **global** column indices |
| Global NumPy state `z, v, a` of length `N` and global index sets (`tx`, `ty`, `rot`, attachment, contact) | Rank-local owned slices. Global interface index sets are replicated, and their values are gathered with an exact `SUM` reduction (one owner per entry) |
| `M @ x` with a SciPy matrix | Distributed PETSc `MATMPIAIJ` mass matrix (foam consistent mass and plate mid-line mass) |
| `fem.assemble_scalar` (energy, dissipation, penalty energy) | Local assembly with an `MPI_Allreduce` sum |
| Beam residual, tangent, energy and tie on one process | Beam state broadcast from its owner. The plate pieces are evaluated redundantly on every rank, and each rank inserts only the rows it owns |
| `sp.bmat([[J_ff, s G^T], [s G, 0]])` reduced system, SuperLU | One distributed saddle-point matrix with the constraints eliminated in place, solved by MUMPS (or SuperLU_dist) |
| Max norms, mean diagonal, feasibility, active set, convergence test | Exact `MAX` reductions, and `SUM` reductions broadcast from rank 0, so every rank takes bitwise the same decision |
| Exceptions are local | Collective error agreement at fixed synchronisation points, and the collective `KSPConvergedReason` |

### Global layout

The solve vector is `[u; q; lambda_tie]`:

- the foam displacements `u` use the DOLFINx global blocked numbering, with `[x, y]` interleaved and contiguous ownership ranges by rank;
- the beam dofs `q` (`u_x, u_y, theta` per beam node) and the tie multipliers belong to the last rank.

The tie blocks are distributed as follows:

- the column block `G_s^T` is inserted by the owner of each slot-face (slave) foam dof;
- the multiplier rows `[G_s, G_b]` are inserted by the last rank with global column indices.

This makes the multipoint constraint correct whichever rank owns the slave nodes. The 3-rank `y_stripes` run checks the case where the last rank (beam and multipliers) owns **no** slave dof.

### Constraints and contact

The prescribed attachment dofs and the active exact-contact dofs are fixed with their prescribed increments. For each fixed dof `i`:

- its column is moved to the right-hand side;
- its row is replaced by `d dz_i = d dzbar_i`, with `d` the mean free diagonal.

This is algebraically the FE-10 reduced system on the free dofs and multipliers. The exact contact uses the **FE-10 primal-dual active-set (semismooth Newton) iteration**, unchanged:

- the active set is chosen by `lambda - c (g) > 0` with `c = max diag`;
- the reactions are the linearised residuals of the active rows;
- convergence requires an unchanged set, feasibility, and the force, increment and tie tolerances.

Section 26 names `SNESVINEWTONRSLS` for the static FE-05 solver. The dynamic FE-10 step was approved with this equivalent active-set form inside the monolithic generalized-alpha Newton loop with tie multipliers. FE-12 keeps it, so no contact enforcement or constraint treatment changes. The penalty baseline is ported through the same UFL forms.

### Linear solver

The sparsity pattern is fixed once per run and holds:

- the DOLFINx tangent pattern;
- a dense beam block;
- the tie blocks;
- the full diagonal.

One matrix and one direct-solver object are reused for every Newton and initial-acceleration solve. The symbolic factorization is reused, and only the numeric factorization is repeated.

An earlier version created a new MUMPS instance at every Newton iteration. It failed on the 400-step 3-rank demonstration with `Internal error in MUMPS_LOAD_RECV_MSGS`, which the fixed-pattern design removes.

On 2–3 ranks with the refined meshes (n = 4 and n = 8), MUMPS's default workspace estimate was too small and the factorization failed with `INFOG(1) = -9`. The cause is delayed pivots on the indefinite saddle-point system, whose multiplier diagonal is zero. The fix has two parts:

- the default `ICNTL(14)` is now 100 %;
- on `INFOG(1) = -8/-9` the workspace is doubled and the solve repeated, at most 4 times.

The value used and the number of retries are reported in `describe()`. This is a linear-algebra setting only: a successful factorization solves the same system. The refined-mesh case `heel_plate_n4` (2398 nodes, 3 ranks) is now in the regression tests.

### Failure handling

Rank-local work is wrapped in collective sections. At the end of each section every rank calls `MPI_Allgather` of an error flag. If any rank failed, every rank raises the same `_StepFailed` with the failing rank's message, and the FE-09 driver stops all ranks at the same step. A linear-solver failure is detected from the collective `KSPConvergedReason`, and non-finite increments with an `MPI_LAND` reduction.

The test `test_rank_local_failure_is_collective` injects an exception on one rank only (rank 1 of 2, and rank 2 of 3) at step 5. Every rank reports the same failed step, and the subprocess has a timeout, so a hang would fail the test.

*Not covered:* an exception raised *inside* a collective DOLFINx or PETSc call on one rank only (for example, an out-of-memory error during assembly). This can still deadlock, as in any MPI code.

## Verification

All cases are illustrative (synthetic shoe, materials and motion). Commands, run in the pinned container (DOLFINx 0.11.0.post0, PETSc 3.25.1, MPICH 5.0.1 Hydra):

```bash
docker compose run --rm -T fe python3 -m pytest tests/benchmarks/test_shoe_fe_petsc.py -v -rs
docker compose run --rm -T fe python3 -m pytest tests/benchmarks -v -rs
```

The predeclared tolerances are in the docstring of `test_shoe_fe_petsc.py`. They are derived from the Newton tolerances (`rtol = 1e-10`, `utol = 1e-12`), not from the observed differences:

| Quantity | Tolerance |
|---|---|
| Displacement | `1e-10 m` |
| Velocity | `1e-6 m/s` |
| Forces and moments | `1e-8` of peak |
| Energy terms | `1e-8` of peak energy |
| Momenta | `1e-9` of peak |
| COM, COP and gap | `1e-10 m` |
| Active sets | identical |
| Newton iterations | `±1` |

The FE-10 balance tolerances are also applied to the distributed runs:

- linear momentum `1e-9` of the step scale;
- angular momentum `1e-3`;
- tie and attachment residuals `1e-13 m`;
- nonpenetration for exact contact.

### Regression cases

| Case | Content | Steps |
|---|---|---|
| `heel_plate` | heel strike with the plate, two foams and variable width; touchdown and rolling contact | 100 at `dt = 2e-4 s` |
| `demo_full` | the documented FE-10 demonstration (heel strike → flat → lift-off) | 400 at `2e-4 s` |
| `no_plate` | heel strike without the plate | 60 at `4e-4 s` |
| `treadmill` | heel strike on a 3 m/s belt | 60 at `4e-4 s` |
| `prescribed_rates` | `attachment_rates = "prescribed"` (comparison option) | 60 at `4e-4 s` |
| `penalty` | quasi-static compression with the penalty baseline, `k_n = 2e8 Pa/m` | 110 at `5e-4 s` |
| `heel_plate_n4` | `heel_plate` on the refined mesh n = 4 (2398 nodes, 5447 unknowns) | 50 at `2e-4 s` |

### Results

Every comparison passes the predeclared tolerances. The observed differences from the serial backend are at round-off level, far inside the tolerances:

| Case | Ranks / partition | max ΔF ground (N) | max ΔF attachment (N) | max ΔM (N m) | max Δu (m) | max Δv (m/s) | max ΔE (J) | Newton its / active sets |
|---|---|---|---|---|---|---|---|---|
| `heel_plate` (peak 331 N) | 1 | 5.2e-12 | 2.7e-11 | 4.8e-13 | 1.4e-16 | 1.3e-11 | 1.1e-15 | identical |
| | 2 default | 5.1e-12 | 2.5e-11 | 4.9e-13 | 1.7e-16 | 1.3e-11 | 2.2e-15 | identical |
| | 2 y_stripes | 5.1e-12 | 3.0e-11 | 4.7e-13 | 1.4e-16 | 1.2e-11 | 1.2e-15 | identical |
| | 3 x_stripes | 4.2e-12 | 2.5e-11 | 4.2e-13 | 1.4e-16 | 1.2e-11 | 4.6e-15 | identical |
| | 3 y_stripes | 3.0e-12 | 2.7e-11 | 3.6e-13 | 1.7e-16 | 1.5e-11 | 1.6e-15 | identical |
| `demo_full` (peak 829 N) | 1 | 5.2e-12 | 2.8e-11 | 4.8e-13 | 1.7e-16 | 1.6e-11 | 2.7e-15 | identical |
| | 3 x_stripes | 5.1e-12 | 2.9e-11 | 4.2e-13 | 1.9e-16 | 1.4e-11 | 4.9e-15 | identical |

| Test | Ranks / partition | Result |
|---|---|---|
| One rank vs serial: `heel_plate`, `no_plate`, `treadmill`, `prescribed_rates`, `penalty` | 1 | pass |
| Demonstration reference values (`DEMO_REFERENCE`, rel `1e-7`), mass `1e-12`, energy closure `abs(D_alg) < 1e-3 D_visc` | 1 | pass |
| Multi-rank vs serial, `heel_plate` | 2 default, 2 y_stripes, 3 x_stripes, 3 y_stripes | pass |
| Multi-rank vs serial, `no_plate` / `penalty` / `treadmill` | 3 default / 2 x_stripes / 3 x_stripes | pass |
| Demonstration reference values (impulse, angular impulse, viscous dissipation, rel `1e-7`) and FE-10 balances | 3 x_stripes | pass |
| Replicated outputs bitwise identical on every rank | all multi-rank runs | pass |
| Rank-local failure → same failed step on all ranks, no hang | 2 (rank 1), 3 (rank 2) | pass |
| Unconverged step flagged (`max_iter = 2`); friction refused; settings validated | 1 | pass |

The tests assert the interface crossings from the recorded partition:

- `x_stripes`: every rank owns contact nodes, attachment nodes and slot-face (slave) dofs. Each stripe boundary cuts the lower/upper foam interface, the slot faces, the outsole contact boundary and the attachment boundary.
- `y_stripes`: the slot-face dofs are split over at least two ranks. With 3 ranks the slave dofs split 14/82/0, so the rank that owns the beam and the multipliers owns no slave dof. The boundaries lie along the material interface and the slot faces.

### Runtime and memory scaling (measured; no speedup claim)

The case is the heel strike with the plate, refinement level `n` (the synthetic mesh with `27n` cells along the sole), the first 50 steps at `dt = 2e-4 s`, default partitioner and MUMPS. It ran in the pinned container on a 4-core cloud VM with 15 GB RAM, with nothing else running. Each configuration was run once. The wall time includes the mesh distribution, form setup and all 50 steps. Peak RSS is the per-process `ru_maxrss`, about 200 MiB of which is the Python/DOLFINx/PETSc baseline. The serial FE-10 backend ran on the same cases with the same driver.

```bash
docker compose run --rm -T fe mpirun -n R python3 scripts/fe12_distributed_study.py scaling N 50
```

| n | nodes | unknowns | serial FE-10 wall (s) | 1 rank | 2 ranks | 3 ranks | 4 ranks | peak RSS max / sum, 4 ranks (MiB) |
|---|---|---|---|---|---|---|---|---|
| 1 | 196 | 560 | 4.3 | 4.0 | 4.3 | 4.5 | 4.6 | 214 / 784 |
| 2 | 660 | 1 649 | 5.5 | 5.2 | 5.6 | 5.6 | 5.4 | 219 / 801 |
| 4 | 2 398 | 5 447 | 10.8 | 10.0 | 10.1 | 10.2 | 9.3 | 224 / 823 |
| 8 | 9 114 | 19 523 | 36.6 | 39.3 | 36.5 | 30.9 | 24.9 | 273 / 1003 |

All columns from "1 rank" to "4 ranks" are PETSc wall times in seconds. Peak RSS on 1 rank: 208, 213, 236 and 323 MiB for n = 1, 2, 4 and 8 (serial: 199, 206, 220 and 280 MiB). Newton iterations are identical for every rank count: 166, 173, 184 and 188 for the 50 steps, with one direct solve per iteration plus the initial-acceleration solve.

Interpretation:

- On the demonstration-size meshes (n ≤ 4) the run is dominated by Python per-step overhead and replicated work: interface gathers, the beam, and the FE-09 outputs. Extra ranks do not help.
- At n = 8 the distributed solve begins to pay: 1.6x faster on 4 ranks than on 1 rank, and 1.5x faster than the serial backend.
- Peak memory per rank falls at n = 8 (323 → 273 MiB) while the total grows, because the per-process baseline is replicated.
- These measurements come from a shared 4-core machine and the illustrative mesh. They are not a performance claim for measured-geometry meshes.

## Open decisions and limitations

1. **Friction is not ported (needs a decision).** Issue #40 says "Do not introduce friction (tracked separately in FE-11)". FE-11 has since merged exact Coulomb friction into the serial backend, and spec Section 32 gate 3 says "the friction rows must be ported with the PETSc/SNES port". The distributed backend refuses `mu > 0` with an explicit error, and the serial backend still provides friction.
   - Porting the existing Alart–Curnier rows would be a direct extension. The slip-row combination `R_x + mu sigma R_y` couples the `x` and `y` rows of the same node, which share an owner.
   - **Recommendation:** port the friction rows in a follow-up PR against the serial friction benchmarks once the researcher confirms the scope.
2. **Phase 1A closure (Section 31 gate 1)** is the researcher's decision. On the demonstration-size meshes the distributed backend runs about as fast as the serial SciPy backend. It is 1.5x faster on 4 ranks at about 9k nodes (see the scaling table). It is a capability for larger measured-geometry meshes, not a speedup on the demonstration mesh.
3. **Serial reference retained.** `ShoeFEBackend` is unchanged and remains the regression reference, as the issue requires. Retiring it would need an approved migration plan.
4. The plate is evaluated redundantly on every rank (a few dozen nodes), and its block is dense in the system pattern. This is negligible for a single plate but would need distributing for many beams.
5. The contact and attachment index sets and the FE-09 nodal outputs are replicated, which costs `O(n_nodes)` gathers per step for the nodal displacement and velocity outputs. This is what the FE-09 contract requires (replicated reference-order arrays).
6. Direct solvers only: there is no iterative solver or preconditioner for the saddle-point system, and none is needed at the current mesh sizes.
7. The rank-local failure mechanism does not cover a failure raised inside a collective library call on a single rank.
8. Same model restrictions as FE-10: P1, level ground for exact contact, illustrative parameters only.
