"""FE-12 study: distributed PETSc/DOLFINx shoe backend (regression, failure, scaling).

Run inside the pinned FE container from the repository root, under MPI::

    docker compose run --rm fe mpirun -n 3 python3 scripts/fe12_distributed_study.py \
        regress heel_plate x_stripes out.npz
    docker compose run --rm fe mpirun -n 2 python3 scripts/fe12_distributed_study.py \
        fault 1 out.json
    docker compose run --rm fe mpirun -n 3 python3 scripts/fe12_distributed_study.py \
        scaling 2 20 [mumps]

Subcommands
-----------
``regress CASE PARTITIONER OUT``
    Run case ``CASE`` of ``tests/benchmarks/distributed_problems.py`` with
    :class:`~running_contact_validation.dynamics.fe_backend_petsc.DistributedShoeFEBackend`
    and the given partitioner. Rank 0 writes the compared FE-09 outputs to
    the ``.npz`` file ``OUT``. Every rank also checks that its replicated
    outputs are bitwise identical to rank 0's.
``fault RANK OUT``
    Run the short heel strike and raise an exception in rank-local work on
    rank ``RANK`` only, at step 5. Rank 0 writes every rank's run status to
    the JSON file ``OUT``. All ranks must report the same failed step, and none
    may hang.
``scaling N STEPS [SOLVER]``
    Heel strike on refinement level ``N`` (mesh ``27N x 5N`` base cells), first
    ``STEPS`` steps at ``dt = 2e-4 s``. Rank 0 prints one JSON line with the
    mesh size, setup and stepping wall times, and the peak resident memory
    (max and sum over ranks).

Shoe, materials and motion are ILLUSTRATIVE; nothing is fitted to measured
running data. Units: m, s, kg, N, N m, J.
"""

from __future__ import annotations

import json
import pathlib
import resource
import sys
import time

import numpy as np
from mpi4py import MPI

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "benchmarks"))

import distributed_problems as dp
from shoe_fe_problems import demo_case

from running_contact_validation.dynamics.fe_backend_petsc import (
    DistributedFEBackendSettings,
    DistributedShoeFEBackend,
)
from running_contact_validation.dynamics.shoe_component import simulate

COMM = MPI.COMM_WORLD


def regress(case: str, partitioner: str, out: str) -> int:
    r, b = dp.run_case(case, "petsc", partitioner)
    arrs = dp.response_arrays(r, b)
    # replicated outputs must be identical on every rank
    ref = COMM.bcast(arrs, root=0)
    same = all(
        np.array_equal(np.asarray(arrs[k]), np.asarray(ref[k]), equal_nan=True)
        if np.asarray(arrs[k]).dtype.kind == "f"
        else np.array_equal(np.asarray(arrs[k]), np.asarray(ref[k]))
        for k in ref
    )
    all_same = COMM.allreduce(same, op=MPI.LAND)
    if COMM.rank == 0:
        arrs["ranks"] = np.array(COMM.size)
        arrs["replicated_identical"] = np.array(all_same)
        np.savez(out, **arrs)
        print(
            f"{case} {partitioner} ranks={COMM.size} completed={r.status.completed} "
            f"steps={r.status.steps_completed} identical={all_same} "
            f"status={r.status.message!r} "
            f"cells/rank={r.backend['partition_cells_per_rank']} "
            f"slave dofs/rank={r.backend['partition_slave_dofs_per_rank']} "
            f"contact/rank={r.backend['partition_contact_nodes_per_rank']} "
            f"attach/rank={r.backend['partition_attachment_nodes_per_rank']}",
            flush=True,
        )
    return 0 if all_same else 1


def fault(rank: int, out: str) -> int:
    d, m = demo_case(1, 2e-4, t_end=0.004)
    b = DistributedShoeFEBackend()
    calls = {"step": 0}

    orig_step = b.step

    def counting_step(t, att):
        calls["step"] += 1
        return orig_step(t, att)

    b.step = counting_step  # type: ignore[method-assign]

    def hook(what: str) -> None:
        if COMM.rank == rank and calls["step"] == 5 and what == "beam tangent":
            raise RuntimeError("injected rank-local failure")

    b._fault = hook
    r = simulate(d, m, b, store_fields=False)
    st = {
        "rank": COMM.rank,
        "completed": bool(r.status.completed),
        "failed_step": r.status.failed_step,
        "steps_completed": int(r.status.steps_completed),
        "message": r.status.message,
    }
    allst = COMM.gather(st, root=0)
    if COMM.rank == 0:
        pathlib.Path(out).write_text(json.dumps(allst, indent=1))
        print(json.dumps(allst, indent=1), flush=True)
    return 0


def scaling(n: int, steps: int, solver: str = "mumps") -> int:
    dt = 2e-4
    d, m = demo_case(n, dt, t_end=steps * dt)
    COMM.Barrier()
    t0 = time.perf_counter()
    b = DistributedShoeFEBackend(DistributedFEBackendSettings(linear_solver=solver))
    r = simulate(d, m, b, store_fields=False)
    COMM.Barrier()
    total = time.perf_counter() - t0
    rss = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    )  # MiB (Linux: KiB)
    rss_max = COMM.allreduce(rss, op=MPI.MAX)
    rss_sum = COMM.allreduce(rss, op=MPI.SUM)
    if COMM.rank == 0:
        print(
            json.dumps(
                {
                    "ranks": COMM.size,
                    "refinement": n,
                    "nodes": int(d.mesh.n_nodes),
                    "cells": int(d.mesh.triangles.shape[0]),
                    "dofs": int(2 * d.mesh.n_nodes + b.nb + b.nt),
                    "steps": int(r.status.steps_completed),
                    "completed": bool(r.status.completed),
                    "newton_iterations": int(np.sum(r.newton_iterations)),
                    "linear_solves": int(b._ksp_count),
                    "wall_s": round(total, 3),
                    "wall_per_step_s": round(total / max(1, steps), 4),
                    "peak_rss_max_MiB": round(rss_max, 1),
                    "peak_rss_sum_MiB": round(rss_sum, 1),
                    "solver": solver,
                    "mumps_icntl14": b.describe().get("mumps_icntl14"),
                    "mumps_workspace_retries": b.describe().get(
                        "mumps_workspace_retries"
                    ),
                }
            ),
            flush=True,
        )
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "regress":
        return regress(args[0], args[1], args[2])
    if cmd == "fault":
        return fault(int(args[0]), args[1])
    if cmd == "scaling":
        return scaling(int(args[0]), int(args[1]), *(args[2:3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
