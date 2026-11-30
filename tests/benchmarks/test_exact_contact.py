"""FE-05 review benchmarks: EXPLORATORY exact nodal contact (primal-dual active set).

Penalty-free comparison method requested in PR review (not an approved
production method). Independent references:

* the analytic homogeneous hyperfoam compression (zero penetration);
* global force and moment balance against the known applied load;
* PETSc's bound-constrained semismooth Newton solver (``SNESVINEWTONRSLS``)
  for the same variational inequality ``u_y >= -Y`` on the contact nodes;
* the penalty solutions of this PR, which must converge to the exact
  solution as ``k_n -> infinity``.

All parameters are SYNTHETIC. Units: m, N.
"""

import numpy as np
import pytest
from contact_problems import (
    MIDSOLE,
    BlockProblem,
    H,
    L,
    assemble_vec,
    homogeneous_compression,
)
from dolfinx import fem
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from petsc4py import PETSc

from running_contact_validation.contact.active_set_ufl import ActiveSetContactSolver
from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters

pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="exploratory active-set solver is serial only"
)
UNUSED = NormalPenaltyParameters(1e10, "ramp")  # penalty forms are built but not used
ECC_STEPS = [0.2, 0.4, 0.6, 0.8, 1.0]


def eccentric(x):
    return np.where(x[0] > 0.5 * L, 1.2e5, 0.0)


def exact(pb, steps):
    solver = ActiveSetContactSolver(
        pb.R_int - pb.R_ext, pb.K_int, pb.u, pb.boundary.facets, pb.bcs
    )
    results = []
    for s in steps:
        pb.load_scale.value = s
        r = solver.solve()
        assert r.converged, r
        results.append(r)
    return solver, results


def test_exact_homogeneous_compression_has_zero_penetration():
    q = 1.0e5
    pb = BlockProblem(
        (12, 4), UNUSED, contact_width=MIDSOLE, load=lambda x: q + 0 * x[0]
    )
    solver, (r,) = exact(pb, [1.0])
    _, lam2 = homogeneous_compression(q)
    assert r.min_gap == 0.0 and r.active_count == 13  # every bottom node in contact
    assert pb.top_corner_uy() == pytest.approx((lam2 - 1.0) * H, rel=1e-10)
    W = pb.applied_force()
    assert solver.total_reaction() == pytest.approx(W, rel=1e-12)
    assert r.min_reaction > 0.0
    assert solver.moment_about() == pytest.approx(-pb.applied_moment(), rel=1e-10)


def test_exact_eccentric_complementarity_and_balance():
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    solver, results = exact(pb, ECC_STEPS)
    r = results[-1]
    lam, g = solver.reactions(), solver.gaps()
    W = pb.applied_force()
    assert 0 < r.active_count < g.size  # partial contact
    assert np.all(g >= -1e-15)  # no penetration
    assert np.all(lam[solver.active] >= -1e-9)  # compressive reactions
    assert np.all(g[~solver.active] > 0.0)  # inactive nodes separated ...
    assert np.all(np.abs(lam[~solver.active]) <= 1e-9 * W)  # ... and traction free
    assert solver.total_reaction() == pytest.approx(W, rel=1e-12)
    assert solver.moment_about() == pytest.approx(-pb.applied_moment(), rel=1e-10)
    assert sum(x.iterations for x in results) <= 40


def test_exact_matches_petsc_variational_inequality_solver():
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    exact(pb, ECC_STEPS)
    u_as = pb.u.x.array.copy()

    vi = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    prob = NonlinearProblem(
        vi.R_int - vi.R_ext,
        vi.u,
        bcs=vi.bcs,
        J=vi.K_int,
        petsc_options_prefix="fe05_vi_",
        petsc_options={
            "snes_type": "vinewtonrsls",
            "snes_rtol": 1e-11,
            "snes_atol": 1e-10,
            "snes_stol": 0.0,
            "snes_max_it": 80,
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
    )
    dofs = fem.locate_dofs_topological(vi.V.sub(1), 1, vi.boundary.facets)
    coords = vi.V.tabulate_dof_coordinates()
    lo, hi = fem.Function(vi.V), fem.Function(vi.V)
    lo.x.array[:] = PETSc.NINFINITY
    hi.x.array[:] = PETSc.INFINITY
    lo.x.array[dofs] = -coords[dofs // 2, 1]
    prob.solver.setVariableBounds(lo.x.petsc_vec, hi.x.petsc_vec)
    for s in ECC_STEPS:
        vi.load_scale.value = s
        prob.solve()
        assert prob.solver.getConvergedReason() > 0
    scale = np.abs(u_as).max()
    np.testing.assert_allclose(vi.u.x.array, u_as, atol=1e-9 * scale)
    lam = assemble_vec(vi.R_int - vi.R_ext).array[dofs]
    assert lam.sum() == pytest.approx(vi.applied_force(), rel=1e-12)


def test_penalty_converges_to_exact_solution():
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    exact(pb, ECC_STEPS)
    uy_exact = pb.top_corner_uy()
    errs = []
    for k in (1e10, 1e11, 1e12):
        pen = BlockProblem(
            (24, 8), NormalPenaltyParameters(k, "ramp"), load=eccentric, support="pin"
        )
        pen.solve(ECC_STEPS)
        errs.append(abs(pen.top_corner_uy() - uy_exact))
    errs = np.array(errs)
    np.testing.assert_allclose(errs[1:] / errs[:-1], 0.1, rtol=0.15)  # O(1/k_n)
    assert errs[-1] < 2e-4 * abs(uy_exact)  # observed 8.6e-5 at k_n = 1e12 Pa/m
