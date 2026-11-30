"""FE-05 benchmarks: exact unilateral normal contact (production, Section 26).

Production method: nodal Signorini conditions on a level rigid plane, solved
with PETSc ``SNESVINEWTONRSLS``
(``running_contact_validation.contact.exact_normal_ufl``). Independent
references:

* the analytic homogeneous hyperfoam compression (zero penetration, exact
  physical compression, uniform nodal pressure);
* global force and moment balance against the known applied load;
* the separately implemented primal-dual active-set solver
  (``contact.active_set_ufl``, after ``running-shoe-kinematics``);
* the penalty solutions (``contact.normal_penalty_ufl``), which must converge
  to the exact solution as ``k_n -> infinity``;
* a mesh-refinement sequence.

All parameters are SYNTHETIC. Units: m, N, Pa.
"""

import math

import numpy as np
import pytest
from contact_problems import (
    CONTACT,
    MIDSOLE,
    BlockProblem,
    H,
    L,
    homogeneous_compression,
)
from mpi4py import MPI

from running_contact_validation.contact.active_set_ufl import ActiveSetContactSolver
from running_contact_validation.contact.exact_normal_ufl import ExactNormalContact
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.fe.variable_width import WidthField, assemble_total

UNUSED = NormalPenaltyParameters(1e10, "ramp")  # penalty forms are built but not used
ECC_STEPS = [0.2, 0.4, 0.6, 0.8, 1.0]
SERIAL = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="reference active-set solver is serial only"
)


def eccentric(x):
    return np.where(x[0] > 0.5 * L, 1.2e5, 0.0)


def smooth(x):
    return 0.6e5 * np.sin(np.pi * x[0] / L) ** 2 * (0.5 + x[0] / L)


def exact(pb, steps):
    contact = ExactNormalContact(
        pb.R_int - pb.R_ext, pb.K_int, pb.u, pb.boundary.facets, pb.bcs
    )
    its = []
    for s in steps:
        pb.load_scale.value = s
        its.append(contact.solve())
    return contact, its


def test_input_validation():
    pb = BlockProblem((6, 2), UNUSED, load=smooth)
    args = (pb.R_int - pb.R_ext, pb.K_int, pb.u, pb.boundary.facets, pb.bcs)
    with pytest.raises(NotImplementedError, match="level plane"):
        ExactNormalContact(*args, plane=RigidPlane((0.0, 0.0), (0.1, 1.0)))
    with pytest.raises(ValueError, match="bound-constrained"):
        ExactNormalContact(*args, petsc_options={"snes_type": "newtonls"})
    contact = ExactNormalContact(*args)
    with pytest.raises(TypeError):
        contact.nodal_pressure(WidthField(pb.domain, MIDSOLE, 4))


def test_homogeneous_compression_exact():
    """Zero penetration; top displacement equals the analytic physical compression."""
    q = 1.0e5
    pb = BlockProblem(
        (12, 4), UNUSED, contact_width=MIDSOLE, load=lambda x: q + 0 * x[0]
    )
    contact, _ = exact(pb, [1.0])
    d = contact.diagnostics()
    _, lam2 = homogeneous_compression(q)
    W = pb.applied_force()
    assert d.max_penetration == 0.0 and d.min_gap >= -1e-15
    assert d.active_nodes == d.candidate_nodes == 13
    assert pb.top_corner_uy() == pytest.approx((lam2 - 1.0) * H, rel=1e-10)
    assert d.force[1] == pytest.approx(W, rel=1e-12)
    assert d.moment_z == pytest.approx(-pb.applied_moment(), rel=1e-10)
    assert d.min_reaction > 0.0
    assert d.complementarity < 1e-12
    # nominal nodal pressure with the explicit contact width b_c = b: uniform q
    np.testing.assert_allclose(contact.nodal_pressure(MIDSOLE), q, rtol=1e-9)


def test_eccentric_load_complementarity_and_balance():
    """Partial contact: separated nodes carry exactly zero traction, closed
    nodes carry compressive reactions, and the resultant balances the load."""
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    contact, its = exact(pb, ECC_STEPS)
    W = pb.applied_force()
    for ref in ((0.0, 0.0), (0.7 * L, 0.01)):
        d = contact.diagnostics(reference_point=ref)
        assert d.force[1] == pytest.approx(W, rel=1e-12)
        assert d.moment_z == pytest.approx(
            -pb.applied_moment(ref), rel=1e-10, abs=1e-12 * W * L
        )
    assert 0 < d.active_nodes < d.candidate_nodes
    assert d.max_penetration == 0.0
    assert d.min_reaction >= -1e-9 * W
    assert d.max_inactive_reaction <= 1e-9 * W  # traction vanishes in separation
    assert d.complementarity < 1e-9
    assert 0.5 * L < d.center_of_pressure[0] < L
    lo, hi = d.closed_contact_span
    assert hi == pytest.approx(L) and lo > 0.0  # heel end lifted off
    p = contact.nodal_pressure(CONTACT)
    assert np.all(p >= -1e-9 * W)
    assert sum(its) <= 45


@SERIAL
def test_matches_independent_active_set_solver():
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    exact(pb, ECC_STEPS)
    ref = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    solver = ActiveSetContactSolver(
        ref.R_int - ref.R_ext, ref.K_int, ref.u, ref.boundary.facets, ref.bcs
    )
    for s in ECC_STEPS:
        ref.load_scale.value = s
        assert solver.solve().converged
    scale = np.abs(ref.u.x.array).max()
    np.testing.assert_allclose(pb.u.x.array, ref.u.x.array, atol=1e-9 * scale)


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


def test_mesh_convergence():
    rows = []
    for n in ((12, 4), (24, 8), (48, 16), (96, 32)):
        pb = BlockProblem(n, UNUSED, load=smooth)
        contact, _ = exact(pb, [0.5, 1.0])
        d = contact.diagnostics()
        assert d.force[1] == pytest.approx(pb.applied_force(), rel=1e-12)
        assert d.max_penetration == 0.0
        uy_mean = assemble_total(pb.u[1] * pb.ds_top) / L
        rows.append([uy_mean, d.center_of_pressure[0]])
    assert d.active_nodes < d.candidate_nodes  # partial contact on the fine mesh
    rows = np.array(rows)
    diffs = np.abs(np.diff(rows, axis=0))
    ratios = diffs[1:] / diffs[:-1]
    assert np.all(ratios < 0.45), ratios  # second order observed
    assert np.all(diffs[-1] <= 2e-3 * np.abs(rows[-1]))
    assert math.isfinite(rows[-1, 0])
