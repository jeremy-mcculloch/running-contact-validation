"""FE-12: distributed PETSc/DOLFINx shoe backend, regression against the serial FE-10 backend.

The distributed backend
:class:`~running_contact_validation.dynamics.fe_backend_petsc.DistributedShoeFEBackend`
solves the FE-10 discrete problem with the FE-10 Newton/active-set iteration.
It uses distributed assembly and a parallel direct solver. This module checks
(issue #40 acceptance criteria):

* one-rank PETSc results agree with the serial
  :class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend`
  (displacement, velocity, ground/attachment resultants, moments, energies,
  momenta, active sets, diagnostics) on cases with the plate and tie, without
  the plate, a treadmill belt, ``attachment_rates="prescribed"`` and the
  penalty baseline, and with exact Coulomb friction (Section 32): heel
  strike with stick/slip/open nodes, gross sliding, sub-threshold stick and a
  moving belt;
* 2- and 3-rank runs (``mpirun`` subprocesses) agree with the serial reference
  under three partitions. The stripe partitions put rank boundaries across
  the foam material interface, the plate slot faces, the attachment boundary
  and the contact boundary. This is asserted from the recorded partition;
* the FE-10 balance tolerances (momentum, action-reaction, tie residual,
  complementarity, energy) hold for the distributed runs, and the documented
  FE-10 demonstration reproduces its stored reference values on 1 and 3 ranks;
* a rank-local failure on one rank makes every rank return the same failed
  step, and no rank hangs (the subprocess has a timeout).

Predeclared tolerances
----------------------
These are fixed before the comparison. Both solvers stop Newton at
``||R|| <= 1e-10 F_ref + atol`` and ``||dz|| <= 1e-12 + 1e-10 max(1, |z|)``.
They differ only by direct-solver round-off (SuperLU versus MUMPS) and
reduction order, so the bounds are set from the Newton tolerances, not from
observed differences. ``F`` is the peak absolute value of the compared
quantity in the serial reference. ``E`` is the peak of
``kinetic + stored + viscous`` energy.

==============================================  ===========================
nodal displacement                              ``<= 1e-10 m``
nodal velocity                                  ``<= 1e-6 m/s``
ground / attachment force and moment            ``<= 1e-8 F``
energies, work, dissipation terms               ``<= 1e-8 E``
linear / angular momentum                       ``<= 1e-9 F``
centre of mass, centre of pressure              ``<= 1e-10 m``
min gap                                         ``<= 1e-10 m``
active-contact history                          identical
Newton iterations per step                      differ by ``<= 1``
backend mass                                    ``<= 1e-12`` relative
FE-10 balances (distributed run)                FE-10 tolerances: linear
                                                momentum ``<= 1e-9`` scale,
                                                angular ``<= 1e-3`` scale,
                                                tie ``<= 1e-13 m``,
                                                attachment ``<= 1e-13 m``
==============================================  ===========================

All parameters are ILLUSTRATIVE. Units: m, s, kg, N, N m, J.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("dolfinx")

import distributed_problems as dp
from shoe_fe_problems import demo_case, metrics
from test_shoe_fe_model import ANG_TOL, DEMO_REFERENCE, LIN_TOL

from running_contact_validation.contact.friction_candidates import FrictionLaw
from running_contact_validation.dynamics.fe_backend_petsc import (
    DistributedFEBackendSettings,
    DistributedShoeFEBackend,
)
from running_contact_validation.dynamics.shoe_component import simulate
from running_contact_validation.dynamics.shoe_interface import (
    shoe_mass_properties,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "fe12_distributed_study.py"
MPI_TIMEOUT = 900  # s; a hung rank fails the test instead of blocking CI

FORCE_KEYS = (
    "ground_force",
    "attachment_force",
    "ground_moment_origin",
    "attachment_moment_origin",
    "min_normal_force",
)
ENERGY_KEYS = (
    "kinetic_energy",
    "stored_energy",
    "contact_stored_energy",
    "viscous_dissipation",
    "contact_dissipation",
    "ground_drive_work",
    "algorithmic_dissipation",
    "unattributed_contact_loss",
    "ground_work",
    "attachment_work",
)

_SERIAL: dict[str, dict[str, np.ndarray]] = {}


def serial_reference(case: str) -> dict[str, np.ndarray]:
    if case not in _SERIAL:
        r, b = dp.run_case(case, "serial")
        assert r.status.completed, r.status.message
        _SERIAL[case] = dp.response_arrays(r, b)
    return _SERIAL[case]


def _peak(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else 0.0


def assert_matches(got: dict, ref: dict) -> None:
    """Compare two response dicts with the predeclared tolerances (module docstring)."""
    assert bool(got["completed"]) and bool(ref["completed"])
    assert int(got["steps_completed"]) == int(ref["steps_completed"])
    np.testing.assert_array_equal(got["time"], ref["time"])

    def close(key, atol):
        a, b = np.asarray(got[key], float), np.asarray(ref[key], float)
        assert a.shape == b.shape, key
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=key)
        m = np.isfinite(b)
        err = float(np.max(np.abs(a[m] - b[m]), initial=0.0))
        assert err <= atol, f"{key}: max |diff| {err:.3e} > {atol:.3e}"

    close("displacement", 1e-10)
    close("velocity", 1e-6)
    for k in FORCE_KEYS:
        close(k, 1e-8 * max(_peak(ref[k]), 1e-300))
    E = _peak(
        np.asarray(ref["kinetic_energy"])
        + np.asarray(ref["stored_energy"])
        + np.asarray(ref["viscous_dissipation"])
    )
    for k in ENERGY_KEYS:
        close(k, 1e-8 * E)
    for k in ("linear_momentum", "angular_momentum"):
        close(k, 1e-9 * max(_peak(ref[k]), 1e-300))
    for k in ("center_of_mass", "center_of_pressure", "min_gap"):
        close(k, 1e-10)
    np.testing.assert_array_equal(got["active_contact"], ref["active_contact"])
    np.testing.assert_array_equal(got["contact_status"], ref["contact_status"])
    assert (
        np.max(np.abs(np.asarray(got["newton_iterations"]) - ref["newton_iterations"]))
        <= 1
    )
    assert float(got["backend_mass"]) == pytest.approx(
        float(ref["backend_mass"]), rel=1e-12
    )
    if "beam_state" in ref:
        close("beam_state", 1e-10)
        for k in ("tie_solid_forces", "tie_beam_forces", "tie_beam_moments"):
            close(k, 1e-8 * max(_peak(ref[k]), 1.0))


def assert_balances(
    got: dict, integrator_rates: bool = True, exact_contact: bool = True
) -> None:
    """FE-10 balance tolerances on a distributed run (MPI reductions).

    The momentum closure applies to the approved ``attachment_rates =
    "integrator"`` (Section 31). The ``"prescribed"`` comparison option
    overwrites the attachment velocity and acceleration and so breaks the
    Newmark identities at those dofs (FE-10 module docstring). For that option
    only agreement with the serial reference is checked.
    """
    if integrator_rates:
        lin = np.abs(got["linear_momentum_residual"]).max(1) / got["momentum_scale"]
        ang = np.abs(got["angular_momentum_residual"]) / got["angular_momentum_scale"]
        assert lin.max() < LIN_TOL
        assert ang.max() < ANG_TOL
    assert np.max(got["attachment_constraint_residual"]) < 1e-13
    assert float(got["tie_residual"]) < 1e-13
    # complementarity of the exact contact: nonpenetration and non-tensile
    # alpha-level reactions are enforced in the solve, gaps >= 0 at the end.
    # (The penalty baseline penetrates by O(1/k_n) by construction.)
    if exact_contact:
        assert np.min(got["min_gap"]) >= -1e-12
    if "tie_solid_forces" in got:
        Fs = got["tie_solid_forces"].sum(0)
        Fb = got["tie_beam_forces"].sum(0)
        assert np.allclose(Fs + Fb, 0.0, atol=1e-9 * max(1.0, np.abs(Fs).max()))


def assert_friction_law(case: str, got: dict) -> None:
    """FE-11 Coulomb checks on a distributed run (Section 32)."""
    Df = np.asarray(got["contact_dissipation"])
    if case not in dp.FRICTION_CASES:
        assert np.all(Df == 0.0)
        return
    assert np.all(np.diff(Df) >= -1e-15)  # D_f nondecreasing
    if case == "gross_slide":
        # total (impulse-consistent) force once the averaging tail has decayed
        Fx, Fy = got["ground_force"][-20:, 0], got["ground_force"][-20:, 1]
        assert np.all(Fy > 10.0)
        assert np.allclose(Fx, -dp.MU * Fy, rtol=1e-6)
        assert np.all(got["contact_status"][got["contact_status"] > 0] == 2)
        assert Df[-1] > 0.0
    if case == "stick_shear":
        n0 = round(0.06 / 5e-4)  # start of the shear phase
        assert np.max(np.diff(Df[n0:])) < 1e-15  # stick: no frictional loss
        assert np.all(got["contact_status"] <= 1)
        Fx, Fy = got["ground_force"][-1]
        assert 1.0 < abs(Fx) < 2.0 * Fy
    if case in ("heel_friction", "friction_belt"):
        assert Df[-1] > 0.0
        assert np.max(np.abs(got["ground_force"][:, 0])) > 1.0


def _petsc_arrays(case: str, **kw) -> dict[str, np.ndarray]:
    r, b = dp.run_case(case, "petsc", **kw)
    assert r.status.completed, r.status.message
    return dp.response_arrays(r, b)


# --------------------------------------------------------------------------
# One rank: PETSc vs serial
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "heel_plate",
        "no_plate",
        "treadmill",
        "prescribed_rates",
        "penalty",
        "heel_friction",
        "gross_slide",
        "stick_shear",
    ],
)
def test_one_rank_petsc_matches_serial(case):
    got = _petsc_arrays(case)
    ref = serial_reference(case)
    assert_matches(got, ref)
    assert_balances(
        got,
        integrator_rates=case != "prescribed_rates",
        exact_contact=case != "penalty",
    )
    if case == "penalty":
        assert np.max(got["contact_stored_energy"]) > 0.0
    else:
        assert np.max(np.sum(got["active_contact"], axis=1)) > 0
    assert_friction_law(case, got)


@pytest.fixture(scope="module")
def demo_petsc():
    d, m = demo_case(1, 2e-4)
    b = DistributedShoeFEBackend()
    r = simulate(d, m, b, raise_on_failure=True)
    return d, b, r


def test_one_rank_demo_reproduces_fe10_reference(demo_petsc):
    _, _, r = demo_petsc
    got = metrics(r)
    for k, v in DEMO_REFERENCE.items():
        assert got[k] == pytest.approx(v, rel=1e-7), k


def test_one_rank_demo_mass_and_energy_accounting(demo_petsc):
    d, _, r = demo_petsc
    mp = shoe_mass_properties(d)
    assert r.backend_mass == pytest.approx(mp.mass, rel=1e-12)
    assert abs(r.mass_mismatch) < 1e-12
    Dv = r.viscous_dissipation[-1]
    assert np.all(np.diff(r.viscous_dissipation) >= 0.0) and Dv > 0.0
    assert np.all(r.contact_stored_energy == 0.0)
    assert r.unattributed_contact_loss[-1] > 0.0
    assert abs(r.algorithmic_dissipation[-1]) < 1e-3 * Dv
    assert np.all(r.ground_force[:, 0] == 0.0)
    desc = r.backend
    assert desc["backend"].startswith("DistributedShoeFEBackend")
    assert desc["scheme"] == "gen-alpha(rho=0.8)"
    assert desc["attachment_rates"] == "integrator"
    assert desc["force_averaging"] == "momentum"
    assert "C2" in desc["tie"]


def test_unconverged_step_is_flagged_not_accepted():
    d, m = demo_case(1, 2e-4, t_end=0.03)
    b = DistributedShoeFEBackend(DistributedFEBackendSettings(max_iter=2))
    r = simulate(d, m, b)
    assert not r.status.completed
    assert r.status.failed_step is not None
    assert r.time.size == r.status.steps_completed + 1


def test_zero_friction_runs_the_frictionless_path_bitwise():
    d0, m = demo_case(1, 4e-4, t_end=0.02)
    ref = simulate(d0, m, DistributedShoeFEBackend(), raise_on_failure=True)
    for fl in (FrictionLaw.frictionless(), FrictionLaw.coulomb(0.0)):
        d, _ = demo_case(1, 4e-4, t_end=0.02, friction=fl)
        r = simulate(d, m, DistributedShoeFEBackend(), raise_on_failure=True)
        assert np.array_equal(r.ground_force, ref.ground_force)
        assert np.array_equal(r.attachment_force, ref.attachment_force)
        assert np.all(r.contact_dissipation == 0.0)


def test_settings_are_validated():
    with pytest.raises(ValueError):
        DistributedFEBackendSettings(partitioner="metis")
    with pytest.raises(ValueError):
        DistributedFEBackendSettings(linear_solver="petsc")


# --------------------------------------------------------------------------
# Several ranks (mpirun subprocesses in the pinned container)
# --------------------------------------------------------------------------


def _mpirun() -> str:
    exe = shutil.which("mpirun") or shutil.which("mpiexec")
    if exe is None:
        if os.environ.get("RCV_REQUIRE_FENICSX") == "1":
            pytest.fail("mpirun not found in the FE container")
        pytest.skip("mpirun not available")
    return exe


def _clean_env() -> dict[str, str]:
    # do not leak the (singleton) MPI environment of this process into mpirun
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PMI_", "PMIX_", "HYDRA_", "MPIR_", "OMPI_"))
    }


def _run_mpi(n: int, *args: str) -> subprocess.CompletedProcess:
    cmd = [_mpirun(), "-n", str(n), sys.executable, str(SCRIPT), *args]
    p = subprocess.run(
        cmd,
        cwd=ROOT,
        env=_clean_env(),
        check=False,
        capture_output=True,
        text=True,
        timeout=MPI_TIMEOUT,
    )
    assert p.returncode == 0, f"{' '.join(cmd)}\n{p.stdout}\n{p.stderr}"
    return p


MULTI = [
    (2, "default", "heel_plate"),
    (2, "y_stripes", "heel_plate"),
    (3, "x_stripes", "heel_plate"),
    (3, "y_stripes", "heel_plate"),
    (3, "default", "no_plate"),
    (2, "x_stripes", "penalty"),
    (3, "x_stripes", "treadmill"),
    (3, "default", "heel_plate_n4"),
    (3, "x_stripes", "heel_friction"),
    (2, "y_stripes", "heel_friction"),
    (3, "x_stripes", "gross_slide"),
    (2, "default", "stick_shear"),
    (3, "default", "friction_belt"),
]


@pytest.mark.parametrize(("ranks", "partitioner", "case"), MULTI)
def test_multi_rank_matches_serial(tmp_path, ranks, partitioner, case):
    out = tmp_path / "out.npz"
    _run_mpi(ranks, "regress", case, partitioner, str(out))
    got = dict(np.load(out))
    assert int(got["ranks"]) == ranks
    assert bool(got["replicated_identical"])  # every rank returned the same outputs
    cells = got["partition_cells_per_rank"]
    assert cells.size == ranks and np.all(cells > 0)
    assert_matches(got, serial_reference(case))
    assert_balances(got, exact_contact=case != "penalty")
    assert_friction_law(case, got)
    # the partition really crosses the interfaces under test
    contact, attach = (
        got["partition_contact_nodes_per_rank"],
        got["partition_attachment_nodes_per_rank"],
    )
    if partitioner == "x_stripes":
        assert np.count_nonzero(contact) == ranks
        assert np.count_nonzero(attach) == ranks
        if "beam_state" in got:
            assert np.count_nonzero(got["partition_slave_dofs_per_rank"]) == ranks
    if partitioner == "y_stripes" and "beam_state" in got:
        # slot faces split between ranks; beam/multipliers live on the last rank
        assert np.count_nonzero(got["partition_slave_dofs_per_rank"]) >= 2


def test_three_rank_demo_reproduces_fe10_reference(tmp_path):
    out = tmp_path / "demo.npz"
    _run_mpi(3, "regress", "demo_full", "x_stripes", str(out))
    got = dict(np.load(out))
    assert bool(got["replicated_identical"])
    assert_balances(got)
    dt = 2e-4
    Fy = got["ground_force"][:, 1]
    assert float(np.sum(Fy * dt)) == pytest.approx(
        DEMO_REFERENCE["impulse_y"], rel=1e-7
    )
    assert float(np.sum(got["ground_moment_origin"] * dt)) == pytest.approx(
        DEMO_REFERENCE["angular_impulse_O"], rel=1e-7
    )
    assert float(got["viscous_dissipation"][-1]) == pytest.approx(
        DEMO_REFERENCE["viscous_dissipation"], rel=1e-7
    )
    Dv = float(got["viscous_dissipation"][-1])
    assert abs(float(got["algorithmic_dissipation"][-1])) < 1e-3 * Dv


@pytest.mark.parametrize(("ranks", "fail_rank"), [(2, 1), (3, 2)])
def test_rank_local_failure_is_collective(tmp_path, ranks, fail_rank):
    out = tmp_path / "fault.json"
    _run_mpi(ranks, "fault", str(fail_rank), str(out))
    st = json.loads(out.read_text())
    assert len(st) == ranks
    for s in st:
        assert s["completed"] is False
        assert s["failed_step"] == 5 and s["steps_completed"] == 4
        assert f"rank {fail_rank}" in s["message"]
