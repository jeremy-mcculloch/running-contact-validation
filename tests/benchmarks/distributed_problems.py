"""FE-12 regression cases for the distributed PETSc shoe backend (FEniCSx).

Shared by ``tests/benchmarks/test_shoe_fe_petsc.py`` and
``scripts/fe12_distributed_study.py``. Every case is ILLUSTRATIVE
(synthetic shoe, materials and motion of
:mod:`running_contact_validation.dynamics.synthetic_shoe`); nothing uses or is
fitted to measured running data.

A case is run by the serial FE-10 reference
(:class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend`) and by
the distributed FE-12 backend
(:class:`~running_contact_validation.dynamics.fe_backend_petsc.DistributedShoeFEBackend`)
with the same FE-10 settings. :func:`response_arrays` extracts the compared
FE-09 outputs into a flat ``dict`` of arrays, which is also the ``.npz`` layout
written by the MPI driver.

Units: m, s, kg, N, N m, J.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

import numpy as np
from shoe_fe_problems import SHOE, SHOE_NO_PLATE, compression_motion, demo_case

from running_contact_validation.contact.friction_candidates import FrictionLaw
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.dynamics.fe_backend import (
    FEBackendSettings,
    ShoeFEBackend,
)
from running_contact_validation.dynamics.fe_backend_petsc import (
    DistributedFEBackendSettings,
    DistributedShoeFEBackend,
)
from running_contact_validation.dynamics.shoe_component import ShoeResponse, simulate
from running_contact_validation.dynamics.synthetic_shoe import (
    heel_strike_motion,
    illustrative_definition,
)


def _heel_plate():
    # heel strike with plate, two foams and variable width: touchdown, rolling
    # contact and many active-set changes in 100 steps
    d, m = demo_case(1, 2e-4, t_end=0.02)
    return d, m, {}


def _heel_plate_n4():
    # refined mesh (n = 4, 2398 nodes): exercises parallel direct-solver fill
    # (MUMPS workspace) that the coarse mesh does not
    d, m = demo_case(4, 2e-4, t_end=0.01)
    return d, m, {}


def _demo_full():
    # the documented FE-10 demonstration (heel strike -> flat -> lift-off)
    d, m = demo_case(1, 2e-4)
    return d, m, {}


def _no_plate():
    d = illustrative_definition(SHOE_NO_PLATE, 1)
    m = heel_strike_motion(SHOE_NO_PLATE, dt=4e-4, t_end=0.024)
    return d, m, {}


def _treadmill():
    d, m = demo_case(1, 4e-4, t_end=0.024, ground=GroundMotion.treadmill(3.0))
    return d, m, {}


def _prescribed_rates():
    d, m = demo_case(1, 4e-4, t_end=0.024)
    return d, m, {"attachment_rates": "prescribed"}


def _penalty():
    d = illustrative_definition(
        SHOE,
        1,
        contact_method="penalty",
        penalty=NormalPenaltyParameters(2e8, "quadratic", 1e-5),
    )
    m = compression_motion(
        SHOE, phi=0.02, clearance=5e-4, depth=4e-3, ramp=0.05, hold=0.005, dt=5e-4
    )
    return d, m, {}


MU = 0.6  # synthetic friction coefficient (as tests/benchmarks/test_shoe_friction.py)


def _heel_friction():
    # heel strike with Coulomb friction: stick, slip and open nodes
    d, m = demo_case(1, 2e-4, t_end=0.04, friction=FrictionLaw.coulomb(MU))
    return d, m, {}


def _friction_belt():
    # Coulomb friction against a 2 m/s treadmill belt (belt-relative slip)
    d, m = demo_case(
        1,
        4e-4,
        t_end=0.03,
        friction=FrictionLaw.coulomb(MU),
        ground=GroundMotion.treadmill(2.0),
    )
    return d, m, {}


def _gross_slide():
    # compression then steady sliding: f_x = -mu f_y at every slipping node
    from test_shoe_friction import shear_after_compression

    d = illustrative_definition(
        SHOE_NO_PLATE, 1, gravity=(0.0, 0.0), friction=FrictionLaw.coulomb(MU)
    )
    m = shear_after_compression(
        depth=3e-3, displacement=None, speed=0.2, dt=5e-4, duration=0.04
    )
    return d, m, {}


def _stick_shear():
    # sub-threshold shear (mu = 2): the closed nodes stay stuck
    from test_shoe_friction import shear_after_compression

    d = illustrative_definition(
        SHOE_NO_PLATE, 1, gravity=(0.0, 0.0), friction=FrictionLaw.coulomb(2.0)
    )
    m = shear_after_compression(depth=3e-3, displacement=2e-4, speed=None, dt=5e-4)
    return d, m, {}


FRICTION_CASES = ("heel_friction", "friction_belt", "gross_slide", "stick_shear")

CASES: dict[str, Callable] = {
    "heel_plate": _heel_plate,
    "heel_plate_n4": _heel_plate_n4,
    "demo_full": _demo_full,
    "no_plate": _no_plate,
    "treadmill": _treadmill,
    "prescribed_rates": _prescribed_rates,
    "penalty": _penalty,
    "heel_friction": _heel_friction,
    "friction_belt": _friction_belt,
    "gross_slide": _gross_slide,
    "stick_shear": _stick_shear,
}


def run_case(
    name: str, backend: str, partitioner: str = "default", **extra
) -> tuple[ShoeResponse, object]:
    """Run case ``name`` with ``backend`` ``"serial"`` or ``"petsc"``."""
    d, m, opts = CASES[name]()
    opts = {**opts, **extra}
    if backend == "serial":
        b = ShoeFEBackend(FEBackendSettings(**opts))
    elif backend == "petsc":
        b = DistributedShoeFEBackend(
            DistributedFEBackendSettings(partitioner=partitioner, **opts)
        )
    else:
        raise ValueError(backend)
    r = simulate(d, m, b, store_fields=True)
    return r, b


# Arrays compared between backends / partitions.
COMPARED = (
    "time",
    "displacement",
    "velocity",
    "kinetic_energy",
    "stored_energy",
    "contact_stored_energy",
    "viscous_dissipation",
    "contact_dissipation",
    "ground_drive_work",
    "linear_momentum",
    "angular_momentum",
    "center_of_mass",
    "ground_force",
    "ground_moment_origin",
    "attachment_force",
    "attachment_moment_origin",
    "center_of_pressure",
    "active_contact",
    "min_gap",
    "min_normal_force",
    "linear_momentum_residual",
    "angular_momentum_residual",
    "momentum_scale",
    "angular_momentum_scale",
    "attachment_constraint_residual",
    "newton_iterations",
    "algorithmic_dissipation",
    "unattributed_contact_loss",
    "ground_work",
    "attachment_work",
)


def response_arrays(r: ShoeResponse, b) -> dict[str, np.ndarray]:
    out = {k: np.asarray(getattr(r, k)) for k in COMPARED}
    out["completed"] = np.array(r.status.completed)
    out["steps_completed"] = np.array(r.status.steps_completed)
    out["backend_mass"] = np.array(r.backend_mass)
    out["tie_residual"] = np.array(b.tie_residual())
    out["contact_status"] = np.asarray(b.contact_status())
    f = b.tie_interface_forces()
    if f is not None:
        out["tie_solid_forces"] = f["solid_forces"]
        out["tie_beam_forces"] = f["beam_forces"]
        out["tie_beam_moments"] = f["beam_moments"]
    q = b.beam_state()
    if q is not None:
        out["beam_state"] = q
    desc = r.backend
    for k in (
        "partition_cells_per_rank",
        "partition_owned_nodes_per_rank",
        "partition_slave_dofs_per_rank",
        "partition_contact_nodes_per_rank",
        "partition_attachment_nodes_per_rank",
    ):
        if k in desc:
            out[k] = np.asarray(desc[k])
    return out


def settings_record(b) -> dict:
    return asdict(b.settings)
