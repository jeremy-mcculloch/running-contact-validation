"""FE-10 verification problems for the end-to-end shoe FE backend (FEniCSx; serial).

Shared by ``tests/benchmarks/test_shoe_fe_model.py`` and
``scripts/fe10_shoe_study.py``. All geometry, materials and motions are
ILLUSTRATIVE (see :mod:`running_contact_validation.dynamics.synthetic_shoe`);
nothing is fitted to measured running data.

Independent references used here:

* :func:`static_reference` -- the quasi-static limit of a controlled
  compression, computed with the FE-05 production static solver
  (:class:`~running_contact_validation.contact.exact_normal_ufl.ExactNormalContact`,
  PETSc ``SNESVINEWTONRSLS``) on the same mesh and foam forms with the
  attachment nodes as Dirichlet conditions. It shares no code with the
  dynamic backend's Newton/active-set iteration, time integrator or
  reaction bookkeeping.
* closed-form rigid-body mechanics (uniform acceleration, free fall,
  constant spin) for the prescribed-motion cases;
* static equilibrium of the whole shoe (ground + attachment + weight = 0)
  using the closed-form mass of :func:`shoe_mass_properties`.

Units: m, s, kg, N, N m, J.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import basix.ufl
import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI

from running_contact_validation.contact.exact_normal_ufl import ExactNormalContact
from running_contact_validation.contact.normal_penalty import RigidPlane
from running_contact_validation.dynamics.shoe_component import ShoeResponse, simulate
from running_contact_validation.dynamics.shoe_interface import (
    MOTION_UNITS,
    AttachmentMotion,
    ShoeDefinition,
    rigid_point_kinematics,
)
from running_contact_validation.dynamics.synthetic_shoe import (
    SyntheticShoe,
    heel_strike_motion,
    illustrative_definition,
)
from running_contact_validation.fe import foam_regions_ufl as fr
from running_contact_validation.fe.variable_width import WidthField

SHOE = SyntheticShoe()
SHOE_NO_PLATE = SyntheticShoe(with_plate=False)


def run(
    definition: ShoeDefinition, motion: AttachmentMotion, backend, **kw
) -> ShoeResponse:
    return simulate(definition, motion, backend, raise_on_failure=True, **kw)


# --------------------------------------------------------------------------
# Motions
# --------------------------------------------------------------------------


def _motion(t, pos, vel, acc, phi, dphi, ddphi) -> AttachmentMotion:
    return AttachmentMotion(
        time=t,
        position=pos,
        angle=phi,
        velocity=vel,
        angular_velocity=dphi,
        acceleration=acc,
        angular_acceleration=ddphi,
        units=dict(MOTION_UNITS),
    )


def uniform_acceleration_motion(
    r0, v0, a, phi0: float, dt: float, n_steps: int
) -> AttachmentMotion:
    """``r = r0 + v0 t + a t^2/2`` at constant angle ``phi0`` (exact for Newmark)."""
    t = dt * np.arange(n_steps + 1)
    r0, v0, a = (np.asarray(x, dtype=np.float64) for x in (r0, v0, a))
    pos = r0 + np.outer(t, v0) + 0.5 * np.outer(t * t, a)
    vel = v0 + np.outer(t, a)
    acc = np.tile(a, (t.size, 1))
    z = np.zeros_like(t)
    return _motion(t, pos, vel, acc, np.full_like(t, phi0), z, z)


def spin_motion(
    r0, omega: float, phi0: float, dt: float, n_steps: int
) -> AttachmentMotion:
    """Constant spin ``omega`` [rad/s] about the attachment origin held at ``r0``."""
    t = dt * np.arange(n_steps + 1)
    pos = np.tile(np.asarray(r0, dtype=np.float64), (t.size, 1))
    z2 = np.zeros((t.size, 2))
    z = np.zeros_like(t)
    return _motion(t, pos, z2, z2, phi0 + omega * t, np.full_like(t, omega), z)


def compression_motion(
    shoe: SyntheticShoe,
    *,
    phi: float,
    clearance: float,
    depth: float,
    ramp: float,
    hold: float,
    dt: float,
    origin=None,
) -> AttachmentMotion:
    """Quasi-static compression at constant angle ``phi`` (quintic smoothstep ramp, then hold).

    The lowest outsole corner starts ``clearance`` [m] above the ground and
    ends ``depth`` [m] below it (rigid placement); velocity and
    acceleration vanish at both ends of the ramp.
    """
    origin = np.asarray(origin or (0.5 * shoe.L, shoe.H))
    corners = np.array([[0.0, 0.0], [shoe.L, 0.0]]) - origin
    c, s = math.cos(phi), math.sin(phi)
    low = float(np.min(corners @ np.array([s, c])))  # min_k [R(phi) d_k]_y
    y_start, y_end = clearance - low, -depth - low
    n = round((ramp + hold) / dt)
    t = dt * np.arange(n + 1)
    tau = np.clip(t / ramp, 0.0, 1.0)
    S = tau**3 * (10 - 15 * tau + 6 * tau**2)
    dS = 30 * tau**2 * (1 - tau) ** 2 / ramp
    ddS = 60 * tau * (1 - tau) * (1 - 2 * tau) / ramp**2
    dS[t > ramp] = 0.0
    ddS[t > ramp] = 0.0
    dy = y_end - y_start
    pos = np.column_stack([np.zeros_like(t), y_start + dy * S])
    vel = np.column_stack([np.zeros_like(t), dy * dS])
    acc = np.column_stack([np.zeros_like(t), dy * ddS])
    z = np.zeros_like(t)
    return _motion(t, pos, vel, acc, np.full_like(t, phi), z, z)


# --------------------------------------------------------------------------
# Independent static reference (FE-05 SNES VI)
# --------------------------------------------------------------------------


@dataclass
class StaticReference:
    force_y: float  # ground-on-shoe [N]
    moment_origin: float  # about the lab origin [N m]
    attachment_force: np.ndarray  # foot-on-shoe [N]
    center_of_pressure_x: float
    active: int
    snes_iterations: list


def static_reference(
    definition: ShoeDefinition, position, angle: float, increments: int = 8
) -> StaticReference:
    """Static equilibrium at the attachment pose ``(position, angle)`` (no plate, no gravity).

    The attachment nodes are Dirichlet nodes at the rigid placement; the
    load path from the stress-free rigid placement ``increments`` steps
    above is followed with SNES VI (exact contact, FE-05).
    """
    if definition.plate is not None:
        raise ValueError("the static reference supports plate-less shoes only")
    if any(definition.gravity):
        raise ValueError("the static reference assumes zero gravity")
    rm = definition.mesh
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    domain = mesh.create_mesh(MPI.COMM_SELF, rm.triangles, el, rm.nodes)
    tdim = 2
    nc = domain.topology.index_map(tdim).size_local
    orig = np.asarray(domain.topology.original_cell_index)
    tags = mesh.meshtags(
        domain,
        tdim,
        np.arange(nc, dtype=np.int32),
        rm.cell_regions[orig[:nc]].astype(np.int32),
    )
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    width = WidthField(domain, definition.width, 4)
    import ufl

    u, v0 = fem.Function(V), fem.Function(V)
    w, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    R = fr.internal_virtual_work(u, v0, w, definition.foam, width, tags)
    J = fr.tangent_form(u, v0, du, w, definition.foam, width, tags)
    X = V.tabulate_dof_coordinates()[:, :2]
    H = float(rm.nodes[:, 1].max())
    fdim = 1
    domain.topology.create_connectivity(fdim, tdim)
    bottom = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[1], 0.0)
    )
    top_dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[1], H))
    g = fem.Function(V)
    bc = fem.dirichletbc(g, top_dofs)
    plane = RigidPlane((0.0, definition.contact.ground.point[1]), (0.0, 1.0))
    solver = ExactNormalContact(R, J, u, bottom, bcs=[bc], plane=plane)
    origin = np.asarray(definition.attachment_origin)
    pos = np.asarray(position, dtype=np.float64)
    # start from a rigid placement lifted clear of the ground
    lift = 0.02
    its = []
    for k in range(1, increments + 1):
        s = k / increments
        r = pos + np.array([0.0, (1.0 - s) * lift])
        x, _, _ = rigid_point_kinematics(X, origin, r, angle, (0.0, 0.0), 0.0)
        g.x.array[:] = (x - X).reshape(-1)
        if k == 1:
            u.x.array[:] = (x - X).reshape(-1)
        its.append(solver.solve())
    diag = solver.diagnostics((0.0, 0.0))
    res = fem.assemble_vector(fem.form(R)).array.reshape(-1, 2)
    blocks = np.unique(np.asarray(top_dofs).reshape(-1))
    F_A = res[blocks].sum(axis=0)
    return StaticReference(
        force_y=diag.force[1],
        moment_origin=diag.moment_z,
        attachment_force=F_A,
        center_of_pressure_x=diag.center_of_pressure[0],
        active=diag.active_nodes,
        snes_iterations=its,
    )


# --------------------------------------------------------------------------
# Representative dynamic case (documented demonstration)
# --------------------------------------------------------------------------


def demo_case(n: int = 1, dt: float = 2e-4, t_end: float | None = None, **kw):
    """Illustrative heel strike -> flat -> lift-off with the plate (Section 30 contract)."""
    d = illustrative_definition(SHOE, n, **kw)
    m = heel_strike_motion(SHOE, dt=dt, t_end=t_end)
    return d, m


def window_mean(r: ShoeResponse, values: np.ndarray, t0: float, t1: float) -> float:
    """Time average of a step quantity over ``[t0, t1]`` (step grid must align)."""
    dt = r.step_end - r.step_start
    sel = (r.step_start >= t0 - 1e-12) & (r.step_end <= t1 + 1e-12)
    return float(np.sum(values[sel] * dt[sel]) / np.sum(dt[sel]))


def metrics(r: ShoeResponse) -> dict[str, float]:
    """Convergence metrics of a heel-strike response (impulse-type quantities)."""
    dt = r.step_end - r.step_start
    Fy = r.ground_force[:, 1]
    return {
        "impulse_y": float(np.sum(Fy * dt)),
        "angular_impulse_O": float(np.sum(r.ground_moment_origin * dt)),
        "peak_window_force": max(
            window_mean(r, Fy, a, a + 0.004) for a in np.arange(0.032, 0.044, 0.004)
        ),
        "mean_force_20_24ms": window_mean(r, Fy, 0.020, 0.024),
        "viscous_dissipation": float(r.viscous_dissipation[-1]),
        "unattributed_contact_loss": float(r.unattributed_contact_loss[-1]),
        "algorithmic_dissipation": float(r.algorithmic_dissipation[-1]),
    }
