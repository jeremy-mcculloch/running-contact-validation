"""Shoe-component driver and output contract (FE-09).

Pure NumPy. :func:`simulate` takes a validated
:class:`~running_contact_validation.dynamics.shoe_interface.ShoeDefinition`,
a prescribed :class:`~running_contact_validation.dynamics.shoe_interface.AttachmentMotion`
and an FE/contact **backend** implementing :class:`ShoeComponentBackend`, and
returns a :class:`ShoeResponse` with ground-wrench histories, fields, energy
accounting, contact status and balance diagnostics. The backend does the
mechanics; this module defines what goes in and out and checks it. Backends
can be mocks (the unit tests use a rigid mock shoe) before the full FE
assembly (FE-10) exists.

**Status: approved contract (FE-09)**, spec Section 30; see
``docs/shoe_component_interface.md`` for the conventions.

Step contract
-------------
For each grid interval ``[t_n, t_{n+1}]`` the driver passes the prescribed
rigid attachment kinematics at ``t_{n+1}`` (:class:`PrescribedAttachment`).
The backend returns a :class:`ShoeStepResult` with the end-of-step fields and
the **impulse-consistent step-average** nodal forces (spec Section 29):

    f_bar_k = (1/dt) int_{t_n}^{t_{n+1}} f_k dt          [N]

for ground-on-shoe forces at the contact nodes and foot-on-shoe reactions at
the attachment nodes. The step resultants are

    F_bar     = sum_k f_bar_k
    M_bar_P   = sum_k (x_mid,k - P_mid) x f_bar_k,       x_mid = (x_n + x_{n+1})/2

(moment arms at the mid-step configuration, a second-order rule; Section 30).
Moments are reported about the lab origin ``O``, the attachment origin
``r_mid`` and an optional caller-declared point ``P(t)`` (e.g. the
whole-system COM supplied by a multibody model, spec Section 3).

Balance diagnostics (per step, all lab frame)
---------------------------------------------
With shoe mass ``m``, linear momentum ``p``, angular momentum ``L_O`` about
the lab origin and centre of mass ``x_G`` reported by the backend::

    r_p = p_{n+1} - p_n - dt (F_bar_ground + F_bar_attach + m g)
    r_L = L_{n+1} - L_n - dt (M_bar_ground,O + M_bar_attach,O + x_G,mid x m g)

Energy (cumulative, lab frame; ``E = kinetic + stored`` of the shoe)::

    W_attach = sum_n sum_k f_bar_attach,k . (x_{n+1} - x_n)_k
    W_ground = sum_n sum_k f_bar_ground,k . (x_{n+1} - x_n)_k
    W_grav   = sum_n m g . (x_G,n+1 - x_G,n)
    D_alg    = W_attach + W_ground + W_grav - W_visc - (E - E_0)

``D_alg`` is the numerical (algorithmic) dissipation of the shoe step,
positive for numerical damping. Contact energy is reported separately:
``W_ground,rel = W_ground - int F . v_g dt`` (belt-frame work, Section 27),
the penalty potential ``E_c`` and the separately modeled contact
dissipation ``D_c``; the remainder ``-(W_ground,rel + Delta E_c + D_c)`` is
the unattributed contact energy loss (for exact contact the impact
constraint work, Section 29).

Backends may also return read-only energy-audit diagnostics
(``ShoeStepResult.diagnostics``, spec Section 35); they are recorded per grid
time in ``ShoeResponse.extra["diagnostics"]`` and assembled into the energy
ledger by :func:`running_contact_validation.dynamics.energy_audit.energy_ledger`.
``L_c`` of exact contact is a numerical loss of nodal Signorini constraints
with a consistent mass (O(h); Section 35), not a physical contact
dissipation.

Unconverged steps are flagged and stop the run (Section 29); nothing is
clipped or regularized. Tensile ground forces and penetration are flagged,
not corrected.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt

from running_contact_validation.dynamics.ground_wrench import (
    center_of_pressure,
    cross2,
    nodal_wrench,
)
from running_contact_validation.dynamics.shoe_interface import (
    AttachmentMotion,
    InterfaceValidationError,
    MassProperties,
    ShoeDefinition,
    check_kinematic_consistency,
    rigid_point_kinematics,
    shoe_mass_properties,
)

__all__ = [
    "BackendContractError",
    "PrescribedAttachment",
    "RunStatus",
    "ShoeComponentBackend",
    "ShoeResponse",
    "ShoeStepResult",
    "simulate",
]

FloatArray = npt.NDArray[np.float64]


class BackendContractError(RuntimeError):
    """A backend returned data that violates the step contract (shape, finiteness, sign)."""


@dataclass(frozen=True)
class PrescribedAttachment:
    """Prescribed rigid attachment kinematics at one time (lab frame, SI)."""

    time: float
    position: FloatArray  # r [m]
    angle: float  # phi [rad]
    velocity: FloatArray  # r_dot [m/s]
    angular_velocity: float  # omega [rad/s]
    acceleration: FloatArray | None  # r_ddot [m/s^2]
    angular_acceleration: float | None  # alpha [rad/s^2]
    node_positions: FloatArray  # (n_a, 2) [m]
    node_velocities: FloatArray  # (n_a, 2) [m/s]
    node_accelerations: FloatArray | None  # (n_a, 2) [m/s^2]


@dataclass(frozen=True)
class ShoeStepResult:
    """State at the end of a step and step-integrated quantities (backend output).

    Nodal arrays refer to the reference-mesh nodes (displacement, velocity),
    ``mesh.contact_nodes`` (ground force) and ``mesh.attachment_nodes``
    (attachment force), in that node order and in lab-frame components.

    Attributes
    ----------
    converged:
        ``False`` stops the run and flags it as failed.
    displacement, velocity:
        Nodal ``u = x - X`` [m] and ``u_dot`` [m/s] (n, 2) at the step end.
    ground_force:
        Step-average ground-on-shoe nodal force (impulse / dt) (n_c, 2) [N].
    attachment_force:
        Step-average foot-on-shoe nodal reaction (n_a, 2) [N].
    kinetic_energy, stored_energy:
        Shoe kinetic and recoverable elastic energy (foam + plate) [J] at the
        step end.
    contact_stored_energy:
        Penalty potential [J] at the step end (``0`` for exact contact).
    viscous_dissipation:
        Constitutive viscous dissipation over the step [J] (``>= 0``).
    contact_dissipation:
        Separately modeled contact dissipation over the step [J] (``>= 0``;
        ``0`` when none is modeled).
    linear_momentum, angular_momentum, center_of_mass, mass:
        Shoe ``p`` [kg m/s], ``L_O`` about the lab origin [kg m^2/s], lab COM
        [m] at the step end, and the total mass of the backend mass operator
        [kg].
    newton_iterations, active_set_changes, message:
        Solver diagnostics.
    raw_contact_reaction:
        Optional instantaneous end-of-step nodal reaction (n_c, 2) [N]
        (diagnostic only; its peak scales like 1/dt for exact contact).
    diagnostics:
        Optional read-only energy-audit diagnostics of the backend (spec
        Section 35, ``docs/fe13_energy_audit.md``): per-step increments [J]
        or counts, and end-of-step states, keyed by name. ``initialize``
        returns the initial values (zero increments). The driver records
        them in ``ShoeResponse.extra["diagnostics"]``, one value per grid
        time; they never enter the solution or the reported forces.
    """

    converged: bool
    displacement: FloatArray
    velocity: FloatArray
    ground_force: FloatArray
    attachment_force: FloatArray
    kinetic_energy: float
    stored_energy: float
    contact_stored_energy: float
    viscous_dissipation: float
    contact_dissipation: float
    linear_momentum: FloatArray
    angular_momentum: float
    center_of_mass: FloatArray
    mass: float
    newton_iterations: int = 0
    active_set_changes: int = 0
    message: str = ""
    raw_contact_reaction: FloatArray | None = None
    diagnostics: Mapping[str, float] = field(default_factory=dict)


class ShoeComponentBackend(Protocol):
    """FE/contact implementation behind the shoe-component contract."""

    def describe(self) -> Mapping[str, object]:
        """Solver, discretization, tolerance and version information (recorded verbatim)."""
        ...

    def initialize(
        self, definition: ShoeDefinition, attachment: PrescribedAttachment
    ) -> ShoeStepResult:
        """Initial state at ``attachment.time`` (step quantities must be zero)."""
        ...

    def step(self, t_start: float, attachment: PrescribedAttachment) -> ShoeStepResult:
        """Advance from ``t_start`` to ``attachment.time`` with the attachment prescribed there."""
        ...


@dataclass(frozen=True)
class RunStatus:
    completed: bool
    steps_completed: int
    steps_requested: int
    failed_step: int | None = None  # 1-based index of the failed step
    message: str = ""


@dataclass
class ShoeResponse:
    """Outputs of :func:`simulate` (lab frame, SI).

    Grid quantities have one entry per stored grid time (``time``, length
    ``K + 1`` for ``K`` completed steps); step quantities have one entry per
    completed step, for the interval ``[step_start, step_end]``. Ground
    quantities are ground-on-shoe, attachment quantities foot-on-shoe;
    :attr:`shoe_on_foot_force` gives the reaction on the foot.
    """

    status: RunStatus
    backend: Mapping[str, object]
    mass: MassProperties
    backend_mass: float
    mass_mismatch: float  # (backend - definition) / definition
    # grid quantities
    time: FloatArray
    displacement: FloatArray | None  # (K+1, n, 2)
    velocity: FloatArray | None
    kinetic_energy: FloatArray
    stored_energy: FloatArray
    contact_stored_energy: FloatArray
    linear_momentum: FloatArray  # (K+1, 2)
    angular_momentum: FloatArray  # about the lab origin
    center_of_mass: FloatArray  # (K+1, 2)
    viscous_dissipation: FloatArray  # cumulative [J]
    contact_dissipation: FloatArray
    attachment_work: FloatArray
    ground_work: FloatArray  # lab frame
    ground_drive_work: FloatArray  # int F . v_g dt
    gravity_work: FloatArray
    # step quantities
    step_start: FloatArray
    step_end: FloatArray
    ground_force: FloatArray  # (K, 2)
    ground_moment_origin: FloatArray  # (K,)
    ground_moment_attachment: FloatArray
    ground_moment_reference: FloatArray | None
    attachment_force: FloatArray
    attachment_moment_origin: FloatArray
    attachment_moment_attachment: FloatArray
    attachment_moment_reference: FloatArray | None
    center_of_pressure: FloatArray  # (K, 2), nan without normal load
    active_contact: FloatArray  # (K, n_c) bool
    n_active_contact: FloatArray
    contact_span: FloatArray  # (K, 2) reference X_1 range of active nodes (nan if none)
    min_gap: FloatArray
    min_normal_force: FloatArray  # most tensile nodal normal force [N]
    tensile_contact: FloatArray  # bool flags
    linear_momentum_residual: FloatArray  # (K, 2) [kg m/s]
    angular_momentum_residual: FloatArray  # [kg m^2/s]
    momentum_scale: FloatArray  # (K,) dt * (|F_ground| + |F_attach| + m|g|)
    angular_momentum_scale: FloatArray
    attachment_constraint_residual: FloatArray  # max |x_k - x_k,prescribed| [m]
    interface_power: FloatArray  # sum f_bar . v at t_{n+1} [W]
    interface_power_rigid: FloatArray  # F_bar . v_r + M_bar_r omega [W]
    newton_iterations: FloatArray
    active_set_changes: FloatArray
    moment_reference_point: FloatArray | None = None  # (K, 2) P_mid used
    extra: dict = field(default_factory=dict)

    @property
    def shoe_on_foot_force(self) -> FloatArray:
        """Reaction of the shoe on the foot (action–reaction), (K, 2) [N]."""
        return -self.attachment_force

    @property
    def shoe_on_foot_moment_attachment(self) -> FloatArray:
        """Moment of the shoe on the foot about the attachment origin, (K,) [N m]."""
        return -self.attachment_moment_attachment

    @property
    def energy(self) -> FloatArray:
        """Shoe mechanical energy ``kinetic + stored`` [J] (contact potential excluded)."""
        return self.kinetic_energy + self.stored_energy

    @property
    def algorithmic_dissipation(self) -> FloatArray:
        """Cumulative ``W_attach + W_ground + W_grav - W_visc - (E - E_0)`` [J]."""
        return (
            self.attachment_work
            + self.ground_work
            + self.gravity_work
            - self.viscous_dissipation
            - (self.energy - self.energy[0])
        )

    @property
    def unattributed_contact_loss(self) -> FloatArray:
        """Cumulative ``-(W_ground,rel + Delta E_c + D_c)`` [J] (exact-contact impact loss)."""
        rel = self.ground_work - self.ground_drive_work
        return -(
            rel
            + (self.contact_stored_energy - self.contact_stored_energy[0])
            + self.contact_dissipation
        )

    @property
    def ground_impulse(self) -> FloatArray:
        """Per-step ground impulse ``F_bar dt`` (K, 2) [N s]."""
        return self.ground_force * (self.step_end - self.step_start)[:, None]


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _prescribed(
    definition: ShoeDefinition, motion: AttachmentMotion, i: int
) -> PrescribedAttachment:
    s = motion.sample(i)
    Xa = definition.mesh.nodes[definition.mesh.attachment_nodes]
    x, v, a = rigid_point_kinematics(
        Xa,
        definition.attachment_origin,
        s["position"],
        s["angle"],  # type: ignore[arg-type]
        s["velocity"],
        s["angular_velocity"],  # type: ignore[arg-type]
        s["acceleration"],  # type: ignore[arg-type]
        s["angular_acceleration"],  # type: ignore[arg-type]
    )
    return PrescribedAttachment(
        time=s["time"],  # type: ignore[arg-type]
        position=np.asarray(s["position"]),
        angle=s["angle"],  # type: ignore[arg-type]
        velocity=np.asarray(s["velocity"]),
        angular_velocity=s["angular_velocity"],  # type: ignore[arg-type]
        acceleration=None
        if s["acceleration"] is None
        else np.asarray(s["acceleration"]),
        angular_acceleration=s["angular_acceleration"],  # type: ignore[arg-type]
        node_positions=x,
        node_velocities=v,
        node_accelerations=a,
    )


def _check_result(
    res: ShoeStepResult, n: int, n_c: int, n_a: int, initial: bool
) -> None:
    def arr(name, shape):
        a = np.asarray(getattr(res, name), dtype=np.float64)
        if a.shape != shape:
            raise BackendContractError(
                f"backend {name} has shape {a.shape}; expected {shape}"
            )
        if not np.all(np.isfinite(a)):
            raise BackendContractError(f"backend {name} is not finite")

    for name, shape in (
        ("displacement", (n, 2)),
        ("velocity", (n, 2)),
        ("ground_force", (n_c, 2)),
        ("attachment_force", (n_a, 2)),
        ("linear_momentum", (2,)),
        ("center_of_mass", (2,)),
    ):
        arr(name, shape)
    if res.raw_contact_reaction is not None:
        arr("raw_contact_reaction", (n_c, 2))
    for name in (
        "kinetic_energy",
        "stored_energy",
        "contact_stored_energy",
        "viscous_dissipation",
        "contact_dissipation",
        "angular_momentum",
        "mass",
    ):
        if not math.isfinite(float(getattr(res, name))):
            raise BackendContractError(f"backend {name} is not finite")
    for name in ("viscous_dissipation", "contact_dissipation", "kinetic_energy"):
        if float(getattr(res, name)) < 0.0:
            raise BackendContractError(
                f"backend {name} is negative ({getattr(res, name)})"
            )
    if initial and (
        res.viscous_dissipation != 0.0
        or res.contact_dissipation != 0.0
        or np.any(np.asarray(res.ground_force) != 0.0)
        or np.any(np.asarray(res.attachment_force) != 0.0)
    ):
        raise BackendContractError("initialize() must return zero step quantities")


def _reference_points(moment_reference, motion: AttachmentMotion) -> FloatArray | None:
    if moment_reference is None:
        return None
    P = np.asarray(moment_reference, dtype=np.float64)
    if P.shape == (2,):
        P = np.broadcast_to(P, (motion.n_samples, 2))
    if P.shape != (motion.n_samples, 2) or not np.all(np.isfinite(P)):
        raise InterfaceValidationError(
            "moment_reference must be a finite lab point (2,) or one per grid time (N, 2) [m]"
        )
    return np.array(P)


def simulate(
    definition: ShoeDefinition,
    motion: AttachmentMotion,
    backend: ShoeComponentBackend,
    *,
    moment_reference: npt.ArrayLike | None = None,
    consistency_rtol: float = 1e-3,
    raise_on_failure: bool = False,
    store_fields: bool = True,
) -> ShoeResponse:
    """Run the shoe component over the motion grid and assemble the outputs.

    ``moment_reference`` is an optional declared lab point (2,) or trajectory
    (N, 2) [m] about which ground and attachment moments are also reported
    (e.g. the whole-system COM from a multibody model). The motion is checked
    with :func:`check_kinematic_consistency` (``consistency_rtol``) before any
    backend call. A non-converged step stops the run; with
    ``raise_on_failure=True`` a ``RuntimeError`` is raised instead of
    returning the truncated response.
    """
    if not isinstance(definition, ShoeDefinition):
        raise InterfaceValidationError("definition must be a ShoeDefinition")
    if not isinstance(motion, AttachmentMotion):
        raise InterfaceValidationError("motion must be an AttachmentMotion")
    check_kinematic_consistency(motion, rtol=consistency_rtol)
    P_ref = _reference_points(moment_reference, motion)
    mass = shoe_mass_properties(definition)
    mesh = definition.mesh
    X = mesh.nodes
    ic, ia = mesh.contact_nodes, mesh.attachment_nodes
    n, n_c, n_a = X.shape[0], ic.size, ia.size
    g = np.asarray(definition.gravity)
    ground = definition.contact.ground
    nrm = np.asarray(ground.normal)
    vg = np.asarray(ground.velocity)

    prescribed = _prescribed(definition, motion, 0)
    res = backend.initialize(definition, prescribed)
    _check_result(res, n, n_c, n_a, initial=True)
    m_b = float(res.mass)

    grid: dict[str, list] = {
        k: []
        for k in [
            "time",
            "u",
            "v",
            "K",
            "V",
            "Vc",
            "p",
            "L",
            "xG",
            "Wv",
            "Wc",
            "Wa",
            "Wg",
            "Wd",
            "Wgr",
        ]
    }
    steps: dict[str, list] = {
        k: []
        for k in (
            [
                "t0",
                "t1",
                "F",
                "Mo",
                "Ma",
                "Mp",
                "FA",
                "MAo",
                "MAa",
                "MAp",
                "cop",
                "act",
                "nact",
                "span",
                "gmin",
                "fmin",
                "tens",
                "rp",
                "rL",
                "sp",
                "sL",
                "cres",
                "pw",
                "pwr",
                "it",
                "ch",
                "Pmid",
            ]
        )
    }
    cum = {"Wv": 0.0, "Wc": 0.0, "Wa": 0.0, "Wg": 0.0, "Wd": 0.0, "Wgr": 0.0}
    diag: dict[str, list[float]] = {}

    def store_grid(t, r):
        grid["time"].append(t)
        if store_fields:
            grid["u"].append(np.array(r.displacement, dtype=np.float64))
            grid["v"].append(np.array(r.velocity, dtype=np.float64))
        grid["K"].append(float(r.kinetic_energy))
        grid["V"].append(float(r.stored_energy))
        grid["Vc"].append(float(r.contact_stored_energy))
        grid["p"].append(np.array(r.linear_momentum, dtype=np.float64))
        grid["L"].append(float(r.angular_momentum))
        grid["xG"].append(np.array(r.center_of_mass, dtype=np.float64))
        for k, value in cum.items():
            grid[k].append(value)
        n_prev = len(grid["time"]) - 1
        for k, value in dict(r.diagnostics).items():
            diag.setdefault(k, [math.nan] * n_prev).append(float(value))
        for k, values in diag.items():
            if len(values) == n_prev:  # key missing in this result
                values.append(math.nan)

    store_grid(float(motion.time[0]), res)
    prev = res
    x_prev = X + np.asarray(prev.displacement)
    status = None
    n_steps = motion.n_samples - 1
    for i in range(n_steps):
        t0, t1 = float(motion.time[i]), float(motion.time[i + 1])
        dt = t1 - t0
        pres = _prescribed(definition, motion, i + 1)
        try:
            res = backend.step(t0, pres)
        except (ArithmeticError, ValueError) as exc:
            res = None
            msg = f"backend raised {type(exc).__name__}: {exc}"
        else:
            msg = res.message
        if res is None or not res.converged:
            status = RunStatus(
                completed=False,
                steps_completed=i,
                steps_requested=n_steps,
                failed_step=i + 1,
                message=f"step {i + 1} ([{t0:.6g}, {t1:.6g}] s) did not converge: {msg}",
            )
            if raise_on_failure:
                raise RuntimeError(status.message)
            break
        _check_result(res, n, n_c, n_a, initial=False)
        if float(res.mass) != m_b:
            raise BackendContractError("backend mass changed during the run")
        x1 = X + np.asarray(res.displacement)
        x_mid = 0.5 * (x_prev + x1)
        fg = np.asarray(res.ground_force, dtype=np.float64)
        fa = np.asarray(res.attachment_force, dtype=np.float64)
        r_mid = 0.5 * (motion.position[i] + motion.position[i + 1])
        Wg_ = nodal_wrench(x_mid[ic], fg)
        Wa_ = nodal_wrench(x_mid[ia], fa)
        steps["t0"].append(t0)
        steps["t1"].append(t1)
        steps["F"].append(Wg_.force)
        steps["Mo"].append(Wg_.moment)
        steps["Ma"].append(Wg_.about(r_mid).moment)
        steps["FA"].append(Wa_.force)
        steps["MAo"].append(Wa_.moment)
        steps["MAa"].append(Wa_.about(r_mid).moment)
        if P_ref is not None:
            P_mid = 0.5 * (P_ref[i] + P_ref[i + 1])
            steps["Pmid"].append(P_mid)
            steps["Mp"].append(Wg_.about(P_mid).moment)
            steps["MAp"].append(Wa_.about(P_mid).moment)
        t_mid = 0.5 * (t0 + t1)
        steps["cop"].append(center_of_pressure(Wg_, ground.surface_point(t_mid), nrm))
        # Contact status at the step end.
        fn = fg @ nrm
        fscale = max(float(np.max(np.abs(fg))) if fg.size else 0.0, 1e-300)
        act = fn > 0.0
        steps["act"].append(act)
        steps["nact"].append(int(np.count_nonzero(act)))
        Xc = X[ic, 0]
        steps["span"].append(
            (float(Xc[act].min()), float(Xc[act].max()))
            if act.any()
            else (math.nan, math.nan)
        )
        steps["gmin"].append(float(np.min(ground.gap(x1[ic], t1))))
        steps["fmin"].append(float(np.min(fn)))
        steps["tens"].append(bool(np.min(fn) < -1e-10 * fscale))
        # Momentum balance.
        p0, p1 = np.asarray(prev.linear_momentum), np.asarray(res.linear_momentum)
        xG_mid = 0.5 * (
            np.asarray(prev.center_of_mass) + np.asarray(res.center_of_mass)
        )
        F_tot = np.asarray(Wg_.force) + np.asarray(Wa_.force) + m_b * g
        steps["rp"].append(p1 - p0 - dt * F_tot)
        M_tot = Wg_.moment + Wa_.moment + float(cross2(xG_mid, m_b * g))
        steps["rL"].append(
            float(res.angular_momentum) - float(prev.angular_momentum) - dt * M_tot
        )
        steps["sp"].append(
            dt
            * (
                float(np.linalg.norm(Wg_.force))
                + float(np.linalg.norm(Wa_.force))
                + m_b * float(np.linalg.norm(g))
            )
        )
        steps["sL"].append(
            dt
            * (
                float(np.sum(np.abs(cross2(x_mid[ic], fg))))
                + float(np.sum(np.abs(cross2(x_mid[ia], fa))))
                + abs(float(cross2(xG_mid, m_b * g)))
            )
        )
        # Attachment constraint and interface power at the step end.
        steps["cres"].append(float(np.max(np.abs(x1[ia] - pres.node_positions))))
        steps["pw"].append(float(np.sum(fa * pres.node_velocities)))
        Wa_end = nodal_wrench(x1[ia], fa, pres.position)
        steps["pwr"].append(
            float(np.asarray(Wa_end.force) @ pres.velocity)
            + Wa_end.moment * pres.angular_velocity
        )
        steps["it"].append(int(res.newton_iterations))
        steps["ch"].append(int(res.active_set_changes))
        # Work and dissipation.
        dx = x1 - x_prev
        cum["Wv"] += float(res.viscous_dissipation)
        cum["Wc"] += float(res.contact_dissipation)
        cum["Wa"] += float(np.sum(fa * dx[ia]))
        w_ground = float(np.sum(fg * dx[ic]))
        cum["Wgr"] += w_ground
        cum["Wd"] += dt * float(np.asarray(Wg_.force) @ vg)
        cum["Wg"] += m_b * float(
            g @ (np.asarray(res.center_of_mass) - np.asarray(prev.center_of_mass))
        )
        store_grid(t1, res)
        prev, x_prev = res, x1
    if status is None:
        status = RunStatus(True, n_steps, n_steps)

    K = len(steps["t0"])

    def A(key, shape_tail=()):
        if K == 0:
            return np.zeros((0, *shape_tail))
        return np.array(steps[key], dtype=np.float64)

    return ShoeResponse(
        status=status,
        backend=dict(backend.describe()),
        mass=mass,
        backend_mass=m_b,
        mass_mismatch=(m_b - mass.mass) / mass.mass,
        time=np.array(grid["time"]),
        displacement=np.array(grid["u"]) if store_fields else None,
        velocity=np.array(grid["v"]) if store_fields else None,
        kinetic_energy=np.array(grid["K"]),
        stored_energy=np.array(grid["V"]),
        contact_stored_energy=np.array(grid["Vc"]),
        linear_momentum=np.array(grid["p"]),
        angular_momentum=np.array(grid["L"]),
        center_of_mass=np.array(grid["xG"]),
        viscous_dissipation=np.array(grid["Wv"]),
        contact_dissipation=np.array(grid["Wc"]),
        attachment_work=np.array(grid["Wa"]),
        ground_work=np.array(grid["Wgr"]),
        ground_drive_work=np.array(grid["Wd"]),
        gravity_work=np.array(grid["Wg"]),
        step_start=A("t0"),
        step_end=A("t1"),
        ground_force=A("F", (2,)),
        ground_moment_origin=A("Mo"),
        ground_moment_attachment=A("Ma"),
        ground_moment_reference=None if P_ref is None else A("Mp"),
        attachment_force=A("FA", (2,)),
        attachment_moment_origin=A("MAo"),
        attachment_moment_attachment=A("MAa"),
        attachment_moment_reference=None if P_ref is None else A("MAp"),
        center_of_pressure=A("cop", (2,)),
        active_contact=(
            np.array(steps["act"], dtype=bool) if K else np.zeros((0, n_c), dtype=bool)
        ),
        n_active_contact=np.array(steps["nact"], dtype=np.int64),
        contact_span=A("span", (2,)),
        min_gap=A("gmin"),
        min_normal_force=A("fmin"),
        tensile_contact=np.array(steps["tens"], dtype=bool),
        linear_momentum_residual=A("rp", (2,)),
        angular_momentum_residual=A("rL"),
        momentum_scale=A("sp"),
        angular_momentum_scale=A("sL"),
        attachment_constraint_residual=A("cres"),
        interface_power=A("pw"),
        interface_power_rigid=A("pwr"),
        newton_iterations=np.array(steps["it"], dtype=np.int64),
        active_set_changes=np.array(steps["ch"], dtype=np.int64),
        moment_reference_point=None if P_ref is None else A("Pmid", (2,)),
        extra={"diagnostics": {k: np.array(v) for k, v in diag.items()}}
        if diag
        else {},
    )
