"""Two-region foot-to-sole kinematic boundary condition (BIO-06 interface).

Pure NumPy. This module defines the **interface** between the two rigid
anatomical foot bodies (proximal ``calcn``, distal ``toes``; see
:mod:`running_contact_validation.biomechanics.foot_kinematics`) and the
upper-facing boundary of the 2D sole FE mesh. It implements no FE physics and
no dynamic backend: the FE-09/FE-10 backends still accept a single rigid
attachment (:class:`~.shoe_interface.AttachmentMotion`). The minimum backend
extension is described in ``docs/bio06_foot_kinematics.md`` §6.

Idealized kinematic boundary condition (not a plantar contact model)
--------------------------------------------------------------------
The complete upper-facing sole boundary ``Gamma_u`` is partitioned, exactly
once, into a proximal rigid region (``s <= s_a``), a finite-width transition
(``s_a < s < s_b``) and a distal rigid region (``s >= s_b``). ``s = X_1`` is
the heel-to-toe shoe-frame coordinate (Section 30) of the **registered
reference geometry** ``X``. Each rigid region follows its body's planar rigid
motion exactly (no slip or separation). With the planar attachment motion
``(r_k(t), phi_k(t))`` of the attachment frame of body ``k`` (origin ``X_O,k``
in ``S``; ``r_k = X_O,k`` and ``phi_k = 0`` at the registered reference
pose), the rigid displacement fields are

    u_k(X, t) = r_k(t) + R(phi_k(t)) (X - X_O,k) - X,         k in {p, d},

and on the whole of ``Gamma_u``

    u(X, t) = [1 - w(xi)] u_p(X, t) + w(xi) u_d(X, t),   xi = clip((X_1 - s_a)/(s_b - s_a), 0, 1),
    x(X, t) = X + u(X, t),

with the candidate quintic smoothstep ``w = 6 xi^5 - 15 xi^4 + 10 xi^3``
(``w = 0`` proximal, ``w = 1`` distal). The two displacement fields are
evaluated at the **same** reference point ``X``; nothing interpolates pose
parameters (angles) or positions of different points. Because ``w'`` and
``w''`` vanish at ``xi = 0, 1``, the blended field and its first and second
spatial derivatives join the rigid fields continuously (C^2) at both
endpoints; at the reference pose ``u = 0`` (the reference geometry is
unchanged), and if both bodies move identically ``u`` is that common rigid
motion.

Velocities and accelerations follow from the time-independent weights:
``v = (1 - w) v_p + w v_d`` and ``a = (1 - w) a_p + w a_d`` with the rigid
point kinematics of FE-09 (:func:`~.shoe_interface.rigid_point_kinematics`).

Reaction transfer (Phase 3; virtual work)
-----------------------------------------
With body twists ``xi_k = (v_k, omega_k)`` (velocity of the current origin
``r_k`` and angular velocity), the nodal velocities are ``v_j = sum_k G_jk
xi_k`` with ``G_jk = c_jk [1, k x (x_jk - r_k)]``, ``c_jp = 1 - w_j``,
``c_jd = w_j`` and ``x_jk = r_k + R(phi_k)(X_j - X_O,k)``. For constraint
forces ``f_j`` (foot-on-shoe) the virtual power ``sum_j f_j . v_j = sum_k
Q_k . xi_k`` gives the generalized reactions ``Q_k = sum_j G_jk^T f_j``:

    F_k = sum_j c_jk f_j,     M_k = sum_j c_jk (x_jk - r_k) x f_j   (about r_k).

The reactions on the foot bodies are ``-F_k``, ``-M_k``. Since ``c_jp + c_jd
= 1`` and ``x_j = c_jp x_jp + c_jd x_jd``, ``F_p + F_d = sum f_j`` and
``M_p + r_p x F_p + M_d + r_d x F_d = sum x_j x f_j`` exactly (global
action-reaction and moment balance). Lifting ``Q_k`` from the planar
attachment frames to the 3D anatomical bodies is the transpose of the
3D-to-2D projection, which is an open approval gate (D12).

Not modelled: plantar pressure, plantar soft tissue, upper/insole
deformation, foot-in-shoe slip or separation, attachment compliance,
independent metatarsal bending. The transition width and location
(``s_a``, ``s_b``) and the registration transforms have **no defaults**; they
must come from independent static anatomical/geometric registration.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from running_contact_validation.dynamics.shoe_interface import (
    PROHIBITED_INPUT_TOKENS,
    AttachmentMotion,
    InterfaceValidationError,
    ProhibitedInputError,
    ReferenceMesh,
    rigid_point_kinematics,
    rotation,
)

__all__ = [
    "REGIONS",
    "WEIGHT_FUNCTIONS",
    "AttachmentPartition",
    "PlanarRigidMotion",
    "TransitionSpec",
    "TwoRegionAttachmentMotion",
    "blended_displacement",
    "boundary_nodes",
    "constraint_map",
    "generalized_reactions",
    "nodal_prescription",
    "quintic_smoothstep",
    "rigid_displacement",
]

REGIONS = ("proximal", "transition", "distal")
#: Implemented transition weights. The quintic smoothstep is the issue #33 candidate.
WEIGHT_FUNCTIONS = ("quintic_smoothstep",)

FloatArray = npt.NDArray[np.float64]


def quintic_smoothstep(xi: npt.ArrayLike, order: int = 0) -> FloatArray:
    """``w(xi) = 6 xi^5 - 15 xi^4 + 10 xi^3`` and its derivatives in ``xi`` (orders 0-3).

    Defined for ``xi`` in ``[0, 1]``; values outside are clipped (``w`` is
    constant outside the transition, so all derivatives vanish there).
    """
    x = np.asarray(xi, dtype=np.float64)
    inside = (x > 0.0) & (x < 1.0)
    c = np.clip(x, 0.0, 1.0)
    if order == 0:
        return c**3 * (c * (6.0 * c - 15.0) + 10.0)
    if order == 1:
        return np.where(inside, 30.0 * c**2 * (c - 1.0) ** 2, 0.0)
    if order == 2:
        return np.where(inside, 60.0 * c * (c - 1.0) * (2.0 * c - 1.0), 0.0)
    if order == 3:
        return np.where(inside, 60.0 * (6.0 * c**2 - 6.0 * c + 1.0), 0.0)
    raise ValueError("order must be 0, 1, 2 or 3")


@dataclasses.dataclass(frozen=True)
class TransitionSpec:
    """Transition interval ``[s_a, s_b]`` (m, shoe-frame ``X_1``) and its provenance.

    No default exists: the values must come from the independent static
    registration protocol (``docs/bio06_foot_kinematics.md`` §5), never from
    dynamic GRFs, moments, COP or validation outcomes. ``provenance`` must say
    where they came from; synthetic test values must say so.
    """

    s_start_m: float
    s_end_m: float
    provenance: str
    weight: str = "quintic_smoothstep"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.s_start_m) and np.isfinite(self.s_end_m)) or not self.s_end_m > self.s_start_m:
            raise InterfaceValidationError("transition needs finite s_start_m < s_end_m (finite width)")
        if not self.provenance.strip():
            raise InterfaceValidationError("transition provenance is required (no default transition)")
        low = self.provenance.lower()
        bad = [t for t in PROHIBITED_INPUT_TOKENS if t in low]
        if bad:
            raise ProhibitedInputError(
                f"transition provenance mentions {bad}: the partition must come from independent static "
                "registration, not from dynamic force data")
        if self.weight not in WEIGHT_FUNCTIONS:
            raise InterfaceValidationError(f"unknown transition weight {self.weight!r}; implemented {WEIGHT_FUNCTIONS}")

    @property
    def width_m(self) -> float:
        return self.s_end_m - self.s_start_m

    def xi(self, s: npt.ArrayLike) -> FloatArray:
        return (np.asarray(s, dtype=np.float64) - self.s_start_m) / self.width_m

    def weight_and_derivatives(self, s: npt.ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``w``, ``dw/ds`` and ``d2w/ds2`` at longitudinal coordinates ``s`` (m)."""
        xi = self.xi(s)
        h = self.width_m
        return quintic_smoothstep(xi), quintic_smoothstep(xi, 1) / h, quintic_smoothstep(xi, 2) / h**2


def boundary_nodes(triangles: npt.ArrayLike) -> np.ndarray:
    """Sorted indices of nodes on boundary edges (edges used by exactly one triangle)."""
    tri = np.asarray(triangles, dtype=np.int64)
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return np.unique(uniq[counts == 1])


@dataclasses.dataclass(frozen=True)
class AttachmentPartition:
    """Three-region partition of the complete upper-facing sole boundary.

    Build it with :meth:`from_mesh`. ``upper_nodes`` is the declared complete
    upper-facing boundary node set (from the measured geometry, like the FE-09
    ``attachment_nodes``); each is assigned exactly once to ``proximal``,
    ``transition`` or ``distal``. ``weights`` are ``w(X_1)`` of every upper
    node (0 proximal, 1 distal). ``origin_proximal`` / ``origin_distal`` are the
    shoe-frame attachment origins ``X_O,p`` / ``X_O,d``.
    """

    nodes: FloatArray
    upper_nodes: np.ndarray
    contact_nodes: np.ndarray
    transition: TransitionSpec
    origin_proximal: FloatArray
    origin_distal: FloatArray
    region: np.ndarray  # per upper node: 0 proximal, 1 transition, 2 distal
    weights: FloatArray

    @classmethod
    def from_mesh(cls, mesh: ReferenceMesh, upper_nodes: npt.ArrayLike, transition: TransitionSpec,
                  origin_proximal: Sequence[float], origin_distal: Sequence[float]) -> AttachmentPartition:
        """Partition ``upper_nodes`` of ``mesh`` and check the coverage rules.

        Checks: every upper node is a mesh boundary node; no upper node is a
        ground-contact node; the regions are disjoint and cover the upper set
        exactly once; the proximal and distal regions are non-empty; the
        upper set is the mesh's ``attachment_nodes`` when that set is given.
        """
        up = np.asarray(upper_nodes, dtype=np.int64)
        if up.ndim != 1 or up.size == 0 or np.unique(up).size != up.size:
            raise InterfaceValidationError("upper_nodes must be a non-empty set of distinct node indices")
        if up.min() < 0 or up.max() >= mesh.n_nodes:
            raise InterfaceValidationError("upper_nodes reference nodes outside the mesh")
        up = np.sort(up)
        not_boundary = np.setdiff1d(up, boundary_nodes(mesh.triangles))
        if not_boundary.size:
            raise InterfaceValidationError(f"upper nodes {not_boundary.tolist()} are not on the mesh boundary")
        shared = np.intersect1d(up, mesh.contact_nodes)
        if shared.size:
            raise InterfaceValidationError(
                f"nodes {shared.tolist()} are both upper-attachment and ground-contact nodes")
        if mesh.attachment_nodes.size and not np.array_equal(np.sort(mesh.attachment_nodes), up):
            raise InterfaceValidationError(
                "upper_nodes must equal the mesh attachment_nodes (the complete upper-facing boundary)")
        s = mesh.nodes[up, 0]
        region = np.where(s <= transition.s_start_m, 0, np.where(s >= transition.s_end_m, 2, 1))
        if not np.any(region == 0) or not np.any(region == 2):
            raise InterfaceValidationError("both rigid regions (proximal and distal) must contain upper nodes")
        w, _, _ = transition.weight_and_derivatives(s)
        return cls(mesh.nodes, up, mesh.contact_nodes, transition, np.asarray(origin_proximal, dtype=float),
                   np.asarray(origin_distal, dtype=float), region, w)

    def region_nodes(self, name: str) -> np.ndarray:
        return self.upper_nodes[self.region == REGIONS.index(name)]

    @property
    def reference_points(self) -> FloatArray:
        return self.nodes[self.upper_nodes]

    def coverage_check(self) -> dict[str, object]:
        """Each upper node in exactly one region; no overlap with ground-contact nodes."""
        sets = [set(self.region_nodes(r).tolist()) for r in REGIONS]
        union = set().union(*sets)
        return {
            "exactly_once": sum(len(x) for x in sets) == len(union) == self.upper_nodes.size,
            "covers_upper": union == set(self.upper_nodes.tolist()),
            "disjoint_from_contact": not union.intersection(self.contact_nodes.tolist()),
            "counts": {r: len(x) for r, x in zip(REGIONS, sets, strict=True)},
        }


@dataclasses.dataclass(frozen=True)
class PlanarRigidMotion:
    """Planar rigid motion of one attachment frame at one time (lab frame, SI).

    ``origin`` is ``X_O,k`` in ``S``; ``position``/``angle`` are ``r_k`` and
    ``phi_k``; rates and (optional) accelerations as in FE-09.
    """

    origin: FloatArray
    position: FloatArray
    angle: float
    velocity: FloatArray
    angular_velocity: float
    acceleration: FloatArray | None = None
    angular_acceleration: float | None = None

    def kinematics(self, X: npt.ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        return rigid_point_kinematics(X, self.origin, self.position, self.angle, self.velocity,
                                      self.angular_velocity, self.acceleration, self.angular_acceleration)


def rigid_displacement(X: npt.ArrayLike, motion: PlanarRigidMotion) -> tuple[FloatArray, FloatArray]:
    """``u_k(X) = r + R(phi)(X - X_O) - X`` (k, 2) and its constant gradient ``R - 1`` (2, 2)."""
    x, _, _ = motion.kinematics(X)
    return x - np.asarray(X, dtype=np.float64), rotation(motion.angle) - np.eye(2)


def blended_displacement(X: npt.ArrayLike, proximal: PlanarRigidMotion, distal: PlanarRigidMotion,
                         transition: TransitionSpec) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Blended displacement ``u`` (k, 2), gradient ``du_i/dX_j`` (k, 2, 2) and Hessian ``d2u_i/dX_j dX_l`` (k, 2, 2, 2).

    ``u = (1 - w) u_p + w u_d`` with ``w = w(X_1)``. Analytic derivatives
    (the rigid fields are affine in ``X``)::

        grad u = (1 - w) G_p + w G_d + (u_d - u_p) (x) w' e_1
        hess u = (G_d - G_p) (x) w' e_1 (sym) + (u_d - u_p) (x) w'' e_1 e_1
    """
    Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
    up, gp = rigid_displacement(Xa, proximal)
    ud, gd = rigid_displacement(Xa, distal)
    w, dw, d2w = transition.weight_and_derivatives(Xa[:, 0])
    u = (1.0 - w)[:, None] * up + w[:, None] * ud
    du = ud - up
    e1 = np.array([1.0, 0.0])
    grad = ((1.0 - w)[:, None, None] * gp + w[:, None, None] * gd
            + np.einsum("ki,j,k->kij", du, e1, dw))
    dg = gd - gp
    hess = (np.einsum("ij,l,k->kijl", dg, e1, dw) + np.einsum("il,j,k->kijl", dg, e1, dw)
            + np.einsum("ki,j,l,k->kijl", du, e1, e1, d2w))
    return u, grad, hess


def nodal_prescription(partition: AttachmentPartition, proximal: PlanarRigidMotion, distal: PlanarRigidMotion
                       ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
    """Prescribed lab position, velocity and (if both bodies give it) acceleration of every upper node."""
    X = partition.reference_points
    xp, vp, ap = proximal.kinematics(X)
    xd, vd, ad = distal.kinematics(X)
    w = partition.weights[:, None]
    a = None if ap is None or ad is None else (1.0 - w) * ap + w * ad
    return (1.0 - w) * xp + w * xd, (1.0 - w) * vp + w * vd, a


def constraint_map(partition: AttachmentPartition, proximal: PlanarRigidMotion, distal: PlanarRigidMotion
                   ) -> FloatArray:
    """Kinematic constraint map ``G`` (2 n_upper, 6): ``vec(v_nodes) = G [v_p, omega_p, v_d, omega_d]``.

    ``v_k`` is the velocity of the current attachment origin ``r_k``. The
    Phase 3 generalized reactions are ``G^T vec(f)`` (virtual work).
    """
    X = partition.reference_points
    n = X.shape[0]
    g = np.zeros((n, 2, 6))
    for k, (mot, c) in enumerate(((proximal, 1.0 - partition.weights), (distal, partition.weights))):
        rel = (X - mot.origin) @ rotation(mot.angle).T  # x_jk - r_k
        g[:, 0, 3 * k] = c
        g[:, 1, 3 * k + 1] = c
        g[:, 0, 3 * k + 2] = -c * rel[:, 1]
        g[:, 1, 3 * k + 2] = c * rel[:, 0]
    return g.reshape(2 * n, 6)


def generalized_reactions(partition: AttachmentPartition, proximal: PlanarRigidMotion, distal: PlanarRigidMotion,
                          nodal_forces: npt.ArrayLike) -> dict[str, object]:
    """Transfer upper-node constraint forces (foot-on-shoe, (n_upper, 2) N) to both bodies.

    Returns, per body, the force ``F_k`` and moment ``M_k`` about its current
    origin ``r_k`` acting on the shoe (``Q_k = G_k^T f``; the reactions on the
    foot are their negatives), plus the balance residuals against the nodal
    totals: force ``sum f``, moment about the lab origin ``sum x x f``.
    """
    f = np.asarray(nodal_forces, dtype=np.float64)
    n = partition.upper_nodes.size
    if f.shape != (n, 2):
        raise InterfaceValidationError(f"nodal_forces must have shape ({n}, 2)")
    q = constraint_map(partition, proximal, distal).T @ f.reshape(-1)
    x, _, _ = nodal_prescription(partition, proximal, distal)
    total_f = f.sum(axis=0)
    total_m = float(np.sum(x[:, 0] * f[:, 1] - x[:, 1] * f[:, 0]))
    out: dict[str, object] = {}
    m_origin = 0.0
    for k, (name, mot) in enumerate((("proximal", proximal), ("distal", distal))):
        fk, mk = q[3 * k:3 * k + 2], float(q[3 * k + 2])
        out[name] = {"force_N": fk, "moment_about_origin_N_m": mk, "origin_m": np.asarray(mot.position, float)}
        r = np.asarray(mot.position, float)
        m_origin += mk + r[0] * fk[1] - r[1] * fk[0]
    out["force_balance_residual_N"] = float(np.linalg.norm(q[0:2] + q[3:5] - total_f))
    out["moment_balance_residual_N_m"] = abs(m_origin - total_m)
    out["total_force_N"] = total_f
    out["total_moment_about_lab_origin_N_m"] = total_m
    return out


@dataclasses.dataclass(frozen=True)
class TwoRegionAttachmentMotion:
    """Proposed minimum extension of the FE-09 input: two attachment motions on one grid.

    ``proximal`` and ``distal`` are FE-09 :class:`~.shoe_interface.AttachmentMotion`
    histories of the planar attachment frames (after the approved 3D-to-2D
    reduction, D12 gate) on the same time grid. The backend would prescribe
    :func:`nodal_prescription` on the upper nodes and return the per-body
    reactions of :func:`generalized_reactions`; the ground contact is unchanged.
    Not consumed by any backend yet.
    """

    proximal: AttachmentMotion
    distal: AttachmentMotion
    partition: AttachmentPartition

    def __post_init__(self) -> None:
        if not np.array_equal(self.proximal.time, self.distal.time):
            raise InterfaceValidationError("proximal and distal motions must share one time grid")
        if self.proximal.has_acceleration != self.distal.has_acceleration:
            raise InterfaceValidationError("both motions must supply accelerations, or neither")

    def motions(self, i: int) -> tuple[PlanarRigidMotion, PlanarRigidMotion]:
        out = []
        for m, o in ((self.proximal, self.partition.origin_proximal), (self.distal, self.partition.origin_distal)):
            a = None if m.acceleration is None else m.acceleration[i]
            aa = None if m.angular_acceleration is None else float(m.angular_acceleration[i])
            out.append(PlanarRigidMotion(o, m.position[i], float(m.angle[i]), m.velocity[i],
                                         float(m.angular_velocity[i]), a, aa))
        return out[0], out[1]

    def nodal_motion(self, i: int) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        return nodal_prescription(self.partition, *self.motions(i))
