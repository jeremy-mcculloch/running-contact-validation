"""Bilateral two-rigid-body foot kinematics and MTP status (BIO-06).

This module extracts, from the BIO-05 full-body kinematics, the kinematics of
the approved two-rigid-body anatomical foot on each side:

* **proximal foot** ``rearfoot_{r,l}`` = OpenSim ``calcn_{r,l}``: calcaneus,
  midfoot and metatarsals as **one** rigid body;
* **distal foot** ``toes_{r,l}`` = OpenSim ``toes_{r,l}``: the phalanges as one
  rigid body;
* the existing MTP pin joint ``mtp_{r,l}`` between them, with coordinate
  ``mtp_angle_{r,l}`` (project id ``theta.mtp_{r,l}``, model-to-project sign
  from ``data/models/stingel2026/name_mapping.json``).

**Two-rigid-body approximation.** The model has no independent metatarsal
articulation or deformation, and no metatarsal bodies or additional foot
degrees of freedom are introduced here. :func:`foot_topology` checks this on
the loaded model: ``toes`` is a leaf body attached to ``calcn`` by a single
pin, and nothing else articulates within either foot body.

Everything is evaluated from the actual 3D OpenSim transforms (oblique MTP
axis, oblique ankle axis, subtalar held at its approved value) and the global
pelvis composition of BIO-05; nothing is planarized. All outputs are in the
lab frame ``L`` (= OpenSim ground: ``x`` forward, ``y`` up, ``z`` to the
runner's right), in SI units.

**MTP status.** The MTP coordinate is either ``"estimated"`` (free in the
approved marker-based IK because the marker set has toe-segment markers;
then the BIO-04 fit supplies its angle and rate) or ``"unobserved"``, in
which case it was held at zero by IK as a numerical convention only
(``fixed_for_IK``, spec Section 37 P2). The status is an explicit input and
never defaulted. An unobserved MTP channel refuses to be consumed as a
physical prescribed trajectory (:meth:`MTPChannel.prescribed_trajectory`).
No GRF, moment, COP or force-derived event enters any function here.

The 3D-to-2D reduction of the attachment motion onto the 2D sole is **not**
selected (D12 approval gate). :func:`out_of_plane_report` quantifies the
out-of-plane motion and :func:`planar_projection_candidates` evaluates the
candidate reductions for the assessment in ``docs/bio06_foot_kinematics.md``;
neither is a production mapping.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from running_contact_validation.biomechanics.osim_kinematics import OsimKinematics
from running_contact_validation.biomechanics.scaling import NAME_MAPPING_PATH
from running_contact_validation.biomechanics.segment_kinematics import (
    LAB_FRAME,
    SegmentKinematicModel,
    SegmentKinematicState,
)

__all__ = [
    "FIXED_FOR_IK",
    "MTP_STATUSES",
    "SIDES",
    "BilateralFootKinematics",
    "FootBodyKinematics",
    "FootKinematics",
    "FootKinematicsError",
    "FootMapping",
    "FootTopology",
    "MTPChannel",
    "MTPObservability",
    "UnobservedMTPError",
    "approved_foot_mappings",
    "bilateral_foot_kinematics",
    "foot_topology",
    "mtp_observability",
    "mtp_status_from_ik_settings",
    "out_of_plane_report",
    "planar_projection_candidates",
]

SIDES: tuple[str, str] = ("r", "l")
#: MTP status values. ``"estimated"``: from marker-based IK with toe markers.
#: ``"unobserved"``: held at 0 by IK as a numerical convention (``fixed_for_IK``).
MTP_STATUSES = ("estimated", "unobserved")
FIXED_FOR_IK = "fixed_for_IK"
E_Z = np.array([0.0, 0.0, 1.0])


class FootKinematicsError(ValueError):
    """Invalid foot model, mapping or status."""


class UnobservedMTPError(FootKinematicsError):
    """An unobserved (fixed-for-IK) MTP trajectory was requested as a physical prescription."""


def _ro(a: Any) -> np.ndarray:
    arr = np.array(a, dtype=float)
    arr.setflags(write=False)
    return arr


def _cross_cols(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.cross(w.T, x).T


# ---------------------------------------------------------------------------
# Mapping and topology
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FootMapping:
    """Approved per-side names of the two foot bodies and the MTP joint."""

    side: str
    proximal_body: str  # calcn_s
    proximal_id: str  # rearfoot_s
    distal_body: str  # toes_s
    distal_id: str  # toes_s
    mtp_joint: str  # mtp_s
    mtp_coordinate: str  # mtp_angle_s
    mtp_id: str  # theta.mtp_s
    mtp_model_to_project_sign: int
    note: str = ("proximal foot = calcaneus + midfoot + metatarsals (one rigid body); "
                 "distal foot = phalanges (one rigid body); no independent metatarsal articulation")


def approved_foot_mappings(path: Any = NAME_MAPPING_PATH) -> dict[str, FootMapping]:
    """Per-side :class:`FootMapping` read from the approved ``name_mapping.json``."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    seg = {s["id"]: s["model_body"] for s in data["segments"]}
    coords = {c["id"]: c for c in data["coordinates"]}
    out = {}
    for s in SIDES:
        prox, dist, mtp = f"rearfoot_{s}", f"toes_{s}", f"theta.mtp_{s}"
        if seg.get(prox) != f"calcn_{s}" or seg.get(dist) != f"toes_{s}":
            raise FootKinematicsError(f"name mapping does not map {prox}->calcn_{s} and {dist}->toes_{s}")
        c = coords.get(mtp)
        if c is None or c["model_coordinate"] != f"mtp_angle_{s}":
            raise FootKinematicsError(f"name mapping does not map {mtp} -> mtp_angle_{s}")
        out[s] = FootMapping(s, f"calcn_{s}", prox, f"toes_{s}", dist, f"mtp_{s}", f"mtp_angle_{s}", mtp,
                             int(c["model_to_project_sign"]))
    return out


@dataclasses.dataclass(frozen=True)
class FootTopology:
    """Body-fixed geometry of one foot as found in the loaded model.

    ``mtp_axis_P`` is the unit MTP rotation axis in the proximal (calcn) body
    frame and ``mtp_center_P_m`` the joint centre (origin of the parent offset
    frame) in that frame; ``mtp_axis_D`` is the same axis in the distal (toes)
    frame. ``proximal_parent`` is the body carrying calcn (talus) and
    ``proximal_joint_coordinates`` the coordinates of that joint (subtalar).
    """

    mapping: FootMapping
    mtp_axis_P: np.ndarray
    mtp_center_P_m: np.ndarray
    mtp_axis_D: np.ndarray
    mtp_center_D_m: np.ndarray
    proximal_parent: str
    proximal_joint: str
    proximal_joint_coordinates: tuple[str, ...]
    mtp_axis_angle_from_lab_z_default_rad: float


def foot_topology(kin: OsimKinematics | SegmentKinematicModel,
                  mappings: Mapping[str, FootMapping] | None = None) -> dict[str, FootTopology]:
    """Inspect and check the foot topology of the loaded model on both sides.

    Checks: ``mtp_s`` is a PinJoint from ``calcn_s`` to ``toes_s``; ``toes_s``
    is a leaf; ``calcn_s`` carries no body other than ``toes_s`` (no metatarsal
    bodies); the MTP coordinate is the only coordinate of that joint.
    """
    if isinstance(kin, SegmentKinematicModel):
        kin = kin.kinematics
    maps = dict(mappings or approved_foot_mappings())
    joints = {jt.name: jt for jt in kin.joints}
    by_child = {jt.child.body: jt for jt in kin.joints}
    poses = kin.body_poses()
    out = {}
    for s, m in maps.items():
        jt = joints.get(m.mtp_joint)
        if jt is None or jt.kind != "PinJoint":
            raise FootKinematicsError(f"{m.mtp_joint} must be a PinJoint")
        if jt.parent.body != m.proximal_body or jt.child.body != m.distal_body:
            raise FootKinematicsError(f"{m.mtp_joint} must connect {m.proximal_body} -> {m.distal_body}")
        if jt.coordinates != (m.mtp_coordinate,):
            raise FootKinematicsError(f"{m.mtp_joint} must have the single coordinate {m.mtp_coordinate}")
        kids_p = sorted(j.child.body for j in kin.joints if j.parent.body == m.proximal_body)
        kids_d = [j.child.body for j in kin.joints if j.parent.body == m.distal_body]
        if kids_p != [m.distal_body] or kids_d:
            raise FootKinematicsError(
                f"two-rigid-body foot expected: {m.proximal_body} children {kids_p}, {m.distal_body} children "
                f"{kids_d} (no metatarsal bodies or further foot DOFs)")
        pj = by_child[m.proximal_body]
        axis_p = jt.parent.rotation @ E_Z  # PinJoint rotates about z of the parent offset frame
        axis_d = jt.child.rotation @ E_Z
        ang = math.acos(min(1.0, abs(float(poses[m.proximal_body][0] @ axis_p @ E_Z))))
        out[s] = FootTopology(m, _ro(axis_p), _ro(jt.parent.translation), _ro(axis_d),
                              _ro(jt.child.translation), pj.parent.body, pj.name, pj.coordinates, ang)
    return out


# ---------------------------------------------------------------------------
# MTP status
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MTPChannel:
    """MTP angle and rate on one side with their observability status.

    ``angle_rad``/``rate_rad_s`` are the model coordinate values (project sign
    applied in :attr:`project_angle_rad`). With ``status = "unobserved"`` the
    values are the IK numerical convention (``fixed_for_IK``, zero) and not a
    measured or physically assumed MTP trajectory.
    """

    side: str
    coordinate: str
    project_id: str
    angle_rad: float
    rate_rad_s: float
    status: Literal["estimated", "unobserved"]
    model_to_project_sign: int
    source: str

    @property
    def ik_convention(self) -> str | None:
        return FIXED_FOR_IK if self.status == "unobserved" else None

    @property
    def project_angle_rad(self) -> float:
        return self.model_to_project_sign * self.angle_rad

    @property
    def is_physical_trajectory(self) -> bool:
        return self.status == "estimated"

    def prescribed_trajectory(self) -> tuple[float, float]:
        """``(angle, rate)`` for use as a prescribed physical MTP motion.

        Raises :class:`UnobservedMTPError` when the MTP is unobserved: the
        fixed-for-IK zero must not be passed to the coupled simulation as a
        prescribed toe trajectory; there the MTP is a dynamic unknown (Phase 3).
        """
        if self.status != "estimated":
            raise UnobservedMTPError(
                f"{self.coordinate} is unobserved ({FIXED_FOR_IK}); its zero is an IK convention, not a "
                "prescribed physical trajectory. Treat it as a dynamic coordinate in the coupled solver.")
        return self.angle_rad, self.rate_rad_s


def mtp_status_from_ik_settings(settings: Any) -> dict[str, str]:
    """MTP status per side from BIO-03 ``IKSettings``: locked -> ``"unobserved"``, free -> ``"estimated"``."""
    out = {}
    for s in SIDES:
        c = f"mtp_angle_{s}"
        if c in settings.locked_coordinates:
            out[s] = "unobserved"
        elif c in settings.free_coordinates:
            out[s] = "estimated"
        else:
            raise FootKinematicsError(f"{c} is neither free nor locked in the IK settings")
    return out


@dataclasses.dataclass(frozen=True)
class MTPObservability:
    """Marker-based identifiability of one MTP coordinate.

    ``toe_markers`` are the mapped markers on the distal foot body (the only
    markers the MTP coordinate moves, since ``toes`` is a leaf). ``column_norm_m``
    is ``||dx/d mtp||`` over the mapped markers (m/rad); ``independence`` is
    the norm of the MTP column orthogonal to the span of the other free
    coordinates' columns divided by ``column_norm_m`` (1 = fully independent,
    0 = not identifiable). ``observable`` requires a toe marker and
    ``independence >= min_independence``.
    """

    side: str
    toe_markers: tuple[str, ...]
    column_norm_m: float
    independence: float
    observable: bool
    min_independence: float


def mtp_observability(kin: OsimKinematics, model_markers: Sequence[str], free_coordinates: Sequence[str],
                      q: Mapping[str, float] | None = None, min_independence: float = 0.1
                      ) -> dict[str, MTPObservability]:
    """Assess whether the mapped marker set makes each MTP coordinate observable.

    The threshold ``min_independence`` is a reporting threshold for this
    assessment, not an approved acceptance criterion. Only marker geometry is
    used (no force data).
    """
    markers = tuple(model_markers)
    unknown = sorted(set(markers) - set(kin.markers))
    if unknown:
        raise FootKinematicsError(f"unknown model markers {unknown}")
    coords = tuple(free_coordinates)
    if q is not None:
        q = {k: v for k, v in q.items() if k not in kin.couplers}
    out = {}
    for s in SIDES:
        c = f"mtp_angle_{s}"
        toes = tuple(m for m in markers if kin.markers[m][0] == f"toes_{s}")
        cols = coords if c in coords else coords + (c,)
        _, jac = kin.marker_jacobian(q, markers, cols)
        a = jac.reshape(-1, len(cols))
        k = cols.index(c)
        col = a[:, k]
        nrm = float(np.linalg.norm(col))
        indep = 0.0
        if nrm > 0.0:
            others = np.delete(a, k, axis=1)
            coef, *_ = np.linalg.lstsq(others, col, rcond=None)
            indep = float(np.linalg.norm(col - others @ coef) / nrm)
        out[s] = MTPObservability(s, toes, nrm, indep, bool(toes) and indep >= min_independence, min_independence)
    return out


# ---------------------------------------------------------------------------
# Foot kinematics (model-independent records)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FootBodyKinematics:
    """Pose, velocities and Jacobians of one rigid foot body in ``L``.

    ``J_omega`` and ``J_origin`` are ``(3, n_q)`` in the order of
    ``coordinates`` (the BIO-05 input coordinates), so ``omega = J_omega qdot``
    and ``v_origin = J_origin qdot``.
    """

    body: str
    project_id: str
    role: Literal["proximal", "distal"]
    coordinates: tuple[str, ...]
    R_LB: np.ndarray
    p_LB_m: np.ndarray
    omega_rad_s: np.ndarray
    v_origin_m_s: np.ndarray
    J_omega: np.ndarray
    J_origin: np.ndarray
    qdot: np.ndarray

    def point(self, x_B_m: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lab position, velocity and point Jacobian ``(3, n_q)`` of a body-fixed point."""
        r = self.R_LB @ np.asarray(x_B_m, dtype=float)
        jac = self.J_origin + _cross_cols(self.J_omega, r)
        return self.p_LB_m + r, jac @ self.qdot, jac


@dataclasses.dataclass(frozen=True)
class FootKinematics:
    """Two-rigid-body foot on one side: proximal (calcn) and distal (toes) bodies and the MTP."""

    side: str
    proximal: FootBodyKinematics
    distal: FootBodyKinematics
    mtp: MTPChannel
    topology: FootTopology

    @property
    def relative_rotation(self) -> np.ndarray:
        """``R_PD = R_LP^T R_LD``: distal orientation in the proximal frame."""
        return self.proximal.R_LB.T @ self.distal.R_LB

    @property
    def relative_angular_velocity_P(self) -> np.ndarray:
        """``R_LP^T (omega_D - omega_P)`` in the proximal frame (rad/s)."""
        return self.proximal.R_LB.T @ (self.distal.omega_rad_s - self.proximal.omega_rad_s)

    @property
    def mtp_axis_L(self) -> np.ndarray:
        """Unit MTP axis in ``L`` (oblique; not planarized)."""
        return self.proximal.R_LB @ self.topology.mtp_axis_P

    @property
    def mtp_center_L_m(self) -> np.ndarray:
        return self.proximal.point(self.topology.mtp_center_P_m)[0]


@dataclasses.dataclass(frozen=True)
class BilateralFootKinematics:
    sides: Mapping[str, FootKinematics]
    frame: str = LAB_FRAME

    def __getitem__(self, side: str) -> FootKinematics:
        return self.sides[side]


def _body(state: SegmentKinematicState, body: str, pid: str, role: Literal["proximal", "distal"]
          ) -> FootBodyKinematics:
    i = state.index(body)
    return FootBodyKinematics(body, pid, role, state.coordinates, state.R_LB[i], state.p_LB_m[i],
                              state.omega_rad_s[i], state.J_origin[i] @ state.qdot, state.J_omega[i],
                              state.J_origin[i], state.qdot)


def bilateral_foot_kinematics(state: SegmentKinematicState, topology: Mapping[str, FootTopology],
                              mtp_status: Mapping[str, str], mtp_source: str = "") -> BilateralFootKinematics:
    """Bilateral foot kinematics from a BIO-05 :class:`SegmentKinematicState`.

    ``mtp_status`` must give ``"estimated"`` or ``"unobserved"`` for both sides
    (no default). Consistency is enforced: an unobserved MTP must be a fixed
    coordinate or have zero angle and rate; an estimated MTP must be an input
    coordinate.
    """
    missing = sorted(set(SIDES) - set(mtp_status))
    if missing:
        raise FootKinematicsError(f"mtp_status must be declared for sides {missing} (no default)")
    sides = {}
    for s in SIDES:
        top = topology[s]
        m = top.mapping
        status = mtp_status[s]
        if status not in MTP_STATUSES:
            raise FootKinematicsError(f"unknown MTP status {status!r}; expected one of {MTP_STATUSES}")
        c = m.mtp_coordinate
        angle = float(state.complete_coordinates[c])
        is_input = c in state.coordinates
        rate = float(state.qdot[state.coordinates.index(c)]) if is_input else 0.0
        if status == "estimated" and not is_input:
            raise FootKinematicsError(f"{c} is held fixed in the kinematic model but declared 'estimated'")
        if status == "unobserved" and (angle != 0.0 or rate != 0.0):
            raise FootKinematicsError(f"{c} is declared unobserved ({FIXED_FOR_IK}) but has non-zero angle/rate")
        src = mtp_source or ("marker-based IK (toe-segment markers) + BIO-04 fit" if status == "estimated"
                             else f"IK lock at 0 ({FIXED_FOR_IK}; spec Section 37 P2)")
        mtp = MTPChannel(s, c, m.mtp_id, angle, rate, status, m.mtp_model_to_project_sign, src)  # type: ignore[arg-type]
        sides[s] = FootKinematics(s, _body(state, m.proximal_body, m.proximal_id, "proximal"),
                                  _body(state, m.distal_body, m.distal_id, "distal"), mtp, top)
    return BilateralFootKinematics(sides)


# ---------------------------------------------------------------------------
# Out-of-plane assessment and candidate projections (D12 gate; not production)
# ---------------------------------------------------------------------------


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def out_of_plane_report(R: np.ndarray, p: np.ndarray, omega: np.ndarray, v: np.ndarray,
                        points_B_m: np.ndarray, reference: int = 0) -> dict[str, float]:
    """Out-of-plane motion of a rigid body over a sampled trajectory.

    ``R`` (n, 3, 3), ``p`` (n, 3), ``omega`` (n, 3), ``v`` (n, 3: origin
    velocity) and body-fixed ``points_B_m`` (k, 3). Rotations are measured
    relative to sample ``reference``: ``R_rel = R R_ref^T``. Reports the
    largest excursion of the points along ``z`` from their reference values,
    the largest out-of-plane tilt ``acos(e_z . R_rel e_z)``, and the largest
    out-of-plane angular velocity ``|(omega_x, omega_y)|`` and point velocity
    ``|v_z|``.
    """
    pts = np.einsum("nij,kj->nki", R, points_B_m) + p[:, None, :]
    dz = pts[:, :, 2] - pts[reference, :, 2]
    r_rel = np.einsum("nij,kj->nik", R, R[reference])
    tilt = np.arccos(np.clip(r_rel[:, 2, 2], -1.0, 1.0))
    vel = v[:, None, :] + np.cross(omega[:, None, :], pts - p[:, None, :])
    return {
        "max_abs_z_excursion_m": float(np.max(np.abs(dz))),
        "z_excursion_range_m": float(np.max(np.ptp(pts[:, :, 2], axis=0))),
        "max_tilt_rad": float(np.max(tilt)),
        "max_out_of_plane_omega_rad_s": float(np.max(np.linalg.norm(omega[:, :2], axis=1))),
        "max_abs_point_vz_m_s": float(np.max(np.abs(vel[:, :, 2]))),
    }


def planar_projection_candidates(R: np.ndarray, p: np.ndarray, points_B_m: np.ndarray,
                                 reference: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """Candidate planar reductions ``(angle(t), position(t))`` of a 3D rigid-body motion.

    For assessment only (D12 gate). Angles are relative to sample ``reference``;
    positions are of the first point in ``points_B_m``. Candidates:

    * ``"axis_projection"``: angle of the projection on ``x-y`` of the
      body-fixed direction that is lab ``x`` at the reference; position = ``x-y``
      projection of the point.
    * ``"euler_z_first"``: ``R_rel = Rz(phi) Rx(a) Ry(b)`` (intrinsic ``ZXY``);
      position as above.
    * ``"planar_procrustes"``: least-squares planar rigid motion of the
      projected points from the reference to the current sample; position is
      the fitted image of the reference projection of the first point.
    """
    from scipy.spatial.transform import Rotation

    pts = np.einsum("nij,kj->nki", R, points_B_m) + p[:, None, :]
    r_rel = np.einsum("nij,kj->nik", R, R[reference])
    e = r_rel[:, :, 0]
    a1 = np.unwrap(np.arctan2(e[:, 1], e[:, 0]))
    a2 = np.unwrap(Rotation.from_matrix(r_rel).as_euler("ZXY")[:, 0])
    xy = pts[:, :, :2]
    ref = xy[reference]
    cref = ref.mean(axis=0)
    a3 = np.zeros(len(R))
    pos3 = np.zeros((len(R), 2))
    for n in range(len(R)):
        cur = xy[n]
        cc = cur.mean(axis=0)
        h = (ref - cref).T @ (cur - cc)
        ang = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        a3[n] = ang
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        pos3[n] = cc + rot @ (ref[0] - cref)
    a3 = np.unwrap(a3)
    return {
        "axis_projection": {"angle_rad": a1, "position_m": xy[:, 0]},
        "euler_z_first": {"angle_rad": a2, "position_m": xy[:, 0]},
        "planar_procrustes": {"angle_rad": a3, "position_m": pos3},
    }


def projection_spread(candidates: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, float]:
    """Largest pairwise differences between candidate angles (rad) and positions (m)."""
    names = sorted(candidates)
    da, dp = 0.0, 0.0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            da = max(da, float(np.max(np.abs(_wrap(candidates[a]["angle_rad"] - candidates[b]["angle_rad"])))))
            dp = max(dp, float(np.max(np.linalg.norm(candidates[a]["position_m"] - candidates[b]["position_m"],
                                                     axis=1))))
    return {"max_angle_difference_rad": da, "max_position_difference_m": dp}
