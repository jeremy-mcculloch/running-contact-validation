"""Approved 3D-to-2D attachment projection: weighted planar Procrustes (BIO-06, D12).

**Approval:** the researcher approved option (c), "planar Procrustes
projection of the attachment-region landmarks", on PR #55 (comments
7611634013 and 7611635742; spec Section 40). The approval covers the
**method only**. Landmark coordinates and weights, the foot-to-shoe
transforms, the transition width and location, and the registration
protocol are not approved; they must come from independent static
registration measurements. This module therefore has **no default landmark
set**. A :class:`LandmarkSet` must be supplied with its justification and
provenance.

Mapping
-------
For one anatomical attachment body with landmarks ``i = 1..n``, define:

* ``x_B,i`` - the body-frame coordinates (m);
* ``A_i = (X_1, X_2)_i`` - the registered shoe-frame reference coordinates
  in the sagittal plane of ``S`` (``X_3,i`` is kept for the out-of-plane
  residual);
* ``w_i > 0`` - the weights, with ``W = sum w_i``.

At each sample the 3D OpenSim kinematics give the lab positions
``x_i = p + R_LB x_B,i``, and their sagittal projections are
``b_i = P x_i = (x_i,x, x_i,y)``. The planar rigid map ``A -> b`` that
minimizes ``sum_i w_i |R(theta)(A_i - A_bar) + c - b_i|^2`` is

    A_bar = sum w A / W,   b_bar = sum w b / W,   d_i = A_i - A_bar,
    C = sum w_i d_i . (b_i - b_bar),   S = sum w_i d_i x (b_i - b_bar),
    theta = atan2(S, C),   c = b_bar.

The planar attachment pose of FE-09 (origin ``X_O`` in ``S``) is then
``phi = theta`` and ``r = b_bar + R(theta)(X_O - A_bar)``. At the registered
reference (``b_i = A_i``) this gives ``phi = 0`` and ``r = X_O``.

Velocities and Jacobians come **from the same mapping** (analytic; ``omega_z``
of the 3D body is never substituted for ``phi_dot``). Because ``sum w d = 0``,

    theta_dot = sum_i w_i g_i . b_dot_i,   g_i = [C (k x d_i) - S d_i] / (C^2 + S^2),
    r_dot     = b_bar_dot + theta_dot k x R(theta)(X_O - A_bar),

with ``b_dot_i = P J_i qdot``, where ``J_i`` is the 3D point Jacobian. Hence
``J_phi = sum_i w_i g_i^T P J_i`` and ``J_r = sum_i (w_i/W) P J_i + (k x
R(theta)(X_O - A_bar)) J_phi``.

Per-sample residuals: the in-plane misfit ``e_i = R(theta) d_i + b_bar - b_i``
(weighted RMS and maximum) and the dropped out-of-plane components. The
latter are the landmark ``z`` deviation from ``X_3,i`` and the body's
``omega_x`` and ``omega_y``. Nothing here reads GRFs, moments, COP or events.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from running_contact_validation.biomechanics.foot_kinematics import FootBodyKinematics

__all__ = [
    "APPROVAL_D12",
    "LandmarkSet",
    "PlanarAttachmentPose",
    "ProjectionError",
    "attachment_motion",
    "landmark_set_from_registration",
    "project_attachment",
    "projection_sensitivity",
]

APPROVAL_D12 = ("D12 projection method: planar Procrustes of the attachment-region landmarks; researcher "
                "approval on PR #55, comments 7611634013 and 7611635742 (spec Section 40)")

#: Name fragments that mark a landmark-set source as dynamic or force-derived (refused).
_PROHIBITED = ("grf", "force", "moment", "cop", "pressure", "event", "touchdown", "takeoff", "toe_off",
               "heel_strike", "validation", "dynamic")
#: Relative threshold on ``sqrt(C^2 + S^2)`` below which the rotation is undetermined (flagged).
DEGENERACY_RTOL = 1e-9


class ProjectionError(ValueError):
    """Invalid landmark set or degenerate projection."""


def _perp(v: np.ndarray) -> np.ndarray:
    """``k x v`` for planar vectors (..., 2)."""
    return np.stack([-v[..., 1], v[..., 0]], -1)


def _rot(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclasses.dataclass(frozen=True)
class LandmarkSet:
    """Declared landmarks of one attachment body for the Procrustes projection.

    ``x_B_m`` (n, 3) are body-frame coordinates. ``reference_S_m`` (n, 3) are
    the registered shoe-frame coordinates ``(X_1, X_2, X_3)``. ``weights`` (n,)
    are positive. ``justification`` gives the anatomical reason for the
    landmarks and weights, and ``provenance`` the measurement they come from.
    Both are required, and neither has a default.
    """

    body: str
    names: tuple[str, ...]
    x_B_m: np.ndarray
    reference_S_m: np.ndarray
    weights: np.ndarray
    justification: str
    provenance: str

    def __post_init__(self) -> None:
        n = len(self.names)
        x = np.asarray(self.x_B_m, dtype=float)
        a = np.asarray(self.reference_S_m, dtype=float)
        w = np.asarray(self.weights, dtype=float)
        if n < 2 or len(set(self.names)) != n:
            raise ProjectionError("need at least two distinct named landmarks")
        if x.shape != (n, 3) or a.shape != (n, 3) or w.shape != (n,):
            raise ProjectionError("x_B_m and reference_S_m must be (n, 3) and weights (n,)")
        if not (np.isfinite(x).all() and np.isfinite(a).all() and np.isfinite(w).all()) or np.any(w <= 0):
            raise ProjectionError("coordinates must be finite and weights positive")
        d = a[:, :2] - (w @ a[:, :2]) / w.sum()
        if np.linalg.norm(d) <= 1e-9 * max(1.0, float(np.abs(a).max())):
            raise ProjectionError("reference landmarks coincide in the sagittal plane; rotation undetermined")
        for label, text in (("justification", self.justification), ("provenance", self.provenance)):
            if not text.strip():
                raise ProjectionError(f"landmark-set {label} is required (no default landmark set)")
        bad = [t for t in _PROHIBITED if t in self.provenance.lower()]
        if bad:
            raise ProjectionError(f"landmark-set provenance mentions {bad}: landmarks and weights come from "
                                  "independent static registration, never from dynamic or force data")
        for name, val in (("x_B_m", x), ("reference_S_m", a), ("weights", w)):
            val.setflags(write=False)
            object.__setattr__(self, name, val)

    def subset(self, keep: Sequence[int]) -> LandmarkSet:
        k = list(keep)
        return dataclasses.replace(self, names=tuple(self.names[i] for i in k), x_B_m=self.x_B_m[k],
                                   reference_S_m=self.reference_S_m[k], weights=self.weights[k])

    def with_weights(self, weights: npt.ArrayLike) -> LandmarkSet:
        return dataclasses.replace(self, weights=np.asarray(weights, dtype=float))


def landmark_set_from_registration(fit, names: Sequence[str], x_B_m: npt.ArrayLike, weights: npt.ArrayLike,
                                   justification: str) -> LandmarkSet:
    """Landmark set whose shoe-frame reference is ``R x_B + t`` of a registration fit.

    The fit is a :class:`~.foot_registration.RegistrationFit`, which is itself
    a proposed method and not approved.
    """
    x = np.asarray(x_B_m, dtype=float)
    return LandmarkSet(fit.body, tuple(names), x, x @ fit.R.T + fit.t_m, np.asarray(weights, dtype=float),
                       justification, f"registration fit: {fit.source}")


@dataclasses.dataclass(frozen=True)
class PlanarAttachmentPose:
    """Projected planar pose of one attachment frame at one sample (lab frame, SI).

    ``J_position`` (2, n_q) and ``J_angle`` (n_q,) are the analytic Jacobians
    of the Procrustes map, so ``velocity = J_position qdot`` and
    ``angular_velocity = J_angle qdot``.
    """

    body: str
    origin_S_m: np.ndarray
    position_m: np.ndarray
    angle_rad: float
    velocity_m_s: np.ndarray
    angular_velocity_rad_s: float
    J_position: np.ndarray
    J_angle: np.ndarray
    residuals_m: np.ndarray  # (n, 2) in-plane misfit R d + b_bar - b
    rms_residual_m: float  # weighted RMS
    max_residual_m: float
    out_of_plane_z_m: np.ndarray  # (n,) landmark z minus reference X_3
    out_of_plane_omega_rad_s: np.ndarray  # (omega_x, omega_y) of the 3D body
    conditioning: float  # sqrt(C^2 + S^2) / sum w |d|^2 (1 = no misfit; small = ill-determined)
    approval: str = APPROVAL_D12


def project_attachment(body: FootBodyKinematics, landmarks: LandmarkSet, origin_S_m: Sequence[float]
                       ) -> PlanarAttachmentPose:
    """Weighted planar Procrustes pose, rates and Jacobians of one attachment body."""
    if landmarks.body != body.body:
        raise ProjectionError(f"landmark set is for {landmarks.body!r}, not {body.body!r}")
    w = landmarks.weights
    wsum = float(w.sum())
    a = landmarks.reference_S_m[:, :2]
    a_bar = (w @ a) / wsum
    d = a - a_bar
    pts, jacs = [], []
    for xb in landmarks.x_B_m:
        x, _, jac = body.point(xb)
        pts.append(x)
        jacs.append(jac)
    x3 = np.array(pts)
    j3 = np.array(jacs)  # (n, 3, n_q)
    b = x3[:, :2]
    jb = j3[:, :2, :]  # P J_i
    b_bar = (w @ b) / wsum
    db = b - b_bar
    c = float(np.sum(w * np.einsum("ij,ij->i", d, db)))
    s = float(np.sum(w * (d[:, 0] * db[:, 1] - d[:, 1] * db[:, 0])))
    rho2 = c * c + s * s
    scale = float(np.sum(w * np.einsum("ij,ij->i", d, d)))
    if math.sqrt(rho2) <= DEGENERACY_RTOL * scale:
        raise ProjectionError("degenerate Procrustes problem: projected landmarks do not determine a rotation")
    theta = math.atan2(s, c)
    rot = _rot(theta)
    g = (c * _perp(d) - s * d) / rho2  # (n, 2)
    j_angle = np.einsum("i,ij,ijk->k", w, g, jb)
    lever = rot @ (np.asarray(origin_S_m, dtype=float) - a_bar)
    j_bbar = np.einsum("i,ijk->jk", w / wsum, jb)
    j_pos = j_bbar + np.outer(_perp(lever), j_angle)
    qd = body.qdot
    res = d @ rot.T + b_bar - b
    rn2 = np.einsum("ij,ij->i", res, res)
    return PlanarAttachmentPose(
        body.body, np.asarray(origin_S_m, dtype=float), b_bar + lever, theta, j_pos @ qd, float(j_angle @ qd),
        j_pos, j_angle, res, float(math.sqrt(np.sum(w * rn2) / wsum)), float(math.sqrt(rn2.max())),
        x3[:, 2] - landmarks.reference_S_m[:, 2], np.asarray(body.omega_rad_s[:2], dtype=float),
        math.sqrt(rho2) / scale)


def attachment_motion(times_s: npt.ArrayLike, poses: Sequence[PlanarAttachmentPose]):
    """FE-09 :class:`~running_contact_validation.dynamics.shoe_interface.AttachmentMotion` from projected poses.

    The angle is unwrapped. No accelerations are supplied, which the approved
    ``"sampled"`` policy permits.
    """
    from running_contact_validation.dynamics.shoe_interface import (
        MOTION_UNITS,
        AttachmentMotion,
    )

    units = {k: v for k, v in MOTION_UNITS.items() if "acceleration" not in k}
    ang = np.unwrap([p.angle_rad for p in poses])
    return AttachmentMotion(np.asarray(times_s, dtype=float), [p.position_m for p in poses], ang,
                            [p.velocity_m_s for p in poses], [p.angular_velocity_rad_s for p in poses], units)


def projection_sensitivity(body: FootBodyKinematics, landmarks: LandmarkSet, origin_S_m: Sequence[float],
                           weight_perturbation: float = 0.2) -> dict[str, object]:
    """Sensitivity of the projected pose to landmark selection and weighting at one sample.

    Reports the change in angle (rad) and position (m) for:
    - **leave-one-out**: each landmark removed in turn, when at least two
      remain and they determine a rotation;
    - **weight perturbation**: each weight scaled by ``1 + p`` and by
      ``1 - p``.
    Every change is relative to the full landmark set.
    """
    base = project_attachment(body, landmarks, origin_S_m)
    loo: dict[str, dict[str, float]] = {}
    n = len(landmarks.names)
    for i in range(n):
        if n - 1 < 2:
            break
        try:
            p = project_attachment(body, landmarks.subset([k for k in range(n) if k != i]), origin_S_m)
        except ProjectionError:
            continue
        loo[landmarks.names[i]] = {"angle_rad": abs(p.angle_rad - base.angle_rad),
                                   "position_m": float(np.linalg.norm(p.position_m - base.position_m))}
    wp: dict[str, dict[str, float]] = {}
    for i in range(n):
        worst_a, worst_p = 0.0, 0.0
        for f in (1.0 + weight_perturbation, 1.0 - weight_perturbation):
            w = landmarks.weights.copy()
            w[i] *= f
            p = project_attachment(body, landmarks.with_weights(w), origin_S_m)
            worst_a = max(worst_a, abs(p.angle_rad - base.angle_rad))
            worst_p = max(worst_p, float(np.linalg.norm(p.position_m - base.position_m)))
        wp[landmarks.names[i]] = {"angle_rad": worst_a, "position_m": worst_p}
    return {"base": base, "leave_one_out": loo, "weight_perturbation": wp,
            "weight_perturbation_fraction": weight_perturbation}
