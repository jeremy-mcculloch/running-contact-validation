"""Static foot-to-shoe registration: proposed transform fit with uncertainty (BIO-06).

**Status: PROPOSAL** (``docs/bio06_foot_kinematics.md`` §5). Nothing here is an
approved registration, and no numerical transform is stored anywhere: the
transforms must come from independent static anatomical and geometric
measurements, never from dynamic GRFs, moments, COP or force-derived events.

For each foot body ``k`` (``calcn``, ``toes``) the registration is the rigid
transform ``T_SB = (R, t)`` mapping body-frame coordinates to the shoe frame
``S``: ``y_S = R x_B + t``. Given ``n >= 3`` non-collinear landmarks with
model (body-frame) coordinates ``x_i`` and measured shoe-frame coordinates
``y_i`` (static calibration pose, e.g. digitized or marker-based), the fit is
the weighted least squares ``min sum_i w_i |R x_i + t - y_i|^2`` (closed form,
Horn/Kabsch with the determinant correction). With isotropic measurement
noise ``sigma`` (m) per landmark coordinate, the first-order covariance of the
six parameters (rotation vector of the small correction, then ``t``) is
``sigma^2 (J^T W J)^-1`` with ``J_i = [-[R x_i]_x, 1]``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

__all__ = ["RegistrationError", "RegistrationFit", "fit_rigid_registration"]

#: Name fragments that would mark a landmark source as force-derived (refused).
_PROHIBITED = ("grf", "force", "moment", "cop", "pressure", "event", "touchdown", "takeoff", "toe_off",
               "heel_strike", "dynamic")


class RegistrationError(ValueError):
    """Invalid registration input."""


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@dataclasses.dataclass(frozen=True)
class RegistrationFit:
    """Fitted ``T_SB`` with residuals and first-order uncertainty.

    ``covariance`` (6, 6) is for ``(delta_rotvec [rad], delta_t [m])``;
    ``rotation_sd_rad`` and ``translation_sd_m`` are its marginal standard
    deviations. ``residuals_m`` (n, 3) are ``R x_i + t - y_i``.
    """

    body: str
    R: np.ndarray
    t_m: np.ndarray
    residuals_m: np.ndarray
    rms_residual_m: float
    covariance: np.ndarray
    rotation_sd_rad: np.ndarray
    translation_sd_m: np.ndarray
    condition_number: float
    landmarks: tuple[str, ...]
    source: str
    status: str = "PROPOSED method; not an approved registration"

    def point_sd_m(self, x_B_m: Sequence[float]) -> np.ndarray:
        """Standard deviation (3,) of the registered shoe-frame position of a body point."""
        rx = self.R @ np.asarray(x_B_m, dtype=float)
        j = np.hstack([-_skew(rx), np.eye(3)])
        return np.sqrt(np.diag(j @ self.covariance @ j.T))


def fit_rigid_registration(body: str, landmarks: Sequence[str], x_body_m: npt.ArrayLike, y_shoe_m: npt.ArrayLike,
                           sigma_m: float, source: str, weights: npt.ArrayLike | None = None) -> RegistrationFit:
    """Fit ``y = R x + t`` to static landmarks and report residuals and uncertainty.

    ``source`` describes the static measurement (required); sources that look
    dynamic or force-derived are refused.
    """
    if not source.strip():
        raise RegistrationError("source of the static landmark measurement is required")
    low = source.lower()
    bad = [t for t in _PROHIBITED if t in low]
    if bad:
        raise RegistrationError(f"registration source mentions {bad}; only static anatomical/geometric "
                                "measurements may register the foot to the shoe")
    x = np.asarray(x_body_m, dtype=float)
    y = np.asarray(y_shoe_m, dtype=float)
    n = len(landmarks)
    if x.shape != (n, 3) or y.shape != (n, 3) or n < 3:
        raise RegistrationError("need n >= 3 landmarks with (n, 3) body and shoe coordinates")
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or not sigma_m > 0:
        raise RegistrationError("coordinates must be finite and sigma_m > 0")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w <= 0):
        raise RegistrationError("weights must be positive, one per landmark")
    xc = (w @ x) / w.sum()
    yc = (w @ y) / w.sum()
    h = (x - xc).T @ (w[:, None] * (y - yc))
    if np.linalg.matrix_rank(x - xc, tol=1e-9 * max(1.0, np.abs(x).max())) < 2:
        raise RegistrationError("landmarks are collinear; the rotation is not determined")
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = yc - rot @ xc
    res = x @ rot.T + t - y
    jac = np.zeros((3 * n, 6))
    for i in range(n):
        jac[3 * i:3 * i + 3, :3] = -_skew(rot @ x[i])
        jac[3 * i:3 * i + 3, 3:] = np.eye(3)
    ww = np.repeat(w, 3)
    info = jac.T @ (ww[:, None] * jac)
    cov = sigma_m**2 * np.linalg.inv(info)
    sd = np.sqrt(np.diag(cov))
    return RegistrationFit(body, rot, t, res, float(np.sqrt(np.mean(np.sum(res**2, axis=1)))), cov, sd[:3], sd[3:],
                           float(np.linalg.cond(info)), tuple(landmarks), source)
