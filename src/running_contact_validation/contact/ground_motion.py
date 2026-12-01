"""Moving-belt ground kinematics: laboratory and belt frames (pure NumPy, FE-06).

Kinematic layer between the shoe and a flat rigid ground surface that may
translate in the laboratory frame (treadmill belt). It supplies the
ground-relative contact-point velocity required by a future tangential
friction module and keeps it separate from the normal gap used by the FE-05
normal-contact solvers (``docs/scientific_specification.md`` Sections 6,
15.4, 18.2, 25.3, 25.4 FE-06). The frame, sign and power conventions below
were approved in the PR #24 review and are recorded in Section 27. **No
friction law is selected or implemented here** (Section 25.6 item 1 remains
open).

Frames
------
* **Laboratory frame** ``L``: the inertial world frame of Section 3 (``x``
  forward, ``y`` upward, counterclockwise positive). For treadmill trials it
  is fixed to the treadmill housing (and force plate). All inputs and outputs
  of this module are laboratory-frame quantities unless stated otherwise.
* **Ground (belt) frame** ``G``: the frame translating with the ground
  surface material, velocity ``v_g`` relative to ``L`` (constant, so ``G`` is
  inertial too). Overground running is the case ``v_g = 0`` (``G = L``).
* **Boosted frame** ``W``: any frame translating with constant velocity ``w``
  relative to ``L`` whose origin coincides with that of ``L`` at ``t = 0``::

      x_W = x_L - w t,     v_W = v_L - w,     v_g,W = v_g - w.

  :meth:`GroundMotion.boosted` re-expresses the ground in ``W``; choosing
  ``w = v_g`` gives the belt frame, in which the ground is stationary.

Ground surface
--------------
A rigid flat surface with unit normal ``n`` (from the ground into the
admissible half-space; ``(0, 1)`` for level ground), unit tangent
``t = (n_y, -n_x)`` (forward ``+x`` for level ground, as
:attr:`RigidPlane.tangent`), and a reference point that moves with the
surface material::

    p(t) = p_0 + v_g t                     [m]  (lab frame)

The ground translates rigidly; it does not rotate. For a treadmill belt the
surface velocity is tangential, ``v_g . n = 0``. :meth:`GroundMotion.treadmill`
defines the sign convention: a runner who faces ``+t`` (forward) runs on a
belt whose upper surface moves **backward**::

    v_g = -V_belt t,     V_belt >= 0 the belt surface speed [m/s].

A general constant ``v_g`` (with a normal component) is accepted only so that
the set of descriptions is closed under Galilean boosts; the FE normal-contact
solvers are given a stationary snapshot :meth:`GroundMotion.plane_at`.

Contact-point kinematics
------------------------
For a shoe material point at lab position ``x`` with lab velocity ``v``
(in the total-Lagrangian FE model with a lab-fixed reference mesh,
``x = X + u`` and ``v = u_dot``)::

    g_n     = (x - p(t)) . n               normal gap [m] (> 0 separated)
    v_rel   = v - v_g                      ground-relative velocity [m/s]
    g_n_dot = v_rel . n                    normal gap rate [m/s] (> 0 opening)
    v_slip  = v_rel . t                    tangential slip rate [m/s]
    s       = (x - p(t)) . t               belt-material tangential coordinate [m]

``v_rel`` is the velocity of the shoe point measured in the belt frame, so it
is invariant under every Galilean boost (``v - w - (v_g - w) = v - v_g``), and
``d/dt [(x - p(t)) . t] = v_slip``. The normal gap does not depend on the belt
displacement along ``t`` because ``t . n = 0``: a pure tangential (horizontal
for level ground) translation of the belt leaves the normal contact geometry,
and hence the frictionless normal response, unchanged. A shoe point that
sticks to the belt has ``v_slip = 0``, i.e. it moves with **lab** velocity
``v_g``; zero lab velocity means sticking only on stationary ground (Section 6).

Forces, power and work
----------------------
Contact forces and tractions are ground-on-shoe, expressed in lab-frame
components; they are the same in every Galilean frame (frame-invariant), and
the normal/tangential split is ``F = F_n n + F_t t``. Power is frame dependent.
The lab-frame power of the contact force on the shoe splits exactly as::

    P_lab    = F . v                       power into the shoe (lab frame) [W]
    P_rel    = F . v_rel = F_n g_n_dot + F_t v_slip
                                           power in the belt frame [W]
    P_ground = F . v_g                     power delivered by the moving ground
                                           (treadmill drive) [W]
    P_lab    = P_rel + P_ground

For tangential belt motion ``P_ground = F_t (v_g . t)``, so frictionless
(purely normal) contact exchanges **no** work with the belt. A future
friction law dissipates ``D_c = -F_t v_slip >= 0`` (to be shown by that
module). Work is the time integral of power in one stated frame; lab-frame
and belt-frame work differ by the treadmill drive work ``int P_ground dt``.

Limitations: rigid, flat, non-rotating ground with constant velocity (a
time-varying belt speed would make the belt frame non-inertial and is not
represented); no out-of-plane belt motion; this module evaluates kinematics
only and does not prescribe how the shoe reference configuration moves with
the foot (FE-09).

Units: m, s, m/s, N, W.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from running_contact_validation.contact.normal_penalty import RigidPlane

__all__ = [
    "ContactKinematics",
    "ContactPower",
    "GroundMotion",
    "contact_kinematics",
    "contact_power",
    "to_frame",
]

FloatArray = npt.NDArray[np.float64]


def _vec2(value, name: str) -> tuple[float, float]:
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (2,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 2-vector")
    return (float(a[0]), float(a[1]))


def _time(t) -> float:
    t = float(t)
    if not math.isfinite(t):
        raise ValueError(f"time must be finite; got {t}")
    return t


def _keep_unit(
    raw: tuple[float, float], normalized: tuple[float, float]
) -> tuple[float, float]:
    """Keep ``raw`` bit-for-bit if it is already a unit vector to round-off.

    Dividing an already normalized vector by its ``hypot`` again is not
    idempotent in floating point (the last bit can change, platform
    dependent). Keeping such a normal unchanged makes
    ``GroundMotion.stationary(plane).plane_at(t) == plane`` exact.
    """
    if abs(math.hypot(*raw) - 1.0) <= 4.0 * np.finfo(np.float64).eps:
        return raw
    return normalized


def _plane(point: tuple[float, float], normal: tuple[float, float]) -> RigidPlane:
    """RigidPlane with exactly the given (already unit) normal."""
    plane = RigidPlane(point, normal)  # validates
    object.__setattr__(plane, "normal", _keep_unit(normal, plane.normal))
    return plane


@dataclass(frozen=True)
class GroundMotion:
    """Flat rigid ground translating with constant lab velocity ``velocity``.

    Attributes
    ----------
    point:
        Reference point ``p_0`` [m] of the surface at ``t = 0`` (lab frame).
    normal:
        Unit normal ``n`` from the ground into the admissible half-space
        (normalized on construction).
    velocity:
        Surface (material) velocity ``v_g`` [m/s] in the lab frame.
    """

    point: tuple[float, float] = (0.0, 0.0)
    normal: tuple[float, float] = (0.0, 1.0)
    velocity: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        # RigidPlane validates point/normal and normalizes the normal.
        raw = _vec2(self.normal, "normal")
        plane = RigidPlane(_vec2(self.point, "point"), raw)
        object.__setattr__(self, "point", plane.point)
        object.__setattr__(self, "normal", _keep_unit(raw, plane.normal))
        object.__setattr__(self, "velocity", _vec2(self.velocity, "velocity"))

    # ------------------------------------------------------------ factories

    @classmethod
    def stationary(cls, plane: RigidPlane | None = None) -> GroundMotion:
        """Stationary (overground) ground, ``v_g = 0``."""
        plane = plane or RigidPlane()
        return cls(plane.point, plane.normal, (0.0, 0.0))

    @classmethod
    def treadmill(
        cls, belt_speed: float, plane: RigidPlane | None = None
    ) -> GroundMotion:
        """Treadmill belt with surface speed ``belt_speed >= 0`` [m/s].

        The belt surface moves backward: ``v_g = -belt_speed * t`` with
        ``t = (n_y, -n_x)`` the forward tangent (``(1, 0)`` for level
        ground). ``belt_speed = 0`` is the stationary-ground limit.
        """
        V = float(belt_speed)
        if not (math.isfinite(V) and V >= 0.0):
            raise ValueError(f"belt_speed must be finite and >= 0 m/s; got {V}")
        plane = plane or RigidPlane()
        tx, ty = plane.tangent
        return cls(plane.point, plane.normal, (-V * tx + 0.0, -V * ty + 0.0))

    # ----------------------------------------------------------- properties

    @property
    def tangent(self) -> tuple[float, float]:
        """Unit tangent ``(n_y, -n_x)`` (forward ``+x`` for level ground)."""
        return (self.normal[1], -self.normal[0])

    @property
    def normal_velocity(self) -> float:
        """``v_g . n`` [m/s]; zero for a treadmill belt or stationary ground."""
        return self.velocity[0] * self.normal[0] + self.velocity[1] * self.normal[1]

    @property
    def tangential_velocity(self) -> float:
        """``v_g . t`` [m/s]; ``-V_belt`` for :meth:`treadmill`."""
        return self.velocity[0] * self.tangent[0] + self.velocity[1] * self.tangent[1]

    @property
    def is_stationary(self) -> bool:
        return self.velocity == (0.0, 0.0)

    @property
    def is_tangential(self) -> bool:
        """True if the surface moves within its own plane (``v_g . n == 0``)."""
        return self.normal_velocity == 0.0

    # ------------------------------------------------------------ kinematics

    def surface_point(self, t: float) -> tuple[float, float]:
        """``p(t) = p_0 + v_g t`` [m] (lab frame)."""
        t = _time(t)
        return (
            self.point[0] + self.velocity[0] * t,
            self.point[1] + self.velocity[1] * t,
        )

    def plane_at(self, t: float) -> RigidPlane:
        """Stationary snapshot of the surface at time ``t`` for normal contact.

        The normal-contact solvers of FE-05 use only this geometric snapshot;
        the surface velocity enters only the relative-velocity kinematics.
        """
        return _plane(self.surface_point(t), self.normal)

    def gap(self, x: npt.ArrayLike, t: float) -> FloatArray:
        """Normal gap ``g_n = (x - p(t)) . n`` [m] for lab positions ``x`` (..., 2)."""
        return self.plane_at(t).gap(x)

    def boosted(self, w: npt.ArrayLike) -> GroundMotion:
        """The same ground observed in frame ``W`` moving with velocity ``w`` [m/s].

        ``W`` coincides with the lab frame at ``t = 0``, so ``p_0`` is
        unchanged and ``v_g,W = v_g - w``. ``boosted(velocity)`` is the belt
        frame, where the ground is stationary.
        """
        wx, wy = _vec2(w, "frame velocity w")
        return GroundMotion(
            self.point, self.normal, (self.velocity[0] - wx, self.velocity[1] - wy)
        )


def to_frame(
    x: npt.ArrayLike, v: npt.ArrayLike, t: float, w: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Galilean transform of lab positions/velocities (..., 2) to frame ``W``.

    ``x_W = x - w t``, ``v_W = v - w`` (``W`` coincides with the lab frame at
    ``t = 0``). Forces and tractions are unchanged by the transform.
    """
    t = _time(t)
    w = np.asarray(_vec2(w, "frame velocity w"))
    xa, va = _points(x), _points(v)
    return xa - w * t, va - w


def _points(a: npt.ArrayLike) -> FloatArray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] != 2:
        raise ValueError("positions/velocities must have trailing dimension 2")
    return arr


@dataclass(frozen=True)
class ContactKinematics:
    """Ground-relative kinematics of shoe contact points (lab-frame components).

    All arrays share the leading shape of the input points. This is the
    interface offered to a future tangential friction module.
    """

    time: float  # [s]
    gap: FloatArray  # g_n [m]; > 0 separated
    gap_rate: FloatArray  # g_n_dot = v_rel . n [m/s]; > 0 opening
    slip_rate: FloatArray  # v_slip = v_rel . t [m/s]
    relative_velocity: FloatArray  # v_rel = v - v_g (..., 2) [m/s]
    belt_coordinate: FloatArray  # s = (x - p(t)) . t [m], belt-material coordinate
    normal: tuple[float, float]  # n
    tangent: tuple[float, float]  # t
    surface_velocity: tuple[float, float]  # v_g [m/s] (lab frame)

    @property
    def slip_velocity(self) -> FloatArray:
        """Tangential slip velocity vector ``v_slip t`` (..., 2) [m/s]."""
        return self.slip_rate[..., None] * np.asarray(self.tangent)


def contact_kinematics(
    ground: GroundMotion, x: npt.ArrayLike, v: npt.ArrayLike, t: float
) -> ContactKinematics:
    """Gap, gap rate, slip rate and belt coordinate of points at lab ``x``, ``v``."""
    t = _time(t)
    xa, va = _points(x), _points(v)
    if xa.shape != va.shape:
        raise ValueError(
            f"positions {xa.shape} and velocities {va.shape} must match in shape"
        )
    n, tg = np.asarray(ground.normal), np.asarray(ground.tangent)
    rel_x = xa - np.asarray(ground.surface_point(t))
    v_rel = va - np.asarray(ground.velocity)
    return ContactKinematics(
        time=t,
        gap=ground.gap(xa, t),  # same arithmetic as RigidPlane.gap (FE-05)
        gap_rate=v_rel @ n,
        slip_rate=v_rel @ tg,
        relative_velocity=v_rel,
        belt_coordinate=rel_x @ tg,
        normal=ground.normal,
        tangent=ground.tangent,
        surface_velocity=ground.velocity,
    )


@dataclass(frozen=True)
class ContactPower:
    """Power of ground-on-shoe contact forces [W]; ``lab = relative + ground``."""

    lab: float  # sum F . v (lab frame)
    relative: float  # sum F . (v - v_g) (belt frame)
    ground: float  # sum F . v_g (delivered by the moving ground)
    normal: float  # sum F_n g_n_dot (normal part of `relative`)
    tangential: float  # sum F_t v_slip (tangential part of `relative`)


def contact_power(
    ground: GroundMotion, force: npt.ArrayLike, v: npt.ArrayLike
) -> ContactPower:
    """Power of point (e.g. nodal) ground-on-shoe forces ``force`` acting at velocities ``v``.

    ``force`` and ``v`` have shape (..., 2) in lab-frame components; the
    totals are summed over all points.
    """
    f, va = _points(force), _points(v)
    if f.shape != va.shape:
        raise ValueError(f"forces {f.shape} and velocities {va.shape} must match")
    vg = np.asarray(ground.velocity)
    n, tg = np.asarray(ground.normal), np.asarray(ground.tangent)
    v_rel = va - vg
    return ContactPower(
        lab=float(np.sum(f * va)),
        relative=float(np.sum(f * v_rel)),
        ground=float(np.sum(f @ vg)),
        normal=float(np.sum((f @ n) * (v_rel @ n))),
        tangential=float(np.sum((f @ tg) * (v_rel @ tg))),
    )
