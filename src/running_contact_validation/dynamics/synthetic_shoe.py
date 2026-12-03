"""Synthetic, explicitly illustrative shoe definition and attachment motion (FE-10 demo).

Pure NumPy. Builds a :class:`~running_contact_validation.dynamics.shoe_interface.ShoeDefinition`
and a prescribed :class:`~running_contact_validation.dynamics.shoe_interface.AttachmentMotion`
for the end-to-end demonstration and the FE-10 verification benchmarks.

**Every number in this module is ILLUSTRATIVE.** None is a measured or
identified property of a real shoe, and nothing is fitted to measured running
data (spec Section 1). The magnitudes were chosen to be of the same order as
the approximate values the researcher supplied for the FE-07 realistic rerun
(Section 28: foam ``E ~ 250 kPa``, ``nu ~ 0.1``; plate ``EI ~ 0.1 N m^2``,
``h ~ 1 mm``; shoe length ~0.3 m). The motion is a smooth analytic
heel-strike/roll-to-flat/lift-off history, not a recorded gait.

Geometry (shoe frame ``S``: ``X_1`` heel to toe, ``X_2`` outsole to upper)
-------------------------------------------------------------------------
A rectangular midsole ``[0, L] x [0, H]`` with a carbon-plate slot
``[x_a, x_b] x [y_0, y_0 + h]`` removed from the foam (Section 28). Two foam
regions are perfectly bonded on conforming cells: region ``1`` below the
plate bottom face ``y_0`` and region ``2`` above it (including the cells
beside the plate terminations). The candidate
contact nodes are the outsole nodes (``X_2 = 0``); the rigid attachment
nodes are the upper nodes (``X_2 = H``). The structured mesh places grid
lines on the slot faces, the plate terminations and the width-profile
stations, so the slot is matched node to node and the width-weighted mass is
integrated exactly.

Motion (lab frame)
------------------
With ``tau = (t - t_0)/T`` and the heel corner ``X_h = (0, 0)``::

    phi(tau)   = phi_0 (1 - tau)^3            for tau <= 1,  0 afterwards
    y_h(tau)   = g_0 - (g_0 + delta) sin(pi tau / 2),        tau in [0, 2]
    r_y        = y_h - [R(phi) (X_h - X_O)]_y,   r_x = x_0 + v_x (t - t_0)

so the rigidly placed heel corner touches down at speed
``(g_0 + delta) pi / (2 T)``, the shoe rolls to flat with a peak rigid
interpenetration ``delta`` of the outsole at ``tau = 1`` and is lifted off
again by ``tau = 2``. ``phi`` is C2 at ``tau = 1``. All rates and
accelerations are evaluated in closed form (nothing is differentiated
numerically).

Units: m, s, kg, Pa, Pa s, N, N m^2, kg/m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from running_contact_validation.contact.friction_candidates import FrictionLaw
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.contact.normal_penalty import NormalPenaltyParameters
from running_contact_validation.dynamics.shoe_interface import (
    MOTION_UNITS,
    AttachmentMotion,
    ContactConfiguration,
    PlateDefinition,
    ReferenceMesh,
    ShoeDefinition,
    rotation,
)
from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
from running_contact_validation.fe.hyperfoam import HyperfoamParameters
from running_contact_validation.fe.plate_section import PlateSection
from running_contact_validation.fe.viscosity import ViscosityParameters
from running_contact_validation.fe.width import PiecewiseLinearWidth

__all__ = [
    "LOWER",
    "UPPER",
    "SyntheticShoe",
    "heel_strike_motion",
    "illustrative_definition",
    "illustrative_foam",
    "illustrative_plate_section",
    "slot_mesh",
]

FloatArray = npt.NDArray[np.float64]

LOWER, UPPER = 1, 2  # foam-region tags


@dataclass(frozen=True)
class SyntheticShoe:
    """Illustrative geometry and base mesh density (refinement factor ``n = 1``).

    All lengths in metres. ``width_stations``/``width_values`` define the
    piecewise-linear midsole effective width ``b(X_1)``; the stations must
    lie on base-mesh grid lines.
    """

    L: float = 0.27  # midsole length
    H: float = 0.030  # midsole thickness
    y0: float = 0.012  # plate bottom-face height
    h: float = 0.001  # plate (slot) thickness
    plate_span: tuple[float, float] = (0.02, 0.25)
    nx: int = 27  # base cells along X_1 (10 mm)
    ny_below: int = 2  # base cell rows below the slot
    ny_above: int = 3  # base cell rows above the slot
    width_stations: tuple[float, ...] = (0.0, 0.09, 0.18, 0.27)
    width_values: tuple[float, ...] = (0.075, 0.065, 0.085, 0.090)
    with_plate: bool = True

    def __post_init__(self) -> None:
        dx = self.L / self.nx
        for x in (*self.plate_span, *self.width_stations):
            if abs(x / dx - round(x / dx)) > 1e-9:
                raise ValueError(
                    f"station {x} m is not on a base grid line (dx = {dx} m)"
                )
        if not (0.0 < self.y0 < self.y0 + self.h < self.H):
            raise ValueError("the plate slot must lie strictly inside the midsole")

    @property
    def yc(self) -> float:
        """Plate mid-line height [m]."""
        return self.y0 + 0.5 * self.h

    def width(self) -> PiecewiseLinearWidth:
        return PiecewiseLinearWidth(self.width_stations, self.width_values)

    def grid_lines(self, n: int = 1) -> tuple[FloatArray, FloatArray]:
        """Grid lines for refinement factor ``n`` (cells along X_1 and per layer scale with n)."""
        if n < 1:
            raise ValueError("refinement factor must be >= 1")
        xs = np.linspace(0.0, self.L, self.nx * n + 1)
        below = np.linspace(0.0, self.y0, self.ny_below * n + 1)
        if self.with_plate:
            above = np.linspace(self.y0 + self.h, self.H, self.ny_above * n + 1)
            ys = np.concatenate([below, above])
        else:
            above = np.linspace(self.y0, self.H, self.ny_above * n + 2)
            ys = np.concatenate([below, above[1:]])
        return xs, ys


def slot_mesh(shoe: SyntheticShoe, n: int = 1) -> ReferenceMesh:
    """Structured counterclockwise triangle mesh of the midsole with the plate slot removed."""
    xs, ys = shoe.grid_lines(n)
    nx, ny = xs.size, ys.size
    pts = np.array([[x, y] for y in ys for x in xs])
    xa, xb = shoe.plate_span
    tol = 1e-12
    cells, regions = [], []
    for j in range(ny - 1):
        for i in range(nx - 1):
            xm, ym = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
            in_slot = (
                shoe.with_plate
                and (xa - tol < xm < xb + tol)
                and (shoe.y0 < ym < shoe.y0 + shoe.h)
            )
            if in_slot:
                continue
            a, b = j * nx + i, j * nx + i + 1
            c, d = a + nx, b + nx
            # alternate the diagonal direction (avoids a preferred direction)
            if (i + j) % 2 == 0:
                tri = [[a, b, d], [a, d, c]]
            else:
                tri = [[a, b, c], [b, d, c]]
            reg = LOWER if ym < shoe.y0 else UPPER
            cells += tri
            regions += [reg, reg]
    cells_a = np.array(cells, dtype=np.int64)
    used = np.unique(cells_a)
    new = -np.ones(pts.shape[0], dtype=np.int64)
    new[used] = np.arange(used.size)
    X = pts[used]
    tri_new = new[cells_a]
    contact = np.flatnonzero(np.isclose(X[:, 1], 0.0, atol=tol))
    attach = np.flatnonzero(np.isclose(X[:, 1], shoe.H, atol=tol))
    return ReferenceMesh(
        nodes=X,
        triangles=tri_new,
        cell_regions=np.array(regions, dtype=np.int64),
        contact_nodes=contact,
        attachment_nodes=attach,
    )


def illustrative_foam(eta: float = 300.0, eta_ratio: float = 0.75) -> FoamRegionMap:
    """Two illustrative foam regions (ILLUSTRATIVE values, not identified properties).

    Small-strain ``E ~ 250 kPa``, ``nu ~ 0.1`` (``mu = E/(2(1 + nu))``,
    ``beta = nu/(1 - 2 nu)``) below the plate and a 20 % stiffer, lighter
    upper foam. ``eta`` [Pa s] is the lower-region viscosity (upper:
    ``eta_ratio * eta``); ``eta = 300 Pa s`` corresponds to a loss tangent of
    order 0.1 at ~10 Hz and is illustrative only.
    """
    E, nu = 250e3, 0.1
    mu, beta = E / (2.0 * (1.0 + nu)), nu / (1.0 - 2.0 * nu)
    return FoamRegionMap(
        {
            LOWER: FoamRegion(
                220.0,
                HyperfoamParameters(mu=mu, alpha=8.0, beta=beta),
                ViscosityParameters(eta),
                name="lower foam",
                source="illustrative (FE-10 demo)",
            ),
            UPPER: FoamRegion(
                180.0,
                HyperfoamParameters(mu=1.2 * mu, alpha=6.0, beta=beta),
                ViscosityParameters(eta_ratio * eta),
                name="upper foam",
                source="illustrative (FE-10 demo)",
            ),
        }
    )


def illustrative_plate_section() -> PlateSection:
    """Illustrative whole-plate properties: ``EI = 0.1 N m^2``, 1 mm x 80 mm carbon layer.

    ``EA = E_1 b_p h`` with ``E_1 = 60 GPa``, ``b_p = 0.08 m``, ``h = 1 mm``;
    ``mu = rho_p b_p h`` with ``rho_p = 1500 kg/m^3``. Whole-plate values,
    never multiplied by the foam width (Sections 16.3, 28).
    """
    b_p, h, E1, rho = 0.08, 1e-3, 60e9, 1500.0
    return PlateSection(
        EA=E1 * b_p * h,
        EI=0.1,
        mu=rho * b_p * h,
        source="illustrative (FE-10 demo)",
    )


def illustrative_definition(
    shoe: SyntheticShoe | None = None,
    n: int = 1,
    *,
    ground: GroundMotion | None = None,
    eta: float = 300.0,
    contact_method: str = "exact",
    penalty: NormalPenaltyParameters | None = None,
    gravity: tuple[float, float] = (0.0, -9.80665),
    attachment_origin: tuple[float, float] | None = None,
    friction: FrictionLaw | None = None,
) -> ShoeDefinition:
    """Complete illustrative :class:`ShoeDefinition` (synthetic geometry and materials).

    The explicit contact width ``b_c`` is set equal to the midsole width
    profile **by explicit choice for this demonstration** (Section 26 requires
    it to be stated, never silently defaulted). ``friction`` defaults to
    frictionless; any coefficient passed here is a synthetic benchmark value.
    """
    shoe = shoe or SyntheticShoe()
    width = shoe.width()
    plate = None
    if shoe.with_plate:
        xa, xb = shoe.plate_span
        plate = PlateDefinition(
            section=illustrative_plate_section(),
            midline=np.array([[xa, shoe.yc], [xb, shoe.yc]]),
            thickness=shoe.h,
        )
    origin = attachment_origin or (0.5 * shoe.L, shoe.H)
    return ShoeDefinition(
        mesh=slot_mesh(shoe, n),
        foam=illustrative_foam(eta),
        width=width,
        contact=ContactConfiguration(
            ground or GroundMotion.stationary(),
            shoe.width(),
            method=contact_method,
            penalty=penalty,
            friction=friction,
        ),
        plate=plate,
        attachment_origin=origin,
        gravity=gravity,
        source="illustrative synthetic shoe (FE-10 demo); not a measured shoe",
    )


def heel_strike_motion(
    shoe: SyntheticShoe | None = None,
    *,
    dt: float = 1e-4,
    T: float = 0.04,
    phi0: float = 0.12,
    gap0: float = 0.001,
    delta: float = 0.005,
    x0: float = 0.0,
    vx: float = 0.3,
    origin: tuple[float, float] | None = None,
    t_end: float | None = None,
    with_acceleration: bool = True,
) -> AttachmentMotion:
    """Analytic heel-strike / roll-to-flat / lift-off attachment motion (lab frame).

    See the module docstring for the formulas. ``dt`` is the grid spacing
    (solver steps equal grid intervals, policy ``"sampled"``); ``T`` the
    loading half-period [s]; ``phi0`` the touchdown angle [rad] (toe up);
    ``gap0`` the initial heel clearance [m]; ``delta`` the peak rigid outsole
    interpenetration at ``tau = 1`` [m]; ``vx`` a constant forward velocity
    [m/s]. ``t_end`` defaults to ``2 T`` (lift-off). Grids are uniform.
    """
    shoe = shoe or SyntheticShoe()
    origin_ = np.asarray(origin or (0.5 * shoe.L, shoe.H), dtype=np.float64)
    t_end = 2.0 * T if t_end is None else float(t_end)
    n_steps = round(t_end / dt)
    if n_steps < 1 or abs(n_steps * dt - t_end) > 1e-9 * t_end:
        raise ValueError("t_end must be an integer multiple of dt")
    t = np.linspace(0.0, t_end, n_steps + 1)
    tau = t / T
    # rotation (C2 at tau = 1)
    s = np.clip(1.0 - tau, 0.0, None)
    phi = phi0 * s**3
    dphi = -3.0 * phi0 * s**2 / T
    ddphi = 6.0 * phi0 * s / T**2
    # heel-corner height
    k = 0.5 * math.pi
    A = gap0 + delta
    yh = gap0 - A * np.sin(k * tau)
    dyh = -A * k / T * np.cos(k * tau)
    ddyh = A * (k / T) ** 2 * np.sin(k * tau)
    # rigid offset of the heel corner from the attachment origin
    d = np.array([0.0, 0.0]) - origin_
    Rd = np.einsum("nij,j->ni", rotation(phi), d)  # R(phi) d
    JRd = np.stack([-Rd[:, 1], Rd[:, 0]], -1)  # k x R d
    # y-components: [R d]_y, d/dt = phi_dot [k x R d]_y, d2/dt2 = phi_ddot [kxRd]_y - phi_dot^2 [R d]_y
    ry = yh - Rd[:, 1]
    dry = dyh - dphi * JRd[:, 1]
    ddry = ddyh - (ddphi * JRd[:, 1] - dphi**2 * Rd[:, 1])
    rx = x0 + vx * t
    pos = np.column_stack([rx, ry])
    vel = np.column_stack([np.full_like(t, vx), dry])
    acc = np.column_stack([np.zeros_like(t), ddry])
    units = dict(MOTION_UNITS)
    kw = {}
    if with_acceleration:
        kw = {"acceleration": acc, "angular_acceleration": ddphi}
    else:
        units.pop("acceleration", None)
        units.pop("angular_acceleration", None)
    return AttachmentMotion(
        time=t,
        position=pos,
        angle=phi,
        velocity=vel,
        angular_velocity=dphi,
        units=units,
        **kw,
    )
