"""Test-only mock shoe definitions and backends for the FE-09 interface tests.

Nothing here is imported from ``src/``. The mock backend is a **rigid** shoe
that follows the prescribed attachment motion exactly, with an independent
nodal Hunt–Crossley-like ground law (``f_n = k d (1 + c d_dot)``, ``d =
-g_n``, clamped at zero; a mock, not an approved contact law). Its mass
properties are supplied from closed-form integrals, not from the module under
test. All values are SYNTHETIC. Units: m, s, kg, N, J.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.dynamics.shoe_component import (
    PrescribedAttachment,
    ShoeStepResult,
)
from running_contact_validation.dynamics.shoe_interface import (
    ContactConfiguration,
    ReferenceMesh,
    ShoeDefinition,
)
from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
from running_contact_validation.fe.hyperfoam import HyperfoamParameters
from running_contact_validation.fe.viscosity import ViscosityParameters
from running_contact_validation.fe.width import ConstantWidth, LinearWidth

L_SHOE, H_SHOE = 0.28, 0.03  # [m]
RHO = (180.0, 240.0)  # two synthetic foam densities [kg/m^3]
B0, B1 = 0.07, 0.10  # linear width at heel / toe [m]


def rectangle_mesh(L=L_SHOE, H=H_SHOE, nx=14, ny=3, split=0.5) -> ReferenceMesh:
    """Structured CCW triangle mesh of [0, L] x [0, H]; region 1 for X < split L, 2 otherwise."""
    xs, ys = np.linspace(0.0, L, nx + 1), np.linspace(0.0, H, ny + 1)
    X = np.array([(x, y) for y in ys for x in xs])
    idx = np.arange(X.shape[0]).reshape(ny + 1, nx + 1)
    tris, regs = [], []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = idx[j, i], idx[j, i + 1], idx[j + 1, i + 1], idx[j + 1, i]
            reg = 1 if (i + 0.5) / nx < split else 2
            tris += [(a, b, c), (a, c, d)]
            regs += [reg, reg]
    return ReferenceMesh(
        nodes=X,
        triangles=np.array(tris),
        cell_regions=np.array(regs),
        contact_nodes=idx[0],
        attachment_nodes=idx[-1],
    )


def foam_regions(rho=RHO) -> FoamRegionMap:
    return FoamRegionMap(
        {
            1: FoamRegion(
                rho[0],
                HyperfoamParameters(3e5, 8.0, 0.1),
                ViscosityParameters(40.0),
                source="synthetic",
            ),
            2: FoamRegion(
                rho[1],
                HyperfoamParameters(4e5, 6.0, 0.2),
                ViscosityParameters(30.0),
                source="synthetic",
            ),
        }
    )


def definition(
    ground: GroundMotion | None = None, origin=(0.1, 0.03), linear_width=True, **kw
) -> ShoeDefinition:
    width = (
        LinearWidth(0.0, B0, L_SHOE, B1)
        if linear_width
        else ConstantWidth(B0, (0.0, L_SHOE))
    )
    return ShoeDefinition(
        mesh=rectangle_mesh(),
        foam=foam_regions(),
        width=width,
        contact=ContactConfiguration(
            ground or GroundMotion.stationary(), ConstantWidth(0.08, (0.0, L_SHOE))
        ),
        attachment_origin=origin,
        **kw,
    )


def analytic_mass(L=L_SHOE, H=H_SHOE, rho=RHO, b0=B0, b1=B1, split=0.5):
    """Closed-form mass, COM and polar inertia about the COM of the two-region block."""
    P = np.polynomial.Polynomial
    b = P([b0, (b1 - b0) / L])
    m = sx = sy = s2 = 0.0
    for r, (a, c) in zip(rho, ((0.0, split * L), (split * L, L)), strict=True):
        ib = b.integ()
        ibx = (b * P([0, 1])).integ()
        ibx2 = (b * P([0, 0, 1])).integ()
        Ib, Ibx, Ibx2 = ib(c) - ib(a), ibx(c) - ibx(a), ibx2(c) - ibx2(a)
        m += r * H * Ib
        sx += r * H * Ibx
        sy += r * H**2 / 2 * Ib
        s2 += r * (H * Ibx2 + H**3 / 3 * Ib)
    G = np.array([sx / m, sy / m])
    return m, G, s2 - m * float(G @ G)


def perp(v):
    v = np.asarray(v, dtype=float)
    return np.stack([-v[..., 1], v[..., 0]], -1)


def cross(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


@dataclass
class HuntCrossleyMock:
    """Mock nodal ground law ``f_n = max(0, k d (1 + c d_dot))`` for ``d > 0`` (``d = -g_n``)."""

    k: float = 2.0e5  # [N/m] per node
    c: float = 0.5  # [s/m]

    def force(self, gap, gap_rate):
        d, dd = -gap, -gap_rate
        f = np.where(d > 0.0, np.maximum(0.0, self.k * d * (1.0 + self.c * dd)), 0.0)
        return f

    def potential(self, gap):
        d = np.maximum(-gap, 0.0)
        return 0.5 * self.k * d * d

    def dissipation_power(self, gap, gap_rate):
        d, dd = -gap, -gap_rate
        f = self.force(gap, gap_rate)
        return np.where(d > 0.0, (f - self.k * d) * dd, 0.0)


Motion = Callable[[float], dict]


class RigidMockShoe:
    """Rigid shoe following the prescribed motion; reactions from Newton–Euler.

    ``motion(t)`` returns ``r, phi, v, omega, a, alpha`` of the attachment
    frame at any time (needed for the in-step Gauss quadrature of the
    impulse-consistent averages).
    """

    def __init__(
        self,
        definition: ShoeDefinition,
        motion: Motion,
        mass: tuple[float, np.ndarray, float],
        law: HuntCrossleyMock | None = None,
        n_quad: int = 8,
        fail_at_step: int | None = None,
        tensile_at_step: int | None = None,
    ):
        self.d = definition
        self.motion = motion
        self.m, self.XG, self.IG = mass
        self.law = law or HuntCrossleyMock()
        self.xi, self.w = np.polynomial.legendre.leggauss(n_quad)
        self.fail_at_step = fail_at_step
        self.tensile_at_step = tensile_at_step
        self.step_count = 0
        self.g = np.asarray(definition.gravity)
        self.ground = definition.contact.ground

    def describe(self):
        return {
            "backend": "RigidMockShoe (test only)",
            "quadrature_points": self.xi.size,
        }

    # -- rigid kinematics ------------------------------------------------
    def points(self, X, t):
        s = self.motion(t)
        rel = (np.asarray(X) - np.asarray(self.d.attachment_origin)) @ rot(s["phi"]).T
        x = s["r"] + rel
        v = s["v"] + s["omega"] * perp(rel)
        a = s["a"] + s["alpha"] * perp(rel) - s["omega"] ** 2 * rel
        return x, v, a, s

    def contact_forces(self, t):
        Xc = self.d.mesh.nodes[self.d.mesh.contact_nodes]
        x, v, _, _ = self.points(Xc, t)
        n = np.asarray(self.ground.normal)
        gap = self.ground.gap(x, t)
        rate = (v - np.asarray(self.ground.velocity)) @ n
        fn = self.law.force(gap, rate)
        return x, fn[:, None] * n, gap, rate

    def instantaneous(self, t):
        xG, vG, aG, s = self.points(self.XG[None, :], t)
        xG, vG, aG = xG[0], vG[0], aG[0]
        xc, fc, gap, rate = self.contact_forces(t)
        Fg = fc.sum(0)
        MgG = float(np.sum(cross(xc - xG, fc)))
        FA = self.m * aG - Fg - self.m * self.g
        MAG = self.IG * s["alpha"] - MgG
        return {
            "fc": fc,
            "FA": FA,
            "AO": float(cross(xG, FA)) + MAG,
            "Dc": float(np.sum(self.law.dissipation_power(gap, rate))),
        }

    def state(self, t):
        X = self.d.mesh.nodes
        x, v, _, s = self.points(X, t)
        xG, vG, _, _ = self.points(self.XG[None, :], t)
        xG, vG = xG[0], vG[0]
        _xc, _, gap, _ = self.contact_forces(t)
        return {
            "u": x - X,
            "v": v,
            "xG": xG,
            "K": 0.5 * self.m * float(vG @ vG) + 0.5 * self.IG * s["omega"] ** 2,
            "p": self.m * vG,
            "L": self.m * float(cross(xG, vG)) + self.IG * s["omega"],
            "Ec": float(np.sum(self.law.potential(gap))),
        }

    def result(self, t, fg, fa, Dc):
        st = self.state(t)
        return ShoeStepResult(
            converged=True,
            displacement=st["u"],
            velocity=st["v"],
            ground_force=fg,
            attachment_force=fa,
            kinetic_energy=st["K"],
            stored_energy=0.0,
            contact_stored_energy=st["Ec"],
            viscous_dissipation=0.0,
            contact_dissipation=Dc,
            linear_momentum=st["p"],
            angular_momentum=st["L"],
            center_of_mass=st["xG"],
            mass=self.m,
            newton_iterations=1,
        )

    def initialize(self, definition, attachment: PrescribedAttachment):
        self.t = attachment.time
        nc, na = self.d.mesh.contact_nodes.size, self.d.mesh.attachment_nodes.size
        return self.result(self.t, np.zeros((nc, 2)), np.zeros((na, 2)), 0.0)

    def step(self, t_start, attachment: PrescribedAttachment):
        self.step_count += 1
        t0, t1 = t_start, attachment.time
        if self.fail_at_step == self.step_count:
            r = self.result(t1, *self._averages(t0, t1)[:3])
            return ShoeStepResult(
                **{**r.__dict__, "converged": False, "message": "mock divergence"}
            )
        fg, fa, Dc = self._averages(t0, t1)
        if self.tensile_at_step == self.step_count:
            fg = fg.copy()
            fg[0, 1] = -1.0
        return self.result(t1, fg, fa, Dc)

    def _averages(self, t0, t1):
        h = t1 - t0
        taus = t0 + 0.5 * h * (self.xi + 1.0)
        ws = 0.5 * self.w
        acc = [self.instantaneous(tau) for tau in taus]
        fg = sum(w * q["fc"] for w, q in zip(ws, acc, strict=True))
        FA = sum(w * q["FA"] for w, q in zip(ws, acc, strict=True))
        AO = sum(w * q["AO"] for w, q in zip(ws, acc, strict=True))
        Dc = h * sum(w * q["Dc"] for w, q in zip(ws, acc, strict=True))
        # Distribute the attachment wrench over the attachment nodes at the
        # mid-step positions (minimum-norm nodal forces with the right
        # resultant force and moment about the origin).
        Xa = self.d.mesh.nodes[self.d.mesh.attachment_nodes]
        xm = 0.5 * (self.points(Xa, t0)[0] + self.points(Xa, t1)[0])
        na = xm.shape[0]
        C = np.zeros((3, 2 * na))
        C[0, 0::2] = 1.0
        C[1, 1::2] = 1.0
        C[2, 0::2] = -xm[:, 1]
        C[2, 1::2] = xm[:, 0]
        rhs = np.array([FA[0], FA[1], AO])
        fa = (C.T @ np.linalg.solve(C @ C.T, rhs)).reshape(na, 2)
        return fg, fa, Dc


def analytic_motion(
    r0=(0.1, 0.08),
    v0=(1.5, 0.0),
    amp=(0.01, 0.02),
    om=(30.0, 45.0),
    phi0=0.2,
    B=0.3,
    Om=25.0,
):
    """Smooth synthetic attachment motion with exact derivatives."""
    r0, v0, amp, om = (np.asarray(q, dtype=float) for q in (r0, v0, amp, om))

    def f(t):
        return {
            "r": r0 + v0 * t + amp * np.sin(om * t),
            "v": v0 + amp * om * np.cos(om * t),
            "a": -amp * om**2 * np.sin(om * t),
            "phi": phi0 + B * np.sin(Om * t),
            "omega": B * Om * np.cos(Om * t),
            "alpha": -B * Om**2 * np.sin(Om * t),
        }

    return f


def sample(motion: Motion, t, accelerations=True) -> dict:
    """Grid samples of ``motion`` in the mapping form of AttachmentMotion.from_mapping."""
    s = [motion(float(ti)) for ti in t]
    data = {
        "time": np.asarray(t),
        "position": np.array([q["r"] for q in s]),
        "angle": np.array([q["phi"] for q in s]),
        "velocity": np.array([q["v"] for q in s]),
        "angular_velocity": np.array([q["omega"] for q in s]),
        "units": {
            "time": "s",
            "position": "m",
            "angle": "rad",
            "velocity": "m/s",
            "angular_velocity": "rad/s",
        },
    }
    if accelerations:
        data["acceleration"] = np.array([q["a"] for q in s])
        data["angular_acceleration"] = np.array([q["alpha"] for q in s])
        data["units"] = {
            **data["units"],
            "acceleration": "m/s^2",
            "angular_acceleration": "rad/s^2",
        }
    return data
