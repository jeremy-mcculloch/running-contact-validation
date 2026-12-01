"""Candidate 2D whole-plate carbon-beam formulations (pure NumPy, FE-07 benchmark).

**Status: verification benchmark, not an approved production choice.** The
beam theory and finite-rotation formulation are OPEN decisions
(``docs/scientific_specification.md`` Sections 16.3, 17.3, 25.6 item 3). This
module provides four candidates so they can be compared; selecting one is
gated on the researcher's review of the FE-07 recommendation.

Geometry and degrees of freedom
-------------------------------
The plate mid-line is a reference polyline with nodes ``X_i`` [m] (plate
curvature is represented by the element orientations ``phi0_e``; kinks in
the reference are stress free). Each node carries ``(u_x, u_y, theta)``:
lab-frame displacement [m] and the rotation [rad, counterclockwise positive]
of the cross-section relative to the reference. The global vector is
node-major, ``q = [u_x0, u_y0, theta_0, u_x1, ...]``. ``S`` is the reference
arc length from the first node. Sectional properties are whole-plate values
(:class:`~running_contact_validation.fe.plate_section.PlateSection`) and are
never multiplied by the foam width ``b(X)``.

Formulations (``formulation=``)
-------------------------------
``"linear_euler_bernoulli"``
    Small-rotation Euler-Bernoulli: linear axial and cubic Hermite bending in
    each element's reference frame. Energy ``U = 1/2 q^T K0 q``. It is the
    linearization of ``"corotational_euler_bernoulli"`` at ``q = 0``. Not
    invariant under finite rigid rotation (spurious strain ~ theta^2/2).
``"corotational_euler_bernoulli"``
    Element-independent corotational Euler-Bernoulli (Crisfield 1991, Ch. 7):
    the current chord defines a rotating local frame (length ``l``, angle
    ``beta``); local axial stretch ``u_l = (l^2 - L^2)/(l + L)`` and local
    end rotations ``theta_il = theta_i - (beta - beta0)`` (wrapped to
    ``(-pi, pi]``) carry the linear element energy
    ``U = 1/2 k_a u_l^2 + 1/2 theta_l^T K_b theta_l``. Exact rigid-body
    invariance for arbitrary rotation; local strains are small. No shear
    deformation (``GA_s`` unused).
``"reissner"``
    Geometrically exact 2D Simo-Reissner (shear-deformable Timoshenko) beam,
    two-node linear interpolation of ``x`` and ``theta`` with one-point
    (reduced) integration, which avoids shear locking. With
    ``phi = phi0 + (theta_1 + theta_2)/2``, ``a1 = (cos phi, sin phi)``,
    ``a2 = (-sin phi, cos phi)`` and ``x' = (x_2 - x_1)/L``::

        eps = x'.a1 - 1,   gam = x'.a2,   kap = (theta_2 - theta_1)/L,
        U_e = L/2 (EA eps^2 + GA_s gam^2 + EI kap^2)   (properties at the midpoint)

    Exact for arbitrary rigid motion and for finite rotations. Requires the
    unapproved shear rigidity ``GA_s``.
``"linear_timoshenko"``
    Linearization of ``"reissner"`` at ``q = 0`` (small-rotation Timoshenko
    with reduced shear integration).

Element integration: Euler-Bernoulli axial ``k_a = (1/L^2) int EA dS`` and
bending ``K_b = int EI N''^T N'' dS`` (3-point Gauss, exact for linear
``EI``); Reissner one-point midpoint rule. Consistent mass matrices at the
reference configuration integrate ``mu(S)`` (and optional rotary inertia
``j(S)``) with 4-point Gauss: Euler-Bernoulli uses linear axial / Hermite
transverse shapes, Reissner linear shapes. A rigid translation therefore
carries exactly ``int mu dS``.

Units: m, rad, N, N m, N m^2, kg/m, J.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from running_contact_validation.fe.plate_section import PlateSection

__all__ = [
    "FORMULATIONS",
    "PlateBeam",
    "rotation_matrix",
]

FloatArray = npt.NDArray[np.float64]

FORMULATIONS = (
    "linear_euler_bernoulli",
    "corotational_euler_bernoulli",
    "reissner",
    "linear_timoshenko",
)
_LINEAR = {
    "linear_euler_bernoulli": "corotational_euler_bernoulli",
    "linear_timoshenko": "reissner",
}

_G3_X, _G3_W = np.polynomial.legendre.leggauss(3)
_G4_X, _G4_W = np.polynomial.legendre.leggauss(4)


def rotation_matrix(theta: float) -> FloatArray:
    """2x2 counterclockwise rotation matrix ``R(theta)``."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def _wrap(angle: float) -> float:
    """Wrap to ``(-pi, pi]``."""
    return angle - 2.0 * math.pi * math.floor((angle + math.pi) / (2.0 * math.pi))


def _gauss(a: float, b: float, xg: FloatArray, wg: FloatArray):
    """Gauss points on ``[a, b]`` and weights; also local coordinate ``xi in [0, 1]``."""
    xi = 0.5 * (xg + 1.0)
    return a + (b - a) * xi, 0.5 * (b - a) * wg, xi


class PlateBeam:
    """Whole-plate 2D beam on a reference polyline (candidate formulations).

    Parameters
    ----------
    nodes:
        Reference node positions, shape ``(n, 2)`` [m], ordered along the plate.
    section:
        Whole-plate sectional properties as functions of arc length ``S``.
    formulation:
        One of :data:`FORMULATIONS`.
    """

    def __init__(
        self, nodes: npt.ArrayLike, section: PlateSection, formulation: str
    ) -> None:
        X = np.asarray(nodes, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != 2 or X.shape[0] < 2:
            raise ValueError("nodes must have shape (n >= 2, 2)")
        if formulation not in FORMULATIONS:
            raise ValueError(f"formulation must be one of {FORMULATIONS}")
        d = np.diff(X, axis=0)
        L = np.hypot(d[:, 0], d[:, 1])
        if np.any(L <= 0.0):
            raise ValueError("beam elements must have positive reference length")
        self.X = X
        self.section = section
        self.formulation = formulation
        self.n_nodes = X.shape[0]
        self.n_elements = X.shape[0] - 1
        self.ndof = 3 * self.n_nodes
        self.L = L
        self.phi0 = np.arctan2(d[:, 1], d[:, 0])
        self.S = np.concatenate([[0.0], np.cumsum(L)])
        self._nonlinear = _LINEAR.get(formulation, formulation)
        self._prepare_properties()
        self._K0: FloatArray | None = None
        if formulation in _LINEAR:
            self._K0 = self._tangent_nonlinear(np.zeros(self.ndof))

    # ------------------------------------------------------------------
    # element properties
    # ------------------------------------------------------------------
    def _prepare_properties(self) -> None:
        sec = self.section
        ne = self.n_elements
        if self._nonlinear == "corotational_euler_bernoulli":
            self.k_axial = np.empty(ne)
            self.K_bend = np.empty((ne, 2, 2))
            for e in range(ne):
                Le = self.L[e]
                s, w, xi = _gauss(self.S[e], self.S[e + 1], _G3_X, _G3_W)
                p = sec.evaluate(s)
                self.k_axial[e] = np.sum(w * p["EA"]) / Le**2
                # curvature shape functions of w(xi) = L (N2 th1 + N4 th2)
                b1 = (-4.0 + 6.0 * xi) / Le
                b2 = (-2.0 + 6.0 * xi) / Le
                B = np.stack([b1, b2])
                self.K_bend[e] = (B * (w * p["EI"])) @ B.T
        else:
            mid = 0.5 * (self.S[:-1] + self.S[1:])
            p = sec.evaluate(mid)
            self.EA_mid = p["EA"]
            self.EI_mid = p["EI"]
            self.GA_mid = sec.shear_rigidity(mid)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def element_dofs(self, e: int) -> npt.NDArray[np.int64]:
        return np.arange(3 * e, 3 * e + 6)

    def current_positions(self, q: npt.ArrayLike) -> FloatArray:
        """Current node positions ``X_i + u_i`` [m], shape ``(n, 2)``."""
        q = np.asarray(q, dtype=np.float64).reshape(self.n_nodes, 3)
        return self.X + q[:, :2]

    def rotations(self, q: npt.ArrayLike) -> FloatArray:
        return np.asarray(q, dtype=np.float64).reshape(self.n_nodes, 3)[:, 2].copy()

    def rigid_motion(
        self,
        angle: float,
        translation: npt.ArrayLike = (0.0, 0.0),
        center: npt.ArrayLike = (0.0, 0.0),
    ) -> FloatArray:
        """DOFs of the exact rigid motion ``x = c + R (X - c) + t``, ``theta = angle``."""
        c = np.asarray(center, dtype=np.float64)
        t = np.asarray(translation, dtype=np.float64)
        x = c + (self.X - c) @ rotation_matrix(angle).T + t
        q = np.zeros((self.n_nodes, 3))
        q[:, :2] = x - self.X
        q[:, 2] = angle
        return q.reshape(-1)

    def infinitesimal_rigid_modes(
        self, center: npt.ArrayLike = (0.0, 0.0)
    ) -> FloatArray:
        """Three linearized rigid modes (x, y translation; rotation about ``center``)."""
        c = np.asarray(center, dtype=np.float64)
        R = np.zeros((self.ndof, 3))
        R[0::3, 0] = 1.0
        R[1::3, 1] = 1.0
        R[0::3, 2] = -(self.X[:, 1] - c[1])
        R[1::3, 2] = self.X[:, 0] - c[0]
        R[2::3, 2] = 1.0
        return R

    # ------------------------------------------------------------------
    # energy, internal force, tangent
    # ------------------------------------------------------------------
    @property
    def is_linear(self) -> bool:
        return self._K0 is not None

    def energy(self, q: npt.ArrayLike) -> float:
        """Strain energy [J] (whole plate)."""
        q = np.asarray(q, dtype=np.float64)
        if self._K0 is not None:
            return 0.5 * float(q @ self._K0 @ q)
        return sum(
            self._element(e, q[self.element_dofs(e)], 0)[0]
            for e in range(self.n_elements)
        )

    def internal_force(self, q: npt.ArrayLike) -> FloatArray:
        """``f_int = dU/dq`` [N, N m]."""
        q = np.asarray(q, dtype=np.float64)
        if self._K0 is not None:
            return self._K0 @ q
        f = np.zeros(self.ndof)
        for e in range(self.n_elements):
            dofs = self.element_dofs(e)
            f[dofs] += self._element(e, q[dofs], 1)[1]
        return f

    def tangent(self, q: npt.ArrayLike | None = None) -> FloatArray:
        """Consistent tangent ``d f_int / dq`` (dense, ``ndof x ndof``)."""
        if self._K0 is not None:
            return self._K0.copy()
        q = np.zeros(self.ndof) if q is None else np.asarray(q, dtype=np.float64)
        return self._tangent_nonlinear(q)

    def _tangent_nonlinear(self, q: FloatArray) -> FloatArray:
        K = np.zeros((self.ndof, self.ndof))
        for e in range(self.n_elements):
            dofs = self.element_dofs(e)
            K[np.ix_(dofs, dofs)] += self._element(e, q[dofs], 2)[2]
        return K

    def _element(self, e: int, qe: FloatArray, order: int):
        if self._nonlinear == "reissner":
            return self._reissner(e, qe, order)
        return self._corotational(e, qe, order)

    def _corotational(self, e: int, qe: FloatArray, order: int):
        L0, b0 = self.L[e], self.phi0[e]
        x1 = self.X[e] + qe[0:2]
        x2 = self.X[e + 1] + qe[3:5]
        d = x2 - x1
        l = math.hypot(d[0], d[1])
        c, s = d / l
        beta = math.atan2(d[1], d[0])
        rb = _wrap(beta - b0)
        ul = (l * l - L0 * L0) / (l + L0)
        th = np.array([_wrap(qe[2] - rb), _wrap(qe[5] - rb)])
        ka, Kb = self.k_axial[e], self.K_bend[e]
        U = 0.5 * ka * ul * ul + 0.5 * th @ Kb @ th
        if order == 0:
            return (U,)
        N = ka * ul
        M = Kb @ th
        r = np.array([-c, -s, 0.0, c, s, 0.0])
        z = np.array([s, -c, 0.0, -s, c, 0.0])
        B = np.zeros((3, 6))
        B[0] = r
        B[1] = -z / l
        B[1, 2] += 1.0
        B[2] = -z / l
        B[2, 5] += 1.0
        f = B.T @ np.array([N, M[0], M[1]])
        if order == 1:
            return U, f
        Kl = np.zeros((3, 3))
        Kl[0, 0] = ka
        Kl[1:, 1:] = Kb
        K = B.T @ Kl @ B + N * np.outer(z, z) / l
        K += (M[0] + M[1]) * (np.outer(r, z) + np.outer(z, r)) / l**2
        return U, f, K

    def _reissner(self, e: int, qe: FloatArray, order: int):
        L0 = self.L[e]
        x1 = self.X[e] + qe[0:2]
        x2 = self.X[e + 1] + qe[3:5]
        xp = (x2 - x1) / L0
        phi = self.phi0[e] + 0.5 * (qe[2] + qe[5])
        a1 = np.array([math.cos(phi), math.sin(phi)])
        a2 = np.array([-math.sin(phi), math.cos(phi)])
        eps = xp @ a1 - 1.0
        gam = xp @ a2
        kap = (qe[5] - qe[2]) / L0
        EA, GA, EI = self.EA_mid[e], self.GA_mid[e], self.EI_mid[e]
        U = 0.5 * L0 * (EA * eps**2 + GA * gam**2 + EI * kap**2)
        if order == 0:
            return (U,)
        ge = np.concatenate([-a1 / L0, [0.5 * gam], a1 / L0, [0.5 * gam]])
        gg = np.concatenate([-a2 / L0, [-0.5 * (1 + eps)], a2 / L0, [-0.5 * (1 + eps)]])
        gk = np.array([0, 0, -1.0 / L0, 0, 0, 1.0 / L0])
        N, V, M = EA * eps, GA * gam, EI * kap
        f = L0 * (N * ge + V * gg + M * gk)
        if order == 1:
            return U, f
        # second derivatives of eps and gam (only u-theta and theta-theta blocks)
        He = np.zeros((6, 6))
        Hg = np.zeros((6, 6))
        for i in (2, 5):
            He[0:2, i] = He[i, 0:2] = -0.5 * a2 / L0
            He[3:5, i] = He[i, 3:5] = 0.5 * a2 / L0
            Hg[0:2, i] = Hg[i, 0:2] = 0.5 * a1 / L0
            Hg[3:5, i] = Hg[i, 3:5] = -0.5 * a1 / L0
        for i in (2, 5):
            for j in (2, 5):
                He[i, j] = -0.25 * (1.0 + eps)
                Hg[i, j] = -0.25 * gam
        K = L0 * (
            EA * (np.outer(ge, ge) + eps * He)
            + GA * (np.outer(gg, gg) + gam * Hg)
            + EI * np.outer(gk, gk)
        )
        return U, f, K

    # ------------------------------------------------------------------
    # section resultants (diagnostics)
    # ------------------------------------------------------------------
    def section_resultants(self, q: npt.ArrayLike) -> dict[str, FloatArray]:
        """Per-element axial force ``N`` [N], shear ``V`` [N] and moment ``M`` [N m].

        ``N`` and ``V`` are the components along ``a1`` (tangent) and ``a2``
        (normal) of the force exerted by the distal part (larger ``S``) on the
        proximal part; ``M = EI kappa`` with ``kappa = d theta / dS`` (CCW
        positive), so ``V = -dM/dS`` for a beam without distributed moments.

        Euler-Bernoulli: ``N = k_a u_l``, end moments ``M_1, M_2`` (local, on the
        element), element-mean moment ``M = (M_2 - M_1)/2`` in the beam sign
        convention (sagging positive for a ``+x`` element) and shear
        ``V = -(M_1 + M_2)/l``. Reissner: midpoint ``N = EA eps``,
        ``V = GA_s gam``, ``M = EI kap``. Linear variants evaluate the same
        quantities with the small-rotation (linearized) strain measures.
        """
        q = np.asarray(q, dtype=np.float64)
        ne = self.n_elements
        N, V, M = np.empty(ne), np.empty(ne), np.empty(ne)
        lin = self.is_linear
        for e in range(ne):
            qe = q[self.element_dofs(e)]
            if self._nonlinear == "reissner":
                L0 = self.L[e]
                if lin:
                    c, s = math.cos(self.phi0[e]), math.sin(self.phi0[e])
                    du = (qe[3:5] - qe[0:2]) / L0
                    tm = 0.5 * (qe[2] + qe[5])
                    eps = c * du[0] + s * du[1]
                    gam = -s * du[0] + c * du[1] - tm
                else:
                    xp = (self.X[e + 1] + qe[3:5] - self.X[e] - qe[0:2]) / L0
                    phi = self.phi0[e] + 0.5 * (qe[2] + qe[5])
                    eps = xp @ np.array([math.cos(phi), math.sin(phi)]) - 1.0
                    gam = xp @ np.array([-math.sin(phi), math.cos(phi)])
                kap = (qe[5] - qe[2]) / L0
                N[e] = self.EA_mid[e] * eps
                V[e] = self.GA_mid[e] * gam
                M[e] = self.EI_mid[e] * kap
            else:
                L0, b0 = self.L[e], self.phi0[e]
                if lin:
                    c, s = math.cos(b0), math.sin(b0)
                    du = qe[3:5] - qe[0:2]
                    ul = c * du[0] + s * du[1]
                    rb = (-s * du[0] + c * du[1]) / L0
                    l = L0
                else:
                    d = self.X[e + 1] + qe[3:5] - self.X[e] - qe[0:2]
                    l = math.hypot(d[0], d[1])
                    ul = (l * l - L0 * L0) / (l + L0)
                    rb = _wrap(math.atan2(d[1], d[0]) - b0)
                th = np.array([qe[2] - rb, qe[5] - rb])
                Me = self.K_bend[e] @ th
                N[e] = self.k_axial[e] * ul
                M[e] = 0.5 * (Me[1] - Me[0])
                V[e] = -(Me[0] + Me[1]) / l
        return {"N": N, "V": V, "M": M}

    # ------------------------------------------------------------------
    # mass and loads
    # ------------------------------------------------------------------
    def mass_matrix(self) -> FloatArray:
        """Consistent mass matrix at the reference configuration [kg, kg m^2].

        Integrates the whole-plate ``mu(S)`` (and ``j(S)``) only; independent of
        foam width.
        """
        Mg = np.zeros((self.ndof, self.ndof))
        sec = self.section
        eb = self._nonlinear == "corotational_euler_bernoulli"
        for e in range(self.n_elements):
            Le = self.L[e]
            s, w, xi = _gauss(self.S[e], self.S[e + 1], _G4_X, _G4_W)
            mu = sec.evaluate(s)["mu"]
            jr = sec.rotary_inertia(s)
            Na = np.stack([1.0 - xi, xi])
            if eb:
                # local dofs (a1, w1, t1, a2, w2, t2)
                H = np.stack(
                    [
                        1 - 3 * xi**2 + 2 * xi**3,
                        Le * (xi - 2 * xi**2 + xi**3),
                        3 * xi**2 - 2 * xi**3,
                        Le * (-(xi**2) + xi**3),
                    ]
                )
                dH = (
                    np.stack(
                        [
                            -6 * xi + 6 * xi**2,
                            Le * (1 - 4 * xi + 3 * xi**2),
                            6 * xi - 6 * xi**2,
                            Le * (-2 * xi + 3 * xi**2),
                        ]
                    )
                    / Le
                )
                Ml = np.zeros((6, 6))
                ia = [0, 3]
                iw = [1, 2, 4, 5]
                Ml[np.ix_(ia, ia)] = (Na * (w * mu)) @ Na.T
                Ml[np.ix_(iw, iw)] = (H * (w * mu)) @ H.T + (dH * (w * jr)) @ dH.T
                c, sn = math.cos(self.phi0[e]), math.sin(self.phi0[e])
                T = np.zeros((6, 6))
                for k in (0, 3):
                    T[k, k], T[k, k + 1] = c, sn
                    T[k + 1, k], T[k + 1, k + 1] = -sn, c
                    T[k + 2, k + 2] = 1.0
                Me = T.T @ Ml @ T
            else:
                mt = (Na * (w * mu)) @ Na.T
                mr = (Na * (w * jr)) @ Na.T
                Me = np.zeros((6, 6))
                for a in range(2):
                    for b in range(2):
                        Me[3 * a, 3 * b] = Me[3 * a + 1, 3 * b + 1] = mt[a, b]
                        Me[3 * a + 2, 3 * b + 2] = mr[a, b]
            dofs = self.element_dofs(e)
            Mg[np.ix_(dofs, dofs)] += Me
        return Mg

    def total_mass(self) -> float:
        """``int mu dS`` [kg] by 4-point Gauss per element (whole plate)."""
        m = 0.0
        for e in range(self.n_elements):
            s, w, _ = _gauss(self.S[e], self.S[e + 1], _G4_X, _G4_W)
            m += float(np.sum(w * self.section.evaluate(s)["mu"]))
        return m

    def distributed_load(self, p: npt.ArrayLike) -> FloatArray:
        """Consistent nodal load of a constant global dead load ``p`` [N/m] per length.

        Euler-Bernoulli formulations use Hermite transverse shapes (producing
        nodal moments); Reissner formulations use linear shapes.
        """
        p = np.asarray(p, dtype=np.float64)
        f = np.zeros(self.ndof)
        eb = self._nonlinear == "corotational_euler_bernoulli"
        for e in range(self.n_elements):
            Le = self.L[e]
            fe = np.zeros(6)
            if eb:
                c, s = math.cos(self.phi0[e]), math.sin(self.phi0[e])
                pa, pt = c * p[0] + s * p[1], -s * p[0] + c * p[1]
                fl = np.array(
                    [
                        pa * Le / 2,
                        pt * Le / 2,
                        pt * Le**2 / 12,
                        pa * Le / 2,
                        pt * Le / 2,
                        -pt * Le**2 / 12,
                    ]
                )
                for k in (0, 3):
                    fe[k] = c * fl[k] - s * fl[k + 1]
                    fe[k + 1] = s * fl[k] + c * fl[k + 1]
                    fe[k + 2] = fl[k + 2]
            else:
                fe[0:2] = fe[3:5] = p * Le / 2
            f[self.element_dofs(e)] += fe
        return f
