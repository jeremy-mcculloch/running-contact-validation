"""Candidate implicit time integrators for semi-discrete FE dynamics (FE-08, benchmark only).

**Status:** the researcher approved the production choice in
``docs/scientific_specification.md`` Section 29 (PR #36 review):
generalized-alpha with ``rho_inf = 0.8`` (``Scheme.generalized_alpha(0.8)``),
exact nodal contact, consistent mass with nonzero foam viscosity, and the
implicit midpoint rule as the verification reference. This module remains
the serial NumPy/SciPy benchmark prototype of the whole candidate family; the
PETSc/DOLFINx production port is a separate gate (Section 29).

Semi-discrete equations
-----------------------
For nodal displacements ``u`` and velocities ``v = u_dot`` (dof vectors,
SI units, interleaved ``[x0, y0, x1, y1, ...]`` layout)::

    M a + f(u, v, t) = f_ext(t) + lambda,     0 <= lambda  _|_  u - u_lb >= 0   (bound dofs)

``M`` is the constant (consistent or lumped) mass matrix [kg], ``f`` the
internal force [N] (hyperfoam + state-free viscosity + any penalty contact
force; everything that is a function of the state), ``f_ext`` a prescribed
external force [N] and ``lambda`` an optional exact unilateral (Signorini)
reaction on a set of bound dofs (``u_d >= u_lb,d``; e.g. ``y + u_y >= 0``
against a level rigid plane, spec Section 26).

Generalized-alpha family (Chung & Hulbert 1993)
-----------------------------------------------
With ``x_{n+1-a} = (1 - a) x_{n+1} + a x_n``, each step solves for
``u_{n+1}``::

    M a_{n+1-am} + f(u_{n+1-af}, v_{n+1-af}, t_{n+1-af}) = f_ext(t_{n+1-af}) + lambda_{n+1}
    u_{n+1} = u_n + dt v_n + dt^2 [(1/2 - beta) a_n + beta a_{n+1}]
    v_{n+1} = v_n + dt [(1 - gamma) a_n + gamma a_{n+1}]

and the exact contact condition is imposed on ``u_{n+1}``. Special cases
(:class:`Scheme` constructors):

* Newmark (``am = af = 0``); average acceleration / trapezoidal rule
  ``beta = 1/4, gamma = 1/2`` (no algorithmic damping, second order);
  ``gamma > 1/2`` damps but is first order.
* HHT-alpha (``am = 0``, ``af = alpha`` in ``[0, 1/3]``,
  ``gamma = 1/2 + alpha``, ``beta = (1 + alpha)^2/4``).
* Generalized-alpha with high-frequency spectral radius ``rho_inf`` in
  ``[0, 1]``: ``am = (2 rho - 1)/(rho + 1)``, ``af = rho/(rho + 1)``,
  ``gamma = 1/2 - am + af``, ``beta = (1 - am + af)^2/4`` (second order,
  unconditionally stable for linear problems). ``rho_inf = 1`` gives
  ``am = af = 1/2`` which is exactly the **implicit midpoint rule** (forces at
  the mid-configuration); for linear systems it coincides with the
  trapezoidal rule.

Newton linearization (consistent)::

    dR/du_{n+1} = (1 - am)/(beta dt^2) M + (1 - af) [K + gamma/(beta dt) C],
    K = df/du,  C = df/dv  (evaluated at the alpha-level state).

Exact unilateral constraints are handled inside the Newton iteration by a
primal-dual active-set (semismooth Newton) update. The reaction
``lambda_{n+1}`` is the force that the constraint adds to the time-discrete
balance; it is reported as such. Unconverged steps are **flagged and stop
the run** (``StepFailure``); nothing is clipped or regularized.

Energy bookkeeping (diagnostic)
-------------------------------
``E = 1/2 v^T M v + V(u)`` with ``V`` the stored (elastic + penalty)
potential supplied by the system. Per step, the physical viscous dissipation
is integrated at the mean state, ``dt D((u_n + u_{n+1})/2, (v_n + v_{n+1})/2)``,
the external work by the trapezoidal rule ``(f_n + f_{n+1})/2 . (u_{n+1} -
u_n)``, and the exact-contact work is ``lambda_{n+1} . (u_{n+1} - u_n)``. The
**algorithmic (numerical) dissipation** is the remainder::

    D_alg,n = W_ext,n + W_contact,n - int_n D dt - (E_{n+1} - E_n),

which is positive for numerical damping and negative for numerical energy
gain. The quadrature error is O(dt^3) per step, so ``D_alg`` is a
second-order-accurate estimate. For a linear system with the trapezoidal
rule the mean-state quadrature is the exact discrete energy identity
(``D_alg = 0`` to round-off).

Momentum: ``P_i = e_i^T M v`` and ``L = r(u)^T M v`` with
``r = (-y, x)`` per node at the current position (valid for a mass matrix of
the form ``m_ab I_2``, which holds for the consistent and lumped Lagrange
mass matrices used here).

Units: m, s, kg, N, J, W.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "BoundConstraint",
    "NewtonOptions",
    "Scheme",
    "SemiDiscreteSystem",
    "StepFailure",
    "Trajectory",
    "amplification_matrix",
    "angular_momentum",
    "consistent_initial_acceleration",
    "integrate",
    "linear_momentum",
    "spectral_properties",
]

FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------
# Scheme parameters
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Scheme:
    """Parameters of one member of the generalized-alpha family.

    Use the constructors (:meth:`newmark`, :meth:`average_acceleration`,
    :meth:`hht`, :meth:`generalized_alpha`, :meth:`midpoint`) rather than raw
    values. The weights follow ``x_{n+1-a} = (1 - a) x_{n+1} + a x_n``.
    """

    name: str
    alpha_m: float
    alpha_f: float
    beta: float
    gamma: float

    def __post_init__(self) -> None:
        for k in ("alpha_m", "alpha_f", "beta", "gamma"):
            if not math.isfinite(getattr(self, k)):
                raise ValueError(f"{k} must be finite")
        if self.beta <= 0.0:
            raise ValueError("beta must be > 0 for an implicit scheme")
        if self.alpha_m >= 1.0 or self.alpha_f >= 1.0:
            raise ValueError("alpha_m and alpha_f must be < 1")

    @classmethod
    def newmark(cls, beta: float, gamma: float, name: str | None = None) -> Scheme:
        return cls(
            name or f"Newmark(beta={beta:g},gamma={gamma:g})", 0.0, 0.0, beta, gamma
        )

    @classmethod
    def average_acceleration(cls) -> Scheme:
        """Trapezoidal Newmark ``beta = 1/4, gamma = 1/2``."""
        return cls("Newmark-trapezoidal", 0.0, 0.0, 0.25, 0.5)

    @classmethod
    def newmark_damped(cls, gamma: float) -> Scheme:
        """Dissipative Newmark ``gamma > 1/2``, ``beta = (gamma + 1/2)^2 / 4`` (first order)."""
        if gamma < 0.5:
            raise ValueError("gamma must be >= 1/2")
        return cls(
            f"Newmark-damped(gamma={gamma:g})",
            0.0,
            0.0,
            0.25 * (gamma + 0.5) ** 2,
            gamma,
        )

    @classmethod
    def hht(cls, alpha: float) -> Scheme:
        """Hilber-Hughes-Taylor with ``alpha`` in ``[0, 1/3]`` (weight on the old state)."""
        if not 0.0 <= alpha <= 1.0 / 3.0:
            raise ValueError("HHT alpha must lie in [0, 1/3]")
        return cls(
            f"HHT(alpha={alpha:g})", 0.0, alpha, 0.25 * (1.0 + alpha) ** 2, 0.5 + alpha
        )

    @classmethod
    def generalized_alpha(cls, rho_inf: float) -> Scheme:
        """Chung-Hulbert generalized-alpha with high-frequency spectral radius ``rho_inf``."""
        if not 0.0 <= rho_inf <= 1.0:
            raise ValueError("rho_inf must lie in [0, 1]")
        am = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0)
        af = rho_inf / (rho_inf + 1.0)
        g = 0.5 - am + af
        return cls(
            f"gen-alpha(rho={rho_inf:g})", am, af, 0.25 * (1.0 - am + af) ** 2, g
        )

    @classmethod
    def midpoint(cls) -> Scheme:
        """Implicit midpoint rule (= generalized-alpha with ``rho_inf = 1``)."""
        return cls("midpoint", 0.5, 0.5, 0.25, 0.5)

    @property
    def order(self) -> int:
        """Formal order of accuracy (2 iff ``gamma = 1/2 - am + af``)."""
        return 2 if abs(self.gamma - (0.5 - self.alpha_m + self.alpha_f)) < 1e-14 else 1


# --------------------------------------------------------------------------
# Linear amplification analysis (independent of the nonlinear integrator)
# --------------------------------------------------------------------------


def amplification_matrix(
    scheme: Scheme, omega_dt: float, xi: float = 0.0
) -> FloatArray:
    """Amplification matrix ``A`` with ``[u, dt v, dt^2 a]_{n+1} = A [u, dt v, dt^2 a]_n``.

    For the SDOF ``a + 2 xi omega v + omega^2 u = 0`` with ``Omega = omega dt``,
    derived directly from the three scheme equations (not from :func:`integrate`).
    """
    am, af, b, g = scheme.alpha_m, scheme.alpha_f, scheme.beta, scheme.gamma
    W, z = float(omega_dt), float(xi)
    # Unknowns y_{n+1} = [U, V, A] (V = dt v, A = dt^2 a); equations L y_{n+1} = R y_n
    Lm = np.array(
        [
            [1.0, 0.0, -b],
            [0.0, 1.0, -g],
            [(1 - af) * W * W, (1 - af) * 2 * z * W, 1 - am],
        ]
    )
    Rm = np.array(
        [
            [1.0, 1.0, 0.5 - b],
            [0.0, 1.0, 1.0 - g],
            [-af * W * W, -af * 2 * z * W, -am],
        ]
    )
    return np.linalg.solve(Lm, Rm)


def spectral_properties(scheme: Scheme, omega_dt: float) -> dict[str, float]:
    """Spectral radius, algorithmic damping ratio and relative period error (undamped SDOF).

    From the principal (complex) eigenvalue pair ``r exp(+- i Omega_bar)`` of
    :func:`amplification_matrix`: ``xi_bar = -ln(r)/Omega_bar`` and the
    relative period elongation ``T_bar/T - 1 = Omega/Omega_bar - 1``.
    """
    lam = np.linalg.eigvals(amplification_matrix(scheme, omega_dt))
    rho = float(np.max(np.abs(lam)))
    cplx = lam[np.abs(lam.imag) > 1e-14]
    if cplx.size == 0:
        return {"rho": rho, "xi_bar": math.nan, "period_error": math.nan}
    principal = cplx[np.argmax(np.abs(cplx))]
    r = abs(principal)
    phase = abs(math.atan2(principal.imag, principal.real))
    return {
        "rho": rho,
        "xi_bar": -math.log(r) / phase,
        "period_error": omega_dt / phase - 1.0,
    }


# --------------------------------------------------------------------------
# System interface
# --------------------------------------------------------------------------


class SemiDiscreteSystem(Protocol):
    """Semi-discrete mechanical system ``M a + f(u, v, t) = f_ext(t)``.

    Implementations: the FEniCSx foam adapter in the FE-08 benchmarks and the
    NumPy spring network in the unit tests.
    """

    mass: sp.spmatrix  # (n, n) constant mass matrix [kg]
    reference_positions: FloatArray  # (n,) interleaved nodal reference coordinates [m]

    def internal_force(self, u: FloatArray, v: FloatArray, t: float) -> FloatArray:
        """``f(u, v, t)`` [N]."""
        ...

    def tangent(
        self, u: FloatArray, v: FloatArray, t: float, c_u: float, c_v: float
    ) -> sp.spmatrix:
        """``c_u df/du + c_v df/dv`` (sparse)."""
        ...

    def external_force(self, t: float) -> FloatArray:
        """``f_ext(t)`` [N]."""
        ...

    def stored_energy(self, u: FloatArray) -> float:
        """Conservative potential ``V(u)`` [J] (elastic + penalty, no kinetic)."""
        ...

    def dissipation_rate(self, u: FloatArray, v: FloatArray) -> float:
        """Physical (constitutive) dissipation rate ``int D dA`` [W] (>= 0)."""
        ...


@dataclass(frozen=True)
class BoundConstraint:
    """Exact unilateral bounds ``u[dofs] >= lower`` (Signorini at nodes).

    ``lambda >= 0`` is the reaction [N] in the bound direction.
    """

    dofs: npt.NDArray[np.int64]
    lower: FloatArray

    def __post_init__(self) -> None:
        d = np.asarray(self.dofs, dtype=np.int64)
        lo = np.asarray(self.lower, dtype=np.float64)
        if d.ndim != 1 or lo.shape != d.shape:
            raise ValueError("dofs and lower must be 1D arrays of equal length")
        if np.unique(d).size != d.size:
            raise ValueError("bound dofs must be unique")
        object.__setattr__(self, "dofs", d)
        object.__setattr__(self, "lower", lo)


@dataclass(frozen=True)
class NewtonOptions:
    """Nonlinear solver settings (candidates under study, not approved tolerances).

    Convergence when ``||R||_inf <= rtol * F_ref + atol`` **and**
    ``||du||_inf <= utol + rtol * max(1 m, ||u||_inf)``, with ``F_ref`` the
    largest of ``||M a_n||``, ``||M v_n||/dt``, ``||f(u_n, v_n)||`` and
    ``||f_ext||`` at the start of the step (scale aware, all inf-norms).
    ``max_iter`` Newton iterations per step; ``line_search`` enables a
    backtracking (Armijo on ``||R||_2``) search for unconstrained problems.
    """

    rtol: float = 1e-10
    atol: float = 1e-14
    utol: float = 1e-12
    max_iter: int = 30
    line_search: bool = True


class StepFailure(RuntimeError):
    """A time step did not converge (reported, never silently accepted)."""


@dataclass
class Trajectory:
    """Time history and diagnostics of :func:`integrate`."""

    scheme: Scheme
    dt: float
    t: FloatArray
    u: FloatArray  # (steps+1, n)
    v: FloatArray
    a: FloatArray
    kinetic: FloatArray
    potential: FloatArray
    dissipation_rate: FloatArray
    viscous_work: FloatArray  # cumulative int D dt [J]
    external_work: FloatArray  # cumulative [J]
    contact_work: FloatArray  # cumulative exact-contact work lambda . du [J]
    reaction: FloatArray | None  # (steps+1, n_bound) exact reaction [N]
    newton_iterations: npt.NDArray[np.int64]
    active_set_changes: npt.NDArray[np.int64]
    runtime_s: float
    failed: bool = False
    failure: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def energy(self) -> FloatArray:
        return self.kinetic + self.potential

    @property
    def algorithmic_dissipation(self) -> FloatArray:
        """Cumulative ``W_ext + W_c - int D dt - (E - E_0)`` [J] (positive = numerical damping)."""
        return (
            self.external_work
            + self.contact_work
            - self.viscous_work
            - (self.energy - self.energy[0])
        )


# --------------------------------------------------------------------------
# Momentum diagnostics
# --------------------------------------------------------------------------


def linear_momentum(M: sp.spmatrix, v: FloatArray) -> FloatArray:
    """``P = (e_x^T M v, e_y^T M v)`` [kg m/s] for interleaved dofs."""
    Mv = M @ v
    return np.array([Mv[0::2].sum(), Mv[1::2].sum()])


def angular_momentum(
    M: sp.spmatrix, X: FloatArray, u: FloatArray, v: FloatArray, origin=(0.0, 0.0)
) -> float:
    """``L_z = sum_ab m_ab (x_a - o) x v_b`` [kg m^2/s] at current positions ``x = X + u``."""
    x = X + u
    r = np.empty_like(x)
    r[0::2] = -(x[1::2] - origin[1])
    r[1::2] = x[0::2] - origin[0]
    return float(r @ (M @ v))


# --------------------------------------------------------------------------
# Integrator
# --------------------------------------------------------------------------


def _factor(A: sp.spmatrix) -> Callable[[FloatArray], FloatArray]:
    return spla.factorized(sp.csc_matrix(A))


def consistent_initial_acceleration(
    system: SemiDiscreteSystem, u0: FloatArray, v0: FloatArray, t0: float = 0.0
) -> FloatArray:
    """``a_0 = M^{-1} (f_ext(t0) - f(u0, v0, t0))`` (no active exact constraints at t0)."""
    rhs = system.external_force(t0) - system.internal_force(u0, v0, t0)
    return _factor(system.mass)(rhs)


class _Step:
    """Scheme kinematics and alpha-level residual for one step from state ``n``."""

    def __init__(self, system, M, scheme: Scheme, dt, u, v, a, tf, fext_f):
        self.system, self.M, self.s, self.dt = system, M, scheme, dt
        self.u, self.v, self.a, self.tf, self.fext_f = u, v, a, tf, fext_f

    def kinematics(self, u1: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``(v_{n+1}, a_{n+1})`` from ``u_{n+1}`` (Newmark relations)."""
        b, g, dt = self.s.beta, self.s.gamma, self.dt
        a1 = (u1 - self.u - dt * self.v) / (b * dt * dt) - (0.5 / b - 1.0) * self.a
        v1 = self.v + dt * ((1.0 - g) * self.a + g * a1)
        return v1, a1

    def residual(self, u1, v1, a1):
        """``M a_{n+1-am} + f(u_{n+1-af}, v_{n+1-af}) - f_ext(t_{n+1-af})`` and the alpha-level state."""
        am, af = self.s.alpha_m, self.s.alpha_f
        uf = (1.0 - af) * u1 + af * self.u
        vf = (1.0 - af) * v1 + af * self.v
        a_m = (1.0 - am) * a1 + am * self.a
        return (
            self.M @ a_m + self.system.internal_force(uf, vf, self.tf) - self.fext_f,
            uf,
            vf,
        )


def integrate(
    system: SemiDiscreteSystem,
    scheme: Scheme,
    u0: npt.ArrayLike,
    v0: npt.ArrayLike,
    dt: float,
    n_steps: int,
    *,
    bounds: BoundConstraint | None = None,
    newton: NewtonOptions | None = None,
    a0: npt.ArrayLike | None = None,
    t0: float = 0.0,
    raise_on_failure: bool = True,
    store_every: int = 1,
) -> Trajectory:
    """Integrate ``n_steps`` steps of size ``dt`` [s] with ``scheme``.

    ``a0`` defaults to :func:`consistent_initial_acceleration`; with exact
    bounds the initial state must satisfy them strictly or with zero reaction.
    On a non-converged step the run stops: ``StepFailure`` is raised unless
    ``raise_on_failure=False``, in which case the truncated trajectory is
    returned with ``failed=True`` and the reason.
    """
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and > 0")
    if n_steps < 1 or store_every < 1:
        raise ValueError("n_steps and store_every must be >= 1")
    newton = NewtonOptions() if newton is None else newton
    am, af, beta, gamma = scheme.alpha_m, scheme.alpha_f, scheme.beta, scheme.gamma
    M = sp.csr_matrix(system.mass)
    u = np.array(u0, dtype=np.float64)
    v = np.array(v0, dtype=np.float64)
    n = u.size
    a = (
        consistent_initial_acceleration(system, u, v, t0)
        if a0 is None
        else np.array(a0, dtype=np.float64)
    )
    if bounds is not None and np.any(u[bounds.dofs] < bounds.lower - 1e-14):
        raise ValueError("initial state violates the exact unilateral bounds")

    nb = 0 if bounds is None else bounds.dofs.size
    lam = np.zeros(nb)
    active = np.zeros(nb, dtype=bool)

    def energy_terms(u_, v_):
        return 0.5 * float(v_ @ (M @ v_)), float(system.stored_energy(u_))

    ts, us, vs, as_ = [t0], [u.copy()], [v.copy()], [a.copy()]
    kin, pot = energy_terms(u, v)
    K_hist, V_hist = [kin], [pot]
    fe_prev = system.external_force(t0)
    D_hist, Wv, We, Wc = [float(system.dissipation_rate(u, v))], [0.0], [0.0], [0.0]
    lam_hist = [lam.copy()]
    iters: list[int] = []
    changes: list[int] = []
    wv = we = wc = 0.0
    failed, reason = False, ""
    start = time.perf_counter()
    c_m = (1.0 - am) / (beta * dt * dt)
    c_u = 1.0 - af
    c_v = (1.0 - af) * gamma / (beta * dt)

    t = t0
    for step in range(n_steps):
        t1 = t + dt
        tf = (1.0 - af) * t1 + af * t
        fext_f = system.external_force(tf)

        st = _Step(system, M, scheme, dt, u, v, a, tf, fext_f)
        kinematics, residual = st.kinematics, st.residual

        # Predictor: constant acceleration (a_{n+1} = a_n) displacement.
        u1 = u + dt * v + 0.5 * dt * dt * a
        if bounds is not None:
            u1[bounds.dofs] = np.maximum(u1[bounds.dofs], bounds.lower)
        lam1 = lam.copy()
        act1 = active.copy()
        n_change = 0
        converged = False
        it = 0
        # Scale-aware force reference: inertial (incl. momentum change over
        # one step), internal and external force magnitudes at step start.
        f_ref = max(
            float(np.max(np.abs(M @ a))),
            float(np.max(np.abs(M @ v))) / dt,
            float(np.max(np.abs(system.internal_force(u, v, t)))),
            float(np.max(np.abs(fext_f))),
            1e-300,
        )
        error = ""
        try:
            for it in range(1, newton.max_iter + 1):
                v1, a1 = kinematics(u1)
                R, uf, vf = residual(u1, v1, a1)
                J = c_m * M + system.tangent(uf, vf, tf, c_u, c_v)
                if bounds is None:
                    r_norm = float(np.max(np.abs(R)))
                    du = -_factor(J)(R)
                    if newton.line_search:
                        s, r0 = 1.0, float(np.linalg.norm(R))
                        for _ in range(20):
                            try:
                                u_try = u1 + s * du
                                v_t, a_t = kinematics(u_try)
                                R_try = residual(u_try, v_t, a_t)[0]
                                ok = (
                                    np.all(np.isfinite(R_try))
                                    and np.linalg.norm(R_try) <= (1.0 - 1e-4 * s) * r0
                                )
                            except (ValueError, ArithmeticError):
                                ok = False
                            if ok or r0 == 0.0:
                                break
                            s *= 0.5
                        du = s * du
                    u1 = u1 + du
                    if r_norm <= newton.rtol * f_ref + newton.atol and np.max(
                        np.abs(du)
                    ) <= newton.utol + newton.rtol * max(
                        1.0, float(np.max(np.abs(u1)))
                    ):
                        converged = True
                        break
                else:
                    # Primal-dual active set: R(u) - G^T lam = 0, complementarity on bounds.
                    d, lo = bounds.dofs, bounds.lower
                    lam_full = np.zeros(n)
                    lam_full[d] = lam1
                    Rc = R - lam_full
                    cpen = max(float(np.max(np.abs(J.diagonal()[d]))), 1e-300)
                    new_act = (lam1 - cpen * (u1[d] - lo)) > 0.0
                    if it > 1 and np.any(new_act != act1):
                        n_change += int(np.count_nonzero(new_act != act1))
                    act1 = new_act
                    fixed = d[act1]
                    free = np.setdiff1d(np.arange(n), fixed, assume_unique=False)
                    du = np.zeros(n)
                    du[fixed] = lo[act1] - u1[fixed]
                    J = sp.csr_matrix(J)
                    rhs = -R[free] - J[free][:, fixed] @ du[fixed]
                    du[free] = _factor(J[free][:, free])(rhs)
                    u_new = u1 + du
                    # Reaction from the linearized balance at the active dofs.
                    R_lin_active = R[fixed] + J[fixed] @ du
                    lam_new = np.zeros(nb)
                    lam_new[act1] = R_lin_active
                    feas = np.all(lam_new[act1] >= -newton.rtol * f_ref) and np.all(
                        u_new[d[~act1]] >= lo[~act1] - newton.utol
                    )
                    r_norm = float(np.max(np.abs(Rc)))
                    u1, lam1 = u_new, lam_new
                    if (
                        it > 1
                        and not np.any(((lam1 - cpen * (u1[d] - lo)) > 0.0) != act1)
                        and feas
                        and r_norm <= newton.rtol * f_ref + newton.atol
                        and np.max(np.abs(du))
                        <= newton.utol
                        + newton.rtol * max(1.0, float(np.max(np.abs(u1))))
                    ):
                        converged = True
                        break
        except (ValueError, ArithmeticError) as exc:  # inadmissible state (e.g. J <= 0)
            converged, error = False, f": {exc}"
        if not converged or not np.all(np.isfinite(u1)):
            failed = True
            reason = f"step {step + 1} (t={t1:.6g} s) did not converge in {it} Newton iterations{error}"
            if raise_on_failure:
                raise StepFailure(reason)
            break
        v1, a1 = kinematics(u1)
        if bounds is not None:
            # Final reaction from the converged residual (consistent nodal reaction).
            R = residual(u1, v1, a1)[0]
            lam1 = np.where(act1, R[bounds.dofs], 0.0)
            wc += float(lam1 @ (u1[bounds.dofs] - u[bounds.dofs]))
        D1 = float(system.dissipation_rate(u1, v1))
        fe1 = system.external_force(t1)
        # Mean-state (midpoint-in-time) quadrature of the viscous power: second
        # order for every scheme, and the exact discrete identity for linear
        # trapezoidal Newmark and for the viscous part of the midpoint rule.
        wv += dt * float(system.dissipation_rate(0.5 * (u + u1), 0.5 * (v + v1)))
        we += 0.5 * float((fe_prev + fe1) @ (u1 - u))
        fe_prev = fe1
        u, v, a, t = u1, v1, a1, t1
        lam, active = lam1, act1
        iters.append(it)
        changes.append(n_change)
        if (step + 1) % store_every == 0 or step + 1 == n_steps:
            kin, pot = energy_terms(u, v)
            ts.append(t)
            us.append(u.copy())
            vs.append(v.copy())
            as_.append(a.copy())
            K_hist.append(kin)
            V_hist.append(pot)
            D_hist.append(D1)
            Wv.append(wv)
            We.append(we)
            Wc.append(wc)
            lam_hist.append(lam.copy())

    return Trajectory(
        scheme=scheme,
        dt=dt,
        t=np.array(ts),
        u=np.array(us),
        v=np.array(vs),
        a=np.array(as_),
        kinetic=np.array(K_hist),
        potential=np.array(V_hist),
        dissipation_rate=np.array(D_hist),
        viscous_work=np.array(Wv),
        external_work=np.array(We),
        contact_work=np.array(Wc),
        reaction=None if bounds is None else np.array(lam_hist),
        newton_iterations=np.array(iters, dtype=np.int64),
        active_set_changes=np.array(changes, dtype=np.int64),
        runtime_s=time.perf_counter() - start,
        failed=failed,
        failure=reason,
    )
