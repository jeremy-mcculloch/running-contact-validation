"""Tangential shoe-ground friction laws: pure-Python reference (FE-11).

**Status:** exact Coulomb friction (``"coulomb"``) is the approved
production law (``docs/scientific_specification.md`` Section 32). The FE-10
backend implements it, and this module is its independent pure-Python
reference. The regularized law is kept only as a verification baseline, and
the tangential penalty is not adopted. The shoe component refuses both. No
coefficient value is approved: ``mu`` must come from independent tribology
tests (``docs/friction_model_selection.md`` Section 6). Every coefficient used with this module in
the repository is **synthetic** and labelled as such. None is an outsole
property, and none may be fitted to measured running GRFs, moments, COP or
force-derived events (Section 1).

The module is pure NumPy/SciPy. It is a serial prototype for small
lumped-node systems, in the same role as the FE-05 and FE-08 prototypes.
``FrictionLaw`` is also the friction input of the shoe component
(``ContactConfiguration.friction``).

Conventions (SI units, lab frame ``L`` of Sections 3 and 27)
------------------------------------------------------------
* The ground is flat and rigid with unit normal ``n`` (into the admissible
  half-space) and tangent ``t = (n_y, -n_x)`` (forward ``+x`` on level
  ground). It may translate tangentially with constant lab velocity ``v_g``
  (treadmill belt, :class:`~running_contact_validation.contact.ground_motion.GroundMotion`).
* At contact node ``k`` with lab position ``x_k = X_k + u_k``:

      g_k      = (x_k - p(t)) . n                       normal gap [m] (> 0 open)
      s_k      = (x_k - p(t)) . t                       belt-material coordinate [m]
      Delta s_k = s_k(t_{n+1}) - s_k(t_n)
               = (u_k,n+1 - u_k,n) . t - (v_g . t) dt   slip increment over a step [m]

  ``Delta s / dt`` is the step-average slip rate ``v_slip = (v - v_g) . t``
  of Section 27. It is Galilean invariant.
* Reactions are **ground-on-shoe consistent nodal forces** [N] (the
  convention of the exact normal contact, Section 26):
  ``f_k = lambda_n,k n + lambda_t,k t``, ``lambda_n >= 0`` compressive. The
  shoe-on-ground force is ``-f_k`` (action-reaction).
* Frictional power on the shoe in the belt frame is ``lambda_t v_slip``. The
  frictional dissipation is ``D_f = -lambda_t v_slip >= 0`` (Section 27); the
  discrete per-step value is ``-lambda_t Delta s``.

Candidate laws (:class:`FrictionLaw`)
-------------------------------------
``"frictionless"``
    ``lambda_t = 0``: the approved production model (Section 26).
``"coulomb"`` (candidate A, set-valued)
    ``|lambda_t| <= mu lambda_n``; stick ``Delta s = 0`` when
    ``|lambda_t| < mu lambda_n``; slip ``lambda_t = -mu lambda_n sign(Delta s)``.
    Rate independent, with equal static and kinetic coefficient. It is solved
    exactly with the Alart-Curnier augmented-Lagrangian complementarity
    functions (stick / slip / open semismooth Newton), on the slip
    **increment**.
``"regularized"`` (candidate B, single valued)
    ``lambda_t = -mu lambda_n phi(v_slip / eps_v)`` with the step-average slip
    rate ``v_slip = Delta s/dt`` and an odd, increasing shape ``|phi| < 1``:
    ``"algebraic"``: ``phi(w) = w / sqrt(1 + w^2)``; ``"tanh"``:
    ``phi(w) = tanh(w)``. It is smooth in the slip rate. A sustained
    sub-threshold load ``|F| = q mu lambda_n`` gives a steady creep rate
    ``eps_v phi^{-1}(q)`` instead of stick.
``"tangential_penalty"`` (candidate C, elastoplastic regularization)
    Return mapping ``lambda_t = proj_[-mu lambda_n, mu lambda_n](lambda_t,n - k_t Delta s)``.
    Stick is elastic with tangential penalty stiffness ``k_t`` [N/m per
    node]; the tangential penalty stores ``lambda_t^2 / (2 k_t)`` and only
    the plastic part dissipates. ``lambda_t,n`` is the converged reaction of
    the previous step.

In all three, the normal condition stays the exact Signorini condition of
Section 26 (``0 <= lambda_n _|_ g >= 0``). The friction bound uses the
current normal reaction, so friction cannot make ``lambda_n`` tensile, and
an open node carries ``lambda_t = 0``.

Discrete problem (:func:`integrate_friction`)
---------------------------------------------
The benchmark system is linear apart from contact: constant mass ``M``,
damping ``C`` and stiffness ``K`` on interleaved nodal dofs
``[x0, y0, x1, y1, ...]``, with a prescribed external force ``f_ext(t)``. The
dynamic step is the approved generalized-alpha scheme (Section 29; default
``rho_inf = 0.8``), with the reaction at the alpha level as in the FE-10
backend:

    M a_{n+1-am} + C v_{n+1-af} + K u_{n+1-af} = f_ext(t_{n+1-af}) + G_n^T lambda_n + G_t^T lambda_t

The contact conditions are imposed on ``u_{n+1}``. The quasi-static mode
(``quasi_static=True``) solves ``K u_{n+1} = f_ext(t_{n+1}) + G^T lambda``
with the same contact conditions. The complementarity functions, with
augmentation ``r > 0`` and ``xi = lambda_n - r g``, are:

    C_n = lambda_n - max(0, xi)
    C_t = lambda_t - proj_[-mu max(0, xi), mu max(0, xi)](lambda_t - r Delta s)     (Coulomb)
    C_t = lambda_t + mu max(0, xi) phi(Delta s / (dt eps_v))                         (regularized)
    C_t = lambda_t - proj_[-mu max(0, xi), mu max(0, xi)](lambda_t,n - k_t Delta s)  (penalty)

They are solved monolithically with ``u_{n+1}`` by semismooth Newton using
the generalized Jacobian. The tangent is **nonsymmetric** whenever a node
slips (the slip row depends on ``lambda_n``). Convergence requires an
unchanged stick/slip/open set and ``||R||_inf <= rtol F_ref + atol`` on every
row, with the scale-aware ``F_ref`` of Section 29. An unconverged step stops
the run and is flagged; nothing is clipped or regularized.

Energy bookkeeping, cumulative [J]
----------------------------------
``E = 1/2 v^T M v + 1/2 u^T K u + sum lambda_t^2/(2 k_t)`` (the last term
only for the tangential penalty). The per-step contributions are:

* the external work, by the trapezoidal rule;
* the viscous work, by mean-state quadrature;
* the normal contact work ``lambda_n Delta g``;
* the friction work in the belt frame ``lambda_t Delta s``;
* the belt-drive work ``lambda_t (v_g . t) dt``.

The frictional dissipation is ``D_f = -W_friction - Delta E_t`` (``E_t`` the
tangential penalty energy), with the alpha-level reactions. It is
nonnegative step by step by construction. The same quantity evaluated with
the momentum-consistent step averages ``f_bar`` of Section 31 is also
reported. The algorithmic dissipation is the remainder
``D_alg = W_ext + sum f_bar . Delta x - W_visc - (E - E_0)``, with the
contact work of the step averages (Section 30). It is reported separately
from ``D_f``, as Section 29 requires.

Units: m, s, kg, N, J, W.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.solvers.implicit_dynamics import Scheme

__all__ = [
    "FRICTION_LAWS",
    "OPEN",
    "REGULARIZED_SHAPES",
    "SLIP",
    "STICK",
    "ContactBenchmarkSystem",
    "FrictionLaw",
    "FrictionNewtonOptions",
    "FrictionStepFailure",
    "FrictionTrajectory",
    "cone_projection",
    "integrate_friction",
    "regularized_creep_rate",
    "regularized_shape",
    "regularized_shape_derivative",
]

FloatArray = npt.NDArray[np.float64]

FRICTION_LAWS = ("frictionless", "coulomb", "regularized", "tangential_penalty")
REGULARIZED_SHAPES = ("algebraic", "tanh")

OPEN, STICK, SLIP = 0, 1, 2


# --------------------------------------------------------------------------
# Pointwise laws
# --------------------------------------------------------------------------


def regularized_shape(w: npt.ArrayLike, shape: str = "algebraic") -> FloatArray:
    """Odd, increasing shape ``phi(w)`` with ``|phi| < 1`` and ``phi'(0) = 1``."""
    w = np.asarray(w, dtype=np.float64)
    if shape == "algebraic":
        return w / np.sqrt(1.0 + w * w)
    if shape == "tanh":
        return np.tanh(w)
    raise ValueError(f"unknown regularized shape {shape!r}; use {REGULARIZED_SHAPES}")


def regularized_shape_derivative(
    w: npt.ArrayLike, shape: str = "algebraic"
) -> FloatArray:
    """``phi'(w)``."""
    w = np.asarray(w, dtype=np.float64)
    if shape == "algebraic":
        return (1.0 + w * w) ** -1.5
    if shape == "tanh":
        return 1.0 - np.tanh(w) ** 2
    raise ValueError(f"unknown regularized shape {shape!r}; use {REGULARIZED_SHAPES}")


def regularized_creep_rate(
    q: npt.ArrayLike, eps_v: float, shape: str = "algebraic"
) -> FloatArray:
    """Steady slip rate ``eps_v phi^{-1}(q)`` [m/s] under a load ratio ``q = |F|/(mu lambda_n) < 1``.

    This is the creep that the regularized law gives in place of stick.
    """
    q = np.asarray(q, dtype=np.float64)
    if np.any(np.abs(q) >= 1.0):
        raise ValueError("load ratio must satisfy |q| < 1 (sub-threshold)")
    if shape == "algebraic":
        return eps_v * q / np.sqrt(1.0 - q * q)
    if shape == "tanh":
        return eps_v * np.arctanh(q)
    raise ValueError(f"unknown regularized shape {shape!r}; use {REGULARIZED_SHAPES}")


def cone_projection(trial: npt.ArrayLike, radius: npt.ArrayLike) -> FloatArray:
    """Projection of a tangential force onto the 2D friction cone ``[-radius, radius]``."""
    r = np.maximum(np.asarray(radius, dtype=np.float64), 0.0)
    return np.clip(np.asarray(trial, dtype=np.float64), -r, r)


@dataclass(frozen=True)
class FrictionLaw:
    """One candidate tangential law with **synthetic** benchmark parameters.

    ``mu`` [-] is the friction coefficient, ``eps_v`` [m/s] the
    regularization velocity of ``"regularized"`` and ``k_t`` [N/m] the
    per-node tangential penalty stiffness of ``"tangential_penalty"``.
    ``provenance`` must say where a value comes from; it defaults to
    ``"synthetic"``. These are benchmark values only (see the module
    docstring).
    """

    kind: str = "frictionless"
    mu: float = 0.0
    shape: str = "algebraic"
    eps_v: float | None = None
    k_t: float | None = None
    provenance: str = "synthetic"

    def __post_init__(self) -> None:
        if self.kind not in FRICTION_LAWS:
            raise ValueError(f"unknown friction law {self.kind!r}; use {FRICTION_LAWS}")
        if not (math.isfinite(self.mu) and self.mu >= 0.0):
            raise ValueError("mu must be finite and >= 0")
        if self.kind == "frictionless" and self.mu != 0.0:
            raise ValueError("the frictionless law has mu = 0")
        if self.kind == "regularized":
            if self.shape not in REGULARIZED_SHAPES:
                raise ValueError(f"unknown regularized shape {self.shape!r}")
            if self.eps_v is None or not (math.isfinite(self.eps_v) and self.eps_v > 0):
                raise ValueError("the regularized law needs eps_v > 0 [m/s]")
        if self.kind == "tangential_penalty" and (
            self.k_t is None or not (math.isfinite(self.k_t) and self.k_t > 0)
        ):
            raise ValueError("the tangential penalty law needs k_t > 0 [N/m]")
        if not self.provenance:
            raise ValueError("provenance must be stated")

    @classmethod
    def frictionless(cls) -> FrictionLaw:
        return cls("frictionless", 0.0)

    @classmethod
    def coulomb(cls, mu: float, provenance: str = "synthetic") -> FrictionLaw:
        return cls("coulomb", mu, provenance=provenance)

    @classmethod
    def regularized(
        cls,
        mu: float,
        eps_v: float,
        shape: str = "algebraic",
        provenance: str = "synthetic",
    ) -> FrictionLaw:
        return cls("regularized", mu, shape=shape, eps_v=eps_v, provenance=provenance)

    @classmethod
    def tangential_penalty(
        cls, mu: float, k_t: float, provenance: str = "synthetic"
    ) -> FrictionLaw:
        return cls("tangential_penalty", mu, k_t=k_t, provenance=provenance)

    @property
    def name(self) -> str:
        if self.kind == "regularized":
            return f"regularized-{self.shape}(mu={self.mu:g},eps_v={self.eps_v:g})"
        if self.kind == "tangential_penalty":
            return f"tangential-penalty(mu={self.mu:g},k_t={self.k_t:g})"
        if self.kind == "coulomb":
            return f"coulomb(mu={self.mu:g})"
        return "frictionless"


# --------------------------------------------------------------------------
# Benchmark system and integrator
# --------------------------------------------------------------------------


@dataclass
class ContactBenchmarkSystem:
    """Linear lumped-node system in unilateral frictional contact with the ground.

    ``mass``, ``damping`` and ``stiffness`` are ``(n, n)`` arrays on interleaved
    dofs (``n = 2 N``). ``reference_positions`` (n,) gives the lab reference
    coordinates [m], so ``x = X + u``. ``contact_nodes`` lists the node indices
    that can touch the ground. ``external_force(t)`` returns the prescribed
    lab-frame force [N] (n,).
    """

    mass: FloatArray
    damping: FloatArray
    stiffness: FloatArray
    reference_positions: FloatArray
    contact_nodes: npt.NDArray[np.int64]
    external_force: Callable[[float], FloatArray]
    ground: GroundMotion

    def __post_init__(self) -> None:
        self.mass = np.asarray(self.mass, dtype=np.float64)
        self.damping = np.asarray(self.damping, dtype=np.float64)
        self.stiffness = np.asarray(self.stiffness, dtype=np.float64)
        self.reference_positions = np.asarray(
            self.reference_positions, dtype=np.float64
        )
        self.contact_nodes = np.asarray(self.contact_nodes, dtype=np.int64)
        n = self.reference_positions.size
        if n % 2 or self.reference_positions.ndim != 1:
            raise ValueError("reference_positions must be a 1D interleaved array")
        for name in ("mass", "damping", "stiffness"):
            if getattr(self, name).shape != (n, n):
                raise ValueError(f"{name} must be ({n}, {n})")
        if self.contact_nodes.ndim != 1 or np.unique(self.contact_nodes).size != (
            self.contact_nodes.size
        ):
            raise ValueError("contact_nodes must be unique node indices")
        if np.any(self.contact_nodes < 0) or np.any(self.contact_nodes >= n // 2):
            raise ValueError("contact node index out of range")
        if not self.ground.is_tangential:
            raise ValueError("only tangentially moving (belt) ground is supported")

    @property
    def n_dofs(self) -> int:
        return self.reference_positions.size

    def operators(self) -> tuple[FloatArray, FloatArray]:
        """``(G_n, G_t)`` (m, n): normal and tangential rows of the contact nodes."""
        m, n = self.contact_nodes.size, self.n_dofs
        Gn, Gt = np.zeros((m, n)), np.zeros((m, n))
        nv, tv = np.asarray(self.ground.normal), np.asarray(self.ground.tangent)
        for k, i in enumerate(self.contact_nodes):
            Gn[k, 2 * i : 2 * i + 2] = nv
            Gt[k, 2 * i : 2 * i + 2] = tv
        return Gn, Gt

    def contact_positions(self, u: FloatArray) -> FloatArray:
        """Lab positions (m, 2) of the contact nodes."""
        x = (self.reference_positions + u).reshape(-1, 2)
        return x[self.contact_nodes]


@dataclass(frozen=True)
class FrictionNewtonOptions:
    """Semismooth Newton settings (benchmark values, not approved tolerances).

    For the piecewise-linear laws (frictionless, Coulomb, tangential penalty)
    on a linear system, each full-step Newton iterate is determined by its
    stick/slip/open set. A repeated set is therefore an exact cycle. Cycling
    occurs mainly with a large augmentation ``r``.

    The first attempt uses full steps with the initial ``r``. If it detects a
    cycle or reaches the iteration limit, the step restarts from the same
    predictor with a backtracking line search on ``||C(z)||_2``: first with
    ``r``, then with ``r / augmentation_reduction^j`` for
    ``j = 1..augmentation_restarts``. The converged solution does not depend
    on ``r`` or on the globalization: the complementarity functions vanish
    exactly when the contact law holds, for every ``r > 0``.
    """

    rtol: float = 1e-10
    atol: float = 1e-12
    max_iter: int = 50
    augmentation: float | None = None  # r [N/m]; default max |diag| of the step matrix
    augmentation_restarts: int = 3
    augmentation_reduction: float = 10.0


class FrictionStepFailure(RuntimeError):
    """A step did not converge (reported, never silently accepted)."""


@dataclass
class FrictionTrajectory:
    """Time history and diagnostics of :func:`integrate_friction`.

    Reactions are alpha-level (dynamic) or static nodal ground-on-shoe forces
    at grid times; ``force_average`` holds the momentum-consistent step
    averages of Section 31 (dynamic mode, (steps, m, 2), lab components).
    """

    law: FrictionLaw
    scheme: Scheme | None  # None for quasi-static
    dt: float
    t: FloatArray
    u: FloatArray
    v: FloatArray
    normal_reaction: FloatArray  # (steps+1, m) [N]
    tangential_reaction: FloatArray  # (steps+1, m) [N]
    status: npt.NDArray[np.int64]  # (steps+1, m): OPEN / STICK / SLIP
    slip_increment: FloatArray  # (steps, m) [m]
    force_average: FloatArray | None  # (steps, m, 2) [N]
    kinetic: FloatArray
    potential: FloatArray  # elastic + tangential penalty [J]
    tangential_energy: FloatArray  # tangential penalty part [J]
    external_work: FloatArray
    viscous_work: FloatArray
    normal_work: FloatArray
    friction_work: FloatArray  # sum lambda_t Delta s (belt frame), <= 0
    belt_work: FloatArray  # sum lambda_t (v_g . t) dt
    average_contact_work: FloatArray  # sum f_bar . Delta x (lab; dynamic) [J]
    average_friction_work: FloatArray  # sum f_bar_t Delta s (belt frame; dynamic) [J]
    newton_iterations: npt.NDArray[np.int64]  # per step, all attempts
    augmentation_restarts: npt.NDArray[np.int64]  # per step
    augmentation: float  # initial r [N/m]
    runtime_s: float
    failed: bool = False
    failure: str = ""
    ground_normal: tuple[float, float] = (0.0, 1.0)

    @property
    def energy(self) -> FloatArray:
        return self.kinetic + self.potential

    @property
    def friction_dissipation(self) -> FloatArray:
        """Cumulative ``D_f = -W_friction - (E_t - E_t,0)`` [J] (>= 0)."""
        return -self.friction_work - (
            self.tangential_energy - self.tangential_energy[0]
        )

    @property
    def average_friction_dissipation(self) -> FloatArray:
        """Cumulative ``-sum f_bar_t Delta s - (E_t - E_t,0)`` [J] from the step averages.

        Equal to :attr:`friction_dissipation` in quasi-static mode. In dynamic
        mode the momentum-consistent averages carry the decaying
        generalized-alpha tail after stick/slip events (Section 31), so a
        single step can be slightly negative. The cumulative value converges
        to the same dissipation as ``dt -> 0``.
        """
        return -self.average_friction_work - (
            self.tangential_energy - self.tangential_energy[0]
        )

    @property
    def algorithmic_dissipation(self) -> FloatArray:
        """Cumulative ``W_ext + W_contact,lab - W_visc - (E - E_0)`` [J].

        The contact work uses the momentum-consistent step averages,
        ``sum f_bar . Delta x`` (Sections 30-31), in dynamic mode, and the
        static reactions in quasi-static mode. With the alpha-level reactions
        the exact-contact impact work is not consistent with the discrete
        momentum, and the remainder does not vanish as ``dt -> 0``.
        """
        return (
            self.external_work
            + self.average_contact_work
            - self.viscous_work
            - (self.energy - self.energy[0])
        )

    @property
    def lab_contact_work(self) -> FloatArray:
        """Cumulative lab-frame contact work ``W_n + W_friction + W_belt`` [J]."""
        return self.normal_work + self.friction_work + self.belt_work

    def contact_forces(self, step: int) -> FloatArray:
        """Ground-on-shoe nodal forces (m, 2) at grid time index ``step``."""
        n = np.asarray(self.ground_normal)
        tg = np.array([n[1], -n[0]])
        return (
            self.normal_reaction[step][:, None] * n
            + self.tangential_reaction[step][:, None] * tg
        )


def _tangential_rows(
    law: FrictionLaw,
    lam_n: float,
    lam_t: float,
    lam_t_old: float,
    xi: float,
    ds: float,
    r: float,
    dt: float,
) -> tuple[float, float, float, float, float, int]:
    """Tangential residual ``C_t`` and its partials.

    Returns ``(C_t, dC_t/dlam_t, dC_t/dlam_n, dC_t/dg, dC_t/dDelta s, status)``.
    ``g`` enters only through ``xi = lam_n - r g``.
    """
    if xi <= 0.0:
        return lam_t, 1.0, 0.0, 0.0, 0.0, OPEN
    mu = law.mu
    if law.kind == "frictionless" or mu == 0.0:
        return lam_t, 1.0, 0.0, 0.0, 0.0, STICK if lam_n > 0 else OPEN
    if law.kind == "regularized":
        w = ds / (dt * law.eps_v)
        phi = float(regularized_shape(w, law.shape))
        dphi = float(regularized_shape_derivative(w, law.shape))
        # C_t = lam_t + mu xi phi;  dxi/dlam_n = 1, dxi/dg = -r.
        return (
            lam_t + mu * xi * phi,
            1.0,
            mu * phi,
            -mu * r * phi,
            mu * xi * dphi / (dt * law.eps_v),
            SLIP,
        )
    radius = mu * xi
    if law.kind == "coulomb":
        trial, d_trial_dlt, d_trial_dds = lam_t - r * ds, 1.0, -r
    else:  # tangential_penalty
        trial, d_trial_dlt, d_trial_dds = lam_t_old - law.k_t * ds, 0.0, -law.k_t
    if abs(trial) <= radius:
        # C_t = lam_t - trial
        return lam_t - trial, 1.0 - d_trial_dlt, 0.0, 0.0, -d_trial_dds, STICK
    sgn = 1.0 if trial > 0.0 else -1.0
    # C_t = lam_t - mu xi sgn
    return lam_t - radius * sgn, 1.0, -mu * sgn, mu * r * sgn, 0.0, SLIP


def _newton_step(
    law,
    A,
    R0,
    Gn,
    Gt,
    g0,
    u,
    u1,
    lam_n,
    lam_t,
    r,
    dt,
    vgt,
    tol,
    max_iter,
    detect_cycles,
    line_search,
):
    """Semismooth Newton for one step; returns ``(ok, u1, ln, lt, status, iters, reason)``."""
    n, m = A.shape[0], Gn.shape[0]

    def evaluate(u1, ln, lt, jacobian=True):
        g = g0 + Gn @ u1
        ds = Gt @ (u1 - u) - vgt * dt
        Ru = A @ u1 + R0 - Gn.T @ ln - Gt.T @ lt
        Cn = np.empty(m)
        Ct = np.empty(m)
        stat = np.empty(m, dtype=np.int64)
        J = None
        if jacobian:
            J = np.zeros((n + 2 * m, n + 2 * m))
            J[:n, :n] = A
            J[:n, n : n + m] = -Gn.T
            J[:n, n + m :] = -Gt.T
        for k in range(m):
            xi = ln[k] - r * g[k]
            rn = n + k
            if xi > 0.0:
                Cn[k] = r * g[k]
                if jacobian:
                    J[rn, :n] = r * Gn[k]
            else:
                Cn[k] = ln[k]
                if jacobian:
                    J[rn, rn] = 1.0
            ct, d_lt, d_ln, d_g, d_ds, s_k = _tangential_rows(
                law, ln[k], lt[k], lam_t[k], xi, ds[k], r, dt
            )
            Ct[k] = ct
            stat[k] = s_k
            if jacobian:
                rt = n + m + k
                J[rt, rt] = d_lt
                J[rt, rn] += d_ln
                J[rt, :n] += d_g * Gn[k] + d_ds * Gt[k]
        return np.concatenate([Ru, Cn, Ct]), J, stat

    ln, lt = lam_n.copy(), lam_t.copy()
    prev_status = None
    seen: set[bytes] = set()
    stat = np.zeros(m, dtype=np.int64)
    it = 0
    for it in range(1, max_iter + 1):
        res, J, stat = evaluate(u1, ln, lt)
        res_norm = float(np.max(np.abs(res))) if res.size else 0.0
        if (
            prev_status is not None
            and np.array_equal(stat, prev_status)
            and res_norm <= tol
        ):
            return True, u1, ln, lt, stat, it, ""
        key = stat.tobytes()
        if (
            detect_cycles
            and not line_search
            and prev_status is not None
            and not np.array_equal(stat, prev_status)
            and key in seen
        ):
            return False, u1, ln, lt, stat, it, ": stick/slip/open cycle"
        seen.add(key)
        prev_status = stat
        try:
            dz = np.linalg.solve(J, -res)
        except np.linalg.LinAlgError as exc:
            return False, u1, ln, lt, stat, it, f": singular Newton matrix ({exc})"
        if not np.all(np.isfinite(dz)):
            return False, u1, ln, lt, stat, it, ": non-finite Newton update"
        step = 1.0
        if line_search:
            # Backtracking on ||C(z)||_2 along the generalized Newton direction.
            r0 = float(np.linalg.norm(res))
            for _ in range(30):
                trial = evaluate(
                    u1 + step * dz[:n],
                    ln + step * dz[n : n + m],
                    lt + step * dz[n + m :],
                    jacobian=False,
                )[0]
                if float(np.linalg.norm(trial)) <= (1.0 - 1e-4 * step) * r0:
                    break
                step *= 0.5
        u1 = u1 + step * dz[:n]
        ln = ln + step * dz[n : n + m]
        lt = lt + step * dz[n + m :]
    return False, u1, ln, lt, stat, it, ""


def integrate_friction(
    system: ContactBenchmarkSystem,
    law: FrictionLaw,
    u0: npt.ArrayLike,
    v0: npt.ArrayLike,
    dt: float,
    n_steps: int,
    *,
    scheme: Scheme | None = None,
    quasi_static: bool = False,
    initial_reaction: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    newton: FrictionNewtonOptions | None = None,
    t0: float = 0.0,
    raise_on_failure: bool = True,
) -> FrictionTrajectory:
    """Integrate the frictional contact benchmark (see the module docstring).

    ``initial_reaction = (lambda_n0, lambda_t0)`` gives the nodal reactions
    at ``t0``. They enter the consistent initial acceleration and the
    momentum-consistent force averaging (dynamic mode), and they are the
    predictor and the tangential-penalty history. ``scheme`` defaults to
    generalized-alpha with ``rho_inf = 0.8`` (Section 29).
    """
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and > 0")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    newton = FrictionNewtonOptions() if newton is None else newton
    if quasi_static:
        scheme = None
    elif scheme is None:
        scheme = Scheme.generalized_alpha(0.8)
    n, m = system.n_dofs, system.contact_nodes.size
    M, C, K = system.mass, system.damping, system.stiffness
    Gn, Gt = system.operators()
    ground = system.ground
    nvec = np.asarray(ground.normal)
    vgt = ground.tangential_velocity
    X = system.reference_positions

    u = np.array(u0, dtype=np.float64)
    v = np.array(v0, dtype=np.float64)
    if u.shape != (n,) or v.shape != (n,):
        raise ValueError(f"u0 and v0 must have shape ({n},)")
    if initial_reaction is None:
        lam_n, lam_t = np.zeros(m), np.zeros(m)
    else:
        lam_n = np.array(initial_reaction[0], dtype=np.float64).reshape(m)
        lam_t = np.array(initial_reaction[1], dtype=np.float64).reshape(m)
    if np.any(lam_n < 0.0) or np.any(
        np.abs(lam_t) > law.mu * lam_n * (1 + 1e-12) + 1e-300
    ):
        raise ValueError(
            "initial reaction violates lambda_n >= 0 or the friction bound"
        )

    def gaps(u_: FloatArray, t_: float) -> FloatArray:
        p = np.asarray(ground.surface_point(t_))
        return (X.reshape(-1, 2)[system.contact_nodes] - p) @ nvec + Gn @ u_

    if np.any(gaps(u, t0) < -1e-12):
        raise ValueError("initial state penetrates the ground")

    if quasi_static:
        a = np.zeros(n)
    else:
        rhs = system.external_force(t0) - K @ u - C @ v + Gn.T @ lam_n + Gt.T @ lam_t
        a = np.linalg.solve(M, rhs)

    status = np.where(lam_n > 0.0, STICK, OPEN).astype(np.int64)
    if scheme is not None:
        am, af, beta, gamma = scheme.alpha_m, scheme.alpha_f, scheme.beta, scheme.gamma
        c_m = (1.0 - am) / (beta * dt * dt)
        A = c_m * M + (1.0 - af) * K + (1.0 - af) * gamma / (beta * dt) * C
    else:
        am = af = 0.0
        beta = gamma = 1.0
        A = K.copy()
    r = newton.augmentation
    if r is None:
        r = float(np.max(np.abs(np.diag(A))))
    if not r > 0.0:
        raise ValueError("augmentation parameter must be > 0")

    k_t = law.k_t if law.kind == "tangential_penalty" else None

    def tang_energy(lt: FloatArray) -> float:
        return 0.0 if k_t is None else float(np.sum(lt * lt) / (2.0 * k_t))

    def kin(v_: FloatArray) -> float:
        return 0.0 if quasi_static else 0.5 * float(v_ @ (M @ v_))

    ts, us, vs = [t0], [u.copy()], [v.copy()]
    LN, LT, ST = [lam_n.copy()], [lam_t.copy()], [status.copy()]
    DS: list[FloatArray] = []
    FB: list[FloatArray] = []
    Ek, Ep, Et = (
        [kin(v)],
        [0.5 * float(u @ K @ u) + tang_energy(lam_t)],
        [tang_energy(lam_t)],
    )
    We, Wv, Wn, Wf, Wb, Wa, Waf = [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]
    iters: list[int] = []
    restarts: list[int] = []
    piecewise_linear = law.kind != "regularized"
    tvec = np.array([nvec[1], -nvec[0]])
    fhat = lam_n[:, None] * nvec + lam_t[:, None] * tvec  # Section 31 recursion state
    fe_prev = system.external_force(t0)
    du_prev = np.zeros(n)
    we = wv = wn = wf = wb = wa = waf = 0.0
    failed, reason = False, ""
    start = time.perf_counter()
    t = t0
    for step in range(n_steps):
        t1 = t + dt
        if scheme is not None:
            tf = (1.0 - af) * t1 + af * t

            def kinematics(u1_, u=u, v=v, a=a):
                a1_ = (u1_ - u - dt * v) / (beta * dt * dt) - (0.5 / beta - 1.0) * a
                v1_ = v + dt * ((1.0 - gamma) * a + gamma * a1_)
                return v1_, a1_

            v_z, a_z = kinematics(np.zeros(n))
            R0 = (
                M @ ((1.0 - am) * a_z + am * a)
                + C @ ((1.0 - af) * v_z + af * v)
                + K @ (af * u)
                - system.external_force(tf)
            )
            u1 = u + dt * v + 0.5 * dt * dt * a
            f_ref = max(
                float(np.max(np.abs(M @ a))),
                float(np.max(np.abs(M @ v))) / dt,
                float(np.max(np.abs(K @ u + C @ v))),
                float(np.max(np.abs(system.external_force(tf)))),
                1e-300,
            )
        else:
            fe1 = system.external_force(t1)
            R0 = -fe1
            # Secant predictor along the loading path. With u1 = u every node
            # that slipped in the last step would start exactly on the cone
            # boundary (a tie classified as stick), and the active set would
            # then grow by about one node per Newton iteration.
            u1 = u + du_prev
            f_ref = max(
                float(np.max(np.abs(fe1))), float(np.max(np.abs(K @ u))), 1e-300
            )
        g0 = gaps(np.zeros(n), t1)
        tol = newton.rtol * f_ref + newton.atol
        converged, reason, it_total, n_restart = False, "", 0, 0
        attempts = [(r, False)] + [
            (r * newton.augmentation_reduction ** (-j), True)
            for j in range(newton.augmentation_restarts + 1)
        ]
        for n_restart, (r_try, ls) in enumerate(attempts):
            converged, u1n, ln, lt, stat, it, reason = _newton_step(
                law,
                A,
                R0,
                Gn,
                Gt,
                g0,
                u,
                u1,
                lam_n,
                lam_t,
                r_try,
                dt,
                vgt,
                tol,
                newton.max_iter,
                piecewise_linear,
                ls,
            )
            it_total += it
            if converged:
                u1 = u1n
                break
        it = it_total
        if not converged:
            failed = True
            reason = (
                f"step {step + 1} (t={t1:.6g} s) did not converge in {it} "
                f"semismooth Newton iterations in {n_restart + 1} attempt(s){reason}"
            )
            if raise_on_failure:
                raise FrictionStepFailure(reason)
            break
        # Converged: the complementarity rows hold, so ln >= 0 and lt is in the cone.
        g = g0 + Gn @ u1
        ds = Gt @ (u1 - u) - vgt * dt
        if scheme is not None:
            v1, a1 = kinematics(u1)
            F1 = ln[:, None] * nvec + lt[:, None] * tvec
            fhat1 = (F1 - am * fhat) / (1.0 - am)
            fbar = (1.0 - gamma) * fhat + gamma * fhat1
            FB.append(fbar)
            fhat = fhat1
            dx = (u1 - u).reshape(-1, 2)[system.contact_nodes]
            wa += float(np.sum(fbar * dx))
            waf += float((fbar @ tvec) @ ds)
            wv += dt * float((0.5 * (v + v1)) @ (C @ (0.5 * (v + v1))))
        else:
            v1, a1 = (u1 - u) / dt, np.zeros(n)
            dx = (u1 - u).reshape(-1, 2)[system.contact_nodes]
            Fs = ln[:, None] * nvec + lt[:, None] * tvec
            wa += float(np.sum(Fs * dx))
            waf += float(lt @ ds)
        fe1 = system.external_force(t1)
        we += 0.5 * float((fe_prev + fe1) @ (u1 - u))
        fe_prev = fe1
        g_prev = gaps(u, t)
        wn += float(ln @ (g - g_prev))
        wf += float(lt @ ds)
        wb += float(np.sum(lt) * vgt * dt)
        du_prev = u1 - u
        u, v, a, t = u1, v1, a1, t1
        lam_n, lam_t = ln, lt
        status = stat
        iters.append(it)
        restarts.append(n_restart)
        ts.append(t)
        us.append(u.copy())
        vs.append(v.copy())
        LN.append(ln.copy())
        LT.append(lt.copy())
        ST.append(stat.copy())
        DS.append(ds.copy())
        et = tang_energy(lt)
        Ek.append(kin(v))
        Ep.append(0.5 * float(u @ K @ u) + et)
        Et.append(et)
        We.append(we)
        Wv.append(wv)
        Wn.append(wn)
        Wf.append(wf)
        Wb.append(wb)
        Wa.append(wa)
        Waf.append(waf)

    return FrictionTrajectory(
        law=law,
        scheme=scheme,
        dt=dt,
        t=np.array(ts),
        u=np.array(us),
        v=np.array(vs),
        normal_reaction=np.array(LN),
        tangential_reaction=np.array(LT),
        status=np.array(ST, dtype=np.int64),
        slip_increment=np.array(DS).reshape(-1, m),
        force_average=None if scheme is None else np.array(FB).reshape(-1, m, 2),
        kinetic=np.array(Ek),
        potential=np.array(Ep),
        tangential_energy=np.array(Et),
        external_work=np.array(We),
        viscous_work=np.array(Wv),
        normal_work=np.array(Wn),
        friction_work=np.array(Wf),
        belt_work=np.array(Wb),
        average_contact_work=np.array(Wa),
        average_friction_work=np.array(Waf),
        newton_iterations=np.array(iters, dtype=np.int64),
        augmentation_restarts=np.array(restarts, dtype=np.int64),
        augmentation=r,
        runtime_s=time.perf_counter() - start,
        failed=failed,
        failure=reason,
        ground_normal=ground.normal,
    )
