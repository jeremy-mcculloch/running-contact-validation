"""Shoe energy audit and semi-discrete impact-loss analysis (FE-13; pure NumPy/SciPy).

This module does not change any physics. It defines the energy ledger of a
:class:`~running_contact_validation.dynamics.shoe_component.ShoeResponse`
with explicit signs, and gives the tools used to explain the exact-contact
impact loss of the FE-10 model (``docs/fe13_energy_audit.md``):

* :class:`EnergyLedger` / :func:`energy_ledger`: every cumulative energy term
  of a shoe run, its sign convention and the balance identity.
* :func:`impact_compliance` and :func:`inelastic_impact_loss`: the Delassus
  (impact compliance) operator of a set of contact dofs and the energy that a
  perfectly inelastic (Moreau, restitution ``e = 0``) impact removes.
* :func:`event_driven_signorini`: an exact, event-driven solution of a
  *linear* semi-discrete system with one nodal Signorini constraint and the
  ``e = 0`` impact law. It is an independent semi-discrete reference with no
  time-step error, used to separate the semi-discrete impact loss from the
  loss added by the time discretization.

Energy ledger (all lab frame, cumulative from ``t_0``, joules)
----------------------------------------------------------------
Signs: a work term is the work done **on the shoe**; a dissipation term is
energy removed from the shoe and is positive when energy is removed::

    Delta K     = K - K_0                      kinetic (consistent mass, Newmark v)
    Delta V     = V - V_0                      foam hyperfoam + plate strain energy
    W_attach    = sum f_bar_A . Delta x        foot-on-shoe, at the attachment nodes
    W_grav      = sum m g . Delta x_G          gravity
    W_ground    = sum f_bar_c . Delta x        ground-on-shoe, at the contact nodes
    W_drive     = sum dt F_bar_ground . v_g    belt drive (0 on stationary ground)
    Delta E_c   = E_c - E_c,0                  penalty potential (0 for exact contact)
    W_visc      = sum dt D(z_mid, v_mid)       constitutive foam viscous dissipation
    D_c         = sum D_f                      modeled frictional dissipation
    L_c         = -(W_ground - W_drive + Delta E_c + D_c)
                                               unattributed contact loss (exact-contact
                                               constraint work, belt frame)
    D_alg       = W_attach + W_ground + W_grav - W_visc - (Delta K + Delta V)
                                               algorithmic (integrator) dissipation

The terms satisfy, identically,

    W_attach + W_grav + W_drive
        = Delta K + Delta V + Delta E_c + W_visc + D_c + L_c + D_alg.

Every term on the right except ``L_c`` and ``D_alg`` is computed from its own
constitutive source (mass operator, stored-energy form, dissipation-rate form,
friction law). ``L_c`` is the work of the contact reaction itself and
``D_alg`` the residual, so no source is counted twice. This identity is a
bookkeeping check only; the physical attribution is discussed in
``docs/fe13_energy_audit.md``.

Inelastic impact of a semi-discrete system
------------------------------------------
For a semi-discrete system ``M a + f(u, v) = r`` with unilateral nodal
constraints, an impact of the dof set ``I`` at approach velocities
``v_I^- < 0`` is a velocity jump ``Delta v = M^{-1} G^T Lambda`` (``G``
selects ``I``; finite forces such as elasticity and viscosity give no jump).
With the ``e = 0`` (perfectly inelastic) law ``v_I^+ = 0``::

    Lambda = -W^{-1} v_I^-,     W = G M^{-1} G^T     (Delassus operator)
    Delta K = -1/2 (v_I^-)^T W^{-1} v_I^-  <= 0.

Prescribed dofs (attachment nodes) and other bilateral constraints (the plate
tie, nodes already in contact) take impulses too; they are included by
computing ``W`` from the constrained mass (KKT) system. For one dof the loss
is ``1/2 m_eff v^2`` with ``m_eff = 1/(M^{-1})_kk``. For a consistent mass,
``m_eff`` scales with the element area, so the loss per impact vanishes
under mesh refinement at a fixed approach velocity.

Units: m, s, kg, N, J.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "DIAGNOSTIC_INCREMENTS",
    "LEDGER_TERMS",
    "EnergyLedger",
    "ImpactEvent",
    "SemiDiscreteImpactSolution",
    "energy_ledger",
    "event_driven_signorini",
    "impact_compliance",
    "inelastic_impact_loss",
]

FloatArray = npt.NDArray[np.float64]

#: Ledger term names, sign conventions and definitions (cumulative, lab frame).
LEDGER_TERMS: Mapping[str, str] = {
    "delta_kinetic": "K - K_0 (shoe kinetic energy, consistent mass) [J]",
    "delta_stored": "V - V_0 (foam hyperfoam + plate strain energy) [J]",
    "attachment_work": "work of the foot-on-shoe reaction, sum f_bar_A . dx [J]",
    "gravity_work": "work of gravity, sum m g . dx_G [J]",
    "ground_work": "work of the ground-on-shoe reaction (lab), sum f_bar_c . dx [J]",
    "drive_work": "belt-drive work sum dt F_bar . v_g (0 on stationary ground) [J]",
    "delta_contact_potential": "E_c - E_c,0 (penalty potential; 0 for exact contact) [J]",
    "viscous_dissipation": "constitutive viscous dissipation sum dt D(z_mid, v_mid) >= 0 [J]",
    "contact_dissipation": "modeled frictional dissipation sum D_f >= 0 [J]",
    "unattributed_contact_loss": "-(W_ground - W_drive + dE_c + D_c): contact constraint work [J]",
    "algorithmic_dissipation": "W_attach + W_ground + W_grav - W_visc - dE: integrator [J]",
}


#: Backend diagnostics (``ShoeStepResult.diagnostics``) that are per-step
#: increments; :func:`energy_ledger` accumulates them. ``plate_energy`` and
#: ``max_spurious_normal_velocity`` are end-of-step states.
DIAGNOSTIC_INCREMENTS: tuple[str, ...] = (
    "viscous_dissipation_secant",
    "ground_work_impact",
    "ground_work_release",
    "ground_work_persistent",
    "ground_work_open",
    "inelastic_impact_loss_all",
    "inelastic_impact_loss_first",
    "impacts",
    "reimpacts",
)


@dataclass(frozen=True)
class EnergyLedger:
    """Cumulative energy ledger of a shoe run (lab frame, joules; see module docstring).

    Every array has one entry per stored grid time. ``extra`` holds optional
    further cumulative terms (for example a foam/plate split of ``delta_stored``
    or an impact-loss estimate) that are reported but do not enter the
    identity.
    """

    time: FloatArray
    delta_kinetic: FloatArray
    delta_stored: FloatArray
    attachment_work: FloatArray
    gravity_work: FloatArray
    ground_work: FloatArray
    drive_work: FloatArray
    delta_contact_potential: FloatArray
    viscous_dissipation: FloatArray
    contact_dissipation: FloatArray
    unattributed_contact_loss: FloatArray
    algorithmic_dissipation: FloatArray
    extra: dict[str, FloatArray] = field(default_factory=dict)

    @property
    def supplied(self) -> FloatArray:
        """Energy supplied to the shoe by the prescribed loads: ``W_attach + W_grav + W_drive`` [J]."""
        return self.attachment_work + self.gravity_work + self.drive_work

    @property
    def accounted(self) -> FloatArray:
        """``dK + dV + dE_c + W_visc + D_c + L_c + D_alg`` [J]."""
        return (
            self.delta_kinetic
            + self.delta_stored
            + self.delta_contact_potential
            + self.viscous_dissipation
            + self.contact_dissipation
            + self.unattributed_contact_loss
            + self.algorithmic_dissipation
        )

    @property
    def closure_residual(self) -> FloatArray:
        """``supplied - accounted`` [J]; zero to round-off by construction (bookkeeping check)."""
        return self.supplied - self.accounted

    @property
    def total_loss(self) -> FloatArray:
        """All energy leaving the shoe mechanics: ``W_visc + D_c + L_c + D_alg`` [J]."""
        return (
            self.viscous_dissipation
            + self.contact_dissipation
            + self.unattributed_contact_loss
            + self.algorithmic_dissipation
        )

    def final(self) -> dict[str, float]:
        """End-of-run value of every term (and of ``extra``)."""
        out = {name: float(getattr(self, name)[-1]) for name in LEDGER_TERMS}
        out["closure_residual"] = float(self.closure_residual[-1])
        out["total_loss"] = float(self.total_loss[-1])
        out.update({k: float(v[-1]) for k, v in self.extra.items()})
        return out


def energy_ledger(
    response, extra: Mapping[str, npt.ArrayLike] | None = None
) -> EnergyLedger:
    """Build the :class:`EnergyLedger` of a ``ShoeResponse``.

    The terms are taken from the response arrays without modification;
    ``unattributed_contact_loss`` and ``algorithmic_dissipation`` use the
    response's own definitions, which are re-derived here as a check.

    Backend diagnostics recorded in ``response.extra["diagnostics"]``
    (Section 35) are added to ``extra`` automatically: the increments of
    :data:`DIAGNOSTIC_INCREMENTS` are accumulated, ``plate_energy`` gives
    ``delta_plate_energy`` and ``delta_foam_energy``, and other states are
    passed through. Explicit ``extra`` entries take precedence.
    """
    r = response
    auto: dict[str, FloatArray] = {}
    diag = dict(getattr(r, "extra", {}) or {}).get("diagnostics", {})
    for k, v in diag.items():
        a = np.asarray(v, dtype=np.float64)
        if k in DIAGNOSTIC_INCREMENTS:
            auto[k] = np.cumsum(np.where(np.isfinite(a), a, 0.0))
        elif k == "plate_energy":
            auto["delta_plate_energy"] = a - a[0]
            auto["delta_foam_energy"] = (r.stored_energy - r.stored_energy[0]) - (
                a - a[0]
            )
        else:
            auto[k] = a
    extra = {**auto, **dict(extra or {})}
    dK = r.kinetic_energy - r.kinetic_energy[0]
    dV = r.stored_energy - r.stored_energy[0]
    dEc = r.contact_stored_energy - r.contact_stored_energy[0]
    L_c = -(r.ground_work - r.ground_drive_work + dEc + r.contact_dissipation)
    D_alg = (
        r.attachment_work
        + r.ground_work
        + r.gravity_work
        - r.viscous_dissipation
        - (dK + dV)
    )
    for name, mine, theirs in (
        ("unattributed_contact_loss", L_c, r.unattributed_contact_loss),
        ("algorithmic_dissipation", D_alg, r.algorithmic_dissipation),
    ):
        scale = max(1.0, float(np.max(np.abs(r.kinetic_energy + r.stored_energy))))
        if not np.allclose(mine, theirs, rtol=0.0, atol=1e-12 * scale):
            raise ValueError(
                f"{name} of the response disagrees with the ledger definition"
            )
    ex: dict[str, FloatArray] = {}
    for k, v in extra.items():
        a = np.asarray(v, dtype=np.float64)
        if a.shape != r.time.shape:
            raise ValueError(f"extra term {k!r} must have one entry per grid time")
        ex[k] = a
    return EnergyLedger(
        time=np.asarray(r.time, dtype=np.float64),
        delta_kinetic=dK,
        delta_stored=dV,
        attachment_work=np.asarray(r.attachment_work, dtype=np.float64),
        gravity_work=np.asarray(r.gravity_work, dtype=np.float64),
        ground_work=np.asarray(r.ground_work, dtype=np.float64),
        drive_work=np.asarray(r.ground_drive_work, dtype=np.float64),
        delta_contact_potential=dEc,
        viscous_dissipation=np.asarray(r.viscous_dissipation, dtype=np.float64),
        contact_dissipation=np.asarray(r.contact_dissipation, dtype=np.float64),
        unattributed_contact_loss=L_c,
        algorithmic_dissipation=D_alg,
        extra=ex,
    )


# --------------------------------------------------------------------------
# Inelastic impact of a semi-discrete system
# --------------------------------------------------------------------------


def impact_compliance(
    M: sp.spmatrix | npt.ArrayLike,
    impact_dofs: Sequence[int] | npt.ArrayLike,
    *,
    fixed_dofs: Sequence[int] | npt.ArrayLike = (),
    constraint_jacobian: sp.spmatrix | npt.ArrayLike | None = None,
) -> FloatArray:
    """Delassus operator ``W = G M_c^{-1} G^T`` of the dofs ``impact_dofs`` [1/kg].

    ``M_c^{-1}`` is the impulse-to-velocity map of the constrained system:
    ``fixed_dofs`` (prescribed or bilateral dofs, including nodes already in
    contact) take no velocity change, and ``constraint_jacobian`` ``B``
    (rows on all dofs, e.g. the plate tie) imposes ``B dv = 0``. Column ``j``
    of ``W`` is the velocity change of the impact dofs for a unit impulse on
    impact dof ``j``.
    """
    Ms = sp.csr_matrix(M, dtype=np.float64)
    n = Ms.shape[0]
    I = np.asarray(impact_dofs, dtype=np.int64)
    fx = np.asarray(fixed_dofs, dtype=np.int64)
    if np.intersect1d(I, fx).size:
        raise ValueError("an impact dof cannot also be fixed")
    free = np.setdiff1d(np.arange(n), fx)
    pos = -np.ones(n, dtype=np.int64)
    pos[free] = np.arange(free.size)
    Mff = Ms[free][:, free]
    if constraint_jacobian is not None:
        B = sp.csr_matrix(constraint_jacobian, dtype=np.float64)[:, free]
        m = B.shape[0]
        A = sp.bmat([[Mff, B.T], [B, None]], format="csc")
    else:
        m = 0
        A = sp.csc_matrix(Mff)
    rhs = np.zeros((free.size + m, I.size))
    rhs[pos[I], np.arange(I.size)] = 1.0
    sol = spla.splu(A).solve(rhs) if I.size else rhs
    W = sol[pos[I], :]
    return 0.5 * (W + W.T)


def inelastic_impact_loss(W: npt.ArrayLike, v_minus: npt.ArrayLike) -> float:
    """Kinetic energy removed by a perfectly inelastic (``e = 0``) impact [J].

    ``W`` is the Delassus operator (:func:`impact_compliance`) and
    ``v_minus`` the normal velocities of the candidate dofs before the impact
    [m/s] (negative when approaching). The impulses solve the impact LCP
    ``0 <= Lambda _|_ v^+ = v^- + W Lambda >= 0``, which for symmetric
    positive definite ``W`` is the bound-constrained quadratic program
    ``min 1/2 Lambda^T W Lambda + Lambda^T v^-, Lambda >= 0`` (solved exactly
    by non-negative least squares). The loss is
    ``-(Lambda^T v^- + 1/2 Lambda^T W Lambda) >= 0``; when every impulse is
    compressive it equals ``1/2 v^T W^{-1} v``.
    """
    from scipy.optimize import nnls

    Wm = np.atleast_2d(np.asarray(W, dtype=np.float64))
    v = np.atleast_1d(np.asarray(v_minus, dtype=np.float64))
    if v.size == 0:
        return 0.0
    Lc = np.linalg.cholesky(Wm)  # W = Lc Lc^T
    # 1/2 |Lc^T Lam + Lc^{-1} v|^2 = 1/2 Lam^T W Lam + Lam^T v + const
    lam, _ = nnls(Lc.T, -sla.solve_triangular(Lc, v, lower=True))
    return -float(lam @ v + 0.5 * lam @ (Wm @ lam))


# --------------------------------------------------------------------------
# Exact event-driven semi-discrete reference (linear, one constraint)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ImpactEvent:
    """One event of :func:`event_driven_signorini`."""

    time: float
    kind: str  # "impact" or "release"
    approach_velocity: float  # v_k^- [m/s] (0 for a release)
    energy_loss: float  # 1/2 m_eff (v_k^-)^2 [J] (0 for a release)


@dataclass(frozen=True)
class SemiDiscreteImpactSolution:
    """Result of :func:`event_driven_signorini` (all energies in joules)."""

    events: tuple[ImpactEvent, ...]
    u: FloatArray  # final displacement
    v: FloatArray  # final velocity
    kinetic_energy: float
    stored_energy: float
    initial_energy: float
    viscous_dissipation: float  # Simpson quadrature of v^T C v on the propagation grid
    external_work: float

    @property
    def impact_loss(self) -> float:
        """Sum of the inelastic impact losses [J]."""
        return float(sum(e.energy_loss for e in self.events))

    @property
    def n_impacts(self) -> int:
        return sum(e.kind == "impact" for e in self.events)

    @property
    def balance_residual(self) -> float:
        """``E_0 + W_ext - E - W_visc - impact loss`` [J] (quadrature error only)."""
        return (
            self.initial_energy
            + self.external_work
            - self.kinetic_energy
            - self.stored_energy
            - self.viscous_dissipation
            - self.impact_loss
        )


def event_driven_signorini(
    M: npt.ArrayLike,
    K: npt.ArrayLike,
    C: npt.ArrayLike,
    u0: npt.ArrayLike,
    v0: npt.ArrayLike,
    dof: int,
    lower: float,
    t_end: float,
    *,
    force: npt.ArrayLike | None = None,
    n_sub: int = 4000,
    event_tol: float = 1e-14,
    max_events: int = 10000,
) -> SemiDiscreteImpactSolution:
    """Exact solution of ``M a + C v + K u = f + e_k lambda``, ``0 <= lambda _|_ u_k - lower >= 0``.

    Linear time-invariant semi-discrete system with a constant force ``f``
    and one unilateral dof ``k``, with the perfectly inelastic (``e = 0``)
    impact law. Between events the motion is propagated exactly with the
    matrix exponential (free motion, or motion with ``u_k = lower``,
    ``v_k = 0``). Events are located by bisection to ``event_tol t_end``:

    * impact: in free motion ``u_k`` reaches ``lower``; the velocity jumps by
      ``-M^{-1} e_k v_k^- / (M^{-1})_kk`` and ``1/2 v_k^-2 / (M^{-1})_kk``
      is lost; the node then stays in contact if the contact force is
      compressive;
    * release: in constrained motion the contact force
      ``lambda = e_k^T (M a + C v + K u - f)`` becomes negative.

    There is no time-step error; the only approximations are the event
    location tolerance and the Simpson quadrature of the viscous power, which
    is used only for the reported viscous dissipation (``n_sub``
    propagation sub-intervals over ``t_end``).
    """
    Md = np.asarray(M, dtype=np.float64)
    Kd = np.asarray(K, dtype=np.float64)
    Cd = np.asarray(C, dtype=np.float64)
    n = Md.shape[0]
    f = np.zeros(n) if force is None else np.asarray(force, dtype=np.float64)
    k = int(dof)
    Minv = np.linalg.inv(Md)
    fr = np.setdiff1d(np.arange(n), [k])
    Mi_f = np.linalg.inv(Md[np.ix_(fr, fr)])
    N2 = 2 * n + 1
    # Free motion: y = [u, v, 1].
    Af = np.zeros((N2, N2))
    Af[:n, n : 2 * n] = np.eye(n)
    Af[n : 2 * n, :n] = -Minv @ Kd
    Af[n : 2 * n, n : 2 * n] = -Minv @ Cd
    Af[n : 2 * n, 2 * n] = Minv @ f
    # Constrained motion: u_k = lower, v_k = 0.
    Ac = np.zeros((N2, N2))
    Ac[fr, n + fr] = 1.0
    Ac[np.ix_(n + fr, fr)] = -Mi_f @ Kd[np.ix_(fr, fr)]
    Ac[np.ix_(n + fr, n + fr)] = -Mi_f @ Cd[np.ix_(fr, fr)]
    Ac[n + fr, 2 * n] = Mi_f @ (f[fr] - Kd[fr, k] * lower)

    def reaction(y):
        u, v = y[:n], y[n : 2 * n]
        a = np.zeros(n)
        a[fr] = Mi_f @ (f[fr] - Kd[fr] @ u - Cd[fr] @ v)
        return float(Md[k] @ a + Cd[k] @ v + Kd[k] @ u - f[k])

    def power_visc(y):
        v = y[n : 2 * n]
        return float(v @ Cd @ v)

    def power_ext(y):
        return float(f @ y[n : 2 * n])

    h = t_end / n_sub
    E = {"free": sla.expm(Af * h), "contact": sla.expm(Ac * h)}
    Eh = {"free": sla.expm(Af * 0.5 * h), "contact": sla.expm(Ac * 0.5 * h)}
    Amat = {"free": Af, "contact": Ac}
    y = np.concatenate([np.asarray(u0, float), np.asarray(v0, float), [1.0]])
    if y[k] < lower - 1e-15:
        raise ValueError("initial state violates the bound")
    t = 0.0
    mode = (
        "free" if (y[k] > lower or y[n + k] > 0.0 or reaction(y) < 0.0) else "contact"
    )
    if mode == "contact":
        y[n + k] = 0.0
    events: list[ImpactEvent] = []
    Wv = We = 0.0

    def quad(ya, ym, yb, s):
        return (
            s / 6.0 * (power_visc(ya) + 4.0 * power_visc(ym) + power_visc(yb)),
            s / 6.0 * (power_ext(ya) + 4.0 * power_ext(ym) + power_ext(yb)),
        )

    while t < t_end * (1.0 - 1e-14):
        A = Amat[mode]
        s_full = min(h, t_end - t)
        if s_full == h:
            y1, ym = E[mode] @ y, Eh[mode] @ y
        else:
            y1, ym = sla.expm(A * s_full) @ y, sla.expm(A * 0.5 * s_full) @ y
        event_fn = (lambda yy: yy[k] - lower) if mode == "free" else reaction
        if event_fn(y1) >= 0.0:
            dv, de = quad(y, ym, y1, s_full)
            Wv, We, y, t = Wv + dv, We + de, y1, t + s_full
            continue
        lo_, hi_ = 0.0, s_full
        while hi_ - lo_ > event_tol * t_end:
            mid = 0.5 * (lo_ + hi_)
            if event_fn(sla.expm(A * mid) @ y) < 0.0:
                hi_ = mid
            else:
                lo_ = mid
        s = hi_
        ys, ym = sla.expm(A * s) @ y, sla.expm(A * 0.5 * s) @ y
        dv, de = quad(y, ym, ys, s)
        Wv, We, y, t = Wv + dv, We + de, ys, t + s
        if mode == "free":
            vk = float(y[n + k])
            loss = 0.5 * vk * vk / Minv[k, k]
            y[n : 2 * n] -= Minv[:, k] * (vk / Minv[k, k])
            y[k] = lower
            events.append(ImpactEvent(t, "impact", vk, loss))
            mode = "contact" if reaction(y) >= 0.0 else "free"
        else:
            events.append(ImpactEvent(t, "release", 0.0, 0.0))
            mode = "free"
        if len(events) > max_events:
            raise RuntimeError(
                f"more than {max_events} contact events (accumulating impacts)"
            )
    u, v = y[:n], y[n : 2 * n]
    E0 = 0.5 * float(np.asarray(v0) @ Md @ np.asarray(v0)) + 0.5 * float(
        np.asarray(u0) @ Kd @ np.asarray(u0)
    )
    if not math.isfinite(Wv):
        raise ArithmeticError("non-finite viscous dissipation")
    return SemiDiscreteImpactSolution(
        events=tuple(events),
        u=u,
        v=v,
        kinetic_energy=0.5 * float(v @ Md @ v),
        stored_energy=0.5 * float(u @ Kd @ u),
        initial_energy=E0,
        viscous_dissipation=Wv,
        external_work=We,
    )
