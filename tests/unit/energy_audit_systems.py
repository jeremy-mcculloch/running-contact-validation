"""1D bar impact benchmark for the FE-13 energy audit (pure NumPy/SciPy).

A linear elastic bar of P1 elements (Kelvin-Voigt viscosity
``sigma = E eps + eta eps_dot``) falls with uniform velocity ``-V`` onto a
rigid wall with one exact unilateral (Signorini) constraint at its lower end
node. Continuum reference: for ``eta = 0`` the bar rebounds with velocity
``+V`` after ``2 L / c`` without any energy loss (``c = sqrt(E/rho)``).

Used by ``tests/unit/test_energy_audit.py`` and ``scripts/fe13_energy_audit.py``.
ILLUSTRATIVE parameters. Units: m, s, kg, N, J.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from running_contact_validation.dynamics.energy_audit import event_driven_signorini
from running_contact_validation.solvers.implicit_dynamics import (
    BoundConstraint,
    Scheme,
    integrate,
)


class ElasticBar:
    """``n``-element P1 bar on ``[0, L]``; dof 0 is the contact node (satisfies ``SemiDiscreteSystem``)."""

    def __init__(
        self,
        n: int,
        *,
        L: float = 0.1,
        E: float = 1e6,
        rho: float = 200.0,
        A: float = 1.0,
        eta: float = 0.0,
        lumped: bool = False,
        V: float = 1.0,
        gap: float = 1e-4,
    ) -> None:
        h = L / n
        self.n = n + 1
        self.L, self.E, self.rho, self.A, self.eta = L, E, rho, A, eta
        self.V, self.gap = V, gap
        K = sp.lil_matrix((self.n, self.n))
        M = sp.lil_matrix((self.n, self.n))
        ke = E * A / h * np.array([[1.0, -1.0], [-1.0, 1.0]])
        me = (
            rho * A * h / 2.0 * np.eye(2)
            if lumped
            else rho * A * h / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
        )
        for el in range(n):
            idx = (el, el + 1)
            for a in range(2):
                for b in range(2):
                    K[idx[a], idx[b]] += ke[a, b]
                    M[idx[a], idx[b]] += me[a, b]
        self.K = K.tocsr()
        self.mass = M.tocsr()
        self.C = (eta / E) * self.K
        self.reference_positions = h * np.arange(self.n)
        self.u0 = np.zeros(self.n)
        self.v0 = -V * np.ones(self.n)
        self.E0 = 0.5 * float(self.v0 @ (self.mass @ self.v0))
        self.c = math.sqrt(E / rho)
        self.t_end = gap / V + 3.0 * L / self.c

    # SemiDiscreteSystem protocol
    def internal_force(self, u, v, t):
        return self.K @ u + self.C @ v

    def tangent(self, u, v, t, c_u, c_v):
        return c_u * self.K + c_v * self.C

    def external_force(self, t):
        return np.zeros(self.n)

    def stored_energy(self, u):
        return 0.5 * float(u @ (self.K @ u))

    def dissipation_rate(self, u, v):
        return float(v @ (self.C @ v))

    # references
    @property
    def effective_mass(self) -> float:
        """``1/(M^{-1})_00`` [kg], the inelastic impact mass of the contact node."""
        return 1.0 / float(np.linalg.inv(self.mass.toarray())[0, 0])

    def semi_discrete(self, n_sub: int = 4000):
        """Exact semi-discrete solution with the ``e = 0`` impact law."""
        return event_driven_signorini(
            self.mass.toarray(),
            self.K.toarray(),
            self.C.toarray(),
            self.u0,
            self.v0,
            0,
            -self.gap,
            self.t_end,
            n_sub=n_sub,
        )

    def rebound(self, v) -> float:
        """Mass-averaged final velocity over ``V``."""
        m = self.mass @ np.ones(self.n)
        return float(m @ v / m.sum()) / self.V


def bar_drop(bar: ElasticBar, dt: float, rho_inf: float = 0.8):
    """Generalized-alpha run of the bar drop with exact contact (FE-08 integrator)."""
    return integrate(
        bar,
        Scheme.generalized_alpha(rho_inf),
        bar.u0,
        bar.v0,
        dt,
        round(bar.t_end / dt),
        bounds=BoundConstraint(np.array([0]), np.array([-bar.gap])),
    )
