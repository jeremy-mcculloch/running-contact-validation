"""Small NumPy semi-discrete systems for the FE-08 integrator unit tests (test-only).

* :class:`LinearSystem` -- ``M a + C v + K u = f_ext(t)`` (modal / SDOF checks).
* :class:`SpringNetwork` -- point masses joined by geometrically nonlinear
  axial springs with axial dashpots (objective central forces), optional
  nodal penalty contact with the level plane ``y = 0`` (FE-05 smooth-positive
  laws) and optional uniform gravity. Central forces conserve linear and
  angular momentum physically, so any drift is numerical.

Units: m, s, kg, N, J, W. All parameters are synthetic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from running_contact_validation.contact import normal_penalty as npen


class LinearSystem:
    def __init__(
        self, M, K, C=None, f_ext: Callable[[float], np.ndarray] | None = None
    ):
        self.mass = sp.csr_matrix(M)
        self.K = sp.csr_matrix(K)
        self.C = sp.csr_matrix(C) if C is not None else sp.csr_matrix(self.K.shape)
        n = self.K.shape[0]
        self._f = f_ext or (lambda t: np.zeros(n))
        self.reference_positions = np.zeros(n)

    def internal_force(self, u, v, t):
        return self.K @ u + self.C @ v

    def tangent(self, u, v, t, c_u, c_v):
        return c_u * self.K + c_v * self.C

    def external_force(self, t):
        return np.asarray(self._f(t), dtype=float)

    def stored_energy(self, u):
        return 0.5 * float(u @ (self.K @ u))

    def dissipation_rate(self, u, v):
        return float(v @ (self.C @ v))


@dataclass
class Spring:
    i: int
    j: int
    k: float  # N/m
    c: float  # N s/m
    L0: float  # m


class SpringNetwork:
    def __init__(
        self,
        X: np.ndarray,
        masses: np.ndarray,
        springs: list[Spring],
        penalty: npen.NormalPenaltyParameters | None = None,
        contact_nodes: np.ndarray | None = None,
        contact_weight: float = 1.0,
        gravity: float = 0.0,
    ):
        self.Xn = np.asarray(X, float)
        self.nn = self.Xn.shape[0]
        self.reference_positions = self.Xn.reshape(-1).copy()
        m = np.repeat(np.asarray(masses, float), 2)
        self.mass = sp.diags(m).tocsr()
        self.springs = springs
        self.penalty = penalty
        self.contact_nodes = (
            np.arange(self.nn) if contact_nodes is None else np.asarray(contact_nodes)
        )
        self.w = contact_weight  # m^2: nodal area for pressure -> force
        self.g = gravity
        self._fg = np.zeros(2 * self.nn)
        self._fg[1::2] = -np.asarray(masses, float) * gravity

    def _geom(self, u, v, s):
        x = self.reference_positions + u
        d = x[2 * s.j : 2 * s.j + 2] - x[2 * s.i : 2 * s.i + 2]
        w = v[2 * s.j : 2 * s.j + 2] - v[2 * s.i : 2 * s.i + 2]
        l = float(np.hypot(*d))
        e = d / l
        return l, e, w, float(e @ w)

    def internal_force(self, u, v, t):
        f = np.zeros_like(u)
        for s in self.springs:
            l, e, _, ldot = self._geom(u, v, s)
            T = s.k * (l - s.L0) + s.c * ldot
            f[2 * s.j : 2 * s.j + 2] += T * e
            f[2 * s.i : 2 * s.i + 2] -= T * e
        if self.penalty is not None:
            y = (
                self.reference_positions[1::2][self.contact_nodes]
                + u[1::2][self.contact_nodes]
            )
            f[2 * self.contact_nodes + 1] -= self.w * npen.contact_pressure(
                y, self.penalty
            )
        return f

    def tangent(self, u, v, t, c_u, c_v):
        rows, cols, vals = [], [], []

        def add(i, j, B):
            for a in range(2):
                for b in range(2):
                    rows.append(2 * i + a)
                    cols.append(2 * j + b)
                    vals.append(B[a, b])

        for s in self.springs:
            l, e, w, ldot = self._geom(u, v, s)
            T = s.k * (l - s.L0) + s.c * ldot
            P = np.eye(2) - np.outer(e, e)
            dT_dx = s.k * e + s.c * (P @ w) / l
            B = c_u * (np.outer(e, dT_dx) + T * P / l) + c_v * s.c * np.outer(e, e)
            add(s.j, s.j, B)
            add(s.i, s.i, B)
            add(s.i, s.j, -B)
            add(s.j, s.i, -B)
        n = 2 * self.nn
        K = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        if self.penalty is not None:
            y = (
                self.reference_positions[1::2][self.contact_nodes]
                + u[1::2][self.contact_nodes]
            )
            kc = self.w * npen.contact_pressure_derivative(y, self.penalty)
            dofs = 2 * self.contact_nodes + 1
            K = K + sp.coo_matrix((c_u * kc, (dofs, dofs)), shape=(n, n)).tocsr()
        return K

    def external_force(self, t):
        return self._fg.copy()

    def stored_energy(self, u):
        E = 0.0
        z = np.zeros_like(u)
        for s in self.springs:
            l = self._geom(u, z, s)[0]
            E += 0.5 * s.k * (l - s.L0) ** 2
        if self.penalty is not None:
            y = (
                self.reference_positions[1::2][self.contact_nodes]
                + u[1::2][self.contact_nodes]
            )
            E += self.w * float(np.sum(npen.penalty_potential(y, self.penalty)))
        return E

    def dissipation_rate(self, u, v):
        D = 0.0
        for s in self.springs:
            D += s.c * self._geom(u, v, s)[3] ** 2
        return D


def square_network(k=2.0e4, c=0.0, m=0.05, h=0.02, **kw) -> SpringNetwork:
    """Braced unit cell (4 masses, 6 springs) of side ``h`` [m], lower-left at (0, h)."""
    X = np.array([[0.0, h], [h, h], [h, 2 * h], [0.0, 2 * h]])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
    springs = [Spring(i, j, k, c, float(np.linalg.norm(X[j] - X[i]))) for i, j in pairs]
    return SpringNetwork(X, np.full(4, m), springs, **kw)
