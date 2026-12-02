"""Independent analytic references for the FE-11 friction benchmarks.

These solutions are derived by hand (closed form, or closed form plus scalar
root finding at events). They do not use the semismooth Newton solver of
``contact/friction_candidates.py``. All parameter values used with them in
the tests are **synthetic**.

Conventions: the ground-on-block tangential force ``lambda_t`` is along
``+x``. The block of mass ``m`` presses on the ground with a constant normal
load ``N > 0``, so ``lambda_n = N``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


def sliding_block(m: float, mu: float, N: float, v0: float, t: np.ndarray):
    """Coulomb deceleration of a block sliding with initial speed ``v0 > 0`` and no other load.

    Returns ``(x, v, lambda_t)``. The block stops at ``t* = m v0/(mu N)``
    after ``x* = m v0^2/(2 mu N)``. It then sticks with ``lambda_t = 0``.
    """
    t = np.asarray(t, dtype=float)
    a = mu * N / m
    ts = v0 / a
    tc = np.minimum(t, ts)
    x = v0 * tc - 0.5 * a * tc * tc
    v = np.where(t < ts, v0 - a * t, 0.0)
    lam = np.where(t < ts, -mu * N, 0.0)
    return x, v, lam


@dataclass
class _Phase:
    t0: float
    t1: float
    kind: str  # "stick" | "slip"
    x0: float
    v0: float
    sigma: float  # slip direction (slip only)
    seg: int


class CoulombOscillatorReference:
    """Block on Coulomb ground, pulled through a spring ``k`` and dashpot ``c`` by a driver.

    The driver position ``x_d(t)`` is piecewise linear through
    ``(times[i], positions[i])`` and constant after the last point. The
    spring-dashpot force on the block is
    ``F_s = k (x_d - x) + c (x_d' - x')``. Equations:

    * slip in direction ``sigma``: ``m x'' = F_s - sigma mu N``;
    * stick: ``x' = 0`` while ``|F_s| <= mu N``.

    On each driver segment the slip equation is linear with constant
    coefficients. With ``x_d = a + V t`` the particular solution is
    ``x_p = a + V t - sigma mu N / k``, and the deviation ``e = x - x_p`` is a
    free damped oscillation (closed form, ``zeta < 1``). Event times are
    found by bracketing on the closed form plus Brent's method:

    * slip end at ``x' = 0``;
    * stick end at ``|F_s| = mu N``, which is linear in ``t`` (solved exactly);
    * driver breakpoints.

    The block starts at rest at ``x = x0`` at ``t = times[0]``.
    """

    def __init__(self, m, k, c, mu, N, times, positions, x0=0.0, t_end=None):
        self.m, self.k, self.c, self.mu, self.N = m, k, c, mu, N
        self.T = np.asarray(times, dtype=float)
        self.P = np.asarray(positions, dtype=float)
        self.V = np.append(np.diff(self.P) / np.diff(self.T), 0.0)
        self.w = math.sqrt(k / m)
        self.zeta = c / (2.0 * math.sqrt(k * m))
        if not self.zeta < 1.0:
            raise ValueError("reference requires an underdamped oscillator")
        self.wd = self.w * math.sqrt(1.0 - self.zeta**2)
        self.t_end = float(t_end if t_end is not None else self.T[-1])
        self.phases: list[_Phase] = []
        self._solve(float(x0))

    # driver ---------------------------------------------------------------
    def _seg(self, t: float) -> int:
        return int(
            min(max(np.searchsorted(self.T, t, side="right") - 1, 0), self.T.size - 1)
        )

    def driver(self, t: float, seg: int | None = None) -> tuple[float, float]:
        i = self._seg(t) if seg is None else seg
        return self.P[i] + self.V[i] * (t - self.T[i]), self.V[i]

    def _seg_end(self, i: int) -> float:
        return self.T[i + 1] if i + 1 < self.T.size else math.inf

    # closed-form slip motion on one segment ---------------------------------
    def _slip_state(self, ph: _Phase, t: float) -> tuple[float, float]:
        xd0, V = self.driver(ph.t0, ph.seg)
        xp0 = xd0 - ph.sigma * self.mu * self.N / self.k
        e0, ed0 = ph.x0 - xp0, ph.v0 - V
        zw, wd = self.zeta * self.w, self.wd
        A, B = e0, (ed0 + zw * e0) / wd
        tau = t - ph.t0
        ex = math.exp(-zw * tau)
        cs, sn = math.cos(wd * tau), math.sin(wd * tau)
        e = ex * (A * cs + B * sn)
        ed = ex * ((-zw * A + wd * B) * cs + (-zw * B - wd * A) * sn)
        return xp0 + V * tau + e, V + ed

    def _force(self, t: float, x: float, v: float, seg: int) -> float:
        xd, V = self.driver(t, seg)
        return self.k * (xd - x) + self.c * (V - v)

    def _solve(self, x: float) -> None:
        t, v = float(self.T[0]), 0.0
        fN = self.mu * self.N
        period = 2.0 * math.pi / self.wd
        seg = self._seg(t)
        kind = "stick"
        sigma = 0.0
        guard = 0
        while t < self.t_end - 1e-15 and guard < 100000:
            guard += 1
            t_seg = min(self._seg_end(seg), self.t_end)
            if kind == "stick":
                F = self._force(t, x, 0.0, seg)
                if abs(F) > fN * (1 + 1e-13):
                    kind, sigma = "slip", math.copysign(1.0, F)
                    continue
                # F(t) = k(xd0 + V (t - t0) - x) + c V  is linear in t
                V = self.V[seg]
                t_rel = math.inf
                if V != 0.0:
                    for target in (fN, -fN):
                        tt = t + (target - F) / (self.k * V)
                        if tt > t + 1e-15:
                            t_rel = min(t_rel, tt)
                if t_rel < t_seg:
                    self.phases.append(_Phase(t, t_rel, "stick", x, 0.0, 0.0, seg))
                    F1 = self._force(t_rel, x, 0.0, seg)
                    t, kind, sigma = t_rel, "slip", math.copysign(1.0, F1)
                else:
                    self.phases.append(_Phase(t, t_seg, "stick", x, 0.0, 0.0, seg))
                    t = t_seg
                    seg = min(seg + 1, self.T.size - 1)
            else:
                ph = _Phase(t, t_seg, "slip", x, v, sigma, seg)
                # first time sigma*v < 0 after start
                h = period / 400.0
                ta = t
                t_stop = None
                while ta < t_seg:
                    tb = min(ta + h, t_seg)
                    vb = self._slip_state(ph, tb)[1]
                    if sigma * vb < 0.0:
                        va = self._slip_state(ph, ta)[1]
                        if sigma * va <= 0.0:  # start point (v = 0): refine forward
                            ta = ta + 1e-12 * h
                        t_stop = brentq(
                            lambda s, ph=ph: self._slip_state(ph, s)[1],
                            ta,
                            tb,
                            xtol=1e-15,
                            rtol=1e-15,
                        )
                        break
                    ta = tb
                if t_stop is None:
                    x, v = self._slip_state(ph, t_seg)
                    self.phases.append(ph)
                    t = t_seg
                    seg = min(seg + 1, self.T.size - 1)
                else:
                    ph.t1 = t_stop
                    self.phases.append(ph)
                    x, _ = self._slip_state(ph, t_stop)
                    v = 0.0
                    t = t_stop
                    F = self._force(t, x, 0.0, seg)
                    if abs(F) <= fN:
                        kind = "stick"
                    else:
                        sigma = math.copysign(1.0, F)
        if guard >= 100000:
            raise RuntimeError("reference event loop did not terminate")

    def evaluate(self, t: np.ndarray):
        """``(x, v, lambda_t, slipping)`` at times ``t``."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        x, v, lam = np.empty_like(t), np.empty_like(t), np.empty_like(t)
        slipping = np.zeros(t.shape, dtype=bool)
        starts = np.array([p.t0 for p in self.phases])
        for j, tj in enumerate(t):
            idx = int(
                np.clip(
                    np.searchsorted(starts, tj, side="right") - 1, 0, len(starts) - 1
                )
            )
            ph = self.phases[idx]
            if ph.kind == "stick":
                x[j], v[j] = ph.x0, 0.0
                lam[j] = -self._force(tj, ph.x0, 0.0, ph.seg)
            else:
                x[j], v[j] = self._slip_state(ph, tj)
                lam[j] = -ph.sigma * self.mu * self.N
                slipping[j] = True
        return x, v, lam, slipping


def bar_partial_slip_discrete(k: float, p: np.ndarray, mu: float, P: float):
    """Exact quasi-static partial-slip solution of a spring chain on Coulomb ground.

    Nodes ``0..N-1`` are joined by springs ``k`` [N/m] and carry the normal
    loads ``p`` [N]. The bar is pulled along ``+x`` at node ``N-1`` by a force
    ``P`` increasing monotonically from zero. With
    ``R_j = P - mu sum_{i >= j} p_i``, the nodes ``j >= J`` slip, where ``J``
    is the smallest index with ``R_j > 0``. The node ``J - 1`` sticks and
    carries ``lambda_t = -R_J``. The nodes ``j < J - 1`` are unloaded.
    Requires ``P < mu sum p`` (no gross sliding).

    Returns ``(u, lambda_t)``.
    """
    p = np.asarray(p, dtype=float)
    Nn = p.size
    if not P < mu * p.sum():
        raise ValueError("gross sliding: no static solution")
    R = P - mu * np.cumsum(p[::-1])[::-1]  # R_j
    J = int(np.argmax(R > 0.0)) if np.any(R > 0.0) else Nn
    u = np.zeros(Nn)
    lam = np.zeros(Nn)
    if J < Nn:
        lam[J:] = -mu * p[J:]
        if J >= 1:
            lam[J - 1] = -R[J]
        for j in range(max(J, 1), Nn):
            u[j] = u[j - 1] + R[j] / k
    else:  # every node sticks; only the pulled node is loaded
        lam[-1] = -P
    return u, lam


def bar_partial_slip_continuum(EA: float, q: float, P: float, L: float):
    """Continuum bar of length ``L`` on uniform friction ``q = mu p`` [N/m], pulled by ``P``.

    The slip zone has length ``a = P/q`` at the pulled end, and the end
    displacement is ``delta = P^2/(2 EA q)``. Requires ``a < L``.
    """
    a = P / q
    if not a < L:
        raise ValueError("gross sliding")
    return a, P * P / (2.0 * EA * q)
