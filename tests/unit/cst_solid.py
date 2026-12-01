"""Test-only NumPy plane-strain linear-elastic CST solid for FE-07 coupling tests.

An independent, FEniCSx-free foam stand-in: structured triangulation of
``[0, L] x [0, H]`` on given grid lines, an optional slot (cells removed,
the plate volume), isotropic plane-strain small-strain elasticity per cell
weighted by the effective width ``b(X)`` at the cell centroid (exact for
linear ``b`` with constant-strain triangles), and the consistent mass
``int rho b N_i N_j dA`` with ``b`` at the centroid.

Solid DOFs are interleaved ``[u_x0, u_y0, u_x1, ...]`` as in DOLFINx.
Not imported by ``src/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class CSTMesh:
    points: np.ndarray  # (n, 2)
    cells: np.ndarray  # (m, 3)
    xs: np.ndarray
    ys: np.ndarray

    def node(self, i: int, j: int) -> int:
        return j * len(self.xs) + i


def structured_mesh(xs, ys, slot=None) -> CSTMesh:
    """Triangulated grid; ``slot = (i0, i1, j0, j1)`` removes cells with
    ``xs[i0] <= x <= xs[i1]`` and ``ys[j0] <= y <= ys[j1]``.

    Nodes inside the slot are dropped. If the slot spans the full length,
    the mesh is split in two along the slot (no connection across it).
    """
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    nx, ny = len(xs), len(ys)
    P = np.array([[x, y] for y in ys for x in xs])
    cells = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if slot is not None:
                i0, i1, j0, j1 = slot
                if i0 <= i < i1 and j0 <= j < j1:
                    continue
            a, b = j * nx + i, j * nx + i + 1
            c, d = a + nx, b + nx
            cells += [[a, b, d], [a, d, c]]
    cells = np.array(cells)
    used = np.unique(cells)
    # keep the full grid numbering for easy lookup; unused nodes are isolated
    # (zero stiffness) and must be fixed by the caller -> renumber instead
    new = -np.ones(len(P), dtype=np.int64)
    new[used] = np.arange(len(used))
    m = CSTMesh(P[used], new[cells], xs, ys)
    m._grid_to_node = new  # type: ignore[attr-defined]
    return m


def grid_node(m: CSTMesh, i: int, j: int) -> int:
    k = int(m._grid_to_node[j * len(m.xs) + i])  # type: ignore[attr-defined]
    if k < 0:
        raise KeyError((i, j))
    return k


def plane_strain_D(E: float, nu: float) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])


def stiffness(m: CSTMesh, D_of_cell, width) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for c, tri in enumerate(m.cells):
        x = m.points[tri]
        A2 = (x[1, 0] - x[0, 0]) * (x[2, 1] - x[0, 1]) - (x[2, 0] - x[0, 0]) * (
            x[1, 1] - x[0, 1]
        )
        A = 0.5 * A2
        bcoef = np.array([x[1, 1] - x[2, 1], x[2, 1] - x[0, 1], x[0, 1] - x[1, 1]]) / A2
        ccoef = np.array([x[2, 0] - x[1, 0], x[0, 0] - x[2, 0], x[1, 0] - x[0, 0]]) / A2
        B = np.zeros((3, 6))
        B[0, 0::2] = bcoef
        B[1, 1::2] = ccoef
        B[2, 0::2] = ccoef
        B[2, 1::2] = bcoef
        xc = x.mean(axis=0)
        Ke = width(xc[0]) * A * B.T @ D_of_cell(c, xc) @ B
        dofs = (2 * tri[:, None] + np.arange(2)).reshape(-1)
        rows.append(np.repeat(dofs, 6))
        cols.append(np.tile(dofs, 6))
        vals.append(Ke.reshape(-1))
    n = 2 * len(m.points)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )


def mass(m: CSTMesh, rho: float, width) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    base = (np.ones((3, 3)) + np.eye(3)) / 12.0
    for tri in m.cells:
        x = m.points[tri]
        A = 0.5 * abs(
            (x[1, 0] - x[0, 0]) * (x[2, 1] - x[0, 1])
            - (x[2, 0] - x[0, 0]) * (x[1, 1] - x[0, 1])
        )
        Me = rho * width(x[:, 0].mean()) * A * base
        for a in range(3):
            for b in range(3):
                for k in range(2):
                    rows.append(2 * tri[a] + k)
                    cols.append(2 * tri[b] + k)
                    vals.append(Me[a, b])
    n = 2 * len(m.points)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def foam_area_width_integral(m: CSTMesh, width) -> float:
    tot = 0.0
    for tri in m.cells:
        x = m.points[tri]
        A = 0.5 * abs(
            (x[1, 0] - x[0, 0]) * (x[2, 1] - x[0, 1])
            - (x[2, 0] - x[0, 0]) * (x[1, 1] - x[0, 1])
        )
        tot += A * width(x[:, 0].mean())
    return tot
