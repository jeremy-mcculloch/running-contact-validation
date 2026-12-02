"""Plate-slot detection and plate inertia for the bonded whole-plate beam (pure NumPy, FE-10).

Used by the FE-10 shoe backend to build the approved exact rigid-section tie
(C2, ``docs/scientific_specification.md`` Section 28) from a
:class:`~running_contact_validation.dynamics.shoe_interface.ShoeDefinition`:

* :func:`find_slot_tie` locates the foam nodes on the faces of the plate slot
  (the plate volume is excluded from the foam mesh) and places a beam node on
  the plate mid-line at every slave station (matching meshes), so that every
  slave ``s`` follows the rigid cross-section of its master beam node ``i``:
  ``x_s = x_i + R(theta_i) (X_s - X_i)``. It rejects meshes with foam nodes or
  cells inside the plate volume (otherwise the foam mass in the plate volume
  would be counted in addition to ``int mu dS``).
* :func:`plate_mass_matrix` is the consistent mass of the linearly
  interpolated plate mid-line, ``M_ab = int mu N_a N_b dS`` for each
  translation component, plus the rotary inertia ``int j N_a N_b dS``. It is
  invariant under finite rotation (``m_ab I_2`` form) and carries exactly the
  plate mass ``int mu dS`` and the plate centre of mass; it is never weighted
  by the foam width.

Units: m, kg, kg/m, kg m.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from running_contact_validation.dynamics.shoe_interface import (
    InterfaceValidationError,
    ShoeDefinition,
)
from running_contact_validation.fe.beam import PlateBeam

__all__ = ["SlotTie", "find_slot_tie", "plate_mass_matrix"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
_G4_X, _G4_W = np.polynomial.legendre.leggauss(4)


@dataclass(frozen=True)
class SlotTie:
    """Beam nodes and slot-face slaves of the rigid-section tie (reference geometry)."""

    beam_nodes: FloatArray  # (n_b, 2) [m] on the plate mid-line
    slave_nodes: IntArray  # reference-mesh node indices
    master_nodes: IntArray  # beam node index of each slave


def _polyline_projection(P: FloatArray, line: FloatArray):
    """Unclamped projection of points on each polyline segment.

    Returns, per point, the segment index, local parameter ``s`` (unclamped),
    arc length, signed normal offset, for the segment that minimizes the
    distance to the clamped projection.
    """
    seg = np.diff(line, axis=0)
    Ls = np.linalg.norm(seg, axis=1)
    t = seg / Ls[:, None]
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    S0 = np.concatenate([[0.0], np.cumsum(Ls)])
    rel = P[:, None, :] - line[None, :-1, :]  # (p, s, 2)
    s = np.einsum("psd,sd->ps", rel, t)  # along-segment coordinate [m]
    off = np.einsum("psd,sd->ps", rel, nrm)
    sc = np.clip(s, 0.0, Ls[None, :])
    dist = np.hypot(s - sc, off)
    k = np.argmin(dist, axis=1)
    idx = np.arange(P.shape[0])
    return k, s[idx, k], S0[k] + s[idx, k], off[idx, k], Ls, S0


def find_slot_tie(definition: ShoeDefinition, rel_tol: float = 1e-9) -> SlotTie:
    """Locate the slot-face foam nodes and build matching beam nodes (Section 28, C2).

    Slaves are the foam nodes on the two slot faces (normal offset ``+-h/2``
    with the projection inside the plate span) and on the two end faces (on
    the end cross-sections, ``|offset| <= h/2``). Beam nodes are placed on
    the mid-line at every slave station and at every mid-line vertex. The
    function also checks that no foam cell lies inside the plate volume
    (the plate volume must be excluded, so mass is counted once).
    """
    plate = definition.plate
    if plate is None:
        raise ValueError("the definition has no plate")
    X = definition.mesh.nodes
    line = plate.midline
    h = plate.thickness
    scale = float(np.max(np.ptp(X, axis=0)))
    tol = rel_tol * max(scale, 1.0)
    _, _, S, off, Ls, S0 = _polyline_projection(X, line)
    Ltot = float(S0[-1])
    inside_span = (S > -tol) & (S < Ltot + tol)
    on_face = inside_span & (np.abs(np.abs(off) - 0.5 * h) <= tol)
    at_start = (np.abs(S) <= tol) & (np.abs(off) <= 0.5 * h + tol)
    at_end = (np.abs(S - Ltot) <= tol) & (np.abs(off) <= 0.5 * h + tol)
    slaves = np.flatnonzero(on_face | at_start | at_end)
    if slaves.size == 0:
        raise InterfaceValidationError(
            "no foam nodes found on the plate slot faces; the mesh must exclude the "
            "plate volume and carry nodes on the slot faces (Section 28)"
        )
    # Interior nodes of the plate volume are not allowed (foam in the plate volume).
    strictly_inside = inside_span & (np.abs(off) < 0.5 * h - tol) & ~(at_start | at_end)
    if np.any(strictly_inside):
        raise InterfaceValidationError(
            f"{int(np.count_nonzero(strictly_inside))} foam nodes lie inside the plate "
            "volume; the foam mesh must exclude the plate (Section 28)"
        )
    tri = definition.mesh.triangles
    cen = X[tri].mean(axis=1)
    _, _, Sc, offc, _, _ = _polyline_projection(cen, line)
    in_plate = (Sc > tol) & (Sc < Ltot - tol) & (np.abs(offc) < 0.5 * h - tol)
    if np.any(in_plate):
        raise InterfaceValidationError(
            f"{int(np.count_nonzero(in_plate))} foam cells lie inside the plate volume; "
            "the foam mesh must exclude the plate (Section 28)"
        )
    Sv = np.clip(S[slaves], 0.0, Ltot)
    stations = np.unique(np.concatenate([Sv, S0]))
    # merge stations closer than tol
    keep = np.concatenate([[True], np.diff(stations) > tol])
    stations = stations[keep]
    # beam nodes on the polyline at the stations
    seg = np.clip(np.searchsorted(S0, stations, side="right") - 1, 0, len(Ls) - 1)
    loc = (stations - S0[seg]) / Ls[seg]
    nodes = line[seg] + loc[:, None] * (line[seg + 1] - line[seg])
    masters = np.array(
        [int(np.argmin(np.abs(stations - si))) for si in Sv], dtype=np.int64
    )
    if np.any(np.abs(stations[masters] - Sv) > tol):
        raise InterfaceValidationError("slot-face nodes do not match beam stations")
    return SlotTie(nodes, slaves.astype(np.int64), masters)


def plate_mass_matrix(beam: PlateBeam) -> sp.csr_matrix:
    """Linear-interpolation consistent mass (translations, ``m_ab I_2``) + rotary inertia."""
    rows, cols, vals = [], [], []
    sec = beam.section
    for e in range(beam.n_elements):
        a, b = beam.S[e], beam.S[e + 1]
        xi = 0.5 * (_G4_X + 1.0)
        s = a + (b - a) * xi
        w = 0.5 * (b - a) * _G4_W
        mu = sec.evaluate(s)["mu"]
        jr = sec.rotary_inertia(s)
        N = np.stack([1.0 - xi, xi])
        mt = (N * (w * mu)) @ N.T
        mr = (N * (w * jr)) @ N.T
        for i in range(2):
            for k in range(2):
                ni, nk = e + i, e + k
                for c in range(2):
                    rows.append(3 * ni + c)
                    cols.append(3 * nk + c)
                    vals.append(mt[i, k])
                rows.append(3 * ni + 2)
                cols.append(3 * nk + 2)
                vals.append(mr[i, k])
    n = beam.ndof
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
