"""FE-08 dynamic benchmark problems (FEniCSx; shared by tests and the study script).

A free-free synthetic foam block (two bonded regions with different
hyperfoam/viscosity parameters, linear effective width) in plane strain,
P1 triangles. All parameters are SYNTHETIC and labelled as such; none is an
identified shoe property, and nothing is fitted to measured running data.

* :func:`free_vibration` -- lowest elastic mode from the generalized
  eigenproblem ``K0 phi = omega^2 M phi`` (independent reference frequency).
* :func:`impact_problem` -- the block falls (initial velocity, no gravity)
  onto the level rigid plane ``y = -gap0`` with penalty (FE-05 baseline) or
  exact nodal Signorini contact (Section 26) on the bottom face.

Units: m, s, kg, Pa, Pa*s, N, J.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
from dolfinx import fem, mesh
from mpi4py import MPI

from running_contact_validation.contact import normal_penalty_ufl as npu
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
    penalty_stiffness_from_scale,
)
from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
from running_contact_validation.fe.foam_regions_ufl import tag_cells
from running_contact_validation.fe.hyperfoam import HyperfoamParameters
from running_contact_validation.fe.variable_width import WidthField
from running_contact_validation.fe.viscosity import ViscosityParameters
from running_contact_validation.fe.width import ConstantWidth, LinearWidth
from running_contact_validation.solvers.foam_system_ufl import (
    FoamSystem,
    PenaltyContact,
    boundary_dofs,
)
from running_contact_validation.solvers.implicit_dynamics import BoundConstraint

# Synthetic geometry and materials (illustrative only)
L, H = 0.10, 0.03  # m
WIDTH = (0.08, 0.10)  # m, linear b(X) heel -> toe (synthetic)
QDEG = 4
RHO_LOWER, RHO_UPPER = 220.0, 180.0  # kg/m^3, synthetic
ELASTIC_LOWER = HyperfoamParameters(mu=0.5e6, alpha=8.0, beta=0.15)  # synthetic
ELASTIC_UPPER = HyperfoamParameters(mu=0.3e6, alpha=6.0, beta=0.10)  # synthetic
ETA = 40.0  # Pa*s, synthetic viscosity (lower region; upper uses ETA/2)
LOWER, UPPER = 1, 2
MESH = (16, 6)


def regions(eta: float = 0.0) -> FoamRegionMap:
    return FoamRegionMap(
        {
            LOWER: FoamRegion(
                RHO_LOWER, ELASTIC_LOWER, ViscosityParameters(eta), "lower", "synthetic"
            ),
            UPPER: FoamRegion(
                RHO_UPPER,
                ELASTIC_UPPER,
                ViscosityParameters(0.5 * eta),
                "upper",
                "synthetic",
            ),
        }
    )


@dataclass
class Block:
    domain: mesh.Mesh
    V: fem.FunctionSpace
    cell_tags: mesh.MeshTags
    width: WidthField


def make_block(n=MESH) -> Block:
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([L, H])],
        list(n),
        cell_type=mesh.CellType.triangle,
    )
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    # Interface y = H/2 on cell boundaries requires an even number of rows.
    if n[1] % 2:
        raise ValueError("number of cell rows must be even (interface at H/2)")
    tags = tag_cells(domain, lambda x: np.where(x[1] < 0.5 * H, LOWER, UPPER))
    width = WidthField(domain, LinearWidth(0.0, WIDTH[0], L, WIDTH[1]), QDEG)
    return Block(domain, V, tags, width)


def system(
    block: Block, eta: float = 0.0, contact: PenaltyContact | None = None
) -> FoamSystem:
    return FoamSystem(
        block.V, regions(eta), block.width, block.cell_tags, contact=contact
    )


def lowest_modes(sys: FoamSystem, k: int = 1):
    """``(omega [rad/s], phi)`` of the ``k`` lowest nonrigid modes at ``u = 0`` (M-normalized)."""
    n = sys.n
    K0 = sys.tangent(np.zeros(n), np.zeros(n), 0.0, 1.0, 0.0).toarray()
    M = sys.mass.toarray()
    w2, phi = sla.eigh(0.5 * (K0 + K0.T), M)
    keep = np.argsort(w2)[3 : 3 + k]  # three rigid modes first
    return np.sqrt(w2[keep]), phi[:, keep]


def bottom(x):
    return np.isclose(x[1], 0.0)


@dataclass
class Impact:
    sys: FoamSystem
    bounds: BoundConstraint | None
    u0: np.ndarray
    v0: np.ndarray
    k_n: float | None
    gap0: float
    v_impact: float


def impact_problem(
    block: Block,
    enforcement: str,
    kappa: float = 100.0,
    eta: float = 0.0,
    gap0: float = 2.0e-4,
    v_impact: float = 1.0,
    eps_rel: float = 0.05,
) -> Impact:
    """Downward rigid velocity ``v_impact`` [m/s], bottom face ``gap0`` [m] above the plane.

    ``enforcement`` is ``"penalty"`` (quadratic smoothing, ``k_n = kappa E0/h``
    with the lower-region small-strain Young's modulus ``E0`` and bottom element
    size ``h``; ``eps = eps_rel * gap0``) or ``"exact"`` (nodal bounds).
    """
    plane_y = -gap0
    h = L / MESH[0]
    p = ELASTIC_LOWER
    E0 = 2.0 * p.mu * (1.0 + p.beta / (1.0 + 2.0 * p.beta))  # 2 mu (1 + nu0)
    contact, bounds, k_n = None, None, None
    if enforcement == "penalty":
        k_n = penalty_stiffness_from_scale(kappa, E0, h)
        ftags = npu.tag_boundary_facets(block.domain, bottom, 1)
        boundary = npu.ContactBoundary(block.domain, ftags, 1, ConstantWidth(0.09), 2)
        contact = PenaltyContact(
            RigidPlane((0.0, plane_y), (0.0, 1.0)),
            NormalPenaltyParameters(k_n, "quadratic", eps_rel * gap0),
            boundary,
        )
    elif enforcement != "exact":
        raise ValueError(enforcement)
    sys = system(block, eta, contact)
    if enforcement == "exact":
        dofs = boundary_dofs(block.V, bottom, 1)
        Y = sys.reference_positions[dofs]
        bounds = BoundConstraint(dofs, plane_y - Y)
    n = sys.n
    v0 = np.zeros(n)
    v0[1::2] = -v_impact
    return Impact(sys, bounds, np.zeros(n), v0, k_n, gap0, v_impact)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def modal_frequency(tr, sys: FoamSystem, phi: np.ndarray, omega: float) -> float:
    """Numerical angular frequency [rad/s] of modal coordinate ``q = phi^T M u``.

    The unwrapped phase ``atan2(omega q, q_dot)`` is fitted linearly in time.
    """
    q = tr.u @ (sys.mass @ phi)
    qd = tr.v @ (sys.mass @ phi)
    theta = np.unwrap(np.arctan2(omega * q, qd))
    return float(np.polyfit(tr.t, theta, 1)[0])


@dataclass
class ImpactMetrics:
    rebound_ratio: float  # COM vy(end) / v_impact [-] (1 = elastic rigid bounce)
    t_contact: float  # first contact time [s]
    t_release: float  # last time with contact force [s]
    max_penetration: float  # [m] (exact: largest bound violation)
    peak_force: float  # [N] ground-on-shoe vertical force
    impulse_error: float  # |dP_y - int F dt| / |dP_y| (trapezoidal force quadrature)
    contact_episodes: (
        int  # number of separate contact intervals (>1 = chatter/rebounds)
    )
    energy_ratio: float  # E(end) / E(0)
    alg_dissipation: float  # D_alg(end) / E(0)
    contact_work: float  # W_c(end) / E(0) (exact contact only)
    newton_mean: float
    newton_max: int
    pdas_switches: int
    runtime_s: float


def contact_force_history(tr, P: Impact) -> np.ndarray:
    if P.bounds is not None:
        return tr.reaction.sum(axis=1)
    return np.array([P.sys.contact_force(u)[1::2].sum() for u in tr.u])


def impact_metrics(tr, P: Impact) -> ImpactMetrics:
    m = P.sys.mass.sum() / 2.0
    vy = np.array([float((P.sys.mass @ v)[1::2].sum()) / m for v in tr.v])
    F = contact_force_history(tr, P)
    on = F > 1e-9 * max(1.0, float(np.abs(F).max()))
    idx = np.flatnonzero(on)
    if P.bounds is not None:
        gaps = tr.u[:, P.bounds.dofs] - P.bounds.lower
    else:
        d = boundary_dofs(P.sys.V, bottom, 1)
        gaps = P.sys.reference_positions[d] + tr.u[:, d] + P.gap0
    dP = m * (vy[-1] - vy[0])
    impulse = float(np.trapezoid(F, tr.t))
    episodes = int(np.count_nonzero(np.diff(on.astype(int)) == 1) + (1 if on[0] else 0))
    E0 = tr.energy[0]
    return ImpactMetrics(
        rebound_ratio=vy[-1] / P.v_impact,
        t_contact=float(tr.t[idx[0]]) if idx.size else np.nan,
        t_release=float(tr.t[idx[-1]]) if idx.size else np.nan,
        max_penetration=float(max(0.0, -gaps.min())),
        peak_force=float(F.max()),
        impulse_error=abs(dP - impulse) / abs(dP),
        contact_episodes=episodes,
        energy_ratio=float(tr.energy[-1] / E0),
        alg_dissipation=float(tr.algorithmic_dissipation[-1] / E0),
        contact_work=float(tr.contact_work[-1] / E0),
        newton_mean=float(tr.newton_iterations.mean()),
        newton_max=int(tr.newton_iterations.max()),
        pdas_switches=int(tr.active_set_changes.sum()),
        runtime_s=tr.runtime_s,
    )


def spin_state(sys: FoamSystem, phi: np.ndarray, omega_rot: float, v_trans, amp: float):
    """Rigid rotation ``omega_rot`` [rad/s] about the centroid + translation + modal velocity."""
    X = sys.reference_positions.reshape(-1, 2)
    r = X - X.mean(0)
    v0 = (
        np.column_stack([-r[:, 1], r[:, 0]]) * omega_rot + np.asarray(v_trans)
    ).reshape(-1)
    return np.zeros(sys.n), v0 + amp * phi
