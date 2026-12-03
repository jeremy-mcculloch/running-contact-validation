"""End-to-end shoe FE backend behind the FE-09 contract (FE-10; requires FEniCSx).

Assembles the independently verified shoe components into one dynamic model
and implements :class:`~running_contact_validation.dynamics.shoe_component.ShoeComponentBackend`,
so :func:`~running_contact_validation.dynamics.shoe_component.simulate` maps a
prescribed foot-interface motion to ground-wrench histories, fields and
energy/momentum diagnostics.

Components (approved decisions in ``docs/scientific_specification.md``)
----------------------------------------------------------------------
* Foam: plane-strain, total-Lagrangian, variable effective width ``b(X)``
  (FE-01, Section 16), one-term compressible Ogden/Storakers hyperfoam
  (FE-02, Section 24.2), state-free Green-Lagrange strain-rate viscosity
  (FE-03, Section 25.2), multiple perfectly bonded regions on one conforming
  mesh (FE-04). The UFL forms of
  :mod:`running_contact_validation.fe.foam_regions_ufl` are assembled by
  DOLFINx; consistent mass ``int rho b N_a N_b dA``.
* Plate: whole-plate corotational Euler-Bernoulli beam on the plate
  mid-line, tied to the slot faces by the exact rigid-section multipoint
  constraint with Lagrange multipliers (FE-07, Section 28). The beam mass is
  ``int mu dS`` only (see *Beam inertia*).
* Ground: exact nodal unilateral (Signorini) contact on the candidate contact
  nodes against the level rigid ground (FE-05, Section 26; production), or
  the regularized penalty law (Section 25.3; verification baseline and
  fallback) through the same UFL forms as FE-05. The ground may translate
  tangentially (treadmill belt, FE-06, Section 27); its normal response is
  unchanged by the belt motion.
* Friction (Section 32): frictionless by default, or exact Coulomb
  stick/slip/open at the exact-contact nodes (see *Coulomb friction*).
* Time integration: generalized-alpha, ``rho_inf = 0.8`` (FE-08,
  Section 29), monolithic Newton on all displacement unknowns with the
  consistent tangent; exact contact and the tie are imposed on ``u_{n+1}``
  inside the Newton iteration. The implicit midpoint rule is available as
  the verification reference.
* Foot interface: the rigid attachment nodes follow the prescribed motion
  exactly (FE-09, Section 30); their nodal reactions are the foot-on-shoe
  forces.

Unknowns and equations
----------------------
The global displacement vector is ``z = [u; q]``: foam nodal displacements
``u = x - X`` (DOLFINx blocked order, interleaved ``[x, y]``) and beam nodal
``q = (u_x, u_y, theta)``. With constant mass ``M``, internal force
``f(z, z_dot)`` (foam elastic + viscous, beam elastic, penalty contact if
selected) and gravity ``f_g = M_t g``, each step solves for ``z_{n+1}``::

    M a_{n+1-am} + f(z_{n+1-af}, v_{n+1-af}) - f_g + G(z_{n+1})^T lam_t
        = r_A + r_c                                   (alpha-level balance)
    g_tie(z_{n+1}) = 0,
    z_A,{n+1} = prescribed rigid attachment positions,
    0 <= r_c  _|_  y_k + u_y,k - y_ground >= 0       (exact contact nodes)

with the Newmark relations for ``v_{n+1}``, ``a_{n+1}``. ``r_A`` (foot on
shoe, at the attachment dofs) and ``r_c`` (ground on shoe) are the reactions
of the prescribed and unilateral constraints; ``lam_t`` are the tie
multipliers. The consistent Newton matrix is
``(1 - am)/(beta dt^2) M + (1 - af)(K + gamma/(beta dt) C) + H_tie``.

Prescribed attachment acceleration (OPEN, Section 30 gate 2)
------------------------------------------------------------
``attachment_rates`` selects how the integrator treats the attachment dofs:

* ``"integrator"`` (default, recommended): only ``z_A,{n+1}`` is prescribed;
  ``v_A`` and ``a_A`` follow from the Newmark relations like every other
  dof. The integrator's kinematic identities hold at every dof, so the
  linear-momentum balance closes to round-off. ``v_A`` approximates the
  sampled velocity to second order (the start-up error decays by
  ``rho_inf`` per step). Works without sampled accelerations.
* ``"prescribed"``: ``v_A`` and ``a_A`` are overwritten by the sampled rigid
  velocities and accelerations (requires accelerations). The attachment
  velocities are exact, but the Newmark identities are broken at those dofs.

``"integrator"`` is the approved default (spec Section 31).

Impulse-consistent step averages (Section 29)
---------------------------------------------
For generalized-alpha the reactions ``F_{n+1}`` belong to the alpha-level
balance, not to the interval. With ``force_averaging="momentum"`` (default)
each reaction channel ``c`` (ground, attachment) is converted by the same
linear recursion that relates ``M a`` to the alpha-level forces::

    fhat_{n+1} = (F_{n+1} - am fhat_n) / (1 - am),    fhat_0 = F_0,
    f_bar      = (1 - gamma) fhat_n + gamma fhat_{n+1},

so that ``sum_c f_bar_c + m g = (p_{n+1} - p_n)/dt`` exactly, i.e. the
reported forces are ``Delta P / dt`` per step (the approved definition).
For the midpoint rule ``f_bar = F_{n+1}``. Because the recursion has a
decaying, sign-alternating memory (factor ``-am/(1 - am) = -1/2`` for
``rho_inf = 0.8``), ``f_bar`` can be slightly tensile on the steps after a
node releases; such values are reported and flagged by the driver, never
corrected. ``force_averaging="alpha_level"`` reports ``f_bar = F_{n+1}``
instead; its per-step momentum residual is ``dt (gamma - 1 + am) Delta(M a)``
and telescopes. The raw alpha-level contact reaction is always returned as
``raw_contact_reaction``.

Coulomb friction (Section 32)
-----------------------------
With ``ContactConfiguration(friction=FrictionLaw.coulomb(mu))`` each contact
node ``k`` satisfies, on the belt-relative slip increment
``Delta s_k = u_x,k,n+1 - u_x,k,n - (v_g . t) dt`` and the alpha-level
reactions ``lambda_n,k`` (normal) and ``lambda_t,k`` (tangential)::

    open   (normal inactive):  lambda_t = 0
    stick:  Delta s_k = 0,                |lambda_t| <= mu lambda_n
    slip:   lambda_t = -mu sigma lambda_n, sigma Delta s_k >= 0

The set is chosen inside the Newton iteration by the Alart-Curnier rule
``tau = lambda_t - r Delta s``: stick if ``|tau| <= mu max(0, lambda_n - r g)``,
otherwise slip in the direction ``sigma = -sign(tau)``. This is the primal-dual
(semismooth) form of the pure-Python reference
:mod:`running_contact_validation.contact.friction_candidates`:

* A stick node fixes its ``x`` dof at ``u_x,n + (v_g . t) dt``, so the node
  moves with the belt. Its reaction is the residual of that row.
* A slip node keeps its ``x`` dof free. The row equation
  ``R_x - lambda_t = 0`` with ``lambda_t = -mu sigma lambda_n`` and
  ``lambda_n = R_y`` becomes ``R_x + mu sigma R_y = 0``. The Newton system
  uses the matching row combination of the tangent, which is nonsymmetric.

Two safeguards act on the iteration only:

* a node whose slip direction reverses between iterations is tried as
  stick next, because the full Newton step crossed ``Delta s = 0``;
* if the stick/slip/open set repeats, which is an exact cycle of the
  semismooth iteration, ``r`` is divided by 10.

Convergence always requires the set to agree with the exact classification
at the converged state. The converged solution does not
depend on ``r``. The frictional dissipation
``D_f = sum_slip mu lambda_n |Delta s| >= 0`` is returned as the step's
``contact_dissipation``, separately from viscous dissipation, impact loss and
algorithmic dissipation. ``mu = 0`` and ``FrictionLaw.frictionless()`` run
exactly the frictionless code path. Coulomb friction requires the exact
normal contact.

Beam inertia
------------
The plate translational mass uses the consistent mass of the linearly
interpolated mid-line, ``M_ab = int mu N_a N_b dS`` per component, plus the
rotary inertia ``int j N_a N_b dS`` if ``j`` is given. This mass is
invariant under finite rotation (the corotational Hermite mass at the
reference orientation is not) and has the ``m_ab I_2`` form assumed by the
FE-09 momentum diagnostics. It carries exactly ``int mu dS`` and the plate
COM. The difference from the Hermite mass is an ``O(h^2)`` redistribution of
plate inertia within an element.

Initial state
-------------
At ``t_0`` the whole shoe is placed rigidly at the prescribed pose with the
rigid velocity field (stress free), the beam rotation equals ``phi_0`` and
the tie is satisfied exactly. The initial acceleration solves the
constrained mass system with the attachment acceleration prescribed (the
sampled one, or, without sampled accelerations, the centripetal part only
with ``r_ddot = alpha = 0``). Contact must be open (``g >= 0``) at ``t_0``.

Restrictions
------------
Serial only: matrices are assembled by DOLFINx and converted to SciPy for a
direct sparse solve; the distributed PETSc/SNES port is not part of this
backend. Displacement element degree 1 only (exact contact is exact along
facets for degree 1, and the FE-09 nodal arrays are vertex arrays). Exact
contact needs level ground; the slot detection supports a straight or
polyline plate mid-line whose faces carry mesh nodes at matching stations.

Units: m, s, kg, Pa, Pa s, N, N m, J, W.

Energy diagnostics (Section 35)
-------------------------------
With ``energy_diagnostics=True`` (default) every step also returns read-only
audit quantities in ``ShoeStepResult.diagnostics`` (``docs/fe13_energy_audit.md``):

* ``plate_energy`` (state): plate corotational strain energy [J], so that the
  ledger can split ``stored_energy`` into foam and plate parts;
* ``viscous_dissipation_secant``: ``dt D(z_mid, (z_{n+1} - z_n)/dt)`` [J], the
  viscous integral with the secant velocity (a check that the Newmark
  velocity of landed nodes adds no viscous dissipation);
* ``ground_work_{impact,release,persistent,open}``: the ground work [J] split
  by the nodal contact transition over the step (frictionless persistent
  exact contact does exactly zero work);
* ``inelastic_impact_loss_{first,all}``: the e = 0 semi-discrete impact loss
  ``1/2 v^T W^{-1} v`` [J] of the nodes that become active (first touchdowns /
  all impacts), from the Newmark velocity at ``t_n`` and the Delassus
  operator of the constrained mass (attachment dofs prescribed, plate tie and
  persistent contacts bilateral); ``impacts``, ``reimpacts`` (counts);
* ``max_spurious_normal_velocity`` (state): the largest Newmark normal
  velocity [m/s] of a node that stays in contact (zero for an exact
  semi-discrete solution).

The unattributed exact-contact loss ``L_c`` is a numerical loss of nodal
Signorini constraints with a consistent mass: it is O(h) and vanishes under
mesh refinement, and with ``eta > 0`` only ``W_visc + L_c + D_alg`` is
``dt``-converged (Section 35).

"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import basix.ufl
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import ufl
from dolfinx import __version__ as dolfinx_version
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI
from scipy.spatial import cKDTree

from running_contact_validation.contact import normal_penalty_ufl as npu
from running_contact_validation.dynamics.energy_audit import (
    DIAGNOSTIC_INCREMENTS,
    impact_compliance,
    inelastic_impact_loss,
)
from running_contact_validation.dynamics.shoe_component import (
    PrescribedAttachment,
    ShoeStepResult,
)
from running_contact_validation.dynamics.shoe_interface import (
    InterfaceValidationError,
    ShoeDefinition,
)
from running_contact_validation.fe import foam_regions_ufl as fr
from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe.beam import PlateBeam
from running_contact_validation.fe.beam_solid_coupling import RigidSectionTie
from running_contact_validation.fe.plate_slot import find_slot_tie, plate_mass_matrix
from running_contact_validation.fe.variable_width import WidthField
from running_contact_validation.solvers.implicit_dynamics import Scheme

__all__ = [
    "ATTACHMENT_RATES",
    "FORCE_AVERAGING",
    "FEBackendSettings",
    "ShoeFEBackend",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

ATTACHMENT_RATES = ("integrator", "prescribed")
FORCE_AVERAGING = ("momentum", "alpha_level")
_EPS = np.finfo(np.float64).eps
_PRODUCTION_SCHEME = Scheme.generalized_alpha(0.8)  # Section 29


@dataclass(frozen=True)
class FEBackendSettings:
    """Discretization and solver settings (recorded verbatim by :meth:`ShoeFEBackend.describe`).

    Attributes
    ----------
    scheme:
        Time integrator; production ``Scheme.generalized_alpha(0.8)``
        (Section 29). ``Scheme.midpoint()`` is the verification reference.
    rtol, atol, utol, max_iter:
        Newton tolerances of Section 29: ``||R||_inf <= rtol F_ref + atol``
        and ``||dz||_inf <= utol + rtol max(1 m, ||z||_inf)`` (rotation rows
        and moment rows are scaled by the shoe length).
    roundoff_factor:
        ``atol`` is raised, if necessary, to
        ``roundoff_factor * eps * max|diag K| * max(1 m, |x|_max)``, the
        force round-off floor of the stiffest dof (Section 29: "atol must stay
        above the force round-off floor"). The value used is reported.
    attachment_rates:
        ``"integrator"`` or ``"prescribed"`` (open decision, see module
        docstring).
    force_averaging:
        ``"momentum"`` (``Delta P / dt``) or ``"alpha_level"``.
    quadrature_degree:
        Cell quadrature degree of the width-weighted foam forms.
    contact_quadrature_degree:
        Facet quadrature degree of the penalty contact forms (penalty only).
    slot_tolerance:
        Relative geometric tolerance (times the shoe length) of the slot-face
        detection.
    energy_diagnostics:
        Return the read-only energy-audit diagnostics of spec Section 35
        (``ShoeStepResult.diagnostics``; see *Energy diagnostics*). They do
        not affect the solution.
    """

    scheme: Scheme = _PRODUCTION_SCHEME
    rtol: float = 1e-10
    atol: float = 1e-12
    utol: float = 1e-12
    max_iter: int = 30
    roundoff_factor: float = 100.0
    attachment_rates: str = "integrator"
    force_averaging: str = "momentum"
    quadrature_degree: int = 4
    contact_quadrature_degree: int = 2
    slot_tolerance: float = 1e-9
    energy_diagnostics: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.scheme, Scheme):
            raise TypeError("scheme must be a Scheme")
        if self.attachment_rates not in ATTACHMENT_RATES:
            raise ValueError(f"attachment_rates must be one of {ATTACHMENT_RATES}")
        if self.force_averaging not in FORCE_AVERAGING:
            raise ValueError(f"force_averaging must be one of {FORCE_AVERAGING}")
        for k in ("rtol", "atol", "utol", "roundoff_factor", "slot_tolerance"):
            v = getattr(self, k)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{k} must be finite and >= 0")
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1")


def _to_csr(A) -> sp.csr_matrix:
    return sp.csr_matrix(A.to_scipy())


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


class _StepFailed(Exception):
    pass


class ShoeFEBackend:
    """DOLFINx shoe FE backend implementing the FE-09 step contract (serial).

    Use with :func:`~running_contact_validation.dynamics.shoe_component.simulate`.
    One instance runs one simulation (``initialize`` resets it).
    """

    def __init__(self, settings: FEBackendSettings | None = None) -> None:
        self.settings = settings or FEBackendSettings()
        self._built = False
        self._info: dict[str, object] = {}

    # ------------------------------------------------------------------ info

    def describe(self) -> Mapping[str, object]:
        s = self.settings
        out: dict[str, object] = {
            "backend": "ShoeFEBackend (FE-10)",
            "dolfinx": dolfinx_version,
            "assembly": "DOLFINx forms -> SciPy sparse, serial direct solve (SuperLU)",
            "element": "P1 Lagrange triangles (displacement), plane strain",
            "scheme": s.scheme.name,
            "alpha_m": s.scheme.alpha_m,
            "alpha_f": s.scheme.alpha_f,
            "beta": s.scheme.beta,
            "gamma": s.scheme.gamma,
            **{k: v for k, v in asdict(s).items() if k != "scheme"},
        }
        out.update(self._info)
        return out

    # -------------------------------------------------------------- building

    def _build(self, d: ShoeDefinition) -> None:
        s = self.settings
        if MPI.COMM_WORLD.size != 1:
            raise RuntimeError("ShoeFEBackend is serial only")
        rm = d.mesh
        X = rm.nodes
        n = rm.n_nodes
        el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
        domain = mesh.create_mesh(MPI.COMM_SELF, rm.triangles, el, X)
        tdim = domain.topology.dim
        nc = domain.topology.index_map(tdim).size_local
        orig = np.asarray(domain.topology.original_cell_index, dtype=np.int64)
        tags = mesh.meshtags(
            domain,
            tdim,
            np.arange(nc, dtype=np.int32),
            rm.cell_regions[orig[:nc]].astype(np.int32),
        )
        V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
        coords = V.tabulate_dof_coordinates()[:, :2]
        if coords.shape[0] != n:
            raise RuntimeError("P1 dof count differs from the reference node count")
        dist, block = cKDTree(coords).query(X)
        if (
            np.max(dist) > 1e-12 * max(1.0, float(np.max(np.abs(X))))
            or np.unique(block).size != n
        ):
            raise RuntimeError("could not match DOLFINx dofs to reference nodes")
        self.block = block.astype(np.int64)  # reference node -> dof block
        self.domain, self.V, self.tags = domain, V, tags
        width = WidthField(domain, d.width, s.quadrature_degree)
        self.width = width
        regions = d.foam
        self.uf = fem.Function(V, name="u")
        self.vf = fem.Function(V, name="v")
        du, w = ufl.TrialFunction(V), ufl.TestFunction(V)
        self._rate = fem.Constant(domain, default_scalar_type(0.0))
        method = hf.DEFAULT_METHOD
        R = fr.internal_virtual_work(self.uf, self.vf, w, regions, width, tags, method)
        J = fr.tangent_form(
            self.uf, self.vf, du, w, regions, width, tags, method, self._rate
        )
        W = fr.stored_energy(self.uf, regions, width, tags, method)
        self._penalty = None
        cfg = d.contact
        if cfg.method == "penalty":
            fdim = tdim - 1
            domain.topology.create_connectivity(fdim, tdim)
            ext = mesh.exterior_facet_indices(domain.topology)
            fverts = mesh.entities_to_geometry(domain, fdim, ext)
            gidx = np.asarray(domain.geometry.input_global_indices, dtype=np.int64)
            cset = set(rm.contact_nodes.tolist())
            sel = np.array(
                [all(int(gidx[v]) in cset for v in fv) for fv in fverts], dtype=bool
            )
            facets = np.sort(ext[sel]).astype(np.int32)
            if facets.size == 0:
                raise InterfaceValidationError(
                    "penalty contact: no boundary facet joins two contact nodes"
                )
            ft = mesh.meshtags(
                domain, fdim, facets, np.full(facets.size, 1, dtype=np.int32)
            )
            boundary = npu.ContactBoundary(
                domain, ft, 1, cfg.contact_width, s.contact_quadrature_degree
            )
            plane = cfg.ground.plane_at(0.0)
            R = R + npu.contact_virtual_work(self.uf, w, plane, cfg.penalty, boundary)
            J = J + npu.tangent_form(self.uf, du, w, plane, cfg.penalty, boundary)
            Wc = npu.penalty_energy(self.uf, plane, cfg.penalty, boundary)
            self._penalty = {
                "force": fem.form(
                    -npu.contact_virtual_work(self.uf, w, plane, cfg.penalty, boundary)
                ),
                "energy": fem.form(Wc),
                "n_facets": int(facets.size),
            }
        self._R, self._J, self._W = fem.form(R), fem.form(J), fem.form(W)
        self._D = fem.form(fr.dissipation_rate(self.uf, self.vf, regions, width, tags))
        Mf = _to_csr(
            fem.assemble_matrix(fem.form(fr.mass_form(du, w, regions, width, tags)))
        )
        ns = 2 * n
        self.ns = ns
        # plate
        self.beam: PlateBeam | None = None
        self.tie: RigidSectionTie | None = None
        nb = 0
        Mb = sp.csr_matrix((0, 0))
        if d.plate is not None:
            st = find_slot_tie(d, s.slot_tolerance)
            self.beam = PlateBeam(
                st.beam_nodes, d.plate.section, "corotational_euler_bernoulli"
            )
            self.tie = RigidSectionTie(
                self.beam,
                X[st.slave_nodes],
                self.block[st.slave_nodes],
                st.master_nodes,
                ns,
                linearized=False,
                tolerance=1e-6,
            )
            nb = self.beam.ndof
            Mb = plate_mass_matrix(self.beam)
            self.slot = st
        self.nb = nb
        N = ns + nb
        self.N = N
        self.M = sp.block_diag([Mf, Mb], format="csr") if nb else Mf
        # reference coordinates of translation dofs, translation/rotation index sets
        Xz = np.zeros(N)
        Xz[:ns] = coords.reshape(-1)
        tx = [np.arange(0, ns, 2)]
        ty = [np.arange(1, ns, 2)]
        rot = np.zeros(0, dtype=np.int64)
        if nb:
            Xz[ns:] = np.column_stack(
                [self.beam.X, np.zeros(self.beam.n_nodes)]
            ).reshape(-1)
            tx.append(ns + np.arange(0, nb, 3))
            ty.append(ns + np.arange(1, nb, 3))
            rot = ns + np.arange(2, nb, 3)
        self.Xz = Xz
        self.tx = np.concatenate(tx)
        self.ty = np.concatenate(ty)
        self.rot = rot
        g = np.asarray(d.gravity)
        e_g = np.zeros(N)
        e_g[self.tx] = g[0]
        e_g[self.ty] = g[1]
        self.f_grav = self.M @ e_g
        e_x = np.zeros(N)
        e_x[self.tx] = 1.0
        self.e_x = e_x
        self.e_y = np.zeros(N)
        self.e_y[self.ty] = 1.0
        self.mass_total = float(e_x @ (self.M @ e_x))
        # interface dof sets
        ia = self.block[rm.attachment_nodes]
        self.dofs_A = (2 * ia[:, None] + np.arange(2)).reshape(-1)
        ic = self.block[rm.contact_nodes]
        self.dofs_cx = 2 * ic
        self.dofs_cy = 2 * ic + 1
        self.exact = cfg.method == "exact"
        ground = cfg.ground
        fl = cfg.friction
        self.mu = (
            float(fl.mu)
            if fl is not None and fl.kind == "coulomb" and fl.mu > 0.0
            else 0.0
        )
        self.v_gt = float(ground.tangential_velocity)
        if self.exact:
            self.bound_dofs = self.dofs_cy.copy()
            self.bound_lower = ground.point[1] - X[rm.contact_nodes, 1]
        else:
            self.bound_dofs = np.zeros(0, dtype=np.int64)
            self.bound_lower = np.zeros(0)
        if self.tie is not None:
            sl = set(self.tie.slaves.tolist())
            if sl & set(ia.tolist()) or sl & set(ic.tolist()):
                raise InterfaceValidationError(
                    "slot-face nodes may not be attachment or contact nodes"
                )
        self.L_ref = float(np.max(np.ptp(X, axis=0)))
        self.definition = d
        self._info = {
            "n_nodes": n,
            "n_cells": int(rm.triangles.shape[0]),
            "foam_dofs": ns,
            "beam_nodes": 0 if self.beam is None else self.beam.n_nodes,
            "beam_formulation": None if self.beam is None else self.beam.formulation,
            "tie": None
            if self.tie is None
            else f"exact rigid-section tie (C2), {self.tie.slaves.size} slot-face nodes",
            "beam_mass": "linear-interpolation consistent mass + rotary inertia",
            "contact_method": cfg.method,
            "contact_candidates": int(rm.contact_nodes.size),
            "friction": "frictionless"
            if self.mu == 0.0
            else f"Coulomb mu={self.mu:g} (exact stick/slip/open; provenance: {fl.provenance})",
            "attachment_nodes": int(rm.attachment_nodes.size),
            "mass_operator_total": self.mass_total,
        }
        if self._penalty is not None:
            self._info["penalty"] = {
                "k_n": cfg.penalty.k_n,
                "regularization": cfg.penalty.regularization,
                "eps": cfg.penalty.eps,
                "facets": self._penalty["n_facets"],
            }
        self._built = True

    # ----------------------------------------------------------- assembly

    def _set(self, z: FloatArray, v: FloatArray | None) -> None:
        self.uf.x.array[: self.ns] = z[: self.ns]
        self.uf.x.scatter_forward()
        if v is not None:
            self.vf.x.array[: self.ns] = v[: self.ns]
            self.vf.x.scatter_forward()

    def _internal(self, z: FloatArray, v: FloatArray) -> FloatArray:
        self._set(z, v)
        f = np.zeros(self.N)
        f[: self.ns] = fem.assemble_vector(self._R).array[: self.ns]
        if self.beam is not None:
            f[self.ns :] = self.beam.internal_force(z[self.ns :])
        return f

    def _tangent(
        self, z: FloatArray, v: FloatArray, c_u: float, c_v: float
    ) -> sp.csr_matrix:
        self._set(z, v)
        self._rate.value = c_v / c_u
        Kf = c_u * _to_csr(fem.assemble_matrix(self._J))
        if self.beam is None:
            return Kf
        Kb = c_u * sp.csr_matrix(self.beam.tangent(z[self.ns :]))
        return sp.block_diag([Kf, Kb], format="csr")

    def _penalty_force(self, z: FloatArray) -> FloatArray:
        f = np.zeros(self.N)
        if self._penalty is not None:
            self._set(z, None)
            f[: self.ns] = fem.assemble_vector(self._penalty["force"]).array[: self.ns]
        return f

    def _stored(self, z: FloatArray) -> tuple[float, float]:
        self._set(z, None)
        V = float(fem.assemble_scalar(self._W))
        if self.beam is not None:
            V += float(self.beam.energy(z[self.ns :]))
        Vc = 0.0
        if self._penalty is not None:
            Vc = float(fem.assemble_scalar(self._penalty["energy"]))
        return V, Vc

    def _dissipation_rate(self, z: FloatArray, v: FloatArray) -> float:
        self._set(z, v)
        return float(fem.assemble_scalar(self._D))

    def _tie_parts(self, z: FloatArray):
        if self.tie is None:
            return None, None, None
        q = z[self.ns :]
        Gs, Gb = self.tie.jacobians(q)
        G = sp.hstack([Gs, Gb], format="csr")
        g = self.tie.residual(z[: self.ns], q)
        return G, g, q

    # ---------------------------------------------------------- diagnostics

    def _plate_energy(self, z: FloatArray) -> float:
        return 0.0 if self.beam is None else float(self.beam.energy(z[self.ns :]))

    def _energy_diagnostics(self, z0, v0, z1, v1, dt, act0, act1, fbar_g):
        """Read-only energy-audit quantities of one step (Section 35)."""
        cx, cy = self.dofs_cx, self.dofs_cy
        if not self.exact:  # penalty: contact by the sign of the step-average force
            act0 = self._diag_active
            act1 = fbar_g[cy] > 0.0
        self._diag_active = act1.copy()
        w = fbar_g[cx] * (z1[cx] - z0[cx]) + fbar_g[cy] * (z1[cy] - z0[cy])
        imp, rel = ~act0 & act1, act0 & ~act1
        per, opn = act0 & act1, ~act0 & ~act1
        d = {
            "viscous_dissipation_secant": dt
            * max(self._dissipation_rate(0.5 * (z0 + z1), (z1 - z0) / dt), 0.0),
            "ground_work_impact": float(w[imp].sum()),
            "ground_work_release": float(w[rel].sum()),
            "ground_work_persistent": float(w[per].sum()),
            "ground_work_open": float(w[opn].sum()),
            "inelastic_impact_loss_all": 0.0,
            "inelastic_impact_loss_first": 0.0,
            "impacts": 0.0,
            "reimpacts": 0.0,
            "plate_energy": self._plate_energy(z1),
            "max_spurious_normal_velocity": float(np.max(np.abs(v1[cy[per]])))
            if self.exact and per.any()
            else 0.0,
        }
        if self.exact and imp.any():
            I = cy[imp]
            fixed = np.concatenate([self.dofs_A, cy[per]])
            W = impact_compliance(
                self.M, I, fixed_dofs=fixed, constraint_jacobian=self._tie_parts(z0)[0]
            )
            vI = v0[I]
            first = ~self._ever_active[imp]
            d["inelastic_impact_loss_all"] = inelastic_impact_loss(W, vI)
            if first.any():
                d["inelastic_impact_loss_first"] = inelastic_impact_loss(
                    W[np.ix_(first, first)], vI[first]
                )
            d["impacts"] = float(imp.sum())
            d["reimpacts"] = float((~first).sum())
        self._ever_active |= act1
        return d

    def _result(
        self,
        z: FloatArray,
        v: FloatArray,
        ground: FloatArray,
        attach: FloatArray,
        visc: float,
        raw: FloatArray | None,
        it: int,
        changes: int,
        msg: str,
        converged: bool = True,
        contact_dissipation: float = 0.0,
        diagnostics: dict[str, float] | None = None,
    ) -> ShoeStepResult:
        rm = self.definition.mesh
        b = self.block
        u_nodes = z[: self.ns].reshape(-1, 2)[b]
        v_nodes = v[: self.ns].reshape(-1, 2)[b]
        Mv = self.M @ v
        x = self.Xz + z
        p = np.array([Mv[self.tx].sum(), Mv[self.ty].sum()])
        L = float(np.sum(x[self.tx] * Mv[self.ty] - x[self.ty] * Mv[self.tx]))
        if self.rot.size:
            L += float(Mv[self.rot].sum())
        xG = (
            np.array(
                [
                    self.e_x @ (self.M @ (self.e_x * x)),
                    self.e_y @ (self.M @ (self.e_y * x)),
                ]
            )
            / self.mass_total
        )
        V, Vc = self._stored(z)
        ic, ia = b[rm.contact_nodes], b[rm.attachment_nodes]

        def nodal(vec, blocks):
            return np.column_stack([vec[2 * blocks], vec[2 * blocks + 1]])

        return ShoeStepResult(
            converged=converged,
            displacement=u_nodes,
            velocity=v_nodes,
            ground_force=nodal(ground, ic),
            attachment_force=nodal(attach, ia),
            kinetic_energy=0.5 * float(v @ Mv),
            stored_energy=V,
            contact_stored_energy=Vc,
            viscous_dissipation=visc,
            contact_dissipation=contact_dissipation,
            linear_momentum=p,
            angular_momentum=L,
            center_of_mass=xG,
            mass=self.mass_total,
            newton_iterations=it,
            active_set_changes=changes,
            message=msg,
            raw_contact_reaction=None if raw is None else nodal(raw, ic),
            diagnostics=diagnostics or {},
        )

    # ------------------------------------------------------------- protocol

    def initialize(
        self, definition: ShoeDefinition, attachment: PrescribedAttachment
    ) -> ShoeStepResult:
        self._build(definition)
        d = definition
        s = self.settings
        if s.attachment_rates == "prescribed" and attachment.node_accelerations is None:
            raise InterfaceValidationError(
                "attachment_rates='prescribed' requires sampled accelerations"
            )
        X0 = np.asarray(d.attachment_origin)
        r, phi = np.asarray(attachment.position), float(attachment.angle)
        w = float(attachment.angular_velocity)
        al = attachment.angular_acceleration
        acc = attachment.acceleration
        c, sn = math.cos(phi), math.sin(phi)
        R = np.array([[c, -sn], [sn, c]])
        N, ns = self.N, self.ns
        z = np.zeros(N)
        v = np.zeros(N)
        Xt = np.column_stack([self.Xz[self.tx], self.Xz[self.ty]])
        rel = (Xt - X0) @ R.T
        xt = r + rel
        perp = np.column_stack([-rel[:, 1], rel[:, 0]])
        vt = np.asarray(attachment.velocity) + w * perp
        z[self.tx], z[self.ty] = xt[:, 0] - Xt[:, 0], xt[:, 1] - Xt[:, 1]
        v[self.tx], v[self.ty] = vt[:, 0], vt[:, 1]
        if self.rot.size:
            z[self.rot] = phi
            v[self.rot] = w
        if acc is None or al is None:
            at = -w * w * rel  # centripetal part only (r_ddot = alpha = 0 assumed)
            self._info["initial_attachment_acceleration"] = (
                "centripetal only (no sampled accelerations)"
            )
        else:
            at = np.asarray(acc) + float(al) * perp - w * w * rel
            self._info["initial_attachment_acceleration"] = "sampled"
        a_rigid = np.zeros(N)
        a_rigid[self.tx], a_rigid[self.ty] = at[:, 0], at[:, 1]
        if self.rot.size and al is not None:
            a_rigid[self.rot] = float(al)
        # contact must be open
        if self.exact:
            gap = z[self.bound_dofs] - self.bound_lower
        else:
            ground = d.contact.ground
            Xc = d.mesh.nodes[d.mesh.contact_nodes]
            uc = np.column_stack([z[self.dofs_cx], z[self.dofs_cy]])
            gap = ground.gap(Xc + uc, attachment.time)
        if np.min(gap) < -1e-12 * self.L_ref:
            raise InterfaceValidationError(
                f"the initial rigid placement penetrates the ground (min gap {np.min(gap):.3e} m); "
                "start the motion with the contact open"
            )
        # constrained initial acceleration with the attachment acceleration prescribed
        f0 = self._internal(z, v)
        fp = self._penalty_force(z)
        rhs = self.f_grav - f0  # penalty force already inside f0 (as R_c = -f_pen)
        P = self.dofs_A
        free = np.setdiff1d(np.arange(N), P)
        a = np.zeros(N)
        a[P] = a_rigid[P]
        M = self.M
        G, _, q = self._tie_parts(z)
        if G is None:
            a[free] = spla.spsolve(
                sp.csc_matrix(M[free][:, free]), rhs[free] - M[free][:, P] @ a[P]
            )
        else:
            # G a = -R(theta_i) d_s theta_dot_i^2 (second time derivative of the tie)
            th = q.reshape(-1, 3)[self.tie.masters, 2]
            thd = v[ns:].reshape(-1, 3)[self.tie.masters, 2]
            dvec = self.tie.d
            cth, sth = np.cos(th), np.sin(th)
            Rd = np.column_stack(
                [
                    cth * dvec[:, 0] - sth * dvec[:, 1],
                    sth * dvec[:, 0] + cth * dvec[:, 1],
                ]
            )
            crhs = -(Rd * (thd**2)[:, None]).reshape(-1)
            scale = float(np.mean(np.abs(M.diagonal()[free])))
            A = sp.bmat(
                [[M[free][:, free], scale * G[:, free].T], [scale * G[:, free], None]],
                format="csc",
            )
            b = np.concatenate(
                [rhs[free] - M[free][:, P] @ a[P], scale * (crhs - G[:, P] @ a[P])]
            )
            sol = spla.spsolve(A, b)
            a[free] = sol[: free.size]
        self.z, self.v, self.a = z, v, a
        self.t = float(attachment.time)
        # alpha-level reaction channels at t0 (fhat_0 = F_0)
        Ma = M @ a
        resid = Ma + f0 - self.f_grav
        F_A = np.zeros(N)
        F_A[P] = resid[P]
        self.fhat_A = F_A
        self.fhat_g = fp.copy()
        self.lam_c = np.zeros(self.bound_dofs.size)
        self.active = np.zeros(self.bound_dofs.size, dtype=bool)
        self.lam_tc = np.zeros(self.bound_dofs.size)  # tangential (friction) reactions
        self.stick = np.zeros(self.bound_dofs.size, dtype=bool)
        self.slip_sign = np.zeros(self.bound_dofs.size)  # +-1 on slipping nodes
        self.lam_t = np.zeros(0 if self.tie is None else self.tie.n_constraints)
        self._ever_active = np.zeros(self.dofs_cy.size, dtype=bool)
        self._diag_active = np.zeros(self.dofs_cy.size, dtype=bool)
        zeros = np.zeros(N)
        diag = None
        if self.settings.energy_diagnostics:
            diag = dict.fromkeys(DIAGNOSTIC_INCREMENTS, 0.0)
            diag["plate_energy"] = self._plate_energy(z)
            diag["max_spurious_normal_velocity"] = 0.0
        return self._result(
            z, v, zeros, zeros, 0.0, zeros, 0, 0, "initial state", diagnostics=diag
        )

    # ------------------------------------------------------------------ step

    def step(self, t_start: float, attachment: PrescribedAttachment) -> ShoeStepResult:
        if not self._built:
            raise RuntimeError("initialize() must be called first")
        if abs(t_start - self.t) > 1e-12 * max(1.0, abs(self.t)):
            raise ValueError(f"step starts at {t_start} but the state is at {self.t}")
        s = self.settings
        sch = s.scheme
        am, af, beta, gamma = sch.alpha_m, sch.alpha_f, sch.beta, sch.gamma
        t1 = float(attachment.time)
        dt = t1 - self.t
        if not dt > 0.0:
            raise ValueError("time step must be positive")
        N, ns = self.N, self.ns
        M = self.M
        z0, v0, a0 = self.z, self.v, self.a
        act0 = self.active.copy()
        rm = self.definition.mesh
        Xa = rm.nodes[rm.attachment_nodes]
        P = self.dofs_A
        zP = (np.asarray(attachment.node_positions) - Xa).reshape(-1)
        presc = s.attachment_rates == "prescribed"
        if presc:
            if attachment.node_accelerations is None:
                raise InterfaceValidationError(
                    "attachment_rates='prescribed' requires sampled accelerations"
                )
            vP = np.asarray(attachment.node_velocities).reshape(-1)
            aP = np.asarray(attachment.node_accelerations).reshape(-1)

        c_m = (1.0 - am) / (beta * dt * dt)
        c_u = 1.0 - af
        c_v = (1.0 - af) * gamma / (beta * dt)

        def kin(z1):
            a1 = (z1 - z0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
            v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)
            if presc:
                v1[P], a1[P] = vP, aP
            return v1, a1

        def residual(z1, v1, a1):
            zf = (1.0 - af) * z1 + af * z0
            vf = (1.0 - af) * v1 + af * v0
            a_m = (1.0 - am) * a1 + am * a0
            return M @ a_m + self._internal(zf, vf) - self.f_grav, zf, vf

        # scale-aware force reference (Section 29)
        f_ref = max(
            float(np.max(np.abs(M @ a0))),
            float(np.max(np.abs(M @ v0))) / dt,
            float(np.max(np.abs(self._internal(z0, v0)))),
            float(np.max(np.abs(self.f_grav))),
            1e-300,
        )
        Lr = self.L_ref
        is_rot = np.zeros(N, dtype=bool)
        is_rot[self.rot] = True
        row_scale = np.where(is_rot, 1.0 / Lr, 1.0)  # moments -> forces
        inc_scale = np.where(is_rot, Lr, 1.0)  # rotations -> lengths

        # predictor
        z1 = z0 + dt * v0 + 0.5 * dt * dt * a0
        z1[P] = zP
        bd, lo = self.bound_dofs, self.bound_lower
        if bd.size:
            z1[bd] = np.maximum(z1[bd], lo)
        lam_c = self.lam_c.copy()
        act = self.active.copy()
        lam_t = self.lam_t.copy()
        mu = self.mu if bd.size else 0.0
        cx = self.dofs_cx
        x_stick = z0[cx] + self.v_gt * dt  # stick target: Delta s = 0
        lam_tc = self.lam_tc.copy()
        stick = self.stick.copy()
        slip = np.zeros(bd.size, dtype=bool)
        sig = self.slip_sign.copy()
        r_t = None
        seen: set[bytes] = set()

        def classify(z1_, lam_c_, lam_tc_, act_, cpen_, r_t_):
            ds = z1_[cx] - x_stick
            xi = lam_c_ - cpen_ * (z1_[bd] - lo)
            tau = lam_tc_ - r_t_ * ds
            st = act_ & (np.abs(tau) <= mu * np.maximum(xi, 0.0))
            sl = act_ & ~st
            # slip direction sigma = -sign(tau): lambda_t = -mu sigma lambda_n
            sg = np.where(sl, np.where(tau >= 0.0, -1.0, 1.0), 0.0)
            return st, sl, sg

        n_change = 0
        converged = False
        it = 0
        error = ""
        atol_used = s.atol
        try:
            for it in range(1, s.max_iter + 1):
                v1, a1 = kin(z1)
                R, zf, vf = residual(z1, v1, a1)
                J = c_m * M + self._tangent(zf, vf, c_u, c_v)
                G, g, q1 = self._tie_parts(z1)
                if G is not None:
                    R = R + G.T @ lam_t
                    Hb = self.tie.beam_hessian(lam_t, q1)
                    J = J + sp.block_diag(
                        [sp.csr_matrix((ns, ns)), sp.csr_matrix(Hb)], format="csr"
                    )
                J = sp.csr_matrix(J)
                diag = np.abs(J.diagonal())
                xmax = max(1.0, float(np.max(np.abs(self.Xz + z1))))
                atol_used = max(
                    s.atol, s.roundoff_factor * _EPS * float(np.max(diag)) * xmax
                )
                ftol = s.rtol * f_ref + atol_used
                # active set (exact contact)
                if bd.size:
                    cpen = max(float(np.max(diag[bd])), 1e-300)
                    new_act = (lam_c - cpen * (z1[bd] - lo)) > 0.0
                    if it > 1:
                        n_change += int(np.count_nonzero(new_act != act))
                    act = new_act
                    fixed = np.union1d(P, bd[act])
                else:
                    fixed = P
                Jm, Rm = J, R
                if mu:
                    if r_t is None:
                        r_t = cpen
                    st_n, sl_n, sg_n = classify(z1, lam_c, lam_tc, act, cpen, r_t)
                    if it > 1:
                        n_change += int(np.count_nonzero(st_n != stick))
                        n_change += int(np.count_nonzero(sg_n != sig))
                        # A reversed slip direction means the full Newton step
                        # crossed Delta s = 0: try stick for those nodes. The
                        # convergence test re-checks the exact classification.
                        flip = sl_n & (sg_n * sig < 0.0)
                        st_n, sl_n = st_n | flip, sl_n & ~flip
                        sg_n = np.where(flip, 0.0, sg_n)
                    stick, slip, sig = st_n, sl_n, sg_n
                    key = np.concatenate([act, stick, sig]).tobytes()
                    if key in seen:
                        r_t *= 0.1  # exact semismooth cycle: reduce the augmentation
                    seen.add(key)
                    fixed = np.union1d(fixed, cx[stick])
                    # slip rows: R_x + mu sigma R_y = 0 (lambda_t = -mu sigma lambda_n)
                    T = sp.identity(N, format="csr") + sp.csr_matrix(
                        (mu * sig[slip], (cx[slip], bd[slip])), shape=(N, N)
                    )
                    Jm, Rm = sp.csr_matrix(T @ J), T @ R
                free = np.setdiff1d(np.arange(N), fixed)
                dz = np.zeros(N)
                dz[P] = zP - z1[P]
                if bd.size:
                    dz[bd[act]] = lo[act] - z1[bd[act]]
                if mu:
                    dz[cx[stick]] = x_stick[stick] - z1[cx[stick]]
                rhs_f = -Rm[free] - Jm[free][:, fixed] @ dz[fixed]
                Jff = Jm[free][:, free]
                if G is None:
                    dz[free] = spla.spsolve(sp.csc_matrix(Jff), rhs_f)
                    lam_t_new = lam_t
                else:
                    scale = float(np.mean(np.abs(Jff.diagonal())))
                    Gf = G[:, free]
                    A = sp.bmat([[Jff, scale * Gf.T], [scale * Gf, None]], format="csc")
                    b = np.concatenate([rhs_f, -scale * (g + G[:, fixed] @ dz[fixed])])
                    sol = spla.spsolve(A, b)
                    dz[free] = sol[: free.size]
                    lam_t_new = lam_t + scale * sol[free.size :]
                if not np.all(np.isfinite(dz)):
                    raise _StepFailed("non-finite Newton increment")
                z_new = z1 + dz
                # residual norms (before the update) on free rows; constraint
                r_free = (
                    float(np.max(np.abs((Rm * row_scale)[free]))) if free.size else 0.0
                )
                g_norm = 0.0 if G is None else float(np.max(np.abs(g)))
                feas = True
                if bd.size:
                    R_lin = R[bd] + J[bd] @ dz
                    if G is not None:
                        R_lin = R_lin + (G[:, bd].T @ (lam_t_new - lam_t))
                    lam_new = np.where(act, R_lin, 0.0)
                    feas = bool(
                        np.all(lam_new[act] >= -s.rtol * f_ref - atol_used)
                        and np.all(z_new[bd[~act]] >= lo[~act] - s.utol)
                    )
                    lam_c = lam_new
                    if mu:
                        lam_tc = np.where(
                            stick,
                            R[cx] + J[cx] @ dz,
                            np.where(slip, -mu * sig * lam_new, 0.0),
                        )
                z1, lam_t = z_new, lam_t_new
                zmax = max(1.0, float(np.max(np.abs(z1 * np.where(is_rot, Lr, 1.0)))))
                du_n = float(np.max(np.abs(dz * inc_scale)))
                same_set = True
                if bd.size:
                    same_set = not np.any(((lam_c - cpen * (z1[bd] - lo)) > 0.0) != act)
                    if mu and same_set:
                        st2, _, sg2 = classify(z1, lam_c, lam_tc, act, cpen, r_t)
                        same_set = bool(
                            np.array_equal(st2, stick) and np.array_equal(sg2, sig)
                        )
                if (
                    it > 1
                    and same_set
                    and feas
                    and r_free <= ftol
                    and g_norm <= s.utol + s.rtol * zmax
                    and du_n <= s.utol + s.rtol * zmax
                ):
                    converged = True
                    break
        except (ValueError, ArithmeticError, RuntimeError, _StepFailed) as exc:
            converged, error = False, f": {type(exc).__name__}: {exc}"
        if not converged or not np.all(np.isfinite(z1)):
            msg = f"Newton did not converge in {it} iterations{error}"
            zeros = np.zeros(N)
            return self._result(
                self.z,
                self.v,
                zeros,
                zeros,
                0.0,
                None,
                it,
                n_change,
                msg,
                converged=False,
            )
        v1, a1 = kin(z1)
        R, zf, vf = residual(z1, v1, a1)
        G, g, q1 = self._tie_parts(z1)
        if G is not None:
            R = R + G.T @ lam_t
        # alpha-level reactions
        F_A = np.zeros(N)
        F_A[P] = R[P]
        F_g = self._penalty_force(zf)
        D_f = 0.0
        if bd.size:
            lam_final = np.where(act, R[bd], 0.0)
            F_g[bd] = lam_final
            self.lam_c = lam_final
            if mu:
                lam_tc = np.where(
                    stick, R[cx], np.where(slip, -mu * sig * lam_final, 0.0)
                )
                F_g[cx] = lam_tc
                ds = z1[cx] - x_stick
                D_f = float(
                    np.sum(mu * np.maximum(lam_final[slip], 0.0) * np.abs(ds[slip]))
                )
                self.lam_tc, self.stick, self.slip_sign = lam_tc, stick, sig
        else:
            self.lam_c = lam_c
        raw = F_g.copy()
        if s.force_averaging == "momentum":
            fhat_A = (F_A - am * self.fhat_A) / (1.0 - am)
            fhat_g = (F_g - am * self.fhat_g) / (1.0 - am)
            fbar_A = (1.0 - gamma) * self.fhat_A + gamma * fhat_A
            fbar_g = (1.0 - gamma) * self.fhat_g + gamma * fhat_g
            self.fhat_A, self.fhat_g = fhat_A, fhat_g
        else:
            fbar_A, fbar_g = F_A, F_g
        visc = dt * self._dissipation_rate(0.5 * (z0 + z1), 0.5 * (v0 + v1))
        diag = None
        if s.energy_diagnostics:
            diag = self._energy_diagnostics(z0, v0, z1, v1, dt, act0, act, fbar_g)
        self.z, self.v, self.a, self.t = z1, v1, a1, t1
        self.active, self.lam_t = act, lam_t
        msg = f"converged in {it} iterations; atol used {atol_used:.3e} N"
        if mu:
            msg += (
                f"; stick {int(np.count_nonzero(self.stick))}, "
                f"slip {int(np.count_nonzero(slip))}"
            )
        return self._result(
            z1,
            v1,
            fbar_g,
            fbar_A,
            max(visc, 0.0),
            raw,
            it,
            n_change,
            msg,
            contact_dissipation=D_f,
            diagnostics=diag,
        )

    # -------------------------------------------------------- extra outputs

    def contact_status(self) -> npt.NDArray[np.int64]:
        """Per contact node: 0 open, 1 stick (or closed frictionless), 2 slip (Section 32)."""
        st = np.where(self.active, 1, 0).astype(np.int64)
        if self.mu:
            st[self.active & ~self.stick] = 2
        return st

    def beam_state(self) -> FloatArray | None:
        """Current beam dofs ``q`` (node-major ``(u_x, u_y, theta)``) or ``None``."""
        return None if self.beam is None else self.z[self.ns :].copy()

    def tie_residual(self) -> float:
        """``max |g_tie|`` [m] at the current state (0 without a plate)."""
        if self.tie is None:
            return 0.0
        return float(
            np.max(np.abs(self.tie.residual(self.z[: self.ns], self.z[self.ns :])))
        )

    def tie_interface_forces(self) -> dict[str, FloatArray] | None:
        """Plate-to-foam and foam-to-plate interface forces of the tie (Section 28)."""
        if self.tie is None:
            return None
        return self.tie.interface_forces(
            self.lam_t, self.z[: self.ns], self.z[self.ns :]
        )
