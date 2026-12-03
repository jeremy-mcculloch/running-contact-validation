"""Distributed PETSc/DOLFINx shoe FE backend behind the FE-09 contract (FE-12).

This is an MPI-parallel port of the FE-10 backend
:class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend`. It
solves **the same discrete problem with the same Newton/active-set
iteration**. Only the data layout and the linear algebra change:

* the foam mesh is partitioned across the ranks of ``MPI.COMM_WORLD``;
* foam residuals, tangents, consistent mass, penalty forms and the energy /
  dissipation functionals are assembled by DOLFINx into distributed PETSc
  objects, and scalar functionals are summed with ``MPI_Allreduce``;
* each Newton system is one distributed PETSc ``MATMPIAIJ`` matrix, factored
  by a parallel direct solver (MUMPS by default).

Nothing in the approved model changes (spec Sections 26 and 28-31): P1
displacement, exact nodal Signorini contact (or the penalty baseline),
corotational Euler-Bernoulli plate with the exact rigid-section tie (C2) and
Lagrange multipliers, generalized-alpha ``rho_inf = 0.8``,
``attachment_rates = "integrator"``, momentum-consistent step averages, the
linear-interpolation plate mass, the stress-free rigid initial state and the
Newton round-off floor. The governing equations are those of the FE-10
module docstring.

Global unknown layout
---------------------
The solve vector is ``[u; q; lambda_tie]``:

* ``u``: foam displacements in the DOLFINx global (blocked, interleaved
  ``[x, y]``) numbering. Each rank owns a contiguous range.
* ``q``: beam dofs ``(u_x, u_y, theta)`` per beam node, owned by the last rank.
* ``lambda_tie``: tie multipliers (scaled as in FE-10), owned by the last rank.

The plate is a one-dimensional object with a few dozen nodes, so its residual,
tangent and the tie Jacobian are evaluated redundantly on every rank from the
replicated beam state. Each rank inserts only the matrix rows it owns.
Slot-face (slave) foam dofs may be owned by any rank. The tie column block
``G_s^T`` is inserted by the owner of each slave dof, and the multiplier rows
are inserted by the last rank with global column indices, so the multipoint
constraint is correct across partition boundaries.

Constraints
-----------
The prescribed attachment dofs, the active exact-contact dofs and the fixed
increments are eliminated symmetrically. The fixed columns are moved to the
right-hand side, and each fixed row is replaced by ``d * dz_i = d * dzbar_i``
with ``d`` the mean free diagonal. This gives exactly the FE-10 reduced system
on the free dofs and multipliers. The active set, the feasibility tests and
the convergence test use replicated (gathered) values and exact ``MAX``
reductions, so every rank takes the same decision.

Contact enforcement: the primal-dual active-set (semismooth Newton) iteration
of FE-10 on the exact nodal problem of Section 26. ``SNESVINEWTONRSLS`` is the
static FE-05 solver; the dynamic FE-10 step uses this equivalent active-set
form because the tie multipliers and the Newmark update live in the same
monolithic Newton loop. FE-12 keeps that iteration unchanged so the serial and
distributed solutions agree to round-off.

Coulomb friction (Section 32)
-----------------------------
The exact Coulomb stick/slip/open law of FE-11 is ported unchanged (spec
Section 32 gate 3; researcher's decision in the PR #45 review). The
Alart-Curnier classification, the reversed-slip and set-cycle safeguards, the
stick targets ``u_x,n + (v_g . t) dt`` and the reactions are computed on
replicated per-node arrays, exactly as in FE-10. Stick nodes join the
eliminated set. On slip nodes the ``x`` row is replaced by
``R_x + mu sigma R_y`` (a nonsymmetric row combination). The ``x`` and ``y``
rows of one node belong to the same dof block, so they have the same owner,
and the combination is a rank-local row operation. ``D_f`` is returned as
``contact_dissipation``. ``mu = 0`` runs the frictionless path.

Output ordering
---------------
All FE-09 outputs (nodal displacement and velocity in reference-node order,
contact and attachment nodal forces, energies, momenta, COM, mass) are
replicated on every rank and do not depend on the partition. Reference node
``k`` is mapped to its DOLFINx dof through the mesh input indices, and the
mapping is verified against the dof coordinates.

Failure handling
----------------
Errors raised in rank-local work (Python exceptions, non-finite values) are
gathered at fixed synchronisation points with ``MPI_Allgather``, and every rank
then returns the same unconverged result. A PETSc linear-solver failure is
detected from the collective ``KSPConvergedReason``. No rank returns success
when another fails. Exceptions raised inside a collective DOLFINx/PETSc call
are outside this mechanism, see *Restrictions*.

Restrictions
------------
* The serial FE-10 backend remains the regression reference and the
  default backend (researcher's decision in the PR #45 review).
* Displacement degree 1 only; exact contact needs level ground (as FE-10).

Units: m, s, kg, Pa, Pa s, N, N m, J, W.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import basix.ufl
import dolfinx.fem.petsc as fem_petsc
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import ufl
from dolfinx import __version__ as dolfinx_version
from dolfinx import default_scalar_type, fem, graph, mesh
from mpi4py import MPI
from petsc4py import PETSc

from running_contact_validation.contact import normal_penalty_ufl as npu
from running_contact_validation.dynamics.fe_backend import (
    _EPS,
    FEBackendSettings,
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

__all__ = [
    "LINEAR_SOLVERS",
    "PARTITIONERS",
    "DistributedFEBackendSettings",
    "DistributedShoeFEBackend",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

PARTITIONERS = ("default", "x_stripes", "y_stripes")
LINEAR_SOLVERS = ("mumps", "superlu_dist")


@dataclass(frozen=True)
class DistributedFEBackendSettings(FEBackendSettings):
    """FE-10 settings plus the distribution options of FE-12.

    Attributes
    ----------
    partitioner:
        ``"default"``: the DOLFINx graph partitioner. ``"x_stripes"`` /
        ``"y_stripes"``: cells are assigned to ranks by equal stripes of the
        reference centroid coordinate ``X_1`` / ``X_2``. These verification
        partitions put rank boundaries across the foam material interface, the
        plate slot faces, and the attachment and contact boundaries
        (``x_stripes``), or along the slot faces and the material interface
        (``y_stripes``). The partition never changes the solution beyond
        round-off.
    linear_solver:
        PETSc direct solver for the monolithic Newton systems: ``"mumps"``
        (default) or ``"superlu_dist"``.
    mumps_workspace_percent:
        Initial MUMPS ``ICNTL(14)`` (workspace relaxation, %). It is doubled
        automatically, at most 4 times, if MUMPS reports insufficient
        workspace (``INFOG(1) = -8/-9``). The value used is reported by
        ``describe()``.
    """

    partitioner: str = "default"
    linear_solver: str = "mumps"
    mumps_workspace_percent: int = 100

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.partitioner not in PARTITIONERS:
            raise ValueError(f"partitioner must be one of {PARTITIONERS}")
        if self.linear_solver not in LINEAR_SOLVERS:
            raise ValueError(f"linear_solver must be one of {LINEAR_SOLVERS}")
        if self.mumps_workspace_percent < 1:
            raise ValueError("mumps_workspace_percent must be >= 1")


class _StepFailed(Exception):
    pass


class _Indexed:
    """A replicated global index set and its locally owned part.

    ``get`` returns the replicated values of a distributed local array at the
    set (each entry has exactly one owner, so the ``SUM`` reduction is exact),
    ``put`` writes replicated values into the locally owned entries.
    """

    def __init__(self, comm: MPI.Comm, idx: IntArray, lo: int, hi: int) -> None:
        self.comm = comm
        self.idx = np.asarray(idx, dtype=np.int64)
        self.own = (self.idx >= lo) & (self.idx < hi)
        self.loc = (self.idx[self.own] - lo).astype(np.int64)
        self.size = int(self.idx.size)

    def get(self, arr: FloatArray) -> FloatArray:
        out = np.zeros(self.size)
        out[self.own] = arr[self.loc]
        return self.comm.allreduce(out, op=MPI.SUM)

    def put(self, arr: FloatArray, values: FloatArray) -> None:
        arr[self.loc] = np.asarray(values)[self.own]


def _stripe_partitioner(X: FloatArray, axis: int) -> Callable:
    lo, hi = float(np.min(X[:, axis])), float(np.max(X[:, axis]))

    def partition(comm, nparts, cell_types, cells):
        c = np.asarray(cells[0], dtype=np.int64).reshape(-1, 3)
        xm = X[c, axis].mean(axis=1)
        dest = np.floor((xm - lo) / (hi - lo) * nparts).astype(np.int32)
        dest = np.clip(dest, 0, nparts - 1).astype(np.int32)
        return graph.adjacencylist(dest)._cpp_object

    return partition


class DistributedShoeFEBackend:
    """MPI-parallel DOLFINx/PETSc shoe FE backend implementing the FE-09 step contract.

    Run it on every rank of ``MPI.COMM_WORLD`` with identical arguments, e.g.
    ``mpirun -n 3 python3 script.py``. It returns identical replicated FE-09
    results on every rank. One instance runs one simulation (``initialize``
    resets it). With one rank it reproduces
    :class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend` up
    to linear-solver round-off.
    """

    def __init__(self, settings: DistributedFEBackendSettings | None = None) -> None:
        self.settings = settings or DistributedFEBackendSettings()
        if not isinstance(self.settings, DistributedFEBackendSettings):
            raise TypeError("settings must be DistributedFEBackendSettings")
        self.comm: MPI.Comm = MPI.COMM_WORLD
        self._built = False
        self._info: dict[str, object] = {}
        self._fault: Callable[[str], None] | None = None  # test hook (see tests)

    # ------------------------------------------------------------------ info

    def describe(self) -> Mapping[str, object]:
        s = self.settings
        out: dict[str, object] = {
            "backend": "DistributedShoeFEBackend (FE-12)",
            "dolfinx": dolfinx_version,
            "petsc": ".".join(str(v) for v in PETSc.Sys.getVersion()),
            "mpi_ranks": self.comm.size,
            "assembly": "DOLFINx forms -> distributed PETSc MATMPIAIJ, "
            f"parallel direct solve ({s.linear_solver})",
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

    # ---------------------------------------------------- collective helpers

    @contextmanager
    def _collective(self, what: str) -> Iterator[None]:
        """Run rank-local work; raise ``_StepFailed`` on every rank if any rank failed.

        The body must not contain collective calls that a failing rank could
        skip.
        """
        err = None
        try:
            if self._fault is not None:
                self._fault(what)
            yield
        except Exception as exc:  # noqa: BLE001 - re-raised collectively
            err = f"{what} failed on rank {self.comm.rank}: {type(exc).__name__}: {exc}"
        errs = [e for e in self.comm.allgather(err) if e]
        if errs:
            raise _StepFailed("; ".join(errs))

    def _max(self, x: float) -> float:
        return float(self.comm.allreduce(float(x), op=MPI.MAX))

    def _sum(self, x: float) -> float:
        # Broadcast from rank 0 so that every rank uses bitwise the same value.
        return float(self.comm.bcast(self.comm.allreduce(float(x), op=MPI.SUM), root=0))

    def _all_finite(self, *arrays) -> bool:
        ok = all(bool(np.all(np.isfinite(a))) for a in arrays)
        return bool(self.comm.allreduce(ok, op=MPI.LAND))

    # -------------------------------------------------------------- building

    def _build(self, d: ShoeDefinition) -> None:
        s = self.settings
        comm = self.comm
        rank, size = comm.rank, comm.size
        self.last = size - 1
        rm = d.mesh
        X = np.asarray(rm.nodes, dtype=np.float64)
        n = rm.n_nodes
        cfg = d.contact
        fl = cfg.friction
        # Section 32: exact Coulomb at the exact-contact nodes (as FE-10/FE-11);
        # mu = 0 or frictionless runs exactly the frictionless path
        self.mu = (
            float(fl.mu)
            if fl is not None and fl.kind == "coulomb" and fl.mu > 0.0
            else 0.0
        )
        self.v_gt = float(cfg.ground.tangential_velocity)
        el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
        if s.partitioner == "default":
            part = None
        else:
            part = _stripe_partitioner(X, 0 if s.partitioner == "x_stripes" else 1)
        if rank == 0:
            cells, xin = np.asarray(rm.triangles, dtype=np.int64), X
        else:
            cells, xin = np.zeros((0, 3), dtype=np.int64), np.zeros((0, 2))
        domain = mesh.create_mesh(comm, cells, el, xin, partitioner=part)
        tdim = domain.topology.dim
        nc = domain.topology.index_map(tdim).size_local
        orig = np.asarray(domain.topology.original_cell_index, dtype=np.int64)
        tags = mesh.meshtags(
            domain,
            tdim,
            np.arange(nc, dtype=np.int32),
            np.asarray(rm.cell_regions)[orig[:nc]].astype(np.int32),
        )
        V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
        im = V.dofmap.index_map
        if V.dofmap.index_map_bs != 2:
            raise RuntimeError("expected a blocked P1 vector space")
        nown = im.size_local
        lr0 = int(im.local_range[0])
        if im.size_global != n:
            raise RuntimeError("P1 dof count differs from the reference node count")
        # reference node -> global dof block (via input node indices)
        nloc_all = nown + im.num_ghosts
        dof_orig = -np.ones(nloc_all, dtype=np.int64)
        gidx = np.asarray(domain.geometry.input_global_indices, dtype=np.int64)
        gdm = domain.geometry.dofmap
        vdm = V.dofmap.list
        ncl = gdm.shape[0]
        dof_orig[vdm[:ncl].reshape(-1)] = gidx[gdm[:ncl].reshape(-1)]
        coords = V.tabulate_dof_coordinates()[:, :2]
        o_own = dof_orig[:nown]
        ok = bool(np.all(o_own >= 0)) and (
            nown == 0
            or float(np.max(np.abs(coords[:nown] - X[o_own])))
            <= 1e-12 * max(1.0, float(np.max(np.abs(X))))
        )
        if not comm.allreduce(ok, op=MPI.LAND):
            raise RuntimeError("could not match DOLFINx dofs to reference nodes")
        pairs = comm.allgather((o_own, lr0 + np.arange(nown, dtype=np.int64)))
        block = -np.ones(n, dtype=np.int64)
        for o, gb in pairs:
            block[o] = gb
        if np.any(block < 0) or np.unique(block).size != n:
            raise RuntimeError("reference node to dof map is not a bijection")
        self.block = block  # reference node -> global dof block
        self.domain, self.V, self.tags = domain, V, tags
        self.nown = nown
        ns = 2 * n
        self.ns = ns
        f_lo, f_hi = 2 * lr0, 2 * (lr0 + nown)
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
        if cfg.method == "penalty":
            fdim = tdim - 1
            domain.topology.create_connectivity(fdim, tdim)
            ext = mesh.exterior_facet_indices(domain.topology)
            fverts = mesh.entities_to_geometry(domain, fdim, ext)
            cset = set(np.asarray(rm.contact_nodes).tolist())
            sel = np.array(
                [all(int(gidx[v]) in cset for v in fv) for fv in fverts], dtype=bool
            ).reshape(-1)
            facets = np.sort(ext[sel]).astype(np.int32) if ext.size else ext
            n_fac = int(comm.allreduce(int(facets.size), op=MPI.SUM))
            if n_fac == 0:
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
            fpen = fem.form(
                -npu.contact_virtual_work(self.uf, w, plane, cfg.penalty, boundary)
            )
            self._penalty = {
                "force": fpen,
                "force_vec": fem_petsc.create_vector(V),
                "energy": fem.form(Wc),
                "n_facets": n_fac,
            }
        self._R, self._J, self._W = fem.form(R), fem.form(J), fem.form(W)
        self._D = fem.form(fr.dissipation_rate(self.uf, self.vf, regions, width, tags))
        self._R_vec = fem_petsc.create_vector(V)
        self._J_mat = fem_petsc.create_matrix(self._J)
        Mf_mat = fem_petsc.assemble_matrix(
            fem.form(fr.mass_form(du, w, regions, width, tags))
        )
        Mf_mat.assemble()
        Mf = self._local_csr(Mf_mat)
        Mf_mat.destroy()
        # plate
        self.beam: PlateBeam | None = None
        self.tie: RigidSectionTie | None = None
        nb = 0
        Mb = sp.csr_matrix((0, 0))
        slave_dofs = np.zeros(0, dtype=np.int64)
        if d.plate is not None:
            st = find_slot_tie(d, s.slot_tolerance)
            self.beam = PlateBeam(
                st.beam_nodes, d.plate.section, "corotational_euler_bernoulli"
            )
            m_sl = len(st.slave_nodes)
            # compact slave numbering: slave k <-> compact dofs (2k, 2k + 1)
            self.tie = RigidSectionTie(
                self.beam,
                X[st.slave_nodes],
                np.arange(m_sl),
                st.master_nodes,
                2 * m_sl,
                linearized=False,
                tolerance=1e-6,
            )
            sb = self.block[st.slave_nodes]
            slave_dofs = (2 * sb[:, None] + np.arange(2)).reshape(-1)
            nb = self.beam.ndof
            Mb = plate_mass_matrix(self.beam)
            self.slot = st
        self.nb = nb
        nt = 0 if self.tie is None else self.tie.n_constraints
        self.nt = nt
        N = ns + nb
        self.N = N
        self.NS = N + nt
        is_last = rank == self.last
        # local ownership of the z layout [u; q] and solve layout [u; q; lam]
        self.z_lo = f_lo
        self.z_hi = f_hi + (nb if is_last else 0)
        self.nz = self.z_hi - self.z_lo
        self.nsol = self.nz + (nt if is_last else 0)
        self.s_hi = self.z_lo + self.nsol
        self.is_last = is_last
        self.slaves = _Indexed(comm, slave_dofs, self.z_lo, self.z_hi)
        beam_idx = ns + np.arange(nb, dtype=np.int64)
        self.beam_dofs = beam_idx
        # composite mass matrix (local rows of the z layout, global columns)
        Mz = sp.csr_matrix((Mf.data, Mf.indices, Mf.indptr), shape=(Mf.shape[0], N))
        if is_last and nb:
            Mbz = sp.csr_matrix(
                sp.hstack([sp.csr_matrix((nb, ns)), sp.csr_matrix(Mb)], format="csr")
            )
            Mz = sp.vstack([Mz, Mbz], format="csr")
        self.Mz_loc = Mz
        self.M_mat = self._petsc_mat(Mz, (self.nz, N))
        # local reference coordinates and translation / rotation masks
        Xz = np.zeros(self.nz)
        Xz[: 2 * nown] = coords[:nown].reshape(-1)
        tx = np.zeros(self.nz, dtype=bool)
        ty = np.zeros(self.nz, dtype=bool)
        tx[0 : 2 * nown : 2] = True
        ty[1 : 2 * nown : 2] = True
        rot = np.zeros(self.nz, dtype=bool)
        if is_last and nb:
            o = 2 * nown
            Xz[o:] = np.column_stack(
                [self.beam.X, np.zeros(self.beam.n_nodes)]
            ).reshape(-1)
            tx[o + 0 :: 3] = True
            ty[o + 1 :: 3] = True
            rot[o + 2 :: 3] = True
        self.Xz, self.tx, self.ty, self.rot = Xz, tx, ty, rot
        g = np.asarray(d.gravity)
        e_g = np.zeros(self.nz)
        e_g[tx] = g[0]
        e_g[ty] = g[1]
        self.f_grav = self._M(e_g)
        self.e_x = tx.astype(np.float64)
        self.e_y = ty.astype(np.float64)
        self.mass_total = self._sum(float(self.e_x @ self._M(self.e_x)))
        # interface dof sets (replicated global indices)
        ia = self.block[rm.attachment_nodes]
        dofs_A = (2 * ia[:, None] + np.arange(2)).reshape(-1)
        ic = self.block[rm.contact_nodes]
        self.P = _Indexed(comm, dofs_A, self.z_lo, self.z_hi)
        self.cx = _Indexed(comm, 2 * ic, self.z_lo, self.z_hi)
        self.cy = _Indexed(comm, 2 * ic + 1, self.z_lo, self.z_hi)
        self.exact = cfg.method == "exact"
        ground = cfg.ground
        if self.exact:
            self.bd = self.cy
            self.bound_lower = ground.point[1] - X[rm.contact_nodes, 1]
        else:
            self.bd = _Indexed(comm, np.zeros(0, dtype=np.int64), self.z_lo, self.z_hi)
            self.bound_lower = np.zeros(0)
        if self.tie is not None:
            sl = set(self.block[self.slot.slave_nodes].tolist())
            if sl & set(ia.tolist()) or sl & set(ic.tolist()):
                raise InterfaceValidationError(
                    "slot-face nodes may not be attachment or contact nodes"
                )
        self.L_ref = float(np.max(np.ptp(X, axis=0)))
        self.definition = d
        self._ksp_count = 0
        self._build_solver()
        parts = comm.allgather(
            (
                int(nc),
                int(nown),
                int(np.count_nonzero(self.slaves.own)),
                int(np.count_nonzero(self.cy.own)),
                int(np.count_nonzero(self.P.own)) // 2,
            )
        )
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
            "partition_cells_per_rank": [p[0] for p in parts],
            "partition_owned_nodes_per_rank": [p[1] for p in parts],
            "partition_slave_dofs_per_rank": [p[2] for p in parts],
            "partition_contact_nodes_per_rank": [p[3] for p in parts],
            "partition_attachment_nodes_per_rank": [p[4] for p in parts],
            "beam_and_multiplier_owner_rank": self.last,
        }
        if self._penalty is not None:
            self._info["penalty"] = {
                "k_n": cfg.penalty.k_n,
                "regularization": cfg.penalty.regularization,
                "eps": cfg.penalty.eps,
                "facets": self._penalty["n_facets"],
            }
        self._built = True

    # ------------------------------------------------------- linear algebra

    def _local_csr(self, A: PETSc.Mat) -> sp.csr_matrix:
        """Locally owned rows of a DOLFINx PETSc matrix (global column indices)."""
        ip, ci, va = A.getValuesCSR()
        nrow = len(ip) - 1
        return sp.csr_matrix(
            (va.copy(), ci.astype(np.int64), ip.astype(np.int64)),
            shape=(nrow, A.getSize()[1]),
        )

    def _ldiag(self, A: sp.csr_matrix) -> FloatArray:
        """Diagonal entries ``A[i, z_lo + i]`` of the locally owned z-layout rows."""
        m = self.nz
        i = np.arange(m)
        return np.asarray(sp.csr_matrix(A)[i, self.z_lo + i]).reshape(-1)

    def _petsc_mat(
        self, A: sp.csr_matrix, local_rows_size: tuple[int, int]
    ) -> PETSc.Mat:
        nloc, nglob = local_rows_size
        A = sp.csr_matrix(A)
        A.sum_duplicates()
        A.sort_indices()
        # Column layout: same local sizes as the rows (square system).
        mat = PETSc.Mat().createAIJ(
            size=((nloc, nglob), (nloc, nglob)),
            csr=(
                A.indptr.astype(PETSc.IntType),
                A.indices.astype(PETSc.IntType),
                A.data.astype(PETSc.ScalarType),
            ),
            comm=self.comm,
        )
        mat.assemble()
        return mat

    def _vec(self, arr: FloatArray, nglob: int) -> PETSc.Vec:
        return PETSc.Vec().createWithArray(
            np.ascontiguousarray(arr, dtype=PETSc.ScalarType),
            size=(arr.size, nglob),
            comm=self.comm,
        )

    def _M(self, x: FloatArray) -> FloatArray:
        """Local rows of ``M x`` (z layout)."""
        xv = self._vec(x, self.N)
        yv = self.M_mat.createVecLeft()
        self.M_mat.mult(xv, yv)
        out = yv.getArray().copy()
        xv.destroy()
        yv.destroy()
        return out

    def _matvec(self, A: PETSc.Mat, x: FloatArray, nglob: int) -> FloatArray:
        xv = self._vec(x, nglob)
        yv = A.createVecLeft()
        A.mult(xv, yv)
        out = yv.getArray().copy()
        xv.destroy()
        yv.destroy()
        return out

    def _build_solver(self) -> None:
        """Fixed sparsity pattern, matrix and direct solver reused for every solve.

        The pattern holds every entry any Newton or initial-acceleration
        system can use: the foam tangent pattern of DOLFINx, a dense beam
        block, the tie blocks and the full diagonal (for eliminated rows).
        Inserting values into a fixed pattern lets the direct solver reuse
        its symbolic analysis and keeps a single factorization object per
        run. Re-creating a MUMPS instance at every Newton iteration triggered
        MUMPS internal load-balancing message errors on long multi-rank runs.
        """
        NS, nsol, lo = self.NS, self.nsol, self.z_lo
        nown2, ns, nb, N = 2 * self.nown, self.ns, self.nb, self.N
        # Pattern from a separately assembled tangent: calling assemble() on the
        # empty preallocated matrix would compress its pattern, and later
        # insertions would then be dropped.
        Jtmp = fem_petsc.assemble_matrix(self._J)
        Jtmp.assemble()
        Jp = self._local_csr(Jtmp)
        Jtmp.destroy()
        rows = [
            np.repeat(np.arange(Jp.shape[0]), np.diff(Jp.indptr)),
            self.Mz_loc.nonzero()[0],
        ]
        cols = [Jp.indices, self.Mz_loc.nonzero()[1]]
        # full diagonal
        rows.append(np.arange(nsol))
        cols.append(lo + np.arange(nsol))
        if self.is_last and nb:
            br, bc = np.meshgrid(np.arange(nb), np.arange(nb), indexing="ij")
            rows.append(nown2 + br.reshape(-1))
            cols.append(ns + bc.reshape(-1))
        if self.tie is not None:
            nt = self.nt
            mult = N + np.arange(nt)
            m_sl = self.tie.slaves.size
            # G_s: constraint row 2k+a <-> slave dof (2k+a); G_b: beam dofs 3i+a, 3i+2
            sd = self.slaves.idx
            own = (sd >= lo) & (sd < lo + nown2)
            rows.append(sd[own] - lo)
            cols.append(mult[own])
            gr = np.repeat(np.arange(2 * m_sl), 2)
            mi = np.repeat(self.tie.masters, 2)
            a = np.tile(np.arange(2), m_sl)
            gc = np.column_stack([3 * mi + a, 3 * mi + 2]).reshape(-1)
            if self.is_last:
                rows.append(nown2 + gc)
                cols.append(mult[gr])
                mo = nown2 + nb
                rows.append(mo + np.arange(2 * m_sl))
                cols.append(sd)
                rows.append(mo + gr)
                cols.append(ns + gc)
        r = np.concatenate(rows).astype(np.int64)
        c = np.concatenate(cols).astype(np.int64)
        P = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(nsol, NS))
        P.sum_duplicates()
        P.sort_indices()
        P.data[:] = 1.0
        self._pattern = P
        A = PETSc.Mat().createAIJ(
            size=((nsol, NS), (nsol, NS)),
            csr=(
                P.indptr.astype(PETSc.IntType),
                P.indices.astype(PETSc.IntType),
                np.zeros(P.nnz, dtype=PETSc.ScalarType),
            ),
            comm=self.comm,
        )
        A.assemble()
        A.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATION_ERR, True)
        self._A = A
        self._ksp = PETSc.KSP().create(self.comm)
        self._ksp.setOperators(A)
        self._mumps_workspace = self.settings.mumps_workspace_percent
        self._mumps_retries = 0
        self._configure_pc()
        self._info["system_nonzeros"] = int(self.comm.allreduce(int(P.nnz), op=MPI.SUM))

    def _configure_pc(self) -> None:
        """Direct LU on the monolithic system (MUMPS or SuperLU_dist).

        MUMPS ``ICNTL(14)`` is the percentage by which the factorization
        workspace may exceed the analysis estimate. Delayed pivots on the
        indefinite saddle-point system (zero multiplier diagonal) can exceed
        the default and give ``INFOG(1) = -9``, observed on 2-3 ranks with
        the n = 4 and n = 8 meshes. This is a linear-algebra setting. The
        factorization, when it succeeds, is the same.
        """
        ksp = self._ksp
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType(self.settings.linear_solver)
        ksp.setOptionsPrefix("rcv_fe12_")
        ksp.setFromOptions()
        if self.settings.linear_solver == "mumps":
            pc.setFactorSetUpSolverType()
            pc.getFactorMatrix().setMumpsIcntl(14, int(self._mumps_workspace))

    def _ksp_solve(self, bv: PETSc.Vec, xv: PETSc.Vec) -> int:
        """Solve; on a MUMPS workspace failure, double ``ICNTL(14)`` and retry (max 4 times)."""
        self._ksp.solve(bv, xv)
        reason = self._ksp.getConvergedReason()
        while (
            reason < 0
            and self.settings.linear_solver == "mumps"
            and self._mumps_retries < 4
        ):
            info = int(self._ksp.getPC().getFactorMatrix().getMumpsInfog(1))
            # INFOG(1) is global (identical on every rank)
            if info not in (-8, -9):
                break
            self._mumps_retries += 1
            self._mumps_workspace *= 2
            self._ksp.reset()
            self._ksp.setOperators(self._A)
            self._configure_pc()
            self._ksp.solve(bv, xv)
            reason = self._ksp.getConvergedReason()
        self._info["mumps_icntl14"] = int(self._mumps_workspace)
        self._info["mumps_workspace_retries"] = int(self._mumps_retries)
        return reason

    def _solve(
        self,
        A: sp.csr_matrix,
        rhs: FloatArray,
        fixed: IntArray,
        dz_fixed: FloatArray,
        dscale: float,
    ) -> FloatArray:
        """Solve ``A x = rhs`` (solve layout) with ``x[fixed] = dz_fixed`` imposed.

        The fixed columns are moved to the right-hand side and each fixed row
        becomes ``dscale * x_i = dscale * dz_i``, so the free part equals the
        FE-10 reduced system's solution.
        """
        NS = self.NS
        lo, hi = self.z_lo, self.s_hi
        with self._collective("constraint elimination"):
            fixed = np.asarray(fixed, dtype=np.int64)
            dz_fixed = np.asarray(dz_fixed, dtype=np.float64)
            b = rhs.copy()
            if fixed.size:
                b -= A[:, fixed] @ dz_fixed
            keep_c = np.ones(NS)
            keep_c[fixed] = 0.0
            own = (fixed >= lo) & (fixed < hi)
            lf = fixed[own] - lo
            keep_r = np.ones(A.shape[0])
            keep_r[lf] = 0.0
            Ae = sp.diags(keep_r) @ A @ sp.diags(keep_c)
            Ae = Ae + sp.csr_matrix(
                (np.full(lf.size, dscale), (lf, fixed[own])), shape=A.shape
            )
            b[lf] = dscale * dz_fixed[own]
            Ae = sp.csr_matrix(Ae)
            Ae.sum_duplicates()
            Ae.eliminate_zeros()
            Ae.sort_indices()
            inside = Ae.multiply(self._pattern)
            inside.eliminate_zeros()
            if inside.nnz != Ae.nnz:
                raise RuntimeError("system entry outside the fixed sparsity pattern")
        mat = self._A
        mat.zeroEntries()
        mat.setValuesCSR(
            Ae.indptr.astype(PETSc.IntType),
            Ae.indices.astype(PETSc.IntType),
            Ae.data.astype(PETSc.ScalarType),
        )
        mat.assemble()
        bv = self._vec(b, NS)
        xv = mat.createVecRight()
        self._ksp_count += 1
        reason = self._ksp_solve(bv, xv)
        x = xv.getArray().copy()
        for o in (bv, xv):
            o.destroy()
        if reason < 0:
            raise _StepFailed(
                f"PETSc linear solve failed (KSPConvergedReason {reason})"
            )
        return x

    # ----------------------------------------------------------- assembly

    def _beam_q(self, z: FloatArray) -> FloatArray:
        if not self.nb:
            return np.zeros(0)
        q = z[2 * self.nown :] if self.is_last else None
        return np.asarray(self.comm.bcast(q, root=self.last), dtype=np.float64)

    def _set(self, z: FloatArray, v: FloatArray | None) -> None:
        m = 2 * self.nown
        self.uf.x.array[:m] = z[:m]
        self.uf.x.scatter_forward()
        if v is not None:
            self.vf.x.array[:m] = v[:m]
            self.vf.x.scatter_forward()

    def _assemble_vec(self, form, vec: PETSc.Vec) -> FloatArray:
        with vec.localForm() as loc:
            loc.set(0.0)
        fem_petsc.assemble_vector(vec, form)
        vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        return vec.getArray(readonly=True)[: 2 * self.nown].copy()

    def _internal(self, z: FloatArray, v: FloatArray) -> FloatArray:
        self._set(z, v)
        f = np.zeros(self.nz)
        f[: 2 * self.nown] = self._assemble_vec(self._R, self._R_vec)
        q = self._beam_q(z)
        if self.beam is not None:
            with self._collective("beam internal force"):
                fb = self.beam.internal_force(q)
                if self.is_last:
                    f[2 * self.nown :] = fb
        return f

    def _foam_tangent(self, z: FloatArray, v: FloatArray, c_u: float, c_v: float):
        self._set(z, v)
        self._rate.value = c_v / c_u
        A = self._J_mat
        A.zeroEntries()
        fem_petsc.assemble_matrix(A, self._J)
        A.assemble()
        return c_u * self._local_csr(A)

    def _penalty_force(self, z: FloatArray) -> FloatArray:
        f = np.zeros(self.nz)
        if self._penalty is not None:
            self._set(z, None)
            f[: 2 * self.nown] = self._assemble_vec(
                self._penalty["force"], self._penalty["force_vec"]
            )
        return f

    def _stored(self, z: FloatArray) -> tuple[float, float]:
        self._set(z, None)
        V = self._sum(fem.assemble_scalar(self._W))
        q = self._beam_q(z)
        if self.beam is not None:
            V += float(self.beam.energy(q))
        Vc = 0.0
        if self._penalty is not None:
            Vc = self._sum(fem.assemble_scalar(self._penalty["energy"]))
        return V, Vc

    def _dissipation_rate(self, z: FloatArray, v: FloatArray) -> float:
        self._set(z, v)
        return self._sum(fem.assemble_scalar(self._D))

    def _tie_parts(self, z: FloatArray):
        """Replicated tie pieces: compact ``G_s``, ``G_b``, residual ``g``, ``q``, ``u_s``."""
        if self.tie is None:
            return None
        q = self._beam_q(z)
        u_s = self.slaves.get(z)
        Gs, Gb = self.tie.jacobians(q)
        g = self.tie.residual(u_s, q)
        return Gs, Gb, g, q, u_s

    def _system(self, Kz: sp.csr_matrix, tie, tie_scale: float) -> sp.csr_matrix:
        """Local rows (solve layout) of ``[[J, s G^T], [s G, 0]]`` with ``J = Kz``.

        ``Kz`` holds the local rows of the z-layout matrix (foam rows and, on
        the last rank, beam rows) with global columns.
        """
        NS = self.NS
        nown2 = 2 * self.nown
        lo = self.z_lo
        Kz = sp.csr_matrix((Kz.data, Kz.indices, Kz.indptr), shape=(Kz.shape[0], NS))
        if tie is None:
            return Kz
        Gs, Gb = tie[0], tie[1]
        nt, ns, nb = self.nt, self.ns, self.nb
        mult = self.N + np.arange(nt)
        rows, cols, vals = [], [], []
        # G_s^T in the (locally owned) slave foam rows; G_s is a selection matrix
        Gs_coo = Gs.tocoo()
        sd = self.slaves.idx[Gs_coo.col]  # global slave dof of each entry
        own = (sd >= lo) & (sd < lo + nown2)
        rows.append(sd[own] - lo)
        cols.append(mult[Gs_coo.row[own]])
        vals.append(tie_scale * Gs_coo.data[own])
        if self.is_last:
            o = nown2
            Gb_coo = Gb.tocoo()
            # beam rows: K_b (+ H_tie) are already in Kz; add s G_b^T
            rows.append(o + Gb_coo.col)
            cols.append(mult[Gb_coo.row])
            vals.append(tie_scale * Gb_coo.data)
            # multiplier rows: s [G_s, G_b]
            mo = o + nb
            rows.append(mo + Gs_coo.row)
            cols.append(sd)
            vals.append(tie_scale * Gs_coo.data)
            rows.append(mo + Gb_coo.row)
            cols.append(ns + Gb_coo.col)
            vals.append(tie_scale * Gb_coo.data)
        r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
        v = np.concatenate(vals) if vals else np.zeros(0)
        nrow = self.nsol
        Kpad = sp.csr_matrix(
            (
                Kz.data,
                Kz.indices,
                np.concatenate([Kz.indptr, np.full(nrow - Kz.shape[0], Kz.indptr[-1])]),
            ),
            shape=(nrow, NS),
        )
        return sp.csr_matrix(Kpad + sp.csr_matrix((v, (r, c)), shape=(nrow, NS)))

    def _GT_lam(self, tie, lam: FloatArray) -> FloatArray:
        """Local rows (z layout) of ``G^T lam`` (unscaled)."""
        out = np.zeros(self.nz)
        if tie is None:
            return out
        Gs, Gb, *_ = tie
        gs = Gs.T @ lam  # compact slave dofs
        self.slaves.put(out, gs)
        if self.is_last:
            out[2 * self.nown :] += Gb.T @ lam
        return out

    def _z_tangent(self, zf, vf, c_m, c_u, c_v) -> sp.csr_matrix:
        """Local rows of ``c_m M + (1 - af)(K + gamma/(beta dt) C)`` (z layout, N columns)."""
        Kf = self._foam_tangent(zf, vf, c_u, c_v)
        q = self._beam_q(zf)
        with self._collective("beam tangent"):
            K = sp.csr_matrix(
                (Kf.data, Kf.indices, Kf.indptr), shape=(Kf.shape[0], self.N)
            )
            if self.is_last and self.nb:
                Kb = c_u * sp.csr_matrix(self.beam.tangent(q))
                Kbz = sp.hstack([sp.csr_matrix((self.nb, self.ns)), Kb], format="csr")
                K = sp.vstack([K, Kbz], format="csr")
            J = c_m * self.Mz_loc + K
        return sp.csr_matrix(J)

    # ---------------------------------------------------------- diagnostics

    def _gather_nodal(self, arr: FloatArray) -> FloatArray:
        """Reference-node ordered ``(n, 2)`` array from local foam entries."""
        n = self.definition.mesh.n_nodes
        out = np.zeros((n, 2))
        # owned dof blocks -> reference nodes
        if not hasattr(self, "_own_nodes"):
            lr0 = self.z_lo // 2
            b = self.block
            sel = (b >= lr0) & (b < lr0 + self.nown)
            self._own_nodes = np.flatnonzero(sel)
            self._own_blocks = b[sel] - lr0
        out[self._own_nodes] = arr[: 2 * self.nown].reshape(-1, 2)[self._own_blocks]
        return self.comm.allreduce(out, op=MPI.SUM)

    def _result(
        self,
        z: FloatArray,
        v: FloatArray,
        ground_x: FloatArray,
        ground_y: FloatArray,
        attach: FloatArray,
        visc: float,
        raw: tuple[FloatArray, FloatArray] | None,
        it: int,
        changes: int,
        msg: str,
        converged: bool = True,
        contact_dissipation: float = 0.0,
    ) -> ShoeStepResult:
        Mv = self._M(v)
        x = self.Xz + z
        p = np.array(
            [self._sum(float(Mv[self.tx].sum())), self._sum(float(Mv[self.ty].sum()))]
        )
        L_loc = float(np.sum(x[self.tx] * Mv[self.ty] - x[self.ty] * Mv[self.tx]))
        L_loc += float(Mv[self.rot].sum())
        L = self._sum(L_loc)
        xG = (
            np.array(
                [
                    self._sum(float(self.e_x @ self._M(self.e_x * x))),
                    self._sum(float(self.e_y @ self._M(self.e_y * x))),
                ]
            )
            / self.mass_total
        )
        V, Vc = self._stored(z)
        ke = 0.5 * self._sum(float(v @ Mv))
        u_nodes = self._gather_nodal(z)
        v_nodes = self._gather_nodal(v)
        return ShoeStepResult(
            converged=converged,
            displacement=u_nodes,
            velocity=v_nodes,
            ground_force=np.column_stack([ground_x, ground_y]),
            attachment_force=np.asarray(attach).reshape(-1, 2),
            kinetic_energy=ke,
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
            raw_contact_reaction=None if raw is None else np.column_stack(raw),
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
        Rm = np.array([[c, -sn], [sn, c]])
        nz = self.nz
        z = np.zeros(nz)
        v = np.zeros(nz)
        Xt = np.column_stack([self.Xz[self.tx], self.Xz[self.ty]])
        rel = (Xt - X0) @ Rm.T
        xt = r + rel
        perp = np.column_stack([-rel[:, 1], rel[:, 0]])
        vt = np.asarray(attachment.velocity) + w * perp
        z[self.tx], z[self.ty] = xt[:, 0] - Xt[:, 0], xt[:, 1] - Xt[:, 1]
        v[self.tx], v[self.ty] = vt[:, 0], vt[:, 1]
        z[self.rot] = phi
        v[self.rot] = w
        if acc is None or al is None:
            at = -w * w * rel
            self._info["initial_attachment_acceleration"] = (
                "centripetal only (no sampled accelerations)"
            )
        else:
            at = np.asarray(acc) + float(al) * perp - w * w * rel
            self._info["initial_attachment_acceleration"] = "sampled"
        a_rigid = np.zeros(nz)
        a_rigid[self.tx], a_rigid[self.ty] = at[:, 0], at[:, 1]
        if al is not None:
            a_rigid[self.rot] = float(al)
        # contact must be open
        if self.exact:
            gap = self.bd.get(z) - self.bound_lower
        else:
            ground = d.contact.ground
            Xc = d.mesh.nodes[d.mesh.contact_nodes]
            uc = np.column_stack([self.cx.get(z), self.cy.get(z)])
            gap = ground.gap(Xc + uc, attachment.time)
        if np.min(gap) < -1e-12 * self.L_ref:
            raise InterfaceValidationError(
                f"the initial rigid placement penetrates the ground (min gap {np.min(gap):.3e} m); "
                "start the motion with the contact open"
            )
        f0 = self._internal(z, v)
        fp = self._penalty_force(z)
        rhs = self.f_grav - f0
        aP = self.P.get(a_rigid)
        tie = self._tie_parts(z)
        free_diag = self._ldiag(self.Mz_loc)
        is_fixed = np.zeros(self.nz, dtype=bool)
        is_fixed[self.P.loc] = True
        dsum = self._sum(float(np.sum(np.abs(free_diag[~is_fixed]))))
        dcnt = self._sum(float(np.count_nonzero(~is_fixed)))
        scale = dsum / dcnt
        b = np.zeros(self.nsol)
        b[: self.nz] = rhs
        if tie is not None:
            q = tie[3]
            th = q.reshape(-1, 3)[self.tie.masters, 2]
            vq = self._beam_q(v)
            thd = vq.reshape(-1, 3)[self.tie.masters, 2]
            dvec = self.tie.d
            cth, sth = np.cos(th), np.sin(th)
            Rd = np.column_stack(
                [
                    cth * dvec[:, 0] - sth * dvec[:, 1],
                    sth * dvec[:, 0] + cth * dvec[:, 1],
                ]
            )
            crhs = -(Rd * (thd**2)[:, None]).reshape(-1)
            if self.is_last:
                b[self.nz :] = scale * crhs
            A = self._system(self.Mz_loc, tie, scale)
        else:
            A = self._system(self.Mz_loc, None, 1.0)
        try:
            sol = self._solve(A, b, self.P.idx, aP, scale)
        except _StepFailed as exc:
            raise RuntimeError(f"initial acceleration solve failed: {exc}") from exc
        a = sol[: self.nz].copy()
        self.z, self.v, self.a = z, v, a
        self.t = float(attachment.time)
        Ma = self._M(a)
        resid = Ma + f0 - self.f_grav
        F_A = np.zeros(nz)
        F_A[self.P.loc] = resid[self.P.loc]
        self.fhat_A = F_A
        self.fhat_g = fp.copy()
        self.lam_c = np.zeros(self.bd.size)
        self.active = np.zeros(self.bd.size, dtype=bool)
        self.lam_tc = np.zeros(self.bd.size)  # tangential (friction) reactions
        self.stick = np.zeros(self.bd.size, dtype=bool)
        self.slip_sign = np.zeros(self.bd.size)  # +-1 on slipping nodes
        self.lam_t = np.zeros(self.nt)
        nc = self.cx.size
        zc = np.zeros(nc)
        return self._result(
            z,
            v,
            zc,
            zc,
            np.zeros(self.P.size),
            0.0,
            (zc, zc),
            0,
            0,
            "initial state",
        )

    # ------------------------------------------------------------------ step

    def _failed(self, it: int, n_change: int, msg: str) -> ShoeStepResult:
        nc = self.cx.size
        zc = np.zeros(nc)
        return self._result(
            self.z,
            self.v,
            zc,
            zc,
            np.zeros(self.P.size),
            0.0,
            None,
            it,
            n_change,
            msg,
            converged=False,
        )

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
        nz = self.nz
        z0, v0, a0 = self.z, self.v, self.a
        rm = self.definition.mesh
        Xa = rm.nodes[rm.attachment_nodes]
        Pset = self.P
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
                Pset.put(v1, vP)
                Pset.put(a1, aP)
            return v1, a1

        def residual(z1, v1, a1):
            zf = (1.0 - af) * z1 + af * z0
            vf = (1.0 - af) * v1 + af * v0
            a_m = (1.0 - am) * a1 + am * a0
            return self._M(a_m) + self._internal(zf, vf) - self.f_grav, zf, vf

        f_ref = max(
            self._max(np.max(np.abs(self._M(a0)), initial=0.0)),
            self._max(np.max(np.abs(self._M(v0)), initial=0.0)) / dt,
            self._max(np.max(np.abs(self._internal(z0, v0)), initial=0.0)),
            self._max(np.max(np.abs(self.f_grav), initial=0.0)),
            1e-300,
        )
        Lr = self.L_ref
        is_rot = self.rot
        row_scale = np.where(is_rot, 1.0 / Lr, 1.0)
        inc_scale = np.where(is_rot, Lr, 1.0)

        # predictor
        z1 = z0 + dt * v0 + 0.5 * dt * dt * a0
        Pset.put(z1, zP)
        bd, lo = self.bd, self.bound_lower
        if bd.size:
            bd.put(z1, np.maximum(bd.get(z1), lo))
        lam_c = self.lam_c.copy()
        act = self.active.copy()
        lam_t = self.lam_t.copy()
        # Coulomb friction (Section 32), replicated per contact node; see the
        # FE-10/FE-11 backend for the Alart-Curnier rule and its safeguards
        mu = self.mu if bd.size else 0.0
        cx = self.cx
        x_stick = cx.get(z0) + self.v_gt * dt  # stick target: Delta s = 0
        lam_tc = self.lam_tc.copy()
        stick = self.stick.copy()
        slip = np.zeros(bd.size, dtype=bool)
        sig = self.slip_sign.copy()
        r_t = None
        seen: set[bytes] = set()

        def classify(zcx, zbd_, lam_c_, lam_tc_, act_, cpen_, r_t_):
            ds = zcx - x_stick
            xi = lam_c_ - cpen_ * (zbd_ - lo)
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
        cpen = 1.0
        try:
            for it in range(1, s.max_iter + 1):
                v1, a1 = kin(z1)
                R, zf, vf = residual(z1, v1, a1)
                Jz = self._z_tangent(zf, vf, c_m, c_u, c_v)
                tie = self._tie_parts(z1)
                with self._collective("tie residual"):
                    if tie is not None:
                        R = R + self._GT_lam(tie, lam_t)
                        if self.is_last:
                            # H_tie = d2(lam . g)/dq2 in the beam rows
                            Hb = self.tie.beam_hessian(lam_t, tie[3])
                            hr, hc = np.nonzero(Hb)
                            Jz = sp.csr_matrix(
                                Jz
                                + sp.csr_matrix(
                                    (Hb[hr, hc], (2 * self.nown + hr, self.ns + hc)),
                                    shape=Jz.shape,
                                )
                            )
                    diag_loc = np.abs(self._ldiag(Jz))
                xmax = max(1.0, self._max(np.max(np.abs(self.Xz + z1), initial=0.0)))
                atol_used = max(
                    s.atol,
                    s.roundoff_factor
                    * _EPS
                    * self._max(np.max(diag_loc, initial=0.0))
                    * xmax,
                )
                ftol = s.rtol * f_ref + atol_used
                # active set (exact contact), replicated
                if bd.size:
                    diag_bd = bd.get(diag_loc)
                    zbd = bd.get(z1)
                    cpen = max(float(np.max(diag_bd)), 1e-300)
                    new_act = (lam_c - cpen * (zbd - lo)) > 0.0
                    if it > 1:
                        n_change += int(np.count_nonzero(new_act != act))
                    act = new_act
                zPcur = Pset.get(z1)
                keys_l = [Pset.idx]
                vals_l = [zP - zPcur]
                if bd.size:
                    keys_l.append(bd.idx[act])
                    vals_l.append(lo[act] - zbd[act])
                Tloc = None
                if mu:
                    if r_t is None:
                        r_t = cpen
                    zcx = cx.get(z1)
                    st_n, sl_n, sg_n = classify(zcx, zbd, lam_c, lam_tc, act, cpen, r_t)
                    if it > 1:
                        n_change += int(np.count_nonzero(st_n != stick))
                        n_change += int(np.count_nonzero(sg_n != sig))
                        # a reversed slip direction: try stick for those nodes
                        flip = sl_n & (sg_n * sig < 0.0)
                        st_n, sl_n = st_n | flip, sl_n & ~flip
                        sg_n = np.where(flip, 0.0, sg_n)
                    stick, slip, sig = st_n, sl_n, sg_n
                    key = np.concatenate([act, stick, sig]).tobytes()
                    if key in seen:
                        r_t *= 0.1  # exact semismooth cycle: reduce the augmentation
                    seen.add(key)
                    keys_l.append(cx.idx[stick])
                    vals_l.append(x_stick[stick] - zcx[stick])
                    # slip rows: R_x + mu sigma R_y = 0 (lambda_t = -mu sigma lambda_n).
                    # x and y rows of a node have the same owner: rank-local.
                    own_sl = slip & cx.own
                    lx = cx.idx[own_sl] - self.z_lo
                    ly = bd.idx[own_sl] - self.z_lo
                    Tloc = sp.identity(nz, format="csr") + sp.csr_matrix(
                        (mu * sig[own_sl], (lx, ly)), shape=(nz, nz)
                    )
                keys = np.concatenate(keys_l)
                vals = np.concatenate(vals_l)
                order = np.argsort(keys, kind="stable")
                fixed, first = np.unique(keys[order], return_index=True)
                dz_fixed = vals[order][first]
                if Tloc is not None:
                    Jm = sp.csr_matrix(Tloc @ Jz)
                    Rm = Tloc @ R
                    diag_m = np.abs(self._ldiag(Jm))
                else:
                    Jm, Rm, diag_m = Jz, R, diag_loc
                # free-diagonal scale (FE-10: mean |J_ff| diagonal)
                is_fixed = np.zeros(nz, dtype=bool)
                ownf = (fixed >= self.z_lo) & (fixed < self.z_hi)
                is_fixed[fixed[ownf] - self.z_lo] = True
                scale = self._sum(float(np.sum(diag_m[~is_fixed]))) / self._sum(
                    float(np.count_nonzero(~is_fixed))
                )
                tie_scale = scale if tie is not None else 1.0
                A = self._system(Jm, tie, tie_scale)
                rhs = np.zeros(self.nsol)
                rhs[:nz] = -Rm
                if tie is not None and self.is_last:
                    rhs[nz:] = -tie_scale * tie[2]
                sol = self._solve(A, rhs, fixed, dz_fixed, scale)
                dz = sol[:nz]
                if tie is not None:
                    dlam = tie_scale * np.asarray(
                        self.comm.bcast(
                            sol[nz:] if self.is_last else None, root=self.last
                        )
                    )
                    lam_t_new = lam_t + dlam
                else:
                    dlam = np.zeros(0)
                    lam_t_new = lam_t
                if not self._all_finite(dz, lam_t_new):
                    raise _StepFailed("non-finite Newton increment")
                z_new = z1 + dz
                with self._collective("residual norm"):
                    rfree = (Rm * row_scale)[~is_fixed]
                    r_loc = float(np.max(np.abs(rfree))) if rfree.size else 0.0
                r_free = self._max(r_loc)
                g_norm = 0.0 if tie is None else float(np.max(np.abs(tie[2])))
                feas = True
                if bd.size:
                    # R_lin = R + J dz + G^T dlam at the contact rows
                    Jmat = self._petsc_mat(Jz, (nz, self.N))
                    Jdz = self._matvec(Jmat, dz, self.N)
                    Jmat.destroy()
                    R_lin_loc = R + Jdz + self._GT_lam(tie, dlam)
                    R_lin = bd.get(R_lin_loc)
                    lam_new = np.where(act, R_lin, 0.0)
                    zbd_new = bd.get(z_new)
                    feas = bool(
                        np.all(lam_new[act] >= -s.rtol * f_ref - atol_used)
                        and np.all(zbd_new[~act] >= lo[~act] - s.utol)
                    )
                    lam_c = lam_new
                    if mu:
                        Rcx_lin = cx.get(R + Jdz)
                        lam_tc = np.where(
                            stick,
                            Rcx_lin,
                            np.where(slip, -mu * sig * lam_new, 0.0),
                        )
                z1, lam_t = z_new, lam_t_new
                zmax = max(1.0, self._max(np.max(np.abs(z1 * inc_scale), initial=0.0)))
                du_n = self._max(np.max(np.abs(dz * inc_scale), initial=0.0))
                same_set = True
                if bd.size:
                    same_set = not np.any(
                        ((lam_c - cpen * (zbd_new - lo)) > 0.0) != act
                    )
                    if mu and same_set:
                        st2, _, sg2 = classify(
                            cx.get(z1), zbd_new, lam_c, lam_tc, act, cpen, r_t
                        )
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
        except _StepFailed as exc:
            converged, error = False, f": {exc}"
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            # raised identically on every rank by replicated / collective code
            converged, error = False, f": {type(exc).__name__}: {exc}"
        if not converged or not self._all_finite(z1):
            return self._failed(
                it, n_change, f"Newton did not converge in {it} iterations{error}"
            )
        v1, a1 = kin(z1)
        R, zf, vf = residual(z1, v1, a1)
        tie = self._tie_parts(z1)
        if tie is not None:
            R = R + self._GT_lam(tie, lam_t)
        # alpha-level reactions (replicated at the interface sets)
        F_A = np.zeros(nz)
        F_A[Pset.loc] = R[Pset.loc]
        F_g = self._penalty_force(zf)
        D_f = 0.0
        if bd.size:
            lam_final = np.where(act, bd.get(R), 0.0)
            bd.put(F_g, lam_final)
            self.lam_c = lam_final
            if mu:
                Rcx = cx.get(R)
                lam_tc = np.where(
                    stick, Rcx, np.where(slip, -mu * sig * lam_final, 0.0)
                )
                cx.put(F_g, lam_tc)
                ds = cx.get(z1) - x_stick
                D_f = float(
                    np.sum(mu * np.maximum(lam_final[slip], 0.0) * np.abs(ds[slip]))
                )
                self.lam_tc, self.stick, self.slip_sign = lam_tc, stick, sig
        else:
            self.lam_c = lam_c
        raw = (self.cx.get(F_g), self.cy.get(F_g))
        if s.force_averaging == "momentum":
            fhat_A = (F_A - am * self.fhat_A) / (1.0 - am)
            fhat_g = (F_g - am * self.fhat_g) / (1.0 - am)
            fbar_A = (1.0 - gamma) * self.fhat_A + gamma * fhat_A
            fbar_g = (1.0 - gamma) * self.fhat_g + gamma * fhat_g
            self.fhat_A, self.fhat_g = fhat_A, fhat_g
        else:
            fbar_A, fbar_g = F_A, F_g
        visc = dt * self._dissipation_rate(0.5 * (z0 + z1), 0.5 * (v0 + v1))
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
            self.cx.get(fbar_g),
            self.cy.get(fbar_g),
            Pset.get(fbar_A),
            max(visc, 0.0),
            raw,
            it,
            n_change,
            msg,
            contact_dissipation=D_f,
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
        return None if self.beam is None else self._beam_q(self.z).copy()

    def tie_residual(self) -> float:
        """``max |g_tie|`` [m] at the current state (0 without a plate)."""
        tie = self._tie_parts(self.z)
        return 0.0 if tie is None else float(np.max(np.abs(tie[2])))

    def tie_interface_forces(self) -> dict[str, FloatArray] | None:
        """Plate-to-foam and foam-to-plate interface forces of the tie (Section 28)."""
        tie = self._tie_parts(self.z)
        if tie is None:
            return None
        return self.tie.interface_forces(self.lam_t, tie[4], tie[3])
