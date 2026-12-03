"""FE-13 energy-audit instrumentation of the FE-10 shoe backend (FEniCSx; serial).

Shared by ``tests/benchmarks/test_shoe_energy_audit.py`` and
``scripts/fe13_energy_audit.py``. :class:`AuditedShoeFEBackend` runs the
unchanged production :class:`~running_contact_validation.dynamics.fe_backend.ShoeFEBackend`
step and records, read-only, the extra per-step quantities of the energy
audit (``docs/fe13_energy_audit.md``):

* the split of the stored energy into foam and plate strain energy;
* the viscous dissipation evaluated with the secant velocity
  ``(z_{n+1} - z_n)/dt`` instead of the Newmark mean velocity;
* the ground work split by nodal contact transition (impact, release,
  persistent contact, open);
* the impact events of the exact contact (nodes that become active), with
  the perfectly inelastic semi-discrete (Moreau) loss predicted from the
  Newmark velocity at the start of the step and the Delassus operator of the
  constrained mass (attachment dofs prescribed, plate tie and nodes already
  in contact bilateral);
* the largest Newmark normal velocity of a node that stays in contact
  (zero for an exact semi-discrete solution; nonzero values are the
  spurious velocity of the time-discrete impact).

Nothing here feeds back into the solution. Units: m, s, kg, N, J.
"""

from __future__ import annotations

import numpy as np

from running_contact_validation.dynamics.energy_audit import (
    energy_ledger,
    impact_compliance,
    inelastic_impact_loss,
)
from running_contact_validation.dynamics.fe_backend import ShoeFEBackend
from running_contact_validation.dynamics.shoe_component import ShoeResponse, simulate

STEP_KEYS = (
    "plate_energy",
    "visc_secant",
    "w_impact",
    "w_release",
    "w_persistent",
    "w_open",
    "moreau_all",
    "moreau_first",
    "n_impacts",
    "n_reimpacts",
    "spurious_v",
)


class AuditedShoeFEBackend(ShoeFEBackend):
    """Production FE-10 backend with read-only energy-audit recording."""

    def initialize(self, definition, attachment):
        res = super().initialize(definition, attachment)
        self.audit = {k: [] for k in STEP_KEYS}
        self.audit["plate_energy0"] = self._plate_energy(self.z)
        self._ever_active = np.zeros(self.bound_dofs.size, dtype=bool)
        return res

    def _plate_energy(self, z) -> float:
        return 0.0 if self.beam is None else float(self.beam.energy(z[self.ns :]))

    def step(self, t_start, attachment):
        z0, v0 = self.z.copy(), self.v.copy()
        act0 = self.active.copy()
        G0 = self._tie_parts(z0)[0]
        res = super().step(t_start, attachment)
        if not res.converged:
            return res
        z1 = self.z
        dt = self.t - t_start
        A = self.audit
        A["plate_energy"].append(self._plate_energy(z1))
        A["visc_secant"].append(
            dt * max(self._dissipation_rate(0.5 * (z0 + z1), (z1 - z0) / dt), 0.0)
        )
        # nodal ground work by transition class (exact and penalty)
        fg = np.asarray(res.ground_force)
        dx = np.column_stack(
            [z1[self.dofs_cx] - z0[self.dofs_cx], z1[self.dofs_cy] - z0[self.dofs_cy]]
        )
        w = np.sum(fg * dx, axis=1)
        if self.exact:
            act1 = self.active.copy()
        else:  # penalty: classify by the sign of the step-average normal force
            act1 = fg[:, 1] > 0.0
            act0 = self._pen_prev if hasattr(self, "_pen_prev") else np.zeros_like(act1)
            self._pen_prev = act1
        imp, rel = ~act0 & act1, act0 & ~act1
        per, opn = act0 & act1, ~act0 & ~act1
        A["w_impact"].append(float(w[imp].sum()))
        A["w_release"].append(float(w[rel].sum()))
        A["w_persistent"].append(float(w[per].sum()))
        A["w_open"].append(float(w[opn].sum()))
        # impact events and the semi-discrete inelastic loss
        m_all = m_first = 0.0
        n_imp = n_re = 0
        if self.exact and imp.any():
            I = self.bound_dofs[imp]
            vI = v0[I]
            fixed = np.concatenate([self.dofs_A, self.bound_dofs[act0 & act1]])
            Bt = None
            if G0 is not None:
                Bt = G0
            W = impact_compliance(self.M, I, fixed_dofs=fixed, constraint_jacobian=Bt)
            m_all = inelastic_impact_loss(W, vI)
            first = ~self._ever_active[imp]
            if first.any():
                Wf = W[np.ix_(first, first)]
                m_first = inelastic_impact_loss(Wf, vI[first])
            n_imp = int(imp.sum())
            n_re = int((~first).sum())
        if self.exact:
            self._ever_active |= self.active
        A["moreau_all"].append(m_all)
        A["moreau_first"].append(m_first)
        A["n_impacts"].append(n_imp)
        A["n_reimpacts"].append(n_re)
        stay = act0 & act1 if self.exact else np.zeros(0, dtype=bool)
        A["spurious_v"].append(
            float(np.max(np.abs(self.v[self.bound_dofs[stay]])))
            if np.any(stay)
            else 0.0
        )
        return res


def audited_run(definition, motion, settings=None, **kw):
    """Run :func:`simulate` with :class:`AuditedShoeFEBackend`; return ``(response, backend)``."""
    b = AuditedShoeFEBackend(settings)
    r = simulate(definition, motion, b, store_fields=False, raise_on_failure=True, **kw)
    return r, b


def cumulative(values) -> np.ndarray:
    """Per-step values -> cumulative grid array (leading zero)."""
    return np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=np.float64))])


def audit_ledger(r: ShoeResponse, b: AuditedShoeFEBackend):
    """:class:`EnergyLedger` of an audited run, with the audit terms in ``extra``."""
    A = b.audit
    plate = np.concatenate([[A["plate_energy0"]], A["plate_energy"]])
    dVp = plate - plate[0]
    extra = {
        "delta_plate_energy": dVp,
        "delta_foam_energy": (r.stored_energy - r.stored_energy[0]) - dVp,
        "viscous_dissipation_secant": cumulative(A["visc_secant"]),
        "ground_work_impact": cumulative(A["w_impact"]),
        "ground_work_release": cumulative(A["w_release"]),
        "ground_work_persistent": cumulative(A["w_persistent"]),
        "ground_work_open": cumulative(A["w_open"]),
        "moreau_loss_all": cumulative(A["moreau_all"]),
        "moreau_loss_first": cumulative(A["moreau_first"]),
        "impacts": cumulative(A["n_impacts"]),
        "reimpacts": cumulative(A["n_reimpacts"]),
    }
    return energy_ledger(r, extra)
