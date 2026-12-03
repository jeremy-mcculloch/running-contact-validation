"""FE-13 energy-audit helpers for the FE-10 shoe backend (FEniCSx; serial).

Shared by ``tests/benchmarks/test_shoe_energy_audit.py`` and
``scripts/fe13_energy_audit.py``. The audit quantities are the production
backend's read-only energy diagnostics (``FEBackendSettings.energy_diagnostics``,
spec Section 35), recorded by the driver in ``ShoeResponse.extra["diagnostics"]``
and assembled by :func:`~running_contact_validation.dynamics.energy_audit.energy_ledger`
(``docs/fe13_energy_audit.md``). Units: m, s, kg, N, J.
"""

from __future__ import annotations

from running_contact_validation.dynamics.energy_audit import EnergyLedger, energy_ledger
from running_contact_validation.dynamics.fe_backend import ShoeFEBackend
from running_contact_validation.dynamics.shoe_component import ShoeResponse, simulate


def audited_run(definition, motion, settings=None, **kw):
    """Run :func:`simulate` with :class:`ShoeFEBackend`; return ``(response, backend)``."""
    b = ShoeFEBackend(settings)
    r = simulate(definition, motion, b, store_fields=False, raise_on_failure=True, **kw)
    return r, b


def audit_ledger(r: ShoeResponse, b=None) -> EnergyLedger:
    """:class:`EnergyLedger` of a run, with the backend diagnostics in ``extra``."""
    return energy_ledger(r)
