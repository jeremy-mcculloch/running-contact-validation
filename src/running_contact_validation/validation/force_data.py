"""Validation-only force-plate record (BIO-01).

Measured ground reaction forces (GRFs), ground moments and centre of pressure
(COP) are evaluation data only (spec Section 1). This module holds them in a
:class:`ValidationForceRecord`, which is deliberately separate from the
prediction-side :class:`~running_contact_validation.biomechanics.mocap.MarkerTrial`:

* It lives in the ``validation`` package, which no prediction-side package
  imports (enforced by ``tests/unit/test_mocap_boundary.py``).
* Its arrays are private. They are read only through :meth:`ValidationForceRecord.read`,
  which requires an explicit ``purpose`` from :data:`VALIDATION_PURPOSES`;
  any other purpose (for example ``"prediction"``, ``"initialization"``,
  ``"scaling"``, ``"inverse_kinematics"``) raises :class:`ValidationAccessError`.
* It has no conversion to, or constructor argument of, a ``MarkerTrial``.

This is an interface control, not a security boundary: Python code can always
reach private attributes. Its purpose is to make any use of force data on the
prediction side explicit and reviewable. No force processing (filtering,
thresholding, event detection) is implemented here.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Mapping

import numpy as np

from ..biomechanics.mocap_adapters import LabExport

__all__ = [
    "VALIDATION_PURPOSES",
    "ValidationAccessError",
    "ValidationForceRecord",
    "validation_record_from_export",
]

#: The only accepted reasons to read validation force data.
VALIDATION_PURPOSES = ("validation", "reporting")


class ValidationAccessError(PermissionError):
    """Validation-only force data requested for a non-validation purpose."""


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class ValidationForceRecord:
    """Force-plate / COP channels of one trial, readable for validation only.

    ``channels`` maps a channel label to ``(unit, rate_hz, samples)``.
    """

    trial_id: str
    _channels: Mapping[str, tuple[str, float, np.ndarray]]

    def __post_init__(self) -> None:
        frozen = {}
        for label, (unit, rate, data) in dict(self._channels).items():
            a = np.array(data, dtype=np.float64)
            a.setflags(write=False)
            frozen[str(label)] = (str(unit), float(rate), a)
        object.__setattr__(self, "_channels", types.MappingProxyType(frozen))

    @property
    def channel_labels(self) -> tuple[str, ...]:
        """Channel names (metadata only; reading samples requires :meth:`read`)."""
        return tuple(self._channels)

    def read(self, label: str, *, purpose: str) -> tuple[str, float, np.ndarray]:
        """Return ``(unit, rate_hz, samples)`` of one channel for validation use."""
        if purpose not in VALIDATION_PURPOSES:
            raise ValidationAccessError(
                f"force channel {label!r} of trial {self.trial_id!r} is validation-only "
                f"(spec Section 1); purpose {purpose!r} is not one of {VALIDATION_PURPOSES}"
            )
        return self._channels[label]

    def __repr__(self) -> str:
        return f"ValidationForceRecord(trial_id={self.trial_id!r}, channels={list(self._channels)})"


def validation_record_from_export(
    export: LabExport, *, trial_id: str, analog_labels: tuple[str, ...] = ()
) -> ValidationForceRecord:
    """Copy force/moment/COP point channels and selected analog channels.

    Point channels of kind ``"force"``, ``"moment"`` or ``"cop"`` are copied
    with the point rate; analog channels are copied only if named in
    ``analog_labels``. Samples are copied unchanged.
    """
    ch: dict[str, tuple[str, float, np.ndarray]] = {}
    for i, c in enumerate(export.channels):
        if c.kind in ("force", "moment", "cop"):
            ch[c.label] = (
                c.unit,
                float(export.point_rate_hz or float("nan")),
                export.points[:, i, :],
            )
    if analog_labels:
        an = export.analog
        if an is None:
            raise KeyError("export has no analog channels")
        for lab in analog_labels:
            j = an.labels.index(lab)
            ch[lab] = (an.units[j], an.rate_hz, an.data[:, j])
    return ValidationForceRecord(trial_id, ch)
