"""Foam-region integration measures shared by constitutive components (requires FEniCSx).

Each foam material region is identified by a non-negative integer cell tag.
:func:`region_measures` validates a per-region parameter mapping against the
cell tags and returns ``(parameters, measure)`` pairs whose measures use the
quadrature rule of the :class:`~running_contact_validation.fe.variable_width.WidthField`
(so ``b(X)`` is sampled at the integration points and applied exactly once by
the caller's integrand).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar

import numpy as np
import ufl
from dolfinx import mesh
from mpi4py import MPI

from running_contact_validation.fe.variable_width import WidthField

__all__ = ["region_measures"]

T = TypeVar("T")


def region_measures(
    parameters: Mapping[int, T],
    width: WidthField,
    cell_tags: mesh.MeshTags | None,
    what: str,
) -> list[tuple[T, ufl.Measure]]:
    """``[(parameters[tag], dx(tag)), ...]`` for every tagged foam region.

    Without ``cell_tags`` exactly one region must be given and the whole mesh
    is used. With ``cell_tags`` every cell must be tagged and every tag must
    have parameters. ``what`` names the parameter kind in error messages.
    Collective over the mesh communicator.
    """
    if cell_tags is None:
        if len(parameters) != 1:
            raise ValueError(
                "cell_tags are required when more than one foam region is given"
            )
        (params,) = parameters.values()
        return [(params, width.dx)]
    domain = width.domain
    tdim = domain.topology.dim
    if cell_tags.dim != tdim:
        raise ValueError("cell_tags must tag cells of the width-field mesh")
    imap = domain.topology.index_map(tdim)
    n_owned = imap.size_local
    owned = cell_tags.indices < n_owned
    local_tags = set(np.unique(cell_tags.values[owned]).tolist())
    n_tagged = int(np.count_nonzero(owned))
    all_tags = set().union(*domain.comm.allgather(local_tags))
    total_tagged = domain.comm.allreduce(n_tagged, op=MPI.SUM)
    total_cells = imap.size_global
    missing = sorted(all_tags - set(parameters))
    if missing:
        raise ValueError(f"no {what} parameters for tagged foam region(s) {missing}")
    if total_tagged != total_cells:
        raise ValueError(
            f"{total_cells - total_tagged} cell(s) carry no foam-region tag; every cell "
            "must belong to a foam region"
        )
    dx = width.dx(subdomain_data=cell_tags)
    return [(parameters[tag], dx(tag)) for tag in sorted(all_tags)]
