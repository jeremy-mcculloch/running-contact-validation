"""FE-10 pure-Python tests: synthetic shoe definition, analytic motion, plate slot and plate mass.

No FEniCSx. The FE backend itself is verified in
``tests/benchmarks/test_shoe_fe_model.py``. All values are ILLUSTRATIVE.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from running_contact_validation.dynamics.shoe_interface import (
    InterfaceValidationError,
    PlateDefinition,
    ShoeDefinition,
    check_kinematic_consistency,
    rigid_point_kinematics,
    shoe_mass_properties,
)
from running_contact_validation.dynamics.synthetic_shoe import (
    LOWER,
    UPPER,
    SyntheticShoe,
    heel_strike_motion,
    illustrative_definition,
    illustrative_plate_section,
    slot_mesh,
)
from running_contact_validation.fe.beam import PlateBeam
from running_contact_validation.fe.plate_section import (
    PiecewiseLinearProfile,
    PlateSection,
)
from running_contact_validation.fe.plate_slot import find_slot_tie, plate_mass_matrix

SHOE = SyntheticShoe()


# --------------------------------------------------------------------------
# Synthetic geometry
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
def test_slot_mesh_excludes_plate_volume_and_tags_regions(n):
    m = slot_mesh(SHOE, n)
    X, tri = m.nodes, m.triangles
    cen = X[tri].mean(axis=1)
    xa, xb = SHOE.plate_span
    in_slot = (
        (cen[:, 0] > xa)
        & (cen[:, 0] < xb)
        & (cen[:, 1] > SHOE.y0)
        & (cen[:, 1] < SHOE.y0 + SHOE.h)
    )
    assert not in_slot.any()
    assert set(np.unique(m.cell_regions)) == {LOWER, UPPER}
    assert np.all(m.cell_regions[cen[:, 1] < SHOE.y0] == LOWER)
    assert np.all(m.cell_regions[cen[:, 1] > SHOE.y0] == UPPER)
    assert np.allclose(X[m.contact_nodes, 1], 0.0)
    assert np.allclose(X[m.attachment_nodes, 1], SHOE.H)
    assert m.contact_nodes.size == SHOE.nx * n + 1


def test_mass_properties_closed_form_with_slot_and_plate():
    d = illustrative_definition(SHOE, 2)
    mp = shoe_mass_properties(d)
    # closed form: int rho b dA over the rectangle minus the slot, b piecewise linear
    Xs, bs = np.array(SHOE.width_stations), np.array(SHOE.width_values)

    def int_b(a, c):
        x = np.linspace(a, c, 20001)
        return np.trapezoid(np.interp(x, Xs, bs), x)

    xa, xb = SHOE.plate_span
    y0, h = SHOE.y0, SHOE.h
    full = int_b(0.0, SHOE.L)
    span = int_b(xa, xb)
    m_low = 220.0 * y0 * full
    m_up = 180.0 * ((SHOE.H - y0) * full - h * span)
    assert mp.foam_region_masses[LOWER] == pytest.approx(m_low, rel=1e-8)
    assert mp.foam_region_masses[UPPER] == pytest.approx(m_up, rel=1e-8)
    mu = illustrative_plate_section().mu(0.0)
    assert mp.plate_mass == pytest.approx(float(mu) * (xb - xa), rel=1e-13)


def test_synthetic_values_are_labelled_illustrative():
    d = illustrative_definition(SHOE)
    assert "illustrative" in d.source
    for r in d.foam.values():
        assert "illustrative" in r.source
    assert "illustrative" in d.plate.section.source


def test_grid_rejects_off_grid_stations():
    with pytest.raises(ValueError):
        SyntheticShoe(plate_span=(0.021, 0.25))


# --------------------------------------------------------------------------
# Analytic motion
# --------------------------------------------------------------------------


def test_heel_strike_motion_is_consistent_and_matches_finite_differences():
    m = heel_strike_motion(SHOE, dt=1e-5, t_end=0.08)
    worst = check_kinematic_consistency(m)
    assert max(worst.values()) < 1e-6
    h = 1e-5
    fd_v = (m.position[2:] - m.position[:-2]) / (2 * h)
    assert np.max(np.abs(fd_v - m.velocity[1:-1])) < 1e-5
    fd_w = (m.angle[2:] - m.angle[:-2]) / (2 * h)
    assert np.max(np.abs(fd_w - m.angular_velocity[1:-1])) < 1e-5
    fd_a = (m.velocity[2:] - m.velocity[:-2]) / (2 * h)
    assert np.max(np.abs(fd_a - m.acceleration[1:-1])) < 1e-2


def test_heel_corner_follows_the_prescribed_clearance():
    T, gap0, delta = 0.04, 0.001, 0.005
    m = heel_strike_motion(SHOE, dt=1e-4, T=T, gap0=gap0, delta=delta)
    origin = (0.5 * SHOE.L, SHOE.H)
    for i in (0, 100, 400, 600, 800):
        x, _, _ = rigid_point_kinematics(
            [[0.0, 0.0]], origin, m.position[i], m.angle[i], m.velocity[i], 0.0
        )
        tau = m.time[i] / T
        assert x[0, 1] == pytest.approx(
            gap0 - (gap0 + delta) * math.sin(0.5 * math.pi * tau), abs=1e-15
        )
    assert m.angle[400] == 0.0 and m.angle[0] == pytest.approx(0.12)
    # the shoe is flat and lifted off at the end
    assert m.angle[-1] == 0.0
    assert m.position[-1, 1] == pytest.approx(SHOE.H + gap0)


def test_motion_without_accelerations():
    m = heel_strike_motion(SHOE, dt=1e-4, with_acceleration=False)
    assert not m.has_acceleration
    check_kinematic_consistency(m)


# --------------------------------------------------------------------------
# Plate slot detection and plate mass
# --------------------------------------------------------------------------


def test_find_slot_tie_matches_faces_and_end_faces():
    d = illustrative_definition(SHOE, 1)
    st = find_slot_tie(d)
    X = d.mesh.nodes
    xa, xb = SHOE.plate_span
    nseg = round((xb - xa) / (SHOE.L / SHOE.nx))
    # top and bottom faces carry nseg + 1 nodes each; the end faces add no
    # interior nodes for a one-row slot
    assert st.slave_nodes.size == 2 * (nseg + 1)
    assert st.beam_nodes.shape == (nseg + 1, 2)
    assert np.allclose(st.beam_nodes[:, 1], SHOE.yc)
    off = X[st.slave_nodes] - st.beam_nodes[st.master_nodes]
    assert np.allclose(off[:, 0], 0.0, atol=1e-15)
    assert np.allclose(np.abs(off[:, 1]), 0.5 * SHOE.h, atol=1e-15)


def test_find_slot_tie_rejects_foam_in_plate_volume():
    shoe = SyntheticShoe(with_plate=False)
    base = illustrative_definition(shoe, 1)
    # declare a plate where the mesh is filled with foam
    plate = PlateDefinition(
        illustrative_plate_section(),
        np.array([[0.02, 0.0125], [0.25, 0.0125]]),
        0.004,
    )
    d = ShoeDefinition(
        base.mesh, base.foam, base.width, base.contact, plate, base.attachment_origin
    )
    with pytest.raises(InterfaceValidationError, match="plate volume"):
        find_slot_tie(d)


def test_find_slot_tie_on_an_inclined_polyline_plate():
    """Rotate the whole synthetic shoe and plate: detection is frame independent."""
    d0 = illustrative_definition(SHOE, 1)
    a = 0.3
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    st0 = find_slot_tie(d0)
    X = d0.mesh.nodes @ R.T
    from running_contact_validation.dynamics.shoe_interface import ReferenceMesh

    rm = ReferenceMesh(
        X,
        d0.mesh.triangles,
        d0.mesh.cell_regions,
        d0.mesh.contact_nodes,
        d0.mesh.attachment_nodes,
    )
    plate = PlateDefinition(
        d0.plate.section, d0.plate.midline @ R.T, d0.plate.thickness
    )
    from running_contact_validation.fe.width import ConstantWidth

    span = (float(X[:, 0].min()) - 1e-3, float(X[:, 0].max()) + 1e-3)
    contact = type(d0.contact)(d0.contact.ground, ConstantWidth(0.08, span))
    d = ShoeDefinition(rm, d0.foam, ConstantWidth(0.08, span), contact, plate)
    st = find_slot_tie(d)
    assert np.array_equal(np.sort(st.slave_nodes), np.sort(st0.slave_nodes))
    assert np.allclose(st.beam_nodes, st0.beam_nodes @ R.T, atol=1e-15)


def test_plate_mass_matrix_carries_plate_mass_com_and_is_rotation_invariant():
    nodes = np.column_stack([np.linspace(0.02, 0.25, 12), np.full(12, 0.0125)])
    sec = PlateSection(
        EA=4.8e6,
        EI=0.1,
        mu=PiecewiseLinearProfile([0.0, 0.23], [0.1, 0.14]),
        j=1e-6,
    )
    beam = PlateBeam(nodes, sec, "corotational_euler_bernoulli")
    M = plate_mass_matrix(beam).toarray()
    assert np.allclose(M, M.T)
    ex = np.zeros(beam.ndof)
    ex[0::3] = 1.0
    ey = np.zeros(beam.ndof)
    ey[1::3] = 1.0
    m = ex @ M @ ex
    assert m == pytest.approx(0.23 * 0.5 * (0.1 + 0.14), rel=1e-14)
    assert ey @ M @ ey == pytest.approx(m, rel=1e-14)
    assert ex @ M @ ey == 0.0
    # first moment: int mu S dS for linear mu = 0.1 + (0.04/0.23) S
    S = nodes[:, 0] - 0.02
    x = np.zeros(beam.ndof)
    x[0::3] = S
    L = 0.23
    exact = 0.1 * L**2 / 2 + (0.04 / L) * L**3 / 3
    assert ex @ M @ x == pytest.approx(exact, rel=1e-13)
    # rigid-rotation invariance of the kinetic energy (m_ab I_2 form)
    rng = np.random.default_rng(0)
    v = rng.normal(size=beam.ndof)
    c, s = math.cos(0.7), math.sin(0.7)
    vr = v.copy()
    vr[0::3], vr[1::3] = c * v[0::3] - s * v[1::3], s * v[0::3] + c * v[1::3]
    assert vr @ M @ vr == pytest.approx(v @ M @ v, rel=1e-13)
    # rotary inertia
    er = np.zeros(beam.ndof)
    er[2::3] = 1.0
    assert er @ M @ er == pytest.approx(1e-6 * L, rel=1e-13)
