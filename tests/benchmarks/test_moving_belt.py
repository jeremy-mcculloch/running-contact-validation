"""FE-06 benchmarks: moving-belt contact kinematics on the FE contact boundary.

Acceptance criteria (issue #15, spec Section 25.4 FE-06) and their checks:

* stationary-ground limit at zero belt speed:
  :func:`test_zero_belt_speed_recovers_stationary_ground`;
* normal response unchanged by a pure horizontal belt translation (exact
  production contact and the penalty baseline):
  :func:`test_exact_normal_response_invariant_under_belt_translation`,
  :func:`test_penalty_normal_response_invariant_under_belt_translation`;
* Galilean / frame consistency: rigid horizontal translation of the whole
  configuration (:func:`test_exact_normal_response_frame_translation`) and
  boosted-frame relative velocities checked against finite differences of
  belt-frame positions (:func:`test_relative_velocity_galilean_and_fd`);
* the ground-relative velocity exposed for a future friction module (UFL
  expressions and nodal arrays agree): :func:`test_ufl_and_nodal_kinematics_agree`;
* lab / belt-frame power accounting: :func:`test_contact_power_accounting`.

Velocity fields are prescribed analytically (no time integrator is selected;
FE-08). All parameters are SYNTHETIC. Units: m, s, m/s, N, W.
"""

import math
from dataclasses import astuple, replace

import numpy as np
import pytest
import ufl
from contact_problems import (
    CONTACT,
    MIDSOLE,
    PLANE,
    BlockProblem,
    H,
    L,
    assemble_vec,
)
from dolfinx import fem
from mpi4py import MPI

from running_contact_validation.contact import normal_penalty_ufl as cu
from running_contact_validation.contact.exact_normal_ufl import ExactNormalContact
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.contact.ground_motion_ufl import (
    BoundaryNodes,
    GroundMotionField,
    contact_power_forms,
    nodal_contact_power,
)
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.fe.variable_width import assemble_total
from running_contact_validation.fe.width import LinearWidth

UNUSED = NormalPenaltyParameters(1e10, "ramp")  # penalty forms built, not used
PENALTY = NormalPenaltyParameters(1e10, "quadratic", 2e-6)
ECC_STEPS = [0.2, 0.4, 0.6, 0.8, 1.0]
# (belt speed [m/s], time [s]): belt displacement V t up to 12 m (>> block length)
BELT_CASES = [(0.0, 0.0), (0.0, 5.0), (3.5, 0.37), (6.0, 2.0)]
PARALLEL = MPI.COMM_WORLD.size > 1
SERIAL = pytest.mark.skipif(
    PARALLEL, reason="trapezoid reference gathers nodes (serial only)"
)


def assert_same(a, b, scale):
    """Bitwise equality in serial.

    In parallel the distributed direct solver is not bitwise reproducible
    between two separate solves (even of the same problem), so equality to
    1e-12 relative is required there instead.
    """
    if PARALLEL:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * scale)
    else:
        np.testing.assert_array_equal(a, b)


def _flat(obj):
    if isinstance(obj, tuple):
        return [y for x in obj for y in _flat(x)]
    return [obj]


def assert_same_diagnostics(d, dr, scale):
    """Diagnostics dataclasses equal (bitwise in serial, see :func:`assert_same`)."""
    if not PARALLEL:
        assert d == dr
        return
    a, b = _flat(astuple(d)), _flat(astuple(dr))
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        if x is None or y is None or isinstance(x, int):
            assert x == y
        else:
            assert x == pytest.approx(y, rel=1e-10, abs=1e-12 * scale)


def eccentric(x):
    # load step between mesh nodes (not at X = L/2), so a round-off change of
    # the nodal coordinates under rigid translation cannot change the load
    return np.where(x[0] > 0.51 * L, 1.2e5, 0.0)


def solve_exact(pb, plane):
    contact = ExactNormalContact(
        pb.R_int - pb.R_ext, pb.K_int, pb.u, pb.boundary.facets, pb.bcs, plane=plane
    )
    for s in ECC_STEPS:
        pb.load_scale.value = s
        contact.solve()
    return contact


@pytest.fixture(scope="module")
def stationary_exact():
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    return pb, solve_exact(pb, PLANE)


# ------------------------------------------------------ normal-response tests


def test_zero_belt_speed_recovers_stationary_ground():
    """V_belt = 0: the snapshot is the FE-05 plane and v_rel = u_dot at every time."""
    for ground in (GroundMotion.stationary(PLANE), GroundMotion.treadmill(0.0)):
        for t in (0.0, 0.5, 30.0):
            assert ground.plane_at(t) == PLANE
    pb = BlockProblem((6, 2), UNUSED, load=eccentric)
    field = GroundMotionField(pb.domain, GroundMotion.treadmill(0.0), time=7.0)
    u_dot = fem.Function(pb.V)
    u_dot.interpolate(lambda x: np.vstack([0.3 + x[1], -0.2 * x[0]]))
    ds = pb.boundary.ds
    diff = field.relative_velocity(u_dot) - u_dot
    assert assemble_total(ufl.dot(diff, diff) * ds) == 0.0
    nodes = BoundaryNodes(pb.V, pb.boundary.facets)
    k = nodes.kinematics(GroundMotion.treadmill(0.0), pb.u, u_dot, 7.0)
    np.testing.assert_array_equal(k.relative_velocity, nodes.values(u_dot))
    np.testing.assert_array_equal(k.gap, PLANE.gap(nodes.X))


@pytest.mark.parametrize("V, t", BELT_CASES)
def test_exact_normal_response_invariant_under_belt_translation(stationary_exact, V, t):
    """Exact contact on the belt snapshot reproduces the stationary solution exactly."""
    ref_pb, ref = stationary_exact
    plane = GroundMotion.treadmill(V).plane_at(t)
    assert plane.point == (-V * t + 0.0, 0.0) and plane.normal == PLANE.normal
    pb = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin", plane=plane)
    contact = solve_exact(pb, plane)
    W, umax = pb.applied_force(), np.max(np.abs(ref_pb.u.x.array))
    assert_same(pb.u.x.array, ref_pb.u.x.array, umax)
    assert_same(contact.reactions(), ref.reactions(), W)
    assert_same(contact.gaps(), ref.gaps(), umax)
    for r in ((0.0, 0.0), (0.7 * L, 0.01)):
        assert_same_diagnostics(contact.diagnostics(r), ref.diagnostics(r), W)
    d = contact.diagnostics()
    assert 0 < d.active_nodes < d.candidate_nodes  # nontrivial partial contact
    assert d.force[1] == pytest.approx(pb.applied_force(), rel=1e-12)


@pytest.mark.parametrize("V, t", BELT_CASES)
def test_penalty_normal_response_invariant_under_belt_translation(V, t):
    """The penalty baseline is also unchanged by the belt snapshot (level ground)."""
    smooth = lambda x: 0.6e5 * np.sin(np.pi * x[0] / L) ** 2 * (0.5 + x[0] / L)
    ref = BlockProblem((24, 8), PENALTY, load=smooth)
    ref.solve([0.5, 1.0])
    plane = GroundMotion.treadmill(V).plane_at(t)
    pb = BlockProblem((24, 8), PENALTY, load=smooth, plane=plane)
    pb.solve([0.5, 1.0])
    assert_same(pb.u.x.array, ref.u.x.array, np.max(np.abs(ref.u.x.array)))
    d, dr = pb.diagnostics((0.03, 0.0)), ref.diagnostics((0.03, 0.0))
    # every field bitwise equal (serial) except the COP, which the diagnostics
    # measure along the plane from its (shifted) point: equal to round-off only
    assert_same_diagnostics(
        replace(d, center_of_pressure=None),
        replace(dr, center_of_pressure=None),
        pb.applied_force(),
    )
    assert d.center_of_pressure == pytest.approx(dr.center_of_pressure, rel=1e-13)
    assert d.closed_contact_length > 0.0


@pytest.mark.parametrize("V, t", [(3.5, 0.37), (6.0, 2.0)])
def test_exact_normal_response_frame_translation(stationary_exact, V, t):
    """Galilean frame shift: the whole configuration translated by a = -V t.

    The block, its width profiles, the load and the reference point are moved
    rigidly by ``a``; displacements, nodal reactions and resultants are
    unchanged, and the centre of pressure moves by ``a``.
    """
    ref_pb, ref = stationary_exact
    a = -V * t
    shift = lambda p: LinearWidth(a, p(0.0), a + L, p(L))
    pb = BlockProblem(
        (24, 8),
        UNUSED,
        load=eccentric,
        support="pin",
        contact_width=shift(CONTACT),
        midsole_width=shift(MIDSOLE),
        x_offset=a,
    )
    plane = GroundMotion.treadmill(V).plane_at(t)
    contact = solve_exact(pb, plane)
    scale = np.max(np.abs(ref_pb.u.x.array))
    np.testing.assert_allclose(
        pb.u.x.array, ref_pb.u.x.array, rtol=0, atol=1e-10 * scale
    )
    W = ref_pb.applied_force()
    np.testing.assert_allclose(
        contact.reactions(), ref.reactions(), rtol=0, atol=1e-10 * W
    )
    for r in ((0.0, 0.0), (0.7 * L, 0.01)):
        d = contact.diagnostics((r[0] + a, r[1]))
        dr = ref.diagnostics(r)
        assert d.force[1] == pytest.approx(dr.force[1], rel=1e-12)
        assert d.moment_z == pytest.approx(dr.moment_z, rel=1e-9, abs=1e-12 * W * L)
        assert d.center_of_pressure[0] - a == pytest.approx(
            dr.center_of_pressure[0], rel=1e-10
        )
        assert d.active_nodes == dr.active_nodes
        lo, hi = d.closed_contact_span
        assert (lo - a, hi - a) == pytest.approx(dr.closed_contact_span, abs=1e-12)


# ------------------------------------------------------ velocity kinematics

OMEGA = 40.0  # rad/s


def motion(t):
    """Analytic synthetic motion u(X, t) [m] and u_dot(X, t) [m/s] (NumPy callables)."""

    def u(x):
        s = np.sin(OMEGA * t)
        return np.vstack(
            [
                0.3 * t + 0.002 * s * x[1] / H + 0.001 * s * (x[0] / L) ** 2,
                -0.001 * (1.0 - np.cos(OMEGA * t)) * (1.0 + x[0] / L),
            ]
        )

    def u_dot(x):
        c = OMEGA * np.cos(OMEGA * t)
        return np.vstack(
            [
                0.3 + 0.002 * c * x[1] / H + 0.001 * c * (x[0] / L) ** 2,
                -0.001 * OMEGA * np.sin(OMEGA * t) * (1.0 + x[0] / L) + 0.0 * x[0],
            ]
        )

    return u, u_dot


def fields(V, t, w=(0.0, 0.0)):
    """Interpolate u, u_dot at time t as seen in frame W (x_W = x - w t, v_W = v - w)."""
    u_fn, ud_fn = motion(t)
    u, ud = fem.Function(V), fem.Function(V)
    wv = np.asarray(w)[:, None]
    u.interpolate(lambda x: u_fn(x) - wv * t)
    ud.interpolate(lambda x: ud_fn(x) - wv)
    return u, ud


@pytest.fixture(scope="module")
def block():
    pb = BlockProblem((12, 4), UNUSED, load=eccentric)
    return pb.V, pb.boundary


@pytest.mark.parametrize("Vb", [0.0, 3.5])
def test_relative_velocity_galilean_and_fd(block, Vb):
    """Nodal v_rel is boost invariant and equals d/dt of belt-frame position."""
    V, boundary = block
    nodes = BoundaryNodes(V, boundary.facets)
    ground = GroundMotion.treadmill(Vb)
    t, h = 0.13, 1e-6
    u, ud = fields(V, t)
    k = nodes.kinematics(ground, u, ud, t)
    for w in [(-3.5, 0.0), (5.0, 0.0), (1.2, -0.4), ground.velocity]:
        uw, udw = fields(V, t, w)
        kw = nodes.kinematics(ground.boosted(w), uw, udw, t)
        np.testing.assert_allclose(
            kw.relative_velocity, k.relative_velocity, atol=1e-13
        )
        np.testing.assert_allclose(kw.gap, k.gap, rtol=0, atol=1e-15)
        np.testing.assert_allclose(kw.gap_rate, k.gap_rate, rtol=0, atol=1e-13)
        np.testing.assert_allclose(kw.slip_rate, k.slip_rate, rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            kw.belt_coordinate, k.belt_coordinate, rtol=0, atol=1e-14
        )
    # finite differences of positions only (no u_dot): central difference in t
    up, _ = fields(V, t + h)
    um, _ = fields(V, t - h)
    kp = nodes.kinematics(ground, up, ud, t + h)
    km = nodes.kinematics(ground, um, ud, t - h)
    fd_slip = (kp.belt_coordinate - km.belt_coordinate) / (2 * h)
    fd_gap = (kp.gap - km.gap) / (2 * h)
    np.testing.assert_allclose(k.slip_rate, fd_slip, rtol=0, atol=1e-6)
    np.testing.assert_allclose(k.gap_rate, fd_gap, rtol=0, atol=1e-6)
    # treadmill: the slip rate is the lab velocity plus the belt speed
    np.testing.assert_allclose(k.slip_rate, nodes.values(ud)[:, 0] + Vb, atol=1e-14)


def _trapezoid(nodes, values):
    """Independent trapezoid integral along the straight contact edge y = 0 (serial)."""
    order = np.argsort(nodes.X[:, 0])
    return float(np.trapezoid(values[order], nodes.X[order, 0]))


@SERIAL
@pytest.mark.parametrize("Vb", [0.0, 3.5])
def test_ufl_and_nodal_kinematics_agree(block, Vb):
    """UFL boundary expressions agree with the nodal arrays exposed for friction."""
    V, boundary = block
    nodes = BoundaryNodes(V, boundary.facets)
    ground = GroundMotion.treadmill(Vb)
    t = 0.21
    u, ud = fields(V, t)
    field = GroundMotionField(V.mesh, ground, time=t)
    k = nodes.kinematics(ground, u, ud, t)
    ds = boundary.ds
    for expr, vals in [
        (field.gap(u), k.gap),
        (field.gap_rate(ud), k.gap_rate),
        (field.slip_rate(ud), k.slip_rate),
        (field.belt_coordinate(u), k.belt_coordinate),
    ]:
        assert assemble_total(expr * ds) == pytest.approx(
            _trapezoid(nodes, vals), rel=1e-12, abs=1e-15
        )
    # boosted UFL description gives the same slip integral
    w = (2.0, 0.3)
    _, udw = fields(V, t, w)
    fw = GroundMotionField(V.mesh, ground.boosted(w), time=t)
    assert assemble_total(fw.slip_rate(udw) * ds) == pytest.approx(
        assemble_total(field.slip_rate(ud) * ds), rel=1e-12
    )
    # set_time changes the plane position without recompiling: tangential belt
    # motion leaves the gap integral unchanged, a normal ground velocity does not
    gap_form = fem.form(field.gap(u) * ds)
    g0 = fem.assemble_scalar(gap_form)
    field.set_time(t + 10.0)
    assert fem.assemble_scalar(gap_form) == g0
    lift = GroundMotionField(V.mesh, GroundMotion(velocity=(0.0, 0.01)), time=t)
    lift_form = fem.form(lift.gap(u) * ds)
    l0 = fem.assemble_scalar(lift_form)
    lift.set_time(t + 10.0)
    assert fem.assemble_scalar(lift_form) == pytest.approx(l0 - 0.1 * L, rel=1e-12)
    assert field.plane() == ground.plane_at(t + 10.0)


# ------------------------------------------------------------------- power


def test_contact_power_accounting():
    """P_lab = P_rel + P_ground; normal contact does no work on a level belt."""
    Vb, t = 3.5, 0.4
    ground = GroundMotion.treadmill(Vb)
    plane = ground.plane_at(t)

    # penalty state, UFL power forms vs assembled nodal forces
    smooth = lambda x: 0.6e5 * np.sin(np.pi * x[0] / L) ** 2 * (0.5 + x[0] / L)
    pb = BlockProblem((24, 8), PENALTY, load=smooth, plane=plane)
    pb.solve([0.5, 1.0])
    _, ud = fields(pb.V, 0.17)
    field = GroundMotionField(pb.domain, ground, time=t)
    p = cu.pressure(pb.u, plane, PENALTY)
    n = ufl.as_vector(plane.normal)
    b, ds = pb.boundary.width, pb.boundary.ds
    P = {
        k: assemble_total(f)
        for k, f in contact_power_forms(field, p * n, ud, b, ds).items()
    }
    assert P["ground"] == 0.0  # p_n n . v_g = p_n (0 * -V + 1 * 0) exactly
    assert P["lab"] == P["relative"]
    assert abs(P["lab"]) > 0.0
    # independent path: nodal force vector f_k = -R_c (ground-on-shoe) dotted with u_dot
    f = -assemble_vec(pb.R_c).array
    n_owned = pb.V.dofmap.index_map.size_local * 2
    lab_nodal = pb.domain.comm.allreduce(
        float(np.dot(f[:n_owned], ud.x.array[:n_owned])), op=MPI.SUM
    )
    assert lab_nodal == pytest.approx(P["lab"], rel=1e-12)

    # synthetic tangential traction (accounting check only; NOT a friction law)
    tau = 0.3 * p
    trac = p * n + tau * ufl.as_vector(plane.tangent)
    Pt = {
        k: assemble_total(f)
        for k, f in contact_power_forms(field, trac, ud, b, ds).items()
    }
    Ft = assemble_total(b * tau * ds)
    assert Pt["lab"] == pytest.approx(Pt["relative"] + Pt["ground"], rel=1e-12)
    assert Pt["ground"] == pytest.approx(Ft * ground.tangential_velocity, rel=1e-12)
    # P_rel is frame invariant, P_lab is not
    w = (-Vb, 0.0)
    udw = fem.Function(pb.V)
    udw.x.array[:] = ud.x.array - np.tile(w, ud.x.array.size // 2)
    fw = GroundMotionField(pb.domain, ground.boosted(w), time=t)
    Pw = {
        k: assemble_total(f)
        for k, f in contact_power_forms(fw, trac, udw, b, ds).items()
    }
    assert Pw["relative"] == pytest.approx(Pt["relative"], rel=1e-12)
    assert Pw["ground"] == pytest.approx(0.0, abs=1e-12 * abs(Pt["ground"]))

    # exact contact: nodal reactions (0, lambda_k), same node order as BoundaryNodes
    pe = BlockProblem((24, 8), UNUSED, load=eccentric, support="pin")
    contact = solve_exact(pe, plane)
    nodes = BoundaryNodes(pe.V, pe.boundary.facets)
    np.testing.assert_array_equal(nodes.X, contact.X_owned)
    _, ude = fields(pe.V, 0.17)
    lam = contact.reactions()
    forces = np.column_stack([np.zeros_like(lam), lam])
    Pe = nodal_contact_power(ground, nodes, forces, ude)
    assert Pe.ground == 0.0 and Pe.tangential == 0.0
    assert Pe.lab == Pe.relative == pytest.approx(Pe.normal, rel=1e-14)
    lab = pe.domain.comm.allreduce(
        float(np.sum(lam * nodes.values(ude)[:, 1])), op=MPI.SUM
    )
    assert Pe.lab == pytest.approx(lab, rel=1e-14)
    assert math.isfinite(Pe.lab) and Pe.lab != 0.0


def test_inclined_plane_snapshot_rejected_by_exact_contact():
    """Belt snapshots keep the FE-05 restriction: exact contact needs level ground."""
    pb = BlockProblem((6, 2), UNUSED, load=eccentric)
    inclined = GroundMotion.treadmill(2.0, RigidPlane((0.0, 0.0), (0.1, 1.0)))
    with pytest.raises(NotImplementedError, match="level plane"):
        ExactNormalContact(
            pb.R_int - pb.R_ext,
            pb.K_int,
            pb.u,
            pb.boundary.facets,
            pb.bcs,
            plane=inclined.plane_at(0.3),
        )


def test_boundary_nodes_validation(block):
    V, boundary = block
    nodes = BoundaryNodes(V, boundary.facets)
    assert nodes.X.shape[1] == 2 and np.allclose(nodes.X[:, 1], 0.0)
    Q = fem.functionspace(V.mesh, ("Lagrange", 1))
    with pytest.raises(ValueError):
        BoundaryNodes(Q, boundary.facets)
    other = fem.functionspace(V.mesh, ("Lagrange", 1, (2,)))
    with pytest.raises(ValueError):
        nodes.values(fem.Function(other))
    with pytest.raises(ValueError):
        GroundMotionField(V.mesh, GroundMotion(), time=math.inf)
