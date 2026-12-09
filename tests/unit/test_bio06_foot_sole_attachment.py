"""BIO-06 verification: three-region foot-to-sole kinematic boundary condition.

Oracles: closed-form rigid motions, finite differences in space and time, and
exact virtual-work identities. All data are synthetic (illustrative geometry
and motion; the transition interval is a test value, not a registration).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from running_contact_validation.dynamics import foot_sole_attachment as fsa
from running_contact_validation.dynamics.shoe_interface import (
    MOTION_UNITS,
    AttachmentMotion,
    InterfaceValidationError,
    ProhibitedInputError,
    ReferenceMesh,
    rotation,
)

SYNTH = "synthetic test values (not a registration)"
L, H = 0.28, 0.03  # illustrative sole length and thickness (m)
NX, NY = 29, 4


def grid_mesh() -> tuple[ReferenceMesh, np.ndarray]:
    xs, ys = np.linspace(0.0, L, NX), np.linspace(0.0, H, NY)
    nodes = np.array([(x, y) for y in ys for x in xs])
    tri = []
    for j in range(NY - 1):
        for i in range(NX - 1):
            a, b = j * NX + i, j * NX + i + 1
            c, d = a + NX, b + NX
            tri += [(a, b, d), (a, d, c)]
    bottom = np.arange(NX)
    top = np.arange((NY - 1) * NX, NY * NX)
    mesh = ReferenceMesh(nodes, np.array(tri), np.zeros(len(tri), dtype=int), bottom, top)
    return mesh, top


TRANSITION = fsa.TransitionSpec(0.16, 0.20, SYNTH)
XO_P, XO_D = np.array([0.05, H]), np.array([0.24, H])


def motions(t: float = 0.3, scale: float = 1.0):
    """Smooth, different proximal/distal rigid motions with exact rates and accelerations."""
    def mk(origin, a0, w, ph, dx, dy):
        ang = scale * a0 * math.sin(w * t + ph)
        dang = scale * a0 * w * math.cos(w * t + ph)
        ddang = -scale * a0 * w * w * math.sin(w * t + ph)
        r = origin + scale * np.array([dx * math.sin(w * t), dy * math.cos(w * t + ph)])
        v = scale * np.array([dx * w * math.cos(w * t), -dy * w * math.sin(w * t + ph)])
        a = scale * np.array([-dx * w * w * math.sin(w * t), -dy * w * w * math.cos(w * t + ph)])
        return fsa.PlanarRigidMotion(origin, r, ang, v, dang, a, ddang)
    return mk(XO_P, 0.4, 9.0, 0.2, 0.3, 0.05), mk(XO_D, 0.7, 9.0, 1.1, 0.25, 0.04)


@pytest.fixture(scope="module")
def partition():
    mesh, top = grid_mesh()
    return fsa.AttachmentPartition.from_mesh(mesh, top, TRANSITION, XO_P, XO_D)


# ---------------------------------------------------------------------------
# Weight function
# ---------------------------------------------------------------------------


def test_quintic_smoothstep_values_derivatives_and_endpoint_conditions():
    xi = np.linspace(0.01, 0.99, 50)
    h = 1e-6
    for k in range(3):
        fd = (fsa.quintic_smoothstep(xi + h, k) - fsa.quintic_smoothstep(xi - h, k)) / (2 * h)
        assert np.allclose(fd, fsa.quintic_smoothstep(xi, k + 1), rtol=1e-7, atol=1e-6)
    assert fsa.quintic_smoothstep(0.0) == 0.0 and fsa.quintic_smoothstep(1.0) == 1.0
    for k in (1, 2):
        for end in (0.0, 1.0):
            assert fsa.quintic_smoothstep(end, k) == 0.0
            inside = end + (1e-7 if end == 0.0 else -1e-7)
            assert abs(fsa.quintic_smoothstep(inside, k)) < 1e-5  # continuous limit from inside
    assert np.all(np.diff(fsa.quintic_smoothstep(np.linspace(0, 1, 101))) > 0)  # monotone
    assert fsa.quintic_smoothstep(0.5) == 0.5
    assert abs(fsa.quintic_smoothstep(1e-9, 3)) == pytest.approx(60.0, rel=1e-6)  # C^2, not C^3


# ---------------------------------------------------------------------------
# Partition
# ---------------------------------------------------------------------------


def test_upper_boundary_covered_exactly_once_and_disjoint_from_contact(partition):
    chk = partition.coverage_check()
    assert chk["exactly_once"] and chk["covers_upper"] and chk["disjoint_from_contact"]
    assert all(chk["counts"][r] > 0 for r in fsa.REGIONS)
    s = partition.nodes[:, 0]
    assert np.all(s[partition.region_nodes("proximal")] <= TRANSITION.s_start_m)
    assert np.all(s[partition.region_nodes("distal")] >= TRANSITION.s_end_m)
    w = partition.weights
    assert np.all(w[partition.region == 0] == 0.0) and np.all(w[partition.region == 2] == 1.0)
    assert np.all((w[partition.region == 1] > 0) & (w[partition.region == 1] < 1))
    # The sole stays deformable: interior and outsole nodes are not constrained by the attachment.
    interior = np.setdiff1d(np.arange(partition.nodes.shape[0]), np.union1d(partition.upper_nodes,
                                                                            partition.contact_nodes))
    assert interior.size > 0 and not np.intersect1d(interior, partition.upper_nodes).size


def test_partition_rejects_invalid_assignments():
    mesh, top = grid_mesh()
    loose = mesh
    with pytest.raises(InterfaceValidationError, match="ground-contact"):
        fsa.AttachmentPartition.from_mesh(loose, np.append(top, 0), TRANSITION, XO_P, XO_D)
    with pytest.raises(InterfaceValidationError, match="boundary"):
        fsa.AttachmentPartition.from_mesh(loose, np.append(top, NX + 5), TRANSITION, XO_P, XO_D)
    with pytest.raises(InterfaceValidationError, match="complete upper"):
        fsa.AttachmentPartition.from_mesh(mesh, top[:-1], TRANSITION, XO_P, XO_D)
    with pytest.raises(InterfaceValidationError, match="both rigid regions"):
        fsa.AttachmentPartition.from_mesh(mesh, top, fsa.TransitionSpec(0.0, 0.3, SYNTH), XO_P, XO_D)
    with pytest.raises(InterfaceValidationError, match="finite width"):
        fsa.TransitionSpec(0.2, 0.2, SYNTH)
    with pytest.raises(InterfaceValidationError, match="provenance"):
        fsa.TransitionSpec(0.16, 0.2, "")
    with pytest.raises(ProhibitedInputError):
        fsa.TransitionSpec(0.16, 0.2, "tuned to running GRF")
    with pytest.raises(ProhibitedInputError):
        fsa.TransitionSpec(0.16, 0.2, "placed at the COP of the forefoot")


# ---------------------------------------------------------------------------
# Blended displacement field
# ---------------------------------------------------------------------------


def _sample(n=200):
    s = np.linspace(0.0, L, n)
    return np.stack([s, H - 0.002 * np.sin(20 * s)], axis=1)


def test_blend_reduces_to_rigid_prescriptions_outside_and_at_endpoints():
    prox, dist = motions()
    X = _sample()
    u, g, hs = fsa.blended_displacement(X, prox, dist, TRANSITION)
    up, gp = fsa.rigid_displacement(X, prox)
    ud, gd = fsa.rigid_displacement(X, dist)
    lo, hi = X[:, 0] <= TRANSITION.s_start_m, X[:, 0] >= TRANSITION.s_end_m
    assert np.array_equal(u[lo], up[lo]) and np.array_equal(u[hi], ud[hi])
    assert np.allclose(g[lo], gp, atol=0) and np.allclose(g[hi], gd, atol=0)
    assert np.all(hs[lo | hi] == 0.0)
    ends = np.array([[TRANSITION.s_start_m, H], [TRANSITION.s_end_m, H]])
    ue, ge, he = fsa.blended_displacement(ends, prox, dist, TRANSITION)
    assert np.allclose(ue[0], fsa.rigid_displacement(ends[:1], prox)[0], atol=0)
    assert np.allclose(ue[1], fsa.rigid_displacement(ends[1:], dist)[0], atol=0)
    assert np.allclose(ge[0], gp) and np.allclose(ge[1], gd) and np.all(he == 0.0)


def test_reference_pose_leaves_geometry_unchanged_and_common_motion_is_rigid():
    X = _sample()
    ref_p = fsa.PlanarRigidMotion(XO_P, XO_P.copy(), 0.0, np.zeros(2), 0.0)
    ref_d = fsa.PlanarRigidMotion(XO_D, XO_D.copy(), 0.0, np.zeros(2), 0.0)
    u, g, hs = fsa.blended_displacement(X, ref_p, ref_d, TRANSITION)
    assert np.abs(u).max() < 1e-16 and np.abs(g).max() < 1e-13 and np.abs(hs).max() < 1e-11  # round-off x dw/ds
    # Same rigid motion expressed about two different origins -> the blend is exactly that motion.
    phi, r_p = 0.4, np.array([0.3, 0.1])
    r_d = r_p + rotation(phi) @ (XO_D - XO_P)
    m_p = fsa.PlanarRigidMotion(XO_P, r_p, phi, np.array([1.0, 0.2]), 2.0)
    m_d = fsa.PlanarRigidMotion(XO_D, r_d, phi, np.array([1.0, 0.2]) + 2.0 * np.array([-(r_d - r_p)[1],
                                                                                        (r_d - r_p)[0]]), 2.0)
    u, g, hs = fsa.blended_displacement(X, m_p, m_d, TRANSITION)
    assert np.allclose(u, fsa.rigid_displacement(X, m_p)[0], atol=1e-15)
    assert np.abs(hs).max() < 1e-10  # round-off of u_d - u_p (~1e-16 m) times d2w/ds2 (~4e3 /m^2)


def test_blend_is_of_displacements_at_the_same_reference_point_not_of_pose_parameters():
    prox, dist = motions()
    X = _sample()
    u, _, _ = fsa.blended_displacement(X, prox, dist, TRANSITION)
    xp, _, _ = prox.kinematics(X)
    xd, _, _ = dist.kinematics(X)
    w, _, _ = TRANSITION.weight_and_derivatives(X[:, 0])
    assert np.allclose(X + u, (1 - w)[:, None] * xp + w[:, None] * xd, atol=1e-15)
    # An interpolation of the pose parameters (angle/position) is a different field inside the transition.
    mid = (X[:, 0] > TRANSITION.s_start_m) & (X[:, 0] < TRANSITION.s_end_m)
    ang = (1 - w) * prox.angle + w * dist.angle
    pos = (1 - w)[:, None] * prox.position + w[:, None] * dist.position
    org = (1 - w)[:, None] * prox.origin + w[:, None] * dist.origin
    x_pose = pos + np.einsum("kij,kj->ki", rotation(ang), X - org)
    assert np.max(np.linalg.norm(x_pose[mid] - (X + u)[mid], axis=1)) > 1e-4


def test_displacement_and_first_two_derivatives_are_continuous_at_both_endpoints():
    prox, dist = motions()
    X0 = np.array([0.0, H - 0.004])
    h = 1e-5
    for s_end in (TRANSITION.s_start_m, TRANSITION.s_end_m):
        jumps = {}
        for eps in (1e-3, 1e-4, 1e-5):
            pts = np.array([[s_end - eps, X0[1]], [s_end + eps, X0[1]]])
            u, g, hs = fsa.blended_displacement(pts, prox, dist, TRANSITION)
            jumps[eps] = (np.abs(u[1] - u[0]).max(), np.abs(g[1] - g[0]).max(), np.abs(hs[1] - hs[0]).max())
        # Differences across the endpoint vanish linearly as eps -> 0: no jump in u, grad u or hess u
        # (the Hessian difference is O(eps) because the third derivative of w is finite: C^2, not C^3).
        for k in range(3):
            assert jumps[1e-4][k] < jumps[1e-3][k] * 0.2 + 1e-14
            assert jumps[1e-5][k] < jumps[1e-4][k] * 0.2 + 1e-14
    # Analytic gradient and Hessian against finite differences everywhere.
    X = _sample(80)
    u, g, hs = fsa.blended_displacement(X, prox, dist, TRANSITION)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        up_, gp_, _ = fsa.blended_displacement(X + e, prox, dist, TRANSITION)
        um_, gm_, _ = fsa.blended_displacement(X - e, prox, dist, TRANSITION)
        assert np.allclose((up_ - um_) / (2 * h), g[:, :, j], atol=1e-8)
        assert np.allclose((gp_ - gm_) / (2 * h), hs[:, :, :, j], atol=1e-4 * np.abs(hs).max() + 1e-9)
    assert np.allclose(hs, np.swapaxes(hs, 2, 3), atol=1e-15)  # symmetric second derivatives
    assert np.abs(hs).max() > 0.0  # non-trivial inside the transition


def test_nodal_velocity_and_acceleration_match_time_derivatives(partition):
    dt = 1e-6
    x_m, _, _ = fsa.nodal_prescription(partition, *motions(0.3 - dt))
    x_p, _, _ = fsa.nodal_prescription(partition, *motions(0.3 + dt))
    x0, v0, a0 = fsa.nodal_prescription(partition, *motions(0.3))
    assert np.allclose(v0, (x_p - x_m) / (2 * dt), rtol=1e-7, atol=1e-8)
    _, v_m, _ = fsa.nodal_prescription(partition, *motions(0.3 - dt))
    _, v_p, _ = fsa.nodal_prescription(partition, *motions(0.3 + dt))
    assert a0 is not None and np.allclose(a0, (v_p - v_m) / (2 * dt), rtol=1e-6, atol=1e-5)
    u, _, _ = fsa.blended_displacement(partition.reference_points, *motions(0.3), TRANSITION)
    assert np.allclose(x0, partition.reference_points + u, atol=1e-15)


# ---------------------------------------------------------------------------
# Virtual-work reaction transfer
# ---------------------------------------------------------------------------


def test_constraint_map_virtual_work_and_global_force_moment_balance(partition):
    prox, dist = motions()
    g = fsa.constraint_map(partition, prox, dist)
    twist = np.r_[prox.velocity, prox.angular_velocity, dist.velocity, dist.angular_velocity]
    _, v, _ = fsa.nodal_prescription(partition, prox, dist)
    assert np.allclose(g @ twist, v.reshape(-1), atol=1e-14)
    rng = np.random.default_rng(3)
    f = rng.normal(size=(partition.upper_nodes.size, 2)) * 50.0
    out = fsa.generalized_reactions(partition, prox, dist, f)
    q = np.r_[out["proximal"]["force_N"], out["proximal"]["moment_about_origin_N_m"],
              out["distal"]["force_N"], out["distal"]["moment_about_origin_N_m"]]
    assert np.isclose(np.sum(f * v), q @ twist, rtol=1e-13)  # power: sum f.v = Q . xi
    assert out["force_balance_residual_N"] < 1e-11 and out["moment_balance_residual_N_m"] < 1e-11
    # Transition-region forces are shared between the bodies according to the weights, not given to one.
    only = np.zeros_like(f)
    k = int(np.flatnonzero(partition.region == 1)[1])
    only[k] = [0.0, -100.0]
    o2 = fsa.generalized_reactions(partition, prox, dist, only)
    w = partition.weights[k]
    assert np.allclose(o2["proximal"]["force_N"], (1 - w) * only[k], atol=1e-13)
    assert np.allclose(o2["distal"]["force_N"], w * only[k], atol=1e-13)
    assert 0 < w < 1
    # Rigid-region forces go entirely to their own body.
    only[:] = 0.0
    only[partition.region == 0] = [0.0, -10.0]
    o3 = fsa.generalized_reactions(partition, prox, dist, only)
    assert np.all(o3["distal"]["force_N"] == 0.0) and o3["distal"]["moment_about_origin_N_m"] == 0.0


def test_two_region_motion_contract_extension(partition):
    t = np.linspace(0.0, 0.01, 5)
    def am(i):
        mot = [motions(tt)[i] for tt in t]
        return AttachmentMotion(t, [m.position for m in mot], [m.angle for m in mot], [m.velocity for m in mot],
                                [m.angular_velocity for m in mot], dict(MOTION_UNITS),
                                [m.acceleration for m in mot], [m.angular_acceleration for m in mot])
    two = fsa.TwoRegionAttachmentMotion(am(0), am(1), partition)
    x, v, a = two.nodal_motion(2)
    x_ref, v_ref, a_ref = fsa.nodal_prescription(partition, *motions(t[2]))
    assert np.allclose(x, x_ref, atol=0) and np.allclose(v, v_ref, atol=0) and np.allclose(a, a_ref, atol=0)
    p2 = am(1)
    units = {k: v for k, v in MOTION_UNITS.items() if "acceleration" not in k}
    shifted = AttachmentMotion(t + 1.0, p2.position, p2.angle, p2.velocity, p2.angular_velocity, units)
    with pytest.raises(InterfaceValidationError, match="time grid"):
        fsa.TwoRegionAttachmentMotion(am(0), shifted, partition)
