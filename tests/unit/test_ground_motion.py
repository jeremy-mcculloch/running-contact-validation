"""FE-06 unit tests: moving-belt ground kinematics (NumPy).

Independent checks of the lab/belt frame conventions, the stationary-ground
limit, Galilean invariance of the ground-relative velocity, invariance of the
normal gap under tangential belt translation, and the contact power split.
Velocities are checked against finite differences of positions, which use no
code path of the module under test. All values are synthetic. Units: m, s,
m/s, N, W.
"""

import math

import numpy as np
import pytest

from running_contact_validation.contact.ground_motion import (
    GroundMotion,
    contact_kinematics,
    contact_power,
    to_frame,
)
from running_contact_validation.contact.normal_penalty import RigidPlane

RNG = np.random.default_rng(20261130)
LEVEL = RigidPlane((0.1, -0.02), (0.0, 1.0))
INCLINED = RigidPlane((0.3, 0.05), (-0.17, 0.98))
PLANES = [LEVEL, INCLINED]
PIDS = ["level", "inclined"]


def trajectory(t):
    """Synthetic smooth shoe-point trajectories x(t) (5, 2) [m] and exact v(t) [m/s]."""
    a = np.array([[0.00, 0.03], [0.05, 0.01], [0.11, 0.00], [0.20, 0.02], [0.27, 0.04]])
    om = np.array([3.0, 5.0, 7.0, 11.0, 13.0])
    x = a + np.stack([0.4 * t + 0.01 * np.sin(om * t), 0.02 * np.cos(om * t)], -1)
    v = np.stack([0.4 + 0.01 * om * np.cos(om * t), -0.02 * om * np.sin(om * t)], -1)
    return x, v


# --------------------------------------------------------------- conventions


def test_validation_and_normalization():
    g = GroundMotion((0.0, 0.0), (0.0, 2.0), (1.0, 0.0))
    assert g.normal == (0.0, 1.0) and g.tangent == (1.0, 0.0)
    with pytest.raises(ValueError):
        GroundMotion(normal=(0.0, 0.0))
    with pytest.raises(ValueError):
        GroundMotion(velocity=(math.nan, 0.0))
    with pytest.raises(ValueError):
        GroundMotion(velocity=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        GroundMotion.treadmill(-1.0)
    with pytest.raises(ValueError):
        GroundMotion.treadmill(math.inf)
    with pytest.raises(ValueError):
        GroundMotion().gap([[0.0, 0.0]], math.nan)
    with pytest.raises(ValueError):
        contact_kinematics(GroundMotion(), np.zeros((3, 2)), np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError):
        contact_kinematics(GroundMotion(), np.zeros((3, 3)), np.zeros((3, 3)), 0.0)


def test_treadmill_sign_convention():
    """Level treadmill: the belt surface moves backward (-x) at the belt speed."""
    g = GroundMotion.treadmill(3.5)
    assert g.velocity == (-3.5, 0.0)
    assert g.tangential_velocity == -3.5 and g.normal_velocity == 0.0
    assert g.is_tangential and not g.is_stationary
    # inclined treadmill: velocity along -t, still tangential
    gi = GroundMotion.treadmill(2.0, INCLINED)
    np.testing.assert_allclose(gi.velocity, -2.0 * np.asarray(INCLINED.tangent))
    assert abs(gi.normal_velocity) < 1e-15
    assert gi.tangential_velocity == pytest.approx(-2.0, rel=1e-15)
    # a stationary point on the treadmill housing slips forward relative to the belt
    k = contact_kinematics(g, [[0.0, 0.0]], [[0.0, 0.0]], 0.2)
    assert k.slip_rate[0] == 3.5 and k.gap_rate[0] == 0.0
    # a point moving with the belt sticks
    k = contact_kinematics(g, [[0.0, 0.0]], [[-3.5, 0.0]], 0.2)
    assert k.slip_rate[0] == 0.0
    np.testing.assert_array_equal(k.relative_velocity, 0.0)


@pytest.mark.parametrize("plane", PLANES, ids=PIDS)
def test_stationary_ground_limit(plane):
    """V_belt = 0 recovers the FE-05 stationary plane exactly."""
    for g in (GroundMotion.stationary(plane), GroundMotion.treadmill(0.0, plane)):
        assert g.is_stationary and g.velocity == (0.0, 0.0)
        for t in (0.0, 0.3, -2.0, 1e6):
            x, v = trajectory(t)
            assert g.plane_at(t) == plane
            k = contact_kinematics(g, x, v, t)
            np.testing.assert_array_equal(k.gap, plane.gap(x))
            np.testing.assert_array_equal(k.relative_velocity, v)
            np.testing.assert_array_equal(k.gap_rate, v @ np.asarray(plane.normal))
            np.testing.assert_array_equal(k.slip_rate, v @ np.asarray(plane.tangent))
            assert k.surface_velocity == (0.0, 0.0)


# ------------------------------------------------------------ normal geometry


@pytest.mark.parametrize("plane", PLANES, ids=PIDS)
def test_tangential_belt_translation_leaves_gap_unchanged(plane):
    """Pure tangential belt translation does not change the normal gap."""
    stat = GroundMotion.stationary(plane)
    x = RNG.uniform(-0.5, 0.5, (200, 2))
    for V in (0.0, 1.0, 3.5, 7.0):
        g = GroundMotion.treadmill(V, plane)
        for t in (0.0, 0.123, 4.0, 300.0):
            np.testing.assert_allclose(
                g.gap(x, t), stat.gap(x, 0.0), rtol=0, atol=1e-15 * (1 + V * abs(t))
            )
            # the snapshot is the same plane up to a shift along t
            p = np.asarray(g.plane_at(t).point) - np.asarray(plane.point)
            assert abs(p @ np.asarray(plane.normal)) <= 1e-15 * (1 + V * abs(t))
            assert p @ np.asarray(plane.tangent) == pytest.approx(-V * t, abs=1e-12)
    if plane.normal == (0.0, 1.0):  # level ground: gap bitwise identical
        g = GroundMotion.treadmill(3.5, plane)
        np.testing.assert_array_equal(g.gap(x, 0.37), stat.gap(x, 0.0))


def test_normal_ground_motion_changes_gap():
    """Control: a ground velocity with a normal component does move the plane."""
    g = GroundMotion(LEVEL.point, LEVEL.normal, (0.0, 0.2))
    x = np.array([[0.0, 0.1]])
    assert g.gap(x, 0.5)[0] == pytest.approx(LEVEL.gap(x)[0] - 0.1, rel=1e-15)
    assert not g.is_tangential


# ------------------------------------------------------- velocity kinematics


@pytest.mark.parametrize("plane", PLANES, ids=PIDS)
@pytest.mark.parametrize("V", [0.0, 2.5, 6.0])
def test_relative_velocity_is_belt_frame_derivative(plane, V):
    """v_rel, gap rate and slip rate equal finite differences of belt-frame positions."""
    g = GroundMotion.treadmill(V, plane)
    h = 1e-5
    for t in (0.0, 0.17, 0.9):
        x, v = trajectory(t)
        k = contact_kinematics(g, x, v, t)
        xp, _ = trajectory(t + h)
        xm, _ = trajectory(t - h)
        # independent: belt-frame position x - p(t), p(t) = p0 - V t t_hat
        th, n = np.asarray(plane.tangent), np.asarray(plane.normal)
        p0 = np.asarray(plane.point)
        rp = xp - (p0 - V * (t + h) * th)
        rm = xm - (p0 - V * (t - h) * th)
        fd = (rp - rm) / (2 * h)
        np.testing.assert_allclose(k.relative_velocity, fd, rtol=0, atol=1e-8)
        np.testing.assert_allclose(k.gap_rate, fd @ n, rtol=0, atol=1e-8)
        np.testing.assert_allclose(k.slip_rate, fd @ th, rtol=0, atol=1e-8)
        np.testing.assert_allclose(k.belt_coordinate, (x - (p0 - V * t * th)) @ th)
        np.testing.assert_allclose(k.slip_velocity, (fd @ th)[:, None] * th, atol=1e-8)
        # decomposition of v_rel into normal and tangential parts
        np.testing.assert_allclose(
            k.relative_velocity,
            k.gap_rate[:, None] * n + k.slip_rate[:, None] * th,
            rtol=0,
            atol=1e-14,
        )


@pytest.mark.parametrize("plane", PLANES, ids=PIDS)
def test_galilean_invariance(plane):
    """Gap, gap rate, slip rate, v_rel and belt coordinate are frame independent."""
    for V in (0.0, 3.0):
        g = GroundMotion.treadmill(V, plane)
        for w in [(0.0, 0.0), (-3.0, 0.0), (4.2, 0.0), (1.3, -0.7), tuple(g.velocity)]:
            gw = g.boosted(w)
            for t in (0.0, 0.25, 2.0):
                x, v = trajectory(t)
                xw, vw = to_frame(x, v, t, w)
                k, kw = (
                    contact_kinematics(g, x, v, t),
                    contact_kinematics(gw, xw, vw, t),
                )
                tol = 1e-14 * (1 + np.hypot(*w) * t + V * t)
                np.testing.assert_allclose(kw.gap, k.gap, rtol=0, atol=tol)
                np.testing.assert_allclose(
                    kw.belt_coordinate, k.belt_coordinate, atol=tol
                )
                np.testing.assert_allclose(
                    kw.relative_velocity, k.relative_velocity, rtol=0, atol=1e-14
                )
                np.testing.assert_allclose(kw.gap_rate, k.gap_rate, rtol=0, atol=1e-14)
                np.testing.assert_allclose(
                    kw.slip_rate, k.slip_rate, rtol=0, atol=1e-14
                )
    # belt frame: ground is stationary and point velocities equal v_rel
    g = GroundMotion.treadmill(3.0, plane)
    gb = g.boosted(g.velocity)
    assert gb.velocity == (0.0, 0.0) or np.allclose(gb.velocity, 0.0, atol=1e-15)
    x, v = trajectory(0.4)
    _, vb = to_frame(x, v, 0.4, g.velocity)
    np.testing.assert_allclose(vb, contact_kinematics(g, x, v, 0.4).relative_velocity)


def test_overground_and_treadmill_equivalence():
    """Overground running at speed V is the treadmill problem seen from the belt frame.

    A shoe point with lab velocity v on a belt of speed V has the same
    ground-relative velocity as a point moving with v - (-V, 0) over stationary ground.
    """
    V = 4.0
    tread = GroundMotion.treadmill(V)
    over = tread.boosted(tread.velocity)  # belt frame = overground lab frame
    for t in (0.0, 0.3):
        x, v = trajectory(t)
        xo, vo = to_frame(x, v, t, tread.velocity)
        np.testing.assert_allclose(xo, x + np.array([V * t, 0.0]))
        np.testing.assert_allclose(vo, v + np.array([V, 0.0]))
        k_t = contact_kinematics(tread, x, v, t)
        k_o = contact_kinematics(over, xo, vo, t)
        np.testing.assert_allclose(k_o.relative_velocity, k_t.relative_velocity)
        np.testing.assert_allclose(k_o.relative_velocity, vo)  # stationary ground
        np.testing.assert_allclose(k_o.gap, k_t.gap)


# ---------------------------------------------------------------------- power


@pytest.mark.parametrize("plane", PLANES, ids=PIDS)
def test_power_split_and_frame_dependence(plane):
    """P_lab = P_rel + P_ground; P_rel is frame invariant; forces are not transformed."""
    n, th = np.asarray(plane.normal), np.asarray(plane.tangent)
    x, v = trajectory(0.21)
    Fn = RNG.uniform(0.0, 300.0, 5)  # compressive normal forces [N]
    Ft = RNG.uniform(-80.0, 80.0, 5)  # synthetic tangential forces [N] (no law)
    F = Fn[:, None] * n + Ft[:, None] * th
    for V in (0.0, 3.0):
        g = GroundMotion.treadmill(V, plane)
        P = contact_power(g, F, v)
        assert P.lab == pytest.approx(P.relative + P.ground, rel=1e-13)
        assert P.relative == pytest.approx(P.normal + P.tangential, rel=1e-13)
        assert P.ground == pytest.approx(-V * Ft.sum(), rel=1e-13, abs=1e-12)
        k = contact_kinematics(g, x, v, 0.21)
        assert P.normal == pytest.approx(np.sum(Fn * k.gap_rate), rel=1e-13)
        assert P.tangential == pytest.approx(np.sum(Ft * k.slip_rate), rel=1e-13)
        for w in [(2.0, 0.0), (-1.0, 0.5)]:
            _, vw = to_frame(x, v, 0.21, w)
            Pw = contact_power(g.boosted(w), F, vw)
            assert Pw.relative == pytest.approx(P.relative, rel=1e-13)
            assert Pw.lab == pytest.approx(P.lab - np.sum(F @ np.asarray(w)), rel=1e-12)
    # frictionless (purely normal) forces exchange no work with a tangential belt
    Pn = contact_power(GroundMotion.treadmill(5.0, plane), Fn[:, None] * n, v)
    assert abs(Pn.ground) <= 1e-13 * Fn.sum() * 5.0
    assert Pn.tangential == pytest.approx(0.0, abs=1e-12)


def test_belt_drive_work_closed_form():
    """Lab and belt-frame work differ by the drive work F_t (v_g . t) T (constant force)."""
    V, T = 3.0, 0.25
    g = GroundMotion.treadmill(V)
    F = np.array([[-40.0, 900.0]])  # synthetic braking force + normal load [N]
    ts = np.linspace(0.0, T, 2001)
    P = [contact_power(g, F, trajectory(t)[1][:1]) for t in ts]
    lab = np.trapezoid([p.lab for p in P], ts)
    rel = np.trapezoid([p.relative for p in P], ts)
    assert lab - rel == pytest.approx(-40.0 * (-V) * T, rel=1e-12)
