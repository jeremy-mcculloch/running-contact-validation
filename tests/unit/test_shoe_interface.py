"""FE-09 unit tests: shoe-component foot-interface input and ground-wrench output contract.

Independent checks of (i) input validation (units, time grid, shapes,
material/geometry mappings, prohibited GRF channels), (ii) rigid attachment
kinematics against finite differences, (iii) traction and nodal wrench
resultants against closed-form integrals, (iv) mass accounting against
closed-form integrals, and (v) the driver with a rigid mock backend:
prescribed rigid-body motion, action–reaction, momentum/energy balance,
failure flagging, and agreement with an independently integrated six-state
COM model. All values are SYNTHETIC. Units: m, s, rad, kg, N, J.
"""

import dataclasses
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from running_contact_validation.contact.friction_candidates import FrictionLaw
from running_contact_validation.contact.ground_motion import GroundMotion
from running_contact_validation.contact.normal_penalty import (
    NormalPenaltyParameters,
    RigidPlane,
)
from running_contact_validation.dynamics.ground_wrench import (
    Wrench2D,
    center_of_pressure,
    nodal_wrench,
    traction_wrench,
)
from running_contact_validation.dynamics.shoe_component import (
    BackendContractError,
    ShoeStepResult,
    simulate,
)
from running_contact_validation.dynamics.shoe_interface import (
    MOTION_UNITS,
    PROHIBITED_INPUT_TOKENS,
    AttachmentMotion,
    ContactConfiguration,
    InterfaceValidationError,
    PlateDefinition,
    ProhibitedInputError,
    ShoeDefinition,
    UnitError,
    check_kinematic_consistency,
    rigid_point_kinematics,
    shoe_mass_properties,
)
from running_contact_validation.fe.plate_section import PlateSection
from running_contact_validation.fe.width import ConstantWidth, LinearWidth

sys.path.insert(0, str(Path(__file__).parent))

import shoe_mocks as sm

G = np.array([0.0, -9.80665])
T_GRID = np.linspace(0.0, 0.02, 101)  # dt = 2e-4 s


def motion_data(**over):
    data = sm.sample(sm.analytic_motion(), T_GRID)
    data.update(over)
    return data


def motion(**over):
    return AttachmentMotion.from_mapping(motion_data(**over))


# ============================================================== input schema


def test_valid_motion_is_accepted_and_read_only():
    m = motion()
    assert m.n_samples == T_GRID.size and m.has_acceleration
    assert m.frame == "lab" and m.policy == "sampled"
    with pytest.raises(ValueError):
        m.position[0, 0] = 1.0  # stored arrays are read-only copies


@pytest.mark.parametrize(
    "channel, unit",
    [
        ("position", "mm"),
        ("angle", "deg"),
        ("time", "ms"),
        ("velocity", "mm/s"),
        ("angular_velocity", "deg/s"),
        ("acceleration", "g"),
    ],
)
def test_non_si_units_are_rejected(channel, unit):
    d = motion_data()
    d["units"] = {**d["units"], channel: unit}
    with pytest.raises(UnitError, match=channel):
        AttachmentMotion.from_mapping(d)


def test_missing_or_spurious_unit_declarations_are_rejected():
    d = motion_data()
    u = dict(d["units"])
    del u["angle"]
    with pytest.raises(UnitError, match="angle"):
        AttachmentMotion.from_mapping({**d, "units": u})
    with pytest.raises(UnitError):
        AttachmentMotion.from_mapping({k: v for k, v in d.items() if k != "units"})
    d2 = sm.sample(sm.analytic_motion(), T_GRID, accelerations=False)
    d2["units"] = {**d2["units"], "acceleration": "m/s^2"}  # declared but not supplied
    with pytest.raises(UnitError, match="not supplied"):
        AttachmentMotion.from_mapping(d2)
    with pytest.raises(UnitError, match="unknown"):
        AttachmentMotion.from_mapping({**d, "units": {**d["units"], "jerk": "m/s^3"}})


@pytest.mark.parametrize(
    "time",
    [
        np.r_[T_GRID[:50], T_GRID[49], T_GRID[51:]],  # repeated sample (same length)
        np.r_[T_GRID[:50], T_GRID[52], T_GRID[51], T_GRID[53:]],  # out of order
        T_GRID[::-1],
        np.r_[T_GRID[:-1], np.nan],
    ],
    ids=["repeat", "swap", "reversed", "nan"],
)
def test_non_monotone_or_non_finite_time_grid_is_rejected(time):
    with pytest.raises(InterfaceValidationError, match="time"):
        motion(time=time)


def test_single_sample_grid_is_rejected():
    d = sm.sample(sm.analytic_motion(), T_GRID[:1])
    with pytest.raises(InterfaceValidationError, match="two samples"):
        AttachmentMotion.from_mapping(d)


@pytest.mark.parametrize(
    "over",
    [
        {"position": np.zeros((T_GRID.size, 3))},
        {"position": np.zeros((T_GRID.size - 1, 2))},
        {"velocity": np.zeros(T_GRID.size)},
        {"angle": np.zeros((T_GRID.size, 1))},
        {"angular_velocity": np.zeros(T_GRID.size + 1)},
        {"acceleration": np.zeros((T_GRID.size, 2, 1))},
    ],
    ids=["pos3d", "posN-1", "vel1d", "angle2d", "omegaN+1", "acc3d"],
)
def test_incompatible_array_shapes_are_rejected(over):
    with pytest.raises(InterfaceValidationError, match="shape"):
        motion(**over)


def test_nan_channel_and_unpaired_acceleration_are_rejected():
    d = motion_data()
    v = d["velocity"].copy()
    v[3, 1] = np.inf
    with pytest.raises(InterfaceValidationError, match="finite"):
        motion(velocity=v)
    d = sm.sample(sm.analytic_motion(), T_GRID, accelerations=False)
    d["acceleration"] = np.zeros((T_GRID.size, 2))
    d["units"] = {**d["units"], "acceleration": "m/s^2"}
    with pytest.raises(InterfaceValidationError, match="together"):
        AttachmentMotion.from_mapping(d)


def test_frame_policy_and_wrapped_angle_are_rejected():
    with pytest.raises(InterfaceValidationError, match="lab frame"):
        motion(frame="belt")
    with pytest.raises(InterfaceValidationError, match="policy"):
        motion(policy="cubic_hermite")
    d = motion_data()
    phi = d["angle"].copy()
    phi[60:] += 2 * math.pi  # wrapped (discontinuous) angle
    with pytest.raises(InterfaceValidationError, match="unwrapped"):
        motion(angle=phi)


@pytest.mark.parametrize(
    "key",
    [
        "grf",
        "GRF_y",
        "force_plate_fz",
        "measured_force",
        "cop",
        "ground_moment",
        "free_torque",
        "touchdown_times",
        "toe_off",
        "heel_strike_index",
        "pressure_insole",
        "ground_reaction",
        "impulse",
    ],
)
def test_measured_grf_channels_are_refused_as_inputs(key):
    with pytest.raises(ProhibitedInputError, match="Section 1"):
        AttachmentMotion.from_mapping({**motion_data(), key: np.zeros(T_GRID.size)})


def test_unknown_channels_are_rejected_without_being_called_prohibited():
    with pytest.raises(InterfaceValidationError, match="unknown") as err:
        AttachmentMotion.from_mapping(
            {**motion_data(), "knee_angle": np.zeros(T_GRID.size)}
        )
    assert not isinstance(err.value, ProhibitedInputError)


def test_no_input_field_or_driver_argument_can_carry_measured_grf():
    names = [
        f.name
        for cls in (AttachmentMotion, ShoeDefinition, ContactConfiguration)
        for f in dataclasses.fields(cls)
    ]
    names += list(inspect.signature(simulate).parameters)
    for name in names:
        if name == "moment_reference":  # a declared reference *point* [m], not a moment
            continue
        assert not any(tok in name.lower() for tok in PROHIBITED_INPUT_TOKENS), name
    assert set(MOTION_UNITS) == {
        "time",
        "position",
        "angle",
        "velocity",
        "angular_velocity",
        "acceleration",
        "angular_acceleration",
    }


# ------------------------------------------------------- kinematic consistency


def test_exact_motion_passes_consistency_with_tight_tolerance():
    worst = check_kinematic_consistency(motion(), rtol=1e-4)
    # Pose with the end-corrected trapezoid is O(h^5); rates are O(h^3).
    assert worst["position"] < 1e-8 and worst["angle"] < 1e-8
    assert worst["velocity"] < 1e-4 and worst["angular_velocity"] < 1e-4
    d = sm.sample(sm.analytic_motion(), T_GRID, accelerations=False)
    worst = check_kinematic_consistency(AttachmentMotion.from_mapping(d), rtol=1e-3)
    assert max(worst.values()) < 1e-3


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: {"velocity": d["velocity"] * 1000.0},  # mm/s labelled as m/s
        lambda d: {"velocity": -d["velocity"]},
        lambda d: {"angular_velocity": np.degrees(d["angular_velocity"])},
        lambda d: {"angular_velocity": np.roll(d["angular_velocity"], 3)},  # misaligned
        lambda d: {"acceleration": -d["acceleration"]},
    ],
    ids=["mm_per_s", "sign", "deg_per_s", "shift", "acc_sign"],
)
def test_inconsistent_rates_are_rejected(corrupt):
    d = motion_data()
    with pytest.raises(InterfaceValidationError, match="inconsistent"):
        check_kinematic_consistency(AttachmentMotion.from_mapping({**d, **corrupt(d)}))


# ======================================================= rigid attachment map


def test_rigid_point_kinematics_matches_finite_differences():
    f = sm.analytic_motion()
    X = sm.rectangle_mesh().nodes
    O = (0.1, 0.03)

    def pos(t):
        s = f(t)
        return rigid_point_kinematics(X, O, s["r"], s["phi"], s["v"], s["omega"])[0]

    t, h = 0.0137, 1e-5
    s = f(t)
    x, v, a = rigid_point_kinematics(
        X, O, s["r"], s["phi"], s["v"], s["omega"], s["a"], s["alpha"]
    )
    v_fd = (pos(t + h) - pos(t - h)) / (2 * h)
    a_fd = (pos(t + h) - 2 * pos(t) + pos(t - h)) / h**2
    assert np.max(np.abs(v - v_fd)) < 1e-6 * np.max(np.abs(v))
    assert np.max(np.abs(a - a_fd)) < 1e-4 * np.max(np.abs(a))
    # Rigid: distances preserved, origin maps to r, rotation by phi.
    d0 = np.linalg.norm(X[:, None] - X[None], axis=-1)
    d1 = np.linalg.norm(x[:, None] - x[None], axis=-1)
    assert np.max(np.abs(d1 - d0)) < 1e-14
    xo = rigid_point_kinematics(np.array([O]), O, s["r"], s["phi"], s["v"], s["omega"])[
        0
    ]
    assert np.allclose(xo[0], s["r"], atol=1e-15)
    e = x[1] - x[0]
    assert math.isclose(math.atan2(e[1], e[0]), s["phi"], abs_tol=1e-13)


# ========================================================= shoe definition


def test_definition_validates_material_and_geometry_mappings():
    d = sm.definition()
    mesh = d.mesh
    with pytest.raises(InterfaceValidationError, match="no foam material"):
        regs = mesh.cell_regions.copy()
        regs[0] = 7
        dataclasses.replace(d, mesh=dataclasses.replace(mesh, cell_regions=regs))
    with pytest.raises(InterfaceValidationError, match="not used"):
        regs = np.ones_like(mesh.cell_regions)
        dataclasses.replace(d, mesh=dataclasses.replace(mesh, cell_regions=regs))
    with pytest.raises(InterfaceValidationError, match="midsole width"):
        dataclasses.replace(d, width=LinearWidth(0.0, 0.07, 0.2, 0.1))
    with pytest.raises(InterfaceValidationError, match="contact width"):
        dataclasses.replace(
            d,
            contact=ContactConfiguration(
                GroundMotion.stationary(), ConstantWidth(0.08, (0.05, 0.2))
            ),
        )


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda m: {"triangles": m.triangles[:, ::-1]}, "inverted"),
        (lambda m: {"triangles": np.r_[m.triangles[:-1], [[0, 1, 999]]]}, "outside"),
        (lambda m: {"cell_regions": m.cell_regions[:-1]}, "shape"),
        (
            lambda m: {"contact_nodes": np.r_[m.contact_nodes, m.attachment_nodes[0]]},
            "both",
        ),
        (
            lambda m: {
                "attachment_nodes": np.r_[m.attachment_nodes, m.attachment_nodes[0]]
            },
            "repeated",
        ),
        (lambda m: {"contact_nodes": np.array([], dtype=int)}, "empty"),
        (lambda m: {"nodes": np.r_[m.nodes, [[1.0, 1.0]]]}, "at least one triangle"),
    ],
    ids=["inverted", "index", "regions_shape", "overlap", "repeat", "empty", "orphan"],
)
def test_reference_mesh_rejects_inconsistent_geometry(change, match):
    m = sm.rectangle_mesh()
    with pytest.raises(InterfaceValidationError, match=match):
        dataclasses.replace(m, **change(m))


def test_contact_configuration_gates():
    cw = ConstantWidth(0.08)
    inclined = GroundMotion(normal=(-0.1, 1.0))
    with pytest.raises(InterfaceValidationError, match="level ground"):
        ContactConfiguration(inclined, cw)
    with pytest.raises(
        InterfaceValidationError, match="requires NormalPenaltyParameters"
    ):
        ContactConfiguration(GroundMotion.stationary(), cw, method="penalty")
    ContactConfiguration(
        inclined,
        cw,
        method="penalty",
        penalty=NormalPenaltyParameters(1e9, "quadratic", 1e-4),
    )
    with pytest.raises(InterfaceValidationError, match="friction"):
        ContactConfiguration(GroundMotion.stationary(), cw, friction=0.6)  # type: ignore[arg-type]
    # Section 32: frictionless or exact Coulomb only; Coulomb needs exact contact
    ContactConfiguration(
        GroundMotion.stationary(), cw, friction=FrictionLaw.frictionless()
    )
    ContactConfiguration(
        GroundMotion.stationary(), cw, friction=FrictionLaw.coulomb(0.6)
    )
    with pytest.raises(InterfaceValidationError, match="not approved"):
        ContactConfiguration(
            GroundMotion.stationary(), cw, friction=FrictionLaw.regularized(0.6, 1e-3)
        )
    with pytest.raises(InterfaceValidationError, match="not approved"):
        ContactConfiguration(
            GroundMotion.stationary(),
            cw,
            friction=FrictionLaw.tangential_penalty(0.6, 1e5),
        )
    with pytest.raises(InterfaceValidationError, match="requires the exact"):
        ContactConfiguration(
            inclined,
            cw,
            method="penalty",
            penalty=NormalPenaltyParameters(1e9, "quadratic", 1e-4),
            friction=FrictionLaw.coulomb(0.6),
        )
    with pytest.raises(InterfaceValidationError, match="tangential"):
        ContactConfiguration(GroundMotion(velocity=(0.0, 0.1)), cw)
    with pytest.raises(InterfaceValidationError, match="unknown contact method"):
        ContactConfiguration(GroundMotion.stationary(), cw, method="mortar")


# ============================================================ mass accounting


def test_mass_properties_match_closed_form_two_region_linear_width():
    m, Gc, I = sm.analytic_mass()
    mp = shoe_mass_properties(sm.definition())
    assert math.isclose(mp.mass, m, rel_tol=1e-13)
    assert np.allclose(mp.center_of_mass, Gc, rtol=1e-13, atol=0)
    assert math.isclose(mp.inertia, I, rel_tol=1e-11)
    m1, _, _ = sm.analytic_mass(rho=(sm.RHO[0], 0.0 + 1e-300))
    assert math.isclose(mp.foam_region_masses[1], m1, rel_tol=1e-12)
    assert math.isclose(
        sum(mp.foam_region_masses.values()), mp.foam_mass, rel_tol=1e-15
    )
    assert mp.plate_mass == 0.0
    assert math.isclose(mp.total_with(1.0), 1.0 + m, rel_tol=1e-15)
    with pytest.raises(InterfaceValidationError):
        mp.total_with(-1.0)


def test_plate_mass_is_counted_once_and_never_width_weighted():
    mu, j = 0.09, 2e-7  # [kg/m], [kg m]
    line = np.array([[0.02, 0.012], [0.15, 0.012], [0.26, 0.018]])
    plate = PlateDefinition(PlateSection(EA=1e6, EI=0.1, mu=mu, j=j), line, 1e-3)
    d0 = sm.definition()
    d1 = dataclasses.replace(d0, plate=plate)
    a, b = shoe_mass_properties(d0), shoe_mass_properties(d1)
    S = plate.arc_length[-1]
    assert math.isclose(b.plate_mass, mu * S, rel_tol=1e-14)
    assert math.isclose(b.mass, a.mass + mu * S, rel_tol=1e-14)
    assert b.foam_mass == a.foam_mass
    # Same plate with a different midsole width: plate mass unchanged.
    d2 = dataclasses.replace(d1, width=ConstantWidth(0.2, (0.0, sm.L_SHOE)))
    assert shoe_mass_properties(d2).plate_mass == b.plate_mass
    # COM of the composite from the parts (plate segments are uniform).
    seg = np.diff(line, axis=0)
    ls = np.linalg.norm(seg, axis=1)
    cp = np.sum((line[:-1] + 0.5 * seg) * ls[:, None], axis=0) / S
    c = (a.mass * np.array(a.center_of_mass) + mu * S * cp) / b.mass
    assert np.allclose(b.center_of_mass, c, rtol=1e-13)


# =================================================================== wrenches


def test_uniform_and_linear_traction_resultants_are_exact():
    # Flat boundary from x = 0.02 to 0.22 on y = -0.001, nominal pressure p, width b.
    Xs = np.linspace(0.02, 0.22, 6)
    X = np.c_[Xs, np.zeros_like(Xs)]
    x = X + [0.0, -0.001]
    p = 2.0e4
    w = traction_wrench(X, x, np.tile([0.0, p], (6, 1)), 0.08)
    ell = 0.2
    assert np.allclose(w.force, (0.0, p * 0.08 * ell), rtol=1e-14, atol=1e-12)
    assert math.isclose(w.moment, p * 0.08 * ell * 0.12, rel_tol=1e-13)
    # Linear pressure p(X) = p0 + p1 X with linear width b(X): closed form by polynomials.
    P = np.polynomial.Polynomial
    pX, bX = P([1.0e4, 5.0e4]), P([0.07, 0.1])
    width = LinearWidth(0.0, 0.07, 1.0, 0.17)
    w = traction_wrench(X, x, np.c_[np.zeros(6), pX(Xs)], width, point=(0.1, 0.05))
    Fy = (pX * bX).integ()
    Mz = (pX * bX * P([-0.1, 1.0])).integ()
    assert math.isclose(w.force[1], Fy(0.22) - Fy(0.02), rel_tol=1e-13)
    # Moment about (0.1, 0.05) of vertical force at height y=-0.001: only x-arm matters.
    assert math.isclose(w.moment, Mz(0.22) - Mz(0.02), rel_tol=1e-13)


def test_consistent_nodal_loads_reproduce_traction_resultant_on_deformed_boundary():
    rng = np.random.default_rng(18)
    k = 9
    X = np.c_[np.linspace(0.0, 0.28, k), 0.003 * np.sin(np.linspace(0, 3, k))]
    x = X + 0.002 * rng.standard_normal((k, 2))  # deformed, non-straight boundary
    t = 1e4 * rng.standard_normal((k, 2))  # arbitrary vector traction
    b = 0.08
    # P1 consistent nodal forces f_a = int N_a t b dS_0 (exact for linear t).
    f = np.zeros((k, 2))
    for a in range(k - 1):
        L = np.linalg.norm(X[a + 1] - X[a])
        f[a] += b * L * (2 * t[a] + t[a + 1]) / 6
        f[a + 1] += b * L * (t[a] + 2 * t[a + 1]) / 6
    P = (0.13, 0.4)
    wt = traction_wrench(X, x, t, b, point=P)
    wn = nodal_wrench(x, f, point=P)
    assert np.allclose(wt.force, wn.force, rtol=1e-13, atol=1e-9)
    # The nodal moment sum_a x_a x f_a is not the exact traction moment (the
    # integrand x x t is quadratic), so check the traction moment against the
    # closed-form element integral int_0^1 r(s) x t(s) ds instead.
    M = 0.0
    for a in range(k - 1):
        L = np.linalg.norm(X[a + 1] - X[a])
        r0, r1 = x[a] - P, x[a + 1] - P
        c = lambda u, v: u[0] * v[1] - u[1] * v[0]
        M += (
            b
            * L
            * (2 * c(r0, t[a]) + c(r0, t[a + 1]) + c(r1, t[a]) + 2 * c(r1, t[a + 1]))
            / 6
        )
    assert math.isclose(wt.moment, M, rel_tol=1e-12)


def test_moment_transfer_and_action_reaction():
    rng = np.random.default_rng(3)
    x, f = rng.standard_normal((7, 2)), rng.standard_normal((7, 2))
    w0 = nodal_wrench(x, f)
    Q = np.array([0.3, -0.2])
    assert math.isclose(w0.about(Q).moment, nodal_wrench(x, f, Q).moment, rel_tol=1e-13)
    assert math.isclose(w0.about(Q).about((0, 0)).moment, w0.moment, rel_tol=1e-13)
    r = -w0
    s = w0 + r
    assert np.allclose(s.force, 0.0) and abs(s.moment) < 1e-15
    assert isinstance(s, Wrench2D)


def test_center_of_pressure():
    w = nodal_wrench(
        np.array([[0.05, 0.0], [0.15, 0.0]]), np.array([[0.0, 100.0], [0.0, 300.0]])
    )
    assert np.allclose(center_of_pressure(w, (0.0, 0.0), (0.0, 1.0)), (0.125, 0.0))
    # Inclined line: a normal point force applied on the line has its COP there.
    plane = RigidPlane((0.1, 0.02), (-0.2, 1.0))
    n = np.asarray(plane.normal)
    c = np.asarray(plane.point) + 0.07 * np.asarray(plane.tangent)
    w = nodal_wrench(
        c[None], 50.0 * n[None] + 5.0 * np.asarray(plane.tangent)[None], (0.3, 0.3)
    )
    assert np.allclose(center_of_pressure(w, plane.point, plane.normal), c, atol=1e-14)
    # Unloaded or pulling: undefined.
    w = nodal_wrench(np.array([[0.1, 0.0]]), np.array([[0.0, -1.0]]))
    assert all(math.isnan(v) for v in center_of_pressure(w, (0, 0), (0, 1)))


# ====================================================== driver: rigid mock


def run_mock(defn=None, f=None, t=T_GRID, **kw):
    defn = defn or sm.definition()
    f = f or sm.analytic_motion()
    mass = sm.analytic_mass()
    backend_kw = {
        k: kw.pop(k) for k in ("fail_at_step", "tensile_at_step", "law") if k in kw
    }
    be = sm.RigidMockShoe(defn, f, mass, **backend_kw)
    mo = AttachmentMotion.from_mapping(sm.sample(f, t))
    return simulate(defn, mo, be, **kw), mass, f


def test_prescribed_rigid_motion_free_flight():
    res, (m, XG, IG), f = run_mock(moment_reference=(0.2, 0.1))
    assert res.status.completed and res.status.steps_completed == T_GRID.size - 1
    assert abs(res.mass_mismatch) < 1e-13
    # Attachment kinematics are reproduced exactly by the reported fields.
    defn = sm.definition()
    X = defn.mesh.nodes
    for i in (0, 37, 100):
        s = f(T_GRID[i])
        x, v, _ = rigid_point_kinematics(
            X, defn.attachment_origin, s["r"], s["phi"], s["v"], s["omega"]
        )
        assert np.max(np.abs(X + res.displacement[i] - x)) < 1e-15
        assert np.max(np.abs(res.velocity[i] - v)) < 1e-13
    assert np.max(res.attachment_constraint_residual) < 1e-15
    # No contact.
    assert np.all(res.ground_force == 0.0) and np.all(res.n_active_contact == 0)
    assert np.all(np.isnan(res.center_of_pressure)) and np.all(res.min_gap > 0)
    # Foot-on-shoe reaction equals m Delta v_G / dt - m g (independent of the mock's quadrature).
    vG = np.array(
        [
            rigid_point_kinematics(
                XG[None],
                defn.attachment_origin,
                f(t)["r"],
                f(t)["phi"],
                f(t)["v"],
                f(t)["omega"],
            )[1][0]
            for t in T_GRID
        ]
    )
    dt = np.diff(T_GRID)[:, None]
    F_expected = m * np.diff(vG, axis=0) / dt - m * G
    assert np.max(np.abs(res.attachment_force - F_expected)) < 1e-9 * np.max(
        np.abs(F_expected)
    )
    assert np.array_equal(res.shoe_on_foot_force, -res.attachment_force)
    # Angular: attachment moment about G = I_G Delta omega / dt.
    om = np.array([f(t)["omega"] for t in T_GRID])
    xG_mid = 0.5 * (res.center_of_mass[1:] + res.center_of_mass[:-1])
    MA_G = res.attachment_moment_origin - (
        xG_mid[:, 0] * res.attachment_force[:, 1]
        - xG_mid[:, 1] * res.attachment_force[:, 0]
    )
    M_exp = IG * np.diff(om) / dt[:, 0]
    # Step-average moments use mid-step arms: avg(x_G x F_A) - x_G,mid x avg(F_A)
    # = O(dt^2) (about dt^2/12 x_G_dot x F_A_dot), here ~2e-5 relative.
    assert np.max(np.abs(MA_G - M_exp)) < 1e-4 * np.max(np.abs(M_exp))
    # Momentum balances close; declared-point moment obeys the transfer rule.
    assert (
        np.max(
            np.linalg.norm(res.linear_momentum_residual, axis=1) / res.momentum_scale
        )
        < 1e-12
    )
    assert (
        np.max(np.abs(res.angular_momentum_residual) / res.angular_momentum_scale)
        < 1e-5
    )
    P = np.array([0.2, 0.1])
    F = res.attachment_force
    assert np.allclose(
        res.attachment_moment_reference,
        res.attachment_moment_origin - (P[0] * F[:, 1] - P[1] * F[:, 0]),
        rtol=1e-12,
        atol=1e-12,
    )
    # Interface power: nodal sum equals the rigid-body expression F.v_r + M_r omega.
    assert np.allclose(
        res.interface_power, res.interface_power_rigid, rtol=1e-10, atol=1e-10
    )
    # Energy: no stored energy or dissipation; the work balance closes to O(dt^2).
    assert np.all(res.stored_energy == 0.0) and np.all(res.viscous_dissipation == 0.0)
    scale = np.max(np.abs(res.attachment_work)) + np.max(np.abs(res.gravity_work))
    assert abs(res.algorithmic_dissipation[-1]) < 1e-4 * scale


def test_work_balance_converges_second_order():
    errs = []
    for n in (51, 101, 201):
        t = np.linspace(0.0, 0.02, n)
        res, _, _ = run_mock(t=t)
        errs.append(np.max(np.abs(res.algorithmic_dissipation)))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > 1.8), (errs, rates)


def test_failure_is_flagged_and_run_truncated():
    res, _, _ = run_mock(fail_at_step=7)
    st = res.status
    assert not st.completed and st.failed_step == 7 and st.steps_completed == 6
    assert "mock divergence" in st.message
    assert res.time.size == 7 and res.ground_force.shape == (6, 2)
    with pytest.raises(RuntimeError, match="did not converge"):
        run_mock(fail_at_step=3, raise_on_failure=True)


def test_tensile_ground_force_is_flagged_not_corrected():
    res, _, _ = run_mock(tensile_at_step=4)
    assert res.tensile_contact[3] and res.tensile_contact.sum() == 1
    assert res.min_normal_force[3] == -1.0


def test_backend_contract_violations_are_reported():
    class Bad(sm.RigidMockShoe):
        def step(self, t_start, attachment):
            r = super().step(t_start, attachment)
            return dataclasses.replace(r, ground_force=r.ground_force[:-1])

    defn = sm.definition()
    f = sm.analytic_motion()
    mo = AttachmentMotion.from_mapping(sm.sample(f, T_GRID))
    with pytest.raises(BackendContractError, match="ground_force"):
        simulate(defn, mo, Bad(defn, f, sm.analytic_mass()))

    class Neg(sm.RigidMockShoe):
        def step(self, t_start, attachment):
            return dataclasses.replace(
                super().step(t_start, attachment), viscous_dissipation=-1e-9
            )

    with pytest.raises(BackendContractError, match="negative"):
        simulate(defn, mo, Neg(defn, f, sm.analytic_mass()))


def test_inconsistent_motion_is_rejected_before_any_backend_call():
    class Spy(sm.RigidMockShoe):
        def initialize(self, *a):
            raise AssertionError("backend must not be called")

    defn = sm.definition()
    f = sm.analytic_motion()
    d = sm.sample(f, T_GRID)
    d["velocity"] = d["velocity"] * 1000.0
    with pytest.raises(InterfaceValidationError, match="inconsistent"):
        simulate(
            defn, AttachmentMotion.from_mapping(d), Spy(defn, f, sm.analytic_mass())
        )


def test_store_fields_false_and_reference_shape_validation():
    res, _, _ = run_mock(store_fields=False)
    assert res.displacement is None and res.velocity is None
    with pytest.raises(InterfaceValidationError, match="moment_reference"):
        run_mock(moment_reference=np.zeros((3, 2)))


# ================================== six-state COM reference (rigid foot + shoe)


M_FOOT, I_FOOT = 1.0, 4.0e-3  # [kg], [kg m^2] about the foot COM
C_FOOT = np.array([0.12, 0.08])  # foot COM in the shoe frame [m]


def six_state_reference(defn, ground: GroundMotion, law, t_end, z0):
    """Six-state COM model z = [x, y, v_x, v_y, phi, H] of the rigid foot+shoe body.

    Integrated with DOP853 independently of the interface code; augmented with
    the ground impulse so that per-step impulses are available. Returns the
    dense solution and the body constants.
    """
    m_s, XG_s, I_s = sm.analytic_mass()
    m = M_FOOT + m_s
    XG = (M_FOOT * C_FOOT + m_s * XG_s) / m
    I = (
        I_FOOT
        + M_FOOT * np.sum((C_FOOT - XG) ** 2)
        + I_s
        + m_s * np.sum((XG_s - XG) ** 2)
    )
    Xc = defn.mesh.nodes[defn.mesh.contact_nodes]
    n = np.asarray(ground.normal)

    def ground_wrench(t, z):
        xG, vG, phi, om = z[0:2], z[2:4], z[4], z[5] / I
        rel = (Xc - XG) @ sm.rot(phi).T
        x, v = xG + rel, vG + om * sm.perp(rel)
        gap = ground.gap(x, t)
        fn = law.force(gap, (v - np.asarray(ground.velocity)) @ n)
        f = fn[:, None] * n
        return f.sum(0), float(np.sum(sm.cross(rel, f)))

    def rhs(t, z):
        F, M = ground_wrench(t, z)
        return np.r_[z[2:4], F / m + G, z[5] / I, M, F]

    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        np.r_[z0, 0.0, 0.0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
        max_step=5e-5,
    )
    assert sol.success

    def frame_motion(t):
        z = sol.sol(t)
        dz = rhs(t, z)
        phi, om, al = z[4], z[5] / I, dz[5] / I
        rel = (np.asarray(defn.attachment_origin) - XG) @ sm.rot(phi).T
        return {
            "r": z[0:2] + rel,
            "phi": phi,
            "v": z[2:4] + om * sm.perp(rel),
            "omega": om,
            "a": dz[2:4] + al * sm.perp(rel) - om**2 * rel,
            "alpha": al,
        }

    return sol, frame_motion, {"m": m, "XG": XG, "I": I}


@pytest.mark.parametrize("belt_speed", [0.0, 3.0], ids=["overground", "treadmill"])
def test_mock_rigid_shoe_agrees_with_six_state_com_model(belt_speed):
    ground = GroundMotion.treadmill(belt_speed, RigidPlane((0.0, 0.0), (0.0, 1.0)))
    defn = sm.definition(ground=ground)
    law = sm.HuntCrossleyMock()
    t = np.linspace(0.0, 0.05, 1001)  # dt = 5e-5 s resolves the ~4 ms contact transient
    # Heel-first landing: 2 mm clearance, 0.15 rad toe up, falling and pitching forward.
    m_s, XG_s, _ = sm.analytic_mass()
    XG = (M_FOOT * C_FOOT + m_s * XG_s) / (M_FOOT + m_s)
    phi0 = 0.15
    heel = (np.array([0.0, 0.0]) - XG) @ sm.rot(phi0).T
    z0 = np.r_[0.1, 0.002 - heel[1], 1.0, -1.0, phi0, 0.0]
    sol, fm, body = six_state_reference(defn, ground, law, t[-1], z0)
    z0[5] = -5.0 * body["I"]
    sol, fm, body = six_state_reference(defn, ground, law, t[-1], z0)

    P_com = np.array([sol.sol(ti)[0:2] for ti in t])  # whole-system COM, declared point
    be = sm.RigidMockShoe(defn, fm, sm.analytic_mass(), law=law, n_quad=10)
    # Accelerations are optional and omitted here: contact onset puts a kink in
    # the acceleration, so the trapezoidal v/a consistency residual is only
    # O(dt^2 x jerk jump) and would (correctly) fail the default data check.
    mo = AttachmentMotion.from_mapping(sm.sample(fm, t, accelerations=False))
    res = simulate(defn, mo, be, moment_reference=P_com)
    assert res.status.completed
    assert (
        res.n_active_contact.max() > 0 and res.n_active_contact[0] == 0
    )  # contact occurs

    Z = np.array([sol.sol(ti) for ti in t])
    dt = np.diff(t)
    # (1) Ground impulse per step equals the six-state model's impulse. The
    # tolerance is set by the mock's Gauss quadrature on the steps where a node
    # touches down (kinked integrand); elsewhere the agreement is ~1e-10.
    J_ref = np.diff(Z[:, 6:8], axis=0)
    tol = 1e-4 * np.max(np.abs(J_ref))
    assert np.max(np.abs(res.ground_impulse - J_ref)) < tol
    # (2) Mass accounting: shoe mass counted once (foot mass excludes the shoe).
    m_tot = res.mass.total_with(M_FOOT)
    assert math.isclose(m_tot, body["m"], rel_tol=1e-13)
    lin = lambda mm: (
        m_tot * np.diff(Z[:, 2:4], axis=0) - dt[:, None] * (res.ground_force + mm * G)
    )
    assert np.max(np.abs(lin(m_tot))) < tol
    # Counting the shoe twice (foot segment mass including the shoe) breaks the
    # whole-system balance by m_shoe g dt per step, accumulating over the run.
    drift_ok = np.linalg.norm(lin(m_tot).sum(0))
    drift_double = np.linalg.norm(lin(m_tot + res.mass.mass).sum(0))
    assert drift_double > 100 * drift_ok
    assert math.isclose(drift_double, res.mass.mass * 9.80665 * t[-1], rel_tol=1e-3)
    # (3) Action–reaction at the attachment: shoe-on-foot reaction drives the foot.
    vf = np.array(
        [
            fm(ti)["v"]
            + fm(ti)["omega"]
            * sm.perp((C_FOOT - defn.attachment_origin) @ sm.rot(fm(ti)["phi"]).T)
            for ti in t
        ]
    )
    foot = M_FOOT * np.diff(vf, axis=0) - dt[:, None] * (
        res.shoe_on_foot_force + M_FOOT * G
    )
    assert np.max(np.abs(foot)) < tol
    # (4) Whole-system angular momentum about the COM (declared point) from the ground moment.
    dH = np.diff(Z[:, 5])
    err = dH - dt * res.ground_moment_reference
    assert np.max(np.abs(err)) < 5e-4 * np.max(np.abs(dH)), np.max(
        np.abs(err)
    ) / np.max(np.abs(dH))
    # (5) Shoe-only balances, energy and contact bookkeeping.
    active_any = (res.n_active_contact > 0) | np.r_[
        False, res.n_active_contact[:-1] > 0
    ]
    r_p = np.linalg.norm(res.linear_momentum_residual, axis=1)
    assert np.max(r_p[~active_any]) < 1e-12 * np.max(
        res.momentum_scale
    )  # free flight: round-off
    assert np.max(r_p) < 1e-4 * np.max(
        res.momentum_scale
    )  # onset-step quadrature of the mock
    assert (
        np.all(np.diff(res.contact_dissipation) >= 0.0)
        and res.contact_dissipation[-1] > 0.0
    )
    assert np.all(~res.tensile_contact) and np.allclose(res.ground_force[:, 0], 0.0)
    assert np.allclose(
        res.ground_drive_work, 0.0
    )  # frictionless: no work exchanged with the belt
    assert np.allclose(
        res.interface_power, res.interface_power_rigid, rtol=1e-9, atol=1e-9
    )
    loss = res.unattributed_contact_loss[-1]
    assert abs(loss) < 1e-4 * res.contact_dissipation[-1], (
        loss
    )  # contact work = -(dE_c + D_c) up to quadrature
    active = res.n_active_contact > 0
    assert np.all(np.isfinite(res.center_of_pressure[active]))
    span = res.contact_span[active]
    assert np.all((span[:, 0] >= 0.0) & (span[:, 1] <= sm.L_SHOE))


def test_belt_motion_does_not_change_the_frictionless_ground_response():
    out = []
    for V in (0.0, 4.0):
        ground = GroundMotion.treadmill(V)
        defn = sm.definition(ground=ground)
        f = sm.analytic_motion(
            r0=(0.1, 0.012), v0=(0.0, 0.0), amp=(0.0, 0.004), om=(1.0, 200.0), B=0.0
        )
        be = sm.RigidMockShoe(defn, f, sm.analytic_mass())
        out.append(
            simulate(defn, AttachmentMotion.from_mapping(sm.sample(f, T_GRID)), be)
        )
    assert out[0].n_active_contact.max() > 0
    assert np.array_equal(out[0].ground_force, out[1].ground_force)
    assert np.array_equal(out[0].ground_moment_origin, out[1].ground_moment_origin)


def test_step_result_has_no_field_for_measured_input():
    # The backend's step input is only prescribed kinematics.
    from running_contact_validation.dynamics.shoe_component import PrescribedAttachment

    names = [f.name for f in dataclasses.fields(PrescribedAttachment)]
    assert not any(tok in n for n in names for tok in ("force", "grf", "cop", "moment"))
    assert "ground_force" in [
        f.name for f in dataclasses.fields(ShoeStepResult)
    ]  # output only
