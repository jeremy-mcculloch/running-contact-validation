"""FE-03 benchmarks: UFL state-free Green-Lagrange strain-rate viscosity (Section 25.2).

Independent references:

* the NumPy implementation (:mod:`running_contact_validation.fe.viscosity`)
  for pointwise stress, dissipation and tangents;
* UFL automatic differentiation (``ufl.derivative``) and central finite
  differences of the assembled residual for the explicit Jacobians;
* closed-form cycle integrals of the dissipation (homogeneous cyclic
  compression and simple shear) and the exact power identity
  ``R_visc(u, u_dot; u_dot) = int b D dA``;
* a homogeneous quasi-static Kelvin-Voigt creep ODE integrated by SciPy at
  tight tolerance.

The backward-Euler update used in the creep benchmark is a VERIFICATION
DEVICE for the velocity-dependent Jacobian and time-step consistency only; it
does not select the production time integrator (FE-08, unresolved).

All coefficients are SYNTHETIC, ILLUSTRATIVE values; they are not identified
foam properties. Units: m, s, Pa, Pa*s, J, W.
"""

import math
import time

import numpy as np
import pytest
import ufl
from dolfinx import fem, la, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from scipy.integrate import solve_ivp

from running_contact_validation.fe import foam_ufl as fu
from running_contact_validation.fe import hyperfoam as nph
from running_contact_validation.fe import hyperfoam_ufl as hf
from running_contact_validation.fe import viscosity as nvis
from running_contact_validation.fe import viscosity_ufl as vu
from running_contact_validation.fe.hyperfoam import FoamMaterialMap, HyperfoamParameters
from running_contact_validation.fe.variable_width import WidthField, assemble_total
from running_contact_validation.fe.viscosity import (
    FoamViscosityMap,
    ViscosityParameters,
)
from running_contact_validation.fe.width import ConstantWidth, LinearWidth

L, H = 0.28, 0.03  # m, shoe-like reference section
B0 = 0.09  # m, constant synthetic width
B_LIN = (0.07, 0.11)  # m, linear synthetic width heel -> toe
QDEG = 4
ETA = ViscosityParameters(eta=2.5e3)  # Pa*s, synthetic
ELASTIC = HyperfoamParameters(mu=0.8e6, alpha=8.0, beta=0.15)  # synthetic
CELL_TYPES = [mesh.CellType.triangle, mesh.CellType.quadrilateral]
SERIAL = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="matrix-vector FD checks written for serial runs"
)


def embed(H2):
    F = np.eye(3)
    F[:2, :2] += np.asarray(H2, float)
    return F


def embed_rate(G2):
    F = np.zeros((3, 3))
    F[:2, :2] = np.asarray(G2, float)
    return F


def rot2(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def rot2_dot(theta, omega):
    c, s = math.cos(theta), math.sin(theta)
    return omega * np.array([[-s, -c], [c, -s]])


STATES = {
    "compress": (np.diag([-0.6, 0.05]), np.diag([-3.0, 0.4])),
    "shear": (np.array([[0.0, 0.8], [0.0, 0.0]]), np.array([[0.0, 5.0], [0.0, 0.0]])),
    "compress_shear": (
        np.array([[-0.1, 0.5], [0.05, -0.6]]),
        np.array([[0.7, -2.0], [1.1, -4.0]]),
    ),
}


def make_domain(cell_type, n=(8, 3)):
    return mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([L, H])],
        list(n),
        cell_type=cell_type,
    )


def affine(V, G):
    """Function with u(X) = G X (exact in any Lagrange space)."""
    f = fem.Function(V)
    G = np.asarray(G, float)
    f.interpolate(lambda x: G @ x[:2])
    return f


def nonhomogeneous(V, scale=1.0):
    f = fem.Function(V)
    f.interpolate(
        lambda x: (
            scale
            * np.vstack(
                [
                    -0.15 * x[0] + 2.0 * x[1] ** 2 + 0.3 * x[1],
                    -6.0 * x[1] ** 2 * (1 + x[0]) + 0.05 * x[0],
                ]
            )
        )
    )
    return f


def velocity_field(V, scale=1.0):
    f = fem.Function(V)
    f.interpolate(
        lambda x: (
            scale
            * np.vstack(
                [
                    3.0 * x[0] * x[1] - 1.5 * x[1] + 0.4 * x[0],
                    -20.0 * x[1] ** 2 + 0.7 * x[0] ** 2 - 2.0 * x[1],
                ]
            )
        )
    )
    return f


def n_owned(V):
    return V.dofmap.index_map.size_local * V.dofmap.index_map_bs


def assemble_vec(form, V):
    b = fem.assemble_vector(fem.form(form) if isinstance(form, ufl.Form) else form)
    b.scatter_reverse(la.InsertMode.add)
    return b.array[: n_owned(V)].copy()


def assemble_mat(form):
    A = fem.assemble_matrix(fem.form(form))
    A.scatter_reverse()
    return A.to_scipy().tocsr()


def _trapz(y, x):
    y, x = np.asarray(y), np.asarray(x)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def set_owned(f, arr):
    f.x.array[: arr.size] = arr
    f.x.scatter_forward()


# --------------------------------------------- pointwise UFL vs NumPy


class ConstantState:
    """Evaluate UFL viscous expressions of constant 3x3 F, F_dot at one point."""

    def __init__(self, params):
        self.domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
        self.F = fem.Constant(self.domain, np.eye(3))
        self.Fd = fem.Constant(self.domain, np.zeros((3, 3)))
        self.dF = fem.Constant(self.domain, np.zeros((3, 3)))
        exprs = {
            "S": vu.second_piola_kirchhoff_stress(self.F, self.Fd, params),
            "P": vu.first_piola_kirchhoff_stress(self.F, self.Fd, params),
            "D": vu.dissipation_density(self.F, self.Fd, params),
            "dP_F": vu.stress_increment_deformation(self.F, self.Fd, self.dF, params),
            "dP_Fd": vu.stress_increment_rate(self.F, self.dF, params),
            "P_tot": fu.first_piola_kirchhoff_stress(self.F, self.Fd, ELASTIC, params),
        }
        pt = np.array([[1.0 / 3.0, 1.0 / 3.0]])
        self.shapes = {k: ufl.shape(e) for k, e in exprs.items()}
        self.exprs = {k: fem.Expression(e, pt) for k, e in exprs.items()}

    def __call__(self, name, F, Fd, dF=None):
        self.F.value[:] = F
        self.Fd.value[:] = Fd
        self.dF.value[:] = np.zeros((3, 3)) if dF is None else dF
        val = self.exprs[name].eval(self.domain, np.array([0], dtype=np.int32))
        return val.reshape(self.shapes[name] or ())


@pytest.fixture(scope="module")
def pointwise():
    return ConstantState(ETA)


@pytest.mark.parametrize("state", list(STATES))
def test_ufl_pointwise_matches_numpy(pointwise, state):
    H2, G2 = STATES[state]
    F, Fd = embed(H2), embed_rate(G2)
    scale = np.abs(nvis.first_piola_kirchhoff_stress(F, Fd, ETA)).max()
    np.testing.assert_allclose(
        pointwise("S", F, Fd),
        nvis.second_piola_kirchhoff_stress(F, Fd, ETA),
        atol=1e-12 * scale,
    )
    np.testing.assert_allclose(
        pointwise("P", F, Fd),
        nvis.first_piola_kirchhoff_stress(F, Fd, ETA),
        atol=1e-12 * scale,
    )
    assert float(pointwise("D", F, Fd)) == pytest.approx(
        nvis.dissipation_density(F, Fd, ETA), rel=1e-12
    )
    # total stress in one measure: P = dW/dF + F S_visc
    P_tot = nph.first_piola_kirchhoff_stress(F, ELASTIC) + (
        nvis.first_piola_kirchhoff_stress(F, Fd, ETA)
    )
    np.testing.assert_allclose(
        pointwise("P_tot", F, Fd), P_tot, rtol=1e-10, atol=1e-10 * ELASTIC.mu
    )
    rng = np.random.default_rng(5)
    for _ in range(3):
        dF = embed_rate(rng.standard_normal((2, 2)))
        np.testing.assert_allclose(
            pointwise("dP_F", F, Fd, dF),
            nvis.stress_increment_deformation(F, Fd, dF, ETA),
            atol=1e-12 * scale,
        )
        np.testing.assert_allclose(
            pointwise("dP_Fd", F, Fd, dF),
            nvis.stress_increment_rate(F, Fd, dF, ETA),
            atol=1e-12 * ETA.eta * 10,
        )


@pytest.mark.parametrize("state", list(STATES))
def test_ufl_pointwise_superposed_rotation(pointwise, state):
    H2, G2 = STATES[state]
    F, Fd = embed(H2), embed_rate(G2)
    P = pointwise("P", F, Fd)
    D = float(pointwise("D", F, Fd))
    for theta, omega in [(0.4, 7.0), (2.8, -60.0)]:
        Q, Qd = np.eye(3), np.zeros((3, 3))
        Q[:2, :2], Qd[:2, :2] = rot2(theta), rot2_dot(theta, omega)
        Pp = pointwise("P", Q @ F, Qd @ F + Q @ Fd)
        np.testing.assert_allclose(Pp, Q @ P, atol=1e-11 * np.abs(P).max())
        assert float(pointwise("D", Q @ F, Qd @ F + Q @ Fd)) == pytest.approx(
            D, rel=1e-11
        )


def test_rejects_non_3x3():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1)
    c = fem.Constant(domain, np.eye(2))
    with pytest.raises(ValueError, match="3x3"):
        vu.first_piola_kirchhoff_stress(c, c, ETA)


# --------------------------------------------------- assembled FE forms


def setup_fields(cell_type, degree=2, width_profile=None, n=(6, 2)):
    domain = make_domain(cell_type, n)
    profile = width_profile or LinearWidth(0.0, B_LIN[0], L, B_LIN[1])
    width = WidthField(domain, profile, QDEG)
    V = fem.functionspace(domain, ("Lagrange", degree, (2,)))
    return domain, width, V


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_zero_eta_recovers_elastic_residual_and_tangent(cell_type):
    _domain, width, V = setup_fields(cell_type)
    u, ud = nonhomogeneous(V), velocity_field(V, 10.0)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    mats = FoamMaterialMap({0: ELASTIC})
    zero = FoamViscosityMap({0: ViscosityParameters(0.0)})
    R_el = assemble_vec(hf.internal_virtual_work(u, v, mats, width), V)
    R_tot = assemble_vec(fu.internal_virtual_work(u, ud, v, mats, zero, width), V)
    np.testing.assert_allclose(R_tot, R_el, rtol=0, atol=1e-14 * np.abs(R_el).max())
    R_v = assemble_vec(vu.viscous_virtual_work(u, ud, v, zero, width), V)
    assert np.all(R_v == 0.0)
    K_el = assemble_mat(hf.tangent_form(u, du, v, mats, width))
    K_tot = assemble_mat(
        fu.tangent_form(u, ud, du, v, mats, zero, width, rate_factor=1e3)
    )
    assert abs(K_tot - K_el).max() <= 1e-14 * abs(K_el).max()
    assert assemble_total(vu.dissipation_rate(u, ud, zero, width)) == 0.0


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_zero_velocity_gives_zero_viscous_residual(cell_type):
    _domain, width, V = setup_fields(cell_type)
    u, ud = nonhomogeneous(V), fem.Function(V)
    v = ufl.TestFunction(V)
    visc = FoamViscosityMap({0: ETA})
    assert np.all(assemble_vec(vu.viscous_virtual_work(u, ud, v, visc, width), V) == 0)
    assert assemble_total(vu.dissipation_rate(u, ud, visc, width)) == 0.0


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("theta, omega", [(0.3, 5.0), (2.0, -80.0)])
def test_rigid_rotation_gives_no_viscous_force_or_dissipation(cell_type, theta, omega):
    """u = (Q - I) X, u_dot = Q_dot X: E_dot = 0 everywhere."""
    _domain, width, V = setup_fields(cell_type, degree=1)
    Q, Qd = rot2(theta), rot2_dot(theta, omega)
    u, ud = affine(V, Q - np.eye(2)), affine(V, Qd)
    v = ufl.TestFunction(V)
    visc = FoamViscosityMap({0: ETA})
    R = assemble_vec(vu.viscous_virtual_work(u, ud, v, visc, width), V)
    # scale: a non-rigid velocity of the same magnitude
    ud_ref = affine(V, abs(omega) * np.eye(2))
    R_ref = assemble_vec(vu.viscous_virtual_work(u, ud_ref, v, visc, width), V)
    assert np.abs(R).max() < 1e-12 * np.abs(R_ref).max()
    D = assemble_total(vu.dissipation_rate(u, ud, visc, width))
    D_ref = assemble_total(vu.dissipation_rate(u, ud_ref, visc, width))
    assert abs(D) < 1e-22 * D_ref and D_ref > 0


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_superposed_rotation_on_nonhomogeneous_field(cell_type):
    """x' = Q(t) x: R' (nodal) = Q R and the dissipation rate is unchanged."""
    _domain, width, V = setup_fields(cell_type)
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("nodal rotation of ghosted arrays written for serial runs")
    u, ud = nonhomogeneous(V), velocity_field(V, 10.0)
    v = ufl.TestFunction(V)
    visc = FoamViscosityMap({0: ETA})
    R = assemble_vec(vu.viscous_virtual_work(u, ud, v, visc, width), V)
    D = assemble_total(vu.dissipation_rate(u, ud, visc, width))
    X = V.tabulate_dof_coordinates()[:, :2]
    un, vn = u.x.array.reshape(-1, 2), ud.x.array.reshape(-1, 2)
    for theta, omega in [(0.5, 9.0), (2.9, -50.0)]:
        Q, Qd = rot2(theta), rot2_dot(theta, omega)
        up, udp = fem.Function(V), fem.Function(V)
        up.x.array[:] = ((X + un) @ Q.T - X).reshape(-1)
        udp.x.array[:] = ((X + un) @ Qd.T + vn @ Q.T).reshape(-1)
        Rp = assemble_vec(vu.viscous_virtual_work(up, udp, v, visc, width), V)
        np.testing.assert_allclose(
            Rp.reshape(-1, 2), R.reshape(-1, 2) @ Q.T, atol=1e-11 * np.abs(R).max()
        )
        Dp = assemble_total(vu.dissipation_rate(up, udp, visc, width))
        assert Dp == pytest.approx(D, rel=1e-11)


# ------------------------------------------- width weighting exactly once


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("state", list(STATES))
def test_homogeneous_dissipation_width_weighted_once(cell_type, state):
    """Affine u, u_dot: int b D dA = D(F, F_dot) * H L (b0 + b1)/2 exactly."""
    H2, G2 = STATES[state]
    _domain, width, V = setup_fields(cell_type, degree=1)
    u, ud = affine(V, H2), affine(V, G2)
    visc = FoamViscosityMap({0: ETA})
    total = assemble_total(vu.dissipation_rate(u, ud, visc, width))
    area_b = H * L * sum(B_LIN) / 2
    D = nvis.dissipation_density(embed(H2), embed_rate(G2), ETA)
    assert total == pytest.approx(D * area_b, rel=1e-12)
    # applying b twice would scale the result by ~mean width (0.09 m)
    assert abs(total / (D * H * L) - sum(B_LIN) / 2) < 1e-12


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_power_identity_nonhomogeneous(cell_type):
    """R_visc(u, u_dot; v = u_dot) = int b D dA (power conjugacy, width once)."""
    _domain, width, V = setup_fields(cell_type)
    u, ud = nonhomogeneous(V), velocity_field(V, 10.0)
    visc = FoamViscosityMap({0: ETA})
    power = assemble_total(vu.viscous_virtual_work(u, ud, ud, visc, width))
    D = assemble_total(vu.dissipation_rate(u, ud, visc, width))
    assert D > 0
    assert power == pytest.approx(D, rel=1e-12)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_homogeneous_viscous_reaction_constant_width(cell_type):
    """Affine u, u_dot, constant b: reaction on X = L is P_visc,11 H B0."""
    H2, G2 = STATES["compress_shear"]
    domain, width, V = setup_fields(
        cell_type, degree=1, width_profile=ConstantWidth(B0, X_range=(0.0, L))
    )
    u, ud = affine(V, H2), affine(V, G2)
    v = ufl.TestFunction(V)
    visc = FoamViscosityMap({0: ETA})
    R = vu.viscous_virtual_work(u, ud, v, visc, width)
    facets = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], L))
    for comp in (0, 1):
        dofs = fem.locate_dofs_topological(V.sub(comp), 1, facets)
        vr = fem.Function(V)
        fem.dirichletbc(1.0, dofs, V.sub(comp)).set(vr.x.array)
        reaction = assemble_total(ufl.replace(R, {v: vr}))
        P = nvis.first_piola_kirchhoff_stress(embed(H2), embed_rate(G2), ETA)
        assert reaction == pytest.approx(P[comp, 0] * H * B0, rel=1e-11)


# ---------------------------------------- Jacobians vs independent differentiation


@SERIAL
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_viscous_jacobians_match_ad_and_fd(cell_type):
    _domain, width, V = setup_fields(cell_type)
    u, ud = nonhomogeneous(V), velocity_field(V, 10.0)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    visc = FoamViscosityMap({0: ETA})
    R = vu.viscous_virtual_work(u, ud, v, visc, width)
    R_c = fem.form(R)
    K_u = assemble_mat(vu.deformation_tangent_form(u, ud, du, v, visc, width))
    K_v = assemble_mat(vu.rate_tangent_form(u, du, v, visc, width))
    # independent differentiation 1: UFL automatic differentiation
    K_u_ad = assemble_mat(ufl.derivative(R, u, du))
    K_v_ad = assemble_mat(ufl.derivative(R, ud, du))
    assert abs(K_u - K_u_ad).max() <= 1e-11 * abs(K_u).max()
    assert abs(K_v - K_v_ad).max() <= 1e-11 * abs(K_v).max()
    # K_v symmetric positive semidefinite
    Kd = K_v.toarray()
    assert np.abs(Kd - Kd.T).max() <= 1e-12 * np.abs(Kd).max()
    assert np.linalg.eigvalsh(0.5 * (Kd + Kd.T)).min() > -1e-10 * np.abs(Kd).max()
    # independent differentiation 2: central FD of the assembled residual
    n = n_owned(V)
    rng = np.random.default_rng(17)
    w = rng.standard_normal(n)
    u0, ud0 = u.x.array[:n].copy(), ud.x.array[:n].copy()
    for f, f0, K, h in ((u, u0, K_u, 1e-7), (ud, ud0, K_v, 1e-3)):
        vals = []
        for sgn in (+1, -1):
            set_owned(f, f0 + sgn * h * w)
            vals.append(assemble_vec(R_c, V))
        set_owned(f, f0)
        fd = (vals[0] - vals[1]) / (2 * h)
        np.testing.assert_allclose(K[:n, :n] @ w, fd, atol=1e-6 * np.abs(fd).max())
    # combined tangent with a scheme factor c = d u_dot/du
    c = 400.0
    K_c = assemble_mat(vu.tangent_form(u, ud, du, v, visc, width, rate_factor=c))
    assert abs(K_c - (K_u + c * K_v)).max() <= 1e-12 * abs(K_c).max()
    h = 1e-7
    vals = []
    for sgn in (+1, -1):
        set_owned(u, u0 + sgn * h * w)
        set_owned(ud, ud0 + sgn * c * h * w)
        vals.append(assemble_vec(R_c, V))
    set_owned(u, u0)
    set_owned(ud, ud0)
    fd = (vals[0] - vals[1]) / (2 * h)
    np.testing.assert_allclose(K_c[:n, :n] @ w, fd, atol=1e-6 * np.abs(fd).max())


@SERIAL
@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_total_foam_jacobian_matches_fd(cell_type):
    _domain, width, V = setup_fields(cell_type)
    u, ud = nonhomogeneous(V), velocity_field(V, 10.0)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    mats = FoamMaterialMap({0: ELASTIC})
    visc = FoamViscosityMap({0: ETA})
    c = 250.0
    R_c = fem.form(fu.internal_virtual_work(u, ud, v, mats, visc, width))
    K = assemble_mat(fu.tangent_form(u, ud, du, v, mats, visc, width, rate_factor=c))
    n = n_owned(V)
    w = np.random.default_rng(23).standard_normal(n) * 1e-3
    u0, ud0 = u.x.array[:n].copy(), ud.x.array[:n].copy()
    h = 1e-4
    vals = []
    for sgn in (+1, -1):
        set_owned(u, u0 + sgn * h * w)
        set_owned(ud, ud0 + sgn * c * h * w)
        vals.append(assemble_vec(R_c, V))
    set_owned(u, u0)
    set_owned(ud, ud0)
    fd = (vals[0] - vals[1]) / (2 * h)
    np.testing.assert_allclose(K[:n, :n] @ w, fd, atol=1e-6 * np.abs(fd).max())


# ------------------------------------------- cyclic compression and shear


def _cycle_gradients(kind, amp, omega, t):
    if kind == "compression":
        lam = 1 - amp * (1 - math.cos(omega * t)) / 2
        lamd = -amp * omega * math.sin(omega * t) / 2
        return np.diag([0.0, lam - 1]), np.diag([0.0, lamd])
    g, gd = amp * math.sin(omega * t), amp * omega * math.cos(omega * t)
    return np.array([[0.0, g], [0.0, 0.0]]), np.array([[0.0, gd], [0.0, 0.0]])


def _exact_cycle_dissipation(kind, amp, omega, eta):
    T = 2 * math.pi / omega
    if kind == "compression":
        c, d = 1 - amp / 2, amp / 2
        return 2 * eta * (amp * omega / 2) ** 2 * (c**2 * T / 2 + d**2 * T / 8)
    return 2 * eta * (amp**2 * omega**2 * T / 4 + amp**4 * omega**2 * T / 8)


@pytest.mark.parametrize("cell_type", CELL_TYPES)
@pytest.mark.parametrize("kind, amp", [("compression", 0.6), ("shear", 0.8)])
def test_cyclic_homogeneous_dissipation(cell_type, kind, amp):
    """Assembled dissipation rate over a cycle: nonnegative at every sample and
    its time integral equals the closed form times int b dA."""
    domain, width, V = setup_fields(cell_type, degree=1)
    visc = FoamViscosityMap({0: ETA})
    u, ud = fem.Function(V), fem.Function(V)
    D_form = fem.form(vu.dissipation_rate(u, ud, visc, width))
    omega = 2 * math.pi * 3.0
    T = 2 * math.pi / omega
    t = np.linspace(0.0, T, 201)
    rates = []
    for tk in t:
        H2, G2 = _cycle_gradients(kind, amp, omega, tk)
        u.interpolate(lambda x, H2=H2: H2 @ x[:2])
        ud.interpolate(lambda x, G2=G2: G2 @ x[:2])
        rates.append(domain.comm.allreduce(fem.assemble_scalar(D_form), op=MPI.SUM))
    rates = np.array(rates)
    assert np.all(rates >= 0)
    W = _trapz(rates, t)
    area_b = H * L * sum(B_LIN) / 2
    assert W == pytest.approx(
        _exact_cycle_dissipation(kind, amp, omega, ETA.eta) * area_b, rel=1e-10
    )


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_cyclic_nonhomogeneous_dissipation_nonnegative(cell_type):
    """u(X, t) = sin(wt) U(X) (compression + shear mix): D >= 0 everywhere in time."""
    domain, width, V = setup_fields(cell_type)
    visc = FoamViscosityMap({0: ETA})
    U = nonhomogeneous(V)
    u, ud = fem.Function(V), fem.Function(V)
    D_form = fem.form(vu.dissipation_rate(u, ud, visc, width))
    omega = 2 * math.pi * 3.0
    rates = []
    for tk in np.linspace(0.0, 2 * math.pi / omega, 41):
        u.x.array[:] = math.sin(omega * tk) * U.x.array
        ud.x.array[:] = omega * math.cos(omega * tk) * U.x.array
        rates.append(domain.comm.allreduce(fem.assemble_scalar(D_form), op=MPI.SUM))
        hf.check_admissible_deformation(u, QDEG)
    assert min(rates) >= 0 and max(rates) > 0


# ------------------------------------------------------------ multiple regions


def test_region_tagged_viscosity_two_materials():
    domain, width, V = setup_fields(mesh.CellType.quadrilateral, degree=1, n=(10, 4))
    tdim = domain.topology.dim
    n_local = domain.topology.index_map(tdim).size_local
    cells = np.arange(n_local, dtype=np.int32)
    mid = mesh.compute_midpoints(domain, tdim, cells)
    tags_v = np.where(mid[:, 0] < L / 2, 1, 7).astype(np.int32)
    tags = mesh.meshtags(domain, tdim, cells, tags_v)
    e1, e7 = ViscosityParameters(1.0e3), ViscosityParameters(6.0e3)
    visc = FoamViscosityMap({1: e1, 7: e7})
    H2, G2 = STATES["compress_shear"]
    u, ud = affine(V, H2), affine(V, G2)
    total = assemble_total(vu.dissipation_rate(u, ud, visc, width, tags))
    F, Fd = embed(H2), embed_rate(G2)
    b0, b1 = B_LIN
    bmid = 0.5 * (b0 + b1)
    int_b_left = H * (L / 2) * (b0 + bmid) / 2
    int_b_right = H * (L / 2) * (bmid + b1) / 2
    expected = nvis.dissipation_density(F, Fd, e1) * int_b_left + (
        nvis.dissipation_density(F, Fd, e7) * int_b_right
    )
    assert total == pytest.approx(expected, rel=1e-11)
    mats = FoamMaterialMap({1: ELASTIC, 7: ELASTIC})
    v = ufl.TestFunction(V)
    with pytest.raises(
        ValueError, match=r"viscosity parameters for tagged foam region\(s\) \[7\]"
    ):
        vu.dissipation_rate(u, ud, FoamViscosityMap({1: e1}), width, tags)
    with pytest.raises(ValueError, match="region ids differ"):
        fu.internal_virtual_work(
            u, ud, v, mats, FoamViscosityMap({1: e1, 3: e7}), width, tags
        )
    with pytest.raises(ValueError, match="cell_tags are required"):
        vu.dissipation_rate(u, ud, visc, width)


# ------------------------------- quasi-static creep: Jacobian + time-step study


def _creep_reference(t_end, traction, params, eta, t_eval):
    """Homogeneous plane-strain Kelvin-Voigt creep, nominal traction t on X = L,
    lateral face free: P11(l1, l2) + 2 eta l1^2 l1' = t,  P22 + 2 eta l2^2 l2' = 0."""

    def rhs(_t, y):
        P = nph.first_piola_kirchhoff_stress(np.diag([y[0], y[1], 1.0]), params)
        return [
            (traction - P[0, 0]) / (2 * eta * y[0] ** 2),
            -P[1, 1] / (2 * eta * y[1] ** 2),
        ]

    sol = solve_ivp(
        rhs,
        (0.0, max(t_end, t_eval[-1])),
        [1.0, 1.0],
        method="Radau",
        rtol=1e-12,
        atol=1e-14,
        t_eval=t_eval,
    )
    assert sol.success
    return sol.y


def _run_creep(cell_type, dt, t_end, traction, eta):
    domain = make_domain(cell_type, (6, 2))
    width = WidthField(domain, ConstantWidth(B0, X_range=(0.0, L)), QDEG)
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    u, u_n = fem.Function(V), fem.Function(V)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    mats = FoamMaterialMap({0: ELASTIC})
    visc = FoamViscosityMap({0: ViscosityParameters(eta)})
    dt_c = fem.Constant(domain, dt)
    u_dot = (u - u_n) / dt_c  # backward Euler: VERIFICATION DEVICE ONLY
    fdim = 1
    right_facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[0], L)
    )
    ft = mesh.meshtags(
        domain, fdim, right_facets, np.full(right_facets.size, 1, dtype=np.int32)
    )
    ds = ufl.Measure("ds", domain=domain, subdomain_data=ft)
    t_c = fem.Constant(domain, float(traction))
    R = fu.internal_virtual_work(u, u_dot, v, mats, visc, width) - t_c * B0 * v[0] * ds(
        1
    )
    J = fu.tangent_form(u, u_dot, du, v, mats, visc, width, rate_factor=1.0 / dt_c)

    def dofs(marker, comp):
        facets = mesh.locate_entities_boundary(domain, fdim, marker)
        return fem.locate_dofs_topological(V.sub(comp), fdim, facets)

    bcs = [
        fem.dirichletbc(0.0, dofs(lambda x: np.isclose(x[0], 0.0), 0), V.sub(0)),
        fem.dirichletbc(0.0, dofs(lambda x: np.isclose(x[1], 0.0), 1), V.sub(1)),
    ]
    problem = NonlinearProblem(
        R,
        u,
        bcs=bcs,
        J=J,
        petsc_options_prefix=f"fe03_creep_{cell_type.name}_{round(1e7 * dt)}_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "basic",
            "snes_rtol": 1e-12,
            "snes_atol": 1e-10,
            "snes_max_it": 25,
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
    )
    Pi = fem.form(hf.stored_energy(u, mats, width))
    D_form = fem.form(vu.dissipation_rate(u, u_dot, visc, width))
    x = V.tabulate_dof_coordinates()
    nloc = V.dofmap.index_map.size_local
    i_right = np.flatnonzero(np.isclose(x[:nloc, 0], L))
    i_top = np.flatnonzero(np.isclose(x[:nloc, 1], H))
    n_steps = round(t_end / dt)
    lams, its = [], []
    W_ext = W_diss = 0.0
    ux_L_old = 0.0
    for _ in range(n_steps):
        problem.solve()
        reason = problem.solver.getConvergedReason()
        assert reason > 0, f"SNES diverged (reason {reason})"
        its.append(problem.solver.getIterationNumber())
        hf.check_admissible_deformation(u, QDEG)
        uu = u.x.array.reshape(-1, 2)[:nloc]
        # homogeneous solution: u = diag(l1 - 1, l2 - 1) X at all nodes
        l1 = 1 + uu[i_right[0], 0] / L
        l2 = 1 + uu[i_top[0], 1] / H
        np.testing.assert_allclose(uu[:, 0], (l1 - 1) * x[:nloc, 0], atol=1e-10 * L)
        np.testing.assert_allclose(uu[:, 1], (l2 - 1) * x[:nloc, 1], atol=1e-10 * L)
        W_diss += dt * assemble_total(D_form)
        ux_L = (l1 - 1) * L
        W_ext += traction * B0 * H * (ux_L - ux_L_old)
        ux_L_old = ux_L
        lams.append((l1, l2))
        u_n.x.array[:] = u.x.array
    return np.array(lams), its, W_ext, assemble_total(Pi), W_diss


@pytest.mark.parametrize("cell_type", CELL_TYPES)
def test_quasistatic_creep_time_step_convergence(cell_type):
    """Kelvin-Voigt creep under a suddenly applied compressive nominal traction.

    Checks (i) Newton with the consistent velocity-dependent Jacobian converges
    in few iterations, (ii) the FE stretches converge to the ODE reference at
    first order in dt, (iii) the discrete energy balance
    W_ext = Pi + W_diss converges with dt, and (iv) the late-time state
    approaches the FE-02 elastic equilibrium (no residual viscous stress).
    """
    traction = -0.25 * ELASTIC.mu  # Pa, nominal, synthetic
    eta = ETA.eta
    tau = eta / ELASTIC.mu  # ~3 ms characteristic time
    t_end = 4 * tau
    errs, energy_err = [], []
    t0 = time.perf_counter()
    for n_steps in (10, 20, 40):
        dt = t_end / n_steps
        lams, its, W_ext, Pi, W_diss = _run_creep(cell_type, dt, t_end, traction, eta)
        t_eval = dt * np.arange(1, n_steps + 1)
        ref = _creep_reference(t_end, traction, ELASTIC, eta, t_eval)
        errs.append(np.abs(lams - ref.T).max())
        energy_err.append(abs(W_ext - Pi - W_diss) / abs(W_ext))
        assert W_diss > 0 and Pi > 0
        assert max(its) <= 10, its
        print(
            f"[FE-03 creep] {cell_type.name} P1 6x2 qdeg={QDEG} dt={dt:.3e}s "
            f"steps={n_steps} max Newton its={max(its)} max|lam-ref|={errs[-1]:.3e} "
            f"energy residual={energy_err[-1]:.3e} W_ext={W_ext:.4e}J "
            f"Pi={Pi:.4e}J W_diss={W_diss:.4e}J"
        )
    runtime = time.perf_counter() - t0
    print(f"[FE-03 creep] {cell_type.name} runtime {runtime:.2f}s")
    orders = [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
    assert min(orders) > 0.8, (errs, orders)
    assert errs[-1] < 5e-3
    assert energy_err[1] < energy_err[0] and energy_err[2] < energy_err[1]
    # long-time limit: the viscous stress vanishes and the state approaches the
    # elastic equilibrium P11 = t, P22 = 0 (FE-02 law alone)
    lams, *_ = _run_creep(cell_type, tau, 60 * tau, traction, eta)
    l1, l2 = lams[-1]
    P = nph.first_piola_kirchhoff_stress(np.diag([l1, l2, 1.0]), ELASTIC)
    assert P[0, 0] == pytest.approx(traction, rel=1e-6)
    assert abs(P[1, 1]) < 1e-6 * ELASTIC.mu
