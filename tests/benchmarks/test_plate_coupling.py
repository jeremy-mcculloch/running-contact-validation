"""FE-07 benchmarks: whole-plate beam and perfectly bonded beam-foam coupling (FEniCSx).

Benchmark-only comparison of candidate methods (no production selection,
spec Sections 16.3, 17.3, 25.4 FE-07, 25.6 item 3). Independent references:

* a continuum-layer reference in which the plate is meshed as a bonded
  orthotropic solid (fine P2, several elements through the thickness),
  whose whole-plate beam properties are exactly ``E1 b h``,
  ``E1 b h^3/12`` and ``kappa G13 b h``;
* the FE-02 hyperfoam tangent at ``F = I`` (for the linear foam form);
* superposed finite rigid rotation (objectivity of the nonlinear coupled
  hyperfoam / beam / tie problem);
* path-integrated dead-load work versus stored energy;
* direct width-weighted mass integrals.

All values are SYNTHETIC. Serial only (the coupling prototypes use SciPy).
Units: m, Pa, N, N m, J, kg.
"""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import ufl
from dolfinx import fem
from mpi4py import MPI
from plate_problems import (
    FOAM,
    FOAM_TAG,
    HB,
    HP,
    LB,
    QDEG,
    STATIONS,
    WIDTH,
    Y0,
    PlateProblem,
    build_mesh,
    eps,
    foam_stress,
    grid_lines,
    nonlinear_cantilever,
    realistic_scenario,
    to_csr,
)

from running_contact_validation.fe import foam_regions_ufl as fr
from running_contact_validation.fe.beam_solid_coupling import interface_wrench
from running_contact_validation.fe.foam_regions import FoamRegion, FoamRegionMap
from running_contact_validation.fe.variable_width import WidthField
from running_contact_validation.fe.viscosity import ViscosityParameters

pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1, reason="FE-07 coupling prototypes are serial (SciPy)"
)
EB, TI = "linear_euler_bernoulli", "linear_timoshenko"
C = np.array([0.0, 0.5 * HB])


@pytest.fixture(scope="module")
def references():
    return {
        case: PlateProblem(case, "reference", n=4, degree=2, plate_rows=4).solve()
        for case in ("cantilever", "foundation")
    }


def rel_errors(r, ref):
    return (
        abs(r.probe / ref.probe - 1.0),
        abs(r.energy_total / ref.energy_total - 1.0),
        np.abs(r.M - ref.M).max() / np.abs(ref.M).max(),
    )


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


# ----------------------------------------------------------------------
# foam form used by the linear comparisons == FE-02 tangent at F = I
# ----------------------------------------------------------------------


def test_linear_foam_form_is_hyperfoam_tangent_at_identity():
    domain, _ = build_mesh(*grid_lines(1), (0.0, LB), "slot")
    V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
    width = WidthField(domain, WIDTH, QDEG)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    K_lin = to_csr(
        fem.assemble_matrix(
            fem.form(width.function * ufl.inner(foam_stress(u), eps(v)) * width.dx)
        )
    )
    regions = FoamRegionMap({0: FoamRegion(200.0, FOAM, ViscosityParameters(0.0))})
    z, zd = fem.Function(V), fem.Function(V)
    K_hf = to_csr(
        fem.assemble_matrix(fem.form(fr.tangent_form(z, zd, u, v, regions, width)))
    )
    assert abs(K_lin - K_hf).max() < 1e-10 * abs(K_hf).max()


# ----------------------------------------------------------------------
# linear comparison against the continuum-layer reference
# ----------------------------------------------------------------------


@pytest.mark.parametrize("case", ["cantilever", "foundation"])
@pytest.mark.parametrize("form", [EB, TI])
def test_rigid_section_slot_tie_matches_continuum_plate(references, case, form):
    """C2 (P2 foam): probe, energy and plate moment within 1 %, converging."""
    ref = references[case]
    errs = []
    for n in (1, 2):
        r = PlateProblem(case, "C2", n=n, degree=2, beam_form=form).solve()
        assert r.extras["constraint_residual"] < 1e-12 * np.abs(r.u_s).max()
        errs.append(rel_errors(r, ref))
    assert max(errs[-1]) < 1e-2
    assert errs[1][1] < errs[0][1]  # energy error decreases with refinement


@pytest.mark.parametrize("form", [EB, TI])
def test_centreline_tie_less_accurate_than_slot_tie(references, form):
    """C1 (translation-only tie, foam overlapping the plate) has a larger error
    than C2 in the foundation case (overlap stiffness + missing plate thickness)."""
    ref = references["foundation"]
    c1 = rel_errors(PlateProblem("foundation", "C1", n=2, beam_form=form).solve(), ref)
    c2 = rel_errors(PlateProblem("foundation", "C2", n=2, beam_form=form).solve(), ref)
    assert c1[0] > 3 * c2[0] and c1[1] > 3 * c2[1]


@pytest.mark.parametrize("form", [EB, TI])
def test_mortar_non_matching_close_to_pointwise_tie(form):
    """C3 with every 2nd face node as beam node agrees with C2 on P1 foam."""
    for case in ("cantilever", "foundation"):
        a = PlateProblem(case, "C2", n=2, degree=1, beam_form=form).solve()
        b = PlateProblem(
            case, "C3", n=2, degree=1, beam_form=form, beam_every=2
        ).solve()
        assert abs(b.probe / a.probe - 1) < 5e-3
        assert abs(b.energy_total / a.energy_total - 1) < 5e-3


@pytest.mark.parametrize("method", ["C1", "C2", "C3"])
def test_linear_interface_action_reaction_and_global_equilibrium(method):
    deg = 1 if method == "C3" else 2
    p = PlateProblem(
        "foundation", method, n=1, degree=deg, beam_every=2 if method == "C3" else 1
    )
    r = p.solve()
    tie, lam = r.extras["tie"], r.extras["lam"]
    fi = tie.interface_forces(lam, r.u_s, r.q)
    X = r.coords
    Gs, Gb = tie.jacobians()
    fs = -(Gs.T @ lam).reshape(-1, 2)
    scale = abs(p.f.sum())
    for about in ((0.0, 0.0), (0.06, HB)):
        Fs, Ms = interface_wrench(X, fs, about)
        Fb, Mb = interface_wrench(
            r.beam.X, fi["beam_forces"], about, fi["beam_moments"]
        )
        assert np.abs(Fs + Fb).max() < 1e-9 * scale
        assert abs(Ms + Mb) < 1e-9 * scale * LB
    # beam free of supports here: interface load alone equilibrates it
    assert np.abs(r.beam.tangent() @ r.q + Gb.T @ lam).max() < 1e-8 * scale
    # reactions balance the applied load
    reac = (p.K @ r.u_s - p.f + Gs.T @ lam).reshape(-1, 2)
    Fr, Mr = interface_wrench(X, reac, (0.0, 0.0))
    Fa, Ma = interface_wrench(X, p.f.reshape(-1, 2), (0.0, 0.0))
    assert np.abs(Fr + Fa).max() < 1e-9 * scale
    assert abs(Mr + Ma) < 1e-9 * scale * LB


# ----------------------------------------------------------------------
# mass accounting
# ----------------------------------------------------------------------


def test_foam_mesh_excludes_plate_volume_and_plate_mass_is_whole_plate():
    rho = 200.0
    regions = FoamRegionMap({FOAM_TAG: FoamRegion(rho, FOAM, ViscosityParameters(0.0))})
    xa, xb = 0.01, 0.11

    def bint(x0, x1):  # exact for linear b
        return 0.5 * (WIDTH(np.array([x0]))[0] + WIDTH(np.array([x1]))[0]) * (x1 - x0)

    for mode, expected in (
        ("slot", rho * (HB * bint(0, LB) - HP * bint(xa, xb))),
        ("foam", rho * HB * bint(0, LB)),
    ):
        domain, _ = build_mesh(
            *grid_lines(2, centreline=(mode == "foam")), (xa, xb), mode
        )
        width = WidthField(domain, WIDTH, QDEG)
        assert fr.total_mass(regions, width) == pytest.approx(expected, rel=1e-12)
    p = PlateProblem("foundation", "C2", n=2)
    beam = p.solve().beam
    plate = beam.total_mass()
    assert plate == pytest.approx(1500.0 * HP * bint(xa, xb), rel=1e-12)
    # translation is admissible for the tie and carries foam + plate mass once
    ns = 2 * len(p.coords)
    tr_s = np.zeros(ns)
    tr_s[0::2] = 1.0
    tr_b = np.zeros(beam.ndof)
    tr_b[0::3] = 1.0
    _, tie = p._build_coupling()
    assert np.abs(tie.residual(tr_s, tr_b)).max() == 0.0


# ----------------------------------------------------------------------
# nonlinear: finite rotation, energy, action-reaction, power
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def nonlinear_base():
    return {
        form: nonlinear_cantilever(form, True, 0.0)
        for form in ("reissner", "corotational_euler_bernoulli")
    }


@pytest.mark.parametrize("form", ["reissner", "corotational_euler_bernoulli"])
@pytest.mark.parametrize("angle", [0.5, 1.0])
def test_exact_tie_and_finite_rotation_beam_are_objective(nonlinear_base, form, angle):
    """Rotating the clamp and the dead load by alpha rotates the whole solution."""
    r0 = nonlinear_base[form]
    ra = nonlinear_cantilever(form, True, angle)
    x0 = r0.coords + r0.u_s.reshape(-1, 2)
    xa = ra.coords + ra.u_s.reshape(-1, 2)
    scale = np.abs(r0.u_s).max()
    assert np.abs(xa - ((x0 - C) @ rot(angle).T + C)).max() < 1e-10 * scale
    np.testing.assert_allclose(ra.q[2::3], r0.q[2::3] + angle, atol=1e-10)
    np.testing.assert_allclose(
        ra.lam.reshape(-1, 2),
        r0.lam.reshape(-1, 2) @ rot(angle).T,
        atol=1e-8 * np.abs(r0.lam).max(),
    )


@pytest.mark.parametrize(
    "form, exact", [("linear_timoshenko", False), ("reissner", False)]
)
def test_small_rotation_beam_or_tie_is_not_objective(form, exact):
    """Evidence for the finite-rotation requirement: a 0.5 rad rigid rotation of
    the support changes the response by > 0.1 % with a linearized tie."""
    r0 = nonlinear_cantilever(form, exact, 0.0)
    ra = nonlinear_cantilever(form, exact, 0.5)
    x0 = r0.coords + r0.u_s.reshape(-1, 2)
    xa = ra.coords + ra.u_s.reshape(-1, 2)
    err = np.abs(xa - ((x0 - C) @ rot(0.5).T + C)).max() / np.abs(r0.u_s).max()
    assert err > 1e-3


@pytest.mark.parametrize("form", ["reissner", "corotational_euler_bernoulli"])
def test_nonlinear_energy_balance_and_interface_balance(nonlinear_base, form):
    r = nonlinear_base[form]
    stored = r.foam_energy + r.beam_energy
    assert abs(stored - r.work) < 1e-5 * stored  # Simpson path integral, 8 steps
    fi = r.tie.interface_forces(r.lam, r.u_s, r.q)
    scale = np.abs(r.lam).max()
    for about in ((0.0, 0.0), (LB, HB)):
        Fs, Ms = interface_wrench(fi["solid_points"], fi["solid_forces"], about)
        Fb, Mb = interface_wrench(
            fi["beam_points"], fi["beam_forces"], about, fi["beam_moments"]
        )
        assert np.abs(Fs + Fb).max() < 1e-10 * scale * len(r.lam)
        assert abs(Ms + Mb) < 1e-10 * scale * len(r.lam) * LB
    # interface power vanishes for admissible velocities at the deformed state
    Gs, Gb = r.tie.jacobians(r.q)
    G = sp.hstack([Gs, Gb]).toarray()
    Z = sla.null_space(G)
    v = Z @ np.random.default_rng(7).standard_normal(Z.shape[1])
    ns = Gs.shape[1]
    f_s = -(Gs.T @ r.lam)
    f_b = -(Gb.T @ r.lam)
    power = f_s @ v[:ns] + f_b @ v[ns:]
    assert (
        abs(power) < 1e-11 * (np.abs(f_s).sum() + np.abs(f_b).sum()) * np.abs(v).max()
    )


def test_plate_fully_bonded_no_opening_or_slip():
    """Slot faces follow the rigid cross-section exactly at the deformed state."""
    r = nonlinear_cantilever("reissner", True, 1.0)
    assert np.abs(r.tie.residual(r.u_s, r.q)).max() < 1e-12 * LB
    # beam mid-line stays between the bonded faces: |x_top - x_bot| = h
    X = r.coords
    x = X + r.u_s.reshape(-1, 2)
    for s in np.unique(np.round(X[np.isclose(X[:, 1], Y0), 0], 12)):
        bot = np.flatnonzero(np.isclose(X[:, 1], Y0) & np.isclose(X[:, 0], s))[0]
        top = np.flatnonzero(np.isclose(X[:, 1], Y0 + HP) & np.isclose(X[:, 0], s))[0]
        assert np.linalg.norm(x[top] - x[bot]) == pytest.approx(HP, rel=1e-10)


def test_reference_stations_are_inside_the_plate():
    for case, st in STATIONS.items():
        xa, xb = {"cantilever": (0.0, LB), "foundation": (0.01, 0.11)}[case]
        assert np.all((st > xa) & (st < xb))


# ----------------------------------------------------------------------
# realistic scenario (researcher-supplied approximate values, PR #25 review)
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def realistic_reference():
    sc = realistic_scenario(g13=1e9)
    return sc, PlateProblem(
        "foundation", "reference", n=4, degree=2, plate_rows=4, scenario=sc
    ).solve()


def test_realistic_euler_bernoulli_close_to_timoshenko(realistic_reference):
    """Foam E = 250 kPa, EI = 0.1 N m^2, h = 1 mm, L = 0.3 m, G13 = 1 GPa (assumed):
    EB and Timoshenko (C2, P2) differ by < 0.2 % and both match the continuum
    plate within 1 %."""
    sc, ref = realistic_reference
    rr = {
        f: PlateProblem(
            "foundation", "C2", n=2, degree=2, beam_form=f, scenario=sc
        ).solve()
        for f in (EB, TI)
    }
    assert abs(rr[TI].probe / rr[EB].probe - 1) < 2e-3
    assert np.abs(rr[TI].M - rr[EB].M).max() < 2e-3 * np.abs(rr[TI].M).max()
    for r in rr.values():
        assert max(rel_errors(r, ref)) < 1e-2


def test_realistic_nonlinear_corotational_eb_matches_reissner():
    sc = realistic_scenario(g13=1e9)
    a = nonlinear_cantilever("reissner", True, 0.0, P=-0.5, sc=sc)
    b = nonlinear_cantilever("corotational_euler_bernoulli", True, 0.0, P=-0.5, sc=sc)
    tip_a = a.u_s.reshape(-1, 2)[:, 1].min()
    tip_b = b.u_s.reshape(-1, 2)[:, 1].min()
    assert abs(tip_b / tip_a - 1) < 1e-3
