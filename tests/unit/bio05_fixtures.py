"""Synthetic ``.osim`` models and smooth trajectories for the BIO-05 tests.

All data are synthetic (no participant data, no force data). The models use
only the joint/function features of the approved template so that the
production evaluator is exercised on known analytical cases.
"""

from __future__ import annotations

import math

import numpy as np


def _fmt(v) -> str:
    return " ".join(repr(float(x)) for x in np.ravel(v))


def body_xml(name: str, mass: float, com, inertia: np.ndarray) -> str:
    i = np.asarray(inertia, dtype=float)
    six = [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]
    return (f'<Body name="{name}"><mass>{mass!r}</mass><mass_center>{_fmt(com)}</mass_center>'
            f"<inertia>{_fmt(six)}</inertia></Body>")


def _frames(parent: str, child: str, p_trans, p_orient, c_trans=(0, 0, 0), c_orient=(0, 0, 0)) -> str:
    psock = "/ground" if parent == "ground" else f"/bodyset/{parent}"
    return (f'<frames><PhysicalOffsetFrame name="{parent}_offset"><socket_parent>{psock}</socket_parent>'
            f"<translation>{_fmt(p_trans)}</translation><orientation>{_fmt(p_orient)}</orientation>"
            f'</PhysicalOffsetFrame><PhysicalOffsetFrame name="{child}_offset">'
            f"<socket_parent>/bodyset/{child}</socket_parent><translation>{_fmt(c_trans)}</translation>"
            f"<orientation>{_fmt(c_orient)}</orientation></PhysicalOffsetFrame></frames>"
            f"<socket_parent_frame>{parent}_offset</socket_parent_frame>"
            f"<socket_child_frame>{child}_offset</socket_child_frame>")


def _coord(name: str, rng=(-3.0, 3.0), default=0.0) -> str:
    return (f'<Coordinate name="{name}"><default_value>{default!r}</default_value>'
            f"<range>{_fmt(rng)}</range><clamped>false</clamped></Coordinate>")


def _axis(name: str, coord: str | None, axis, func: str) -> str:
    c = coord or ""
    return f'<TransformAxis name="{name}"><coordinates>{c}</coordinates><axis>{_fmt(axis)}</axis>{func}</TransformAxis>'


def linear(a=1.0, b=0.0) -> str:
    return f"<LinearFunction><coefficients>{a!r} {b!r}</coefficients></LinearFunction>"


def constant(v: float) -> str:
    return f"<Constant><value>{v!r}</value></Constant>"


def simm(x, y) -> str:
    return f"<SimmSpline><x>{_fmt(x)}</x><y>{_fmt(y)}</y></SimmSpline>"


def root_joint(child: str, name: str = "ground_root", order=("tilt", "list", "rot")) -> str:
    axes = {"tilt": (0, 0, 1), "list": (1, 0, 0), "rot": (0, 1, 0)}
    rot = "".join(_axis(f"rotation{k + 1}", f"root_{o}", axes[o], linear()) for k, o in enumerate(order))
    trans = "".join(_axis(f"translation{k + 1}", f"root_t{ax}", v, linear())
                    for k, (ax, v) in enumerate((("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1)))))
    coords = "".join(_coord(f"root_{o}") for o in order) + "".join(_coord(f"root_t{a}") for a in "xyz")
    return (f'<CustomJoint name="{name}">{_frames("ground", child, (0, 0, 0), (0, 0, 0))}'
            f"<coordinates>{coords}</coordinates><SpatialTransform>{rot}{trans}</SpatialTransform></CustomJoint>")


def pin_joint(name: str, parent: str, child: str, coord: str, p_trans, p_orient, c_trans=(0, 0, 0)) -> str:
    return (f'<PinJoint name="{name}">{_frames(parent, child, p_trans, p_orient, c_trans, p_orient)}'
            f"<coordinates>{_coord(coord)}</coordinates></PinJoint>")


def weld_joint(name: str, parent: str, child: str, p_trans, p_orient) -> str:
    return f'<WeldJoint name="{name}">{_frames(parent, child, p_trans, p_orient)}</WeldJoint>'


def model_xml(bodies: list[str], joints: list[str], constraints: list[str] = ()) -> bytes:
    cs = "".join(constraints)
    return (f'<?xml version="1.0"?><OpenSimDocument Version="40000"><Model name="synthetic">'
            f"<BodySet><objects>{''.join(bodies)}</objects></BodySet>"
            f"<JointSet><objects>{''.join(joints)}</objects></JointSet>"
            f"<ConstraintSet><objects>{cs}</objects></ConstraintSet>"
            f"</Model></OpenSimDocument>").encode()


def random_inertia(rng: np.random.Generator, scale: float = 0.1) -> np.ndarray:
    """A full (off-diagonal) inertia tensor satisfying the triangle inequality."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a, b, c = rng.uniform(0.5, 1.0, 3) * scale
    j = np.diag([a, b, c])  # second moments
    return q @ (np.trace(j) * np.eye(3) - j) @ q.T


def single_body_model(rng: np.random.Generator) -> tuple[bytes, dict]:
    m, com, inertia = 3.7, rng.normal(size=3) * 0.1, random_inertia(rng)
    xml = model_xml([body_xml("block", m, com, inertia)], [root_joint("block")])
    return xml, {"mass": m, "com": com, "inertia": inertia}


OBLIQUE = (0.4, -0.7, 0.3)  # offset-frame orientation (body-fixed XYZ) giving an oblique pin axis


def chain_model(rng: np.random.Generator) -> tuple[bytes, dict]:
    """Root -> link1 (oblique pin) -> link2 (oblique pin) -> tip (weld) and a spline
    'patella' driven by a dependent coordinate coupled to the first pin."""
    props = {}
    names = ["base", "link1", "link2", "tip", "cap"]
    bodies = []
    for n in names:
        props[n] = (float(rng.uniform(0.5, 5.0)), rng.normal(size=3) * 0.05, random_inertia(rng, 0.05))
        bodies.append(body_xml(n, *props[n]))
    spline_x = np.linspace(-2.0, 2.0, 7)
    joints = [
        root_joint("base"),
        pin_joint("pin1", "base", "link1", "q1", (0.1, -0.2, 0.05), OBLIQUE, (0.0, 0.25, 0.0)),
        pin_joint("pin2", "link1", "link2", "q2", (0.02, -0.4, 0.01), (-0.2, 0.5, 1.1), (0.0, 0.2, 0.0)),
        weld_joint("weld", "link2", "tip", (0.0, -0.35, 0.02), (0.3, 0.2, -0.1)),
        (f'<CustomJoint name="capjoint">{_frames("base", "cap", (0.05, -0.3, 0.0), (0.1, 0.0, 0.2))}'
         f"<coordinates>{_coord('beta')}</coordinates><SpatialTransform>"
         + _axis("rotation1", "beta", (0, 0, 1), simm(spline_x, 0.3 * np.sin(spline_x)))
         + _axis("rotation2", None, (1, 0, 0), constant(0.0))
         + _axis("rotation3", None, (0, 1, 0), constant(0.0))
         + _axis("translation1", "beta", (1, 0, 0), simm(spline_x, 0.02 * spline_x ** 2))
         + _axis("translation2", "beta", (0, 1, 0), simm(spline_x, 0.01 * np.cos(spline_x)))
         + _axis("translation3", None, (0, 0, 1), constant(0.003))
         + "</SpatialTransform></CustomJoint>"),
    ]
    con = ("<CoordinateCouplerConstraint name=\"cap_con\"><isEnforced>true</isEnforced>"
           "<coupled_coordinates_function>" + linear(0.8, 0.0) + "</coupled_coordinates_function>"
           "<independent_coordinate_names>q1</independent_coordinate_names>"
           "<dependent_coordinate_name>beta</dependent_coordinate_name><scale_factor>1</scale_factor>"
           "</CoordinateCouplerConstraint>")
    return model_xml(bodies, joints, [con]), props


def sinusoid_trajectory(coords, rng: np.random.Generator, base: dict | None = None, amp: float = 0.4):
    """Smooth multi-harmonic q(t) and its exact derivative for the given coordinates."""
    a = rng.uniform(-amp, amp, (len(coords), 3))
    w = 2 * math.pi * np.array([1.3, 2.9, 4.1])
    ph = rng.uniform(0, 2 * math.pi, (len(coords), 3))
    base = base or {}

    def q(t: float) -> dict:
        return {c: base.get(c, 0.0) + float(np.sum(a[k] * np.sin(w * t + ph[k]))) for k, c in enumerate(coords)}

    def qd(t: float) -> dict:
        return {c: float(np.sum(a[k] * w * np.cos(w * t + ph[k]))) for k, c in enumerate(coords)}

    return q, qd
