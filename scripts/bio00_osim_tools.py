"""BIO-00 read-only OpenSim model evaluation tools (evaluation prototype only).

This module is **not** a production OpenSim adapter (issue #27 forbids one).
It parses an OpenSim 4.x ``.osim`` XML file with the Python standard library
and evaluates the rigid-body kinematics it defines, so that the candidate
model can be inventoried and its suitability for the Section 3-5 quantities
of ``docs/scientific_specification.md`` demonstrated without OpenSim
installed. Nothing here modifies, rescales or fits the model.

Supported subset (raises ``UnsupportedModelFeature`` otherwise): ``Body``,
``PinJoint``, ``WeldJoint``, ``UniversalJoint``, ``CustomJoint``; ``PhysicalOffsetFrame`` joint
frames; ``LinearFunction``, ``Constant``, ``SimmSpline`` and
``MultiplierFunction`` transform-axis functions; ``CoordinateCouplerConstraint``
with a ``LinearFunction`` of one independent coordinate.

Conventions (OpenSim's, verified against OpenSim 4.6 in
``tests/unit/test_bio00_opensim_model.py``):

* Model ground frame ``O``: ``x`` forward, ``y`` up, ``z`` to the runner's
  right. Lengths m, angles rad, masses kg, inertias kg m^2.
* A ``PhysicalOffsetFrame`` orientation ``(a, b, c)`` is the body-fixed
  X-Y-Z sequence ``R = Rx(a) Ry(b) Rz(c)``.
* A ``UniversalJoint`` gives ``R_FM = Rx(q1) Ry(q2)``.
* A ``PinJoint`` rotates the child offset frame ``M`` about ``z`` of the
  parent offset frame ``F``.
* A ``CustomJoint`` gives ``R_FM = R(a1, f1) R(a2, f2) R(a3, f3)`` (body-fixed
  sequence of the three rotation axes) and ``p_FM = sum_k f_k a_k`` in ``F``.
* Body inertia tensors are about the body COM, expressed in the body frame.

Derivatives with respect to the independent generalized coordinates are
obtained by complex-step differentiation of the forward kinematics, which is
exact to round-off for the analytic joint functions above.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np

COMPLEX_STEP = 1e-30


class UnsupportedModelFeature(ValueError):
    """Raised when the ``.osim`` file uses a feature this reader does not evaluate."""


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(t) for t in (text or "").split()], dtype=float)


@dataclasses.dataclass(frozen=True)
class Function:
    kind: str
    params: dict

    def __call__(self, x):
        k = self.kind
        if k == "LinearFunction":
            a, b = self.params["coefficients"]
            return a * x + b
        if k == "Constant":
            return self.params["value"] + 0.0 * x
        if k == "SimmSpline":
            return _simm_spline_eval(self.params, x)
        if k == "MultiplierFunction":
            return self.params["scale"] * self.params["function"](x)
        raise UnsupportedModelFeature(k)

    def to_json(self) -> dict:
        out = {"type": self.kind}
        for key, val in self.params.items():
            if isinstance(val, Function):
                out[key] = val.to_json()
            elif isinstance(val, np.ndarray):
                out[key] = val.tolist()
            elif key.startswith("_"):
                continue
            else:
                out[key] = val
        return out


def _simm_spline_coefficients(x: np.ndarray, y: np.ndarray):
    """Forsythe-Malcolm-Moler cubic spline used by OpenSim ``SimmSpline``.

    End conditions: the third derivative at each end matches that of the
    cubic through the four end points.
    """
    n = len(x)
    if n < 4:
        raise UnsupportedModelFeature("SimmSpline with fewer than 4 knots")
    nm1 = n - 1
    b = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    d[0] = x[1] - x[0]
    c[1] = (y[1] - y[0]) / d[0]
    for i in range(1, nm1):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    b[0] = -d[0]
    b[nm1] = -d[n - 2]
    c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
    c[nm1] = c[n - 2] / (x[nm1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
    c[0] = c[0] * d[0] * d[0] / (x[3] - x[0])
    c[nm1] = -c[nm1] * d[n - 2] * d[n - 2] / (x[nm1] - x[n - 4])
    for i in range(1, n):
        t = d[i - 1] / b[i - 1]
        b[i] -= t * d[i - 1]
        c[i] -= t * c[i - 1]
    c[nm1] /= b[nm1]
    for i in range(nm1 - 1, -1, -1):
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    b[nm1] = (y[nm1] - y[n - 2]) / d[n - 2] + d[n - 2] * (c[n - 2] + 2.0 * c[nm1])
    for i in range(nm1):
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[nm1] = 3.0 * c[nm1]
    d[nm1] = d[n - 2]
    return b, c, d


def _simm_spline_eval(p: dict, xv):
    x, y = p["x"], p["y"]
    b, c, d = p["_coef"]
    xr = float(np.real(xv))
    if xr < x[0]:
        return y[0] + (xv - x[0]) * b[0]
    if xr > x[-1]:
        return y[-1] + (xv - x[-1]) * b[-1]
    k = int(np.searchsorted(x, xr, side="right") - 1)
    k = min(max(k, 0), len(x) - 2)
    dx = xv - x[k]
    return y[k] + dx * (b[k] + dx * (c[k] + dx * d[k]))


def _parse_function(elem: ET.Element | None) -> Function | None:
    if elem is None:
        return None
    tag = elem.tag
    if tag == "LinearFunction":
        return Function(tag, {"coefficients": tuple(_floats(elem.findtext("coefficients")))})
    if tag == "Constant":
        return Function(tag, {"value": float(elem.findtext("value"))})
    if tag == "SimmSpline":
        x = _floats(elem.findtext("x"))
        y = _floats(elem.findtext("y"))
        return Function(tag, {"x": x, "y": y, "_coef": _simm_spline_coefficients(x, y)})
    if tag == "MultiplierFunction":
        inner = elem.find("function")
        inner_fn = _parse_function(inner[0]) if inner is not None and len(inner) else None
        return Function(tag, {"scale": float(elem.findtext("scale")), "function": inner_fn})
    raise UnsupportedModelFeature(f"function type {tag}")


def _function_child(elem: ET.Element) -> ET.Element | None:
    for ch in elem:
        if ch.tag in ("LinearFunction", "Constant", "SimmSpline", "MultiplierFunction"):
            return ch
        if ch.tag in ("PiecewiseLinearFunction", "NaturalCubicSpline", "GCVSpline", "PolynomialFunction"):
            raise UnsupportedModelFeature(f"function type {ch.tag}")
    return None


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------


def axis_rotation(axis, angle):
    """Rodrigues rotation matrix about the unit vector ``axis`` (complex-safe)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def body_fixed_xyz(angles) -> np.ndarray:
    a, b, c = angles
    return axis_rotation([1, 0, 0], a) @ axis_rotation([0, 1, 0], b) @ axis_rotation([0, 0, 1], c)


def _vee(s: np.ndarray) -> np.ndarray:
    return 0.5 * np.array([s[2, 1] - s[1, 2], s[0, 2] - s[2, 0], s[1, 0] - s[0, 1]])


# ---------------------------------------------------------------------------
# Model data
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Body:
    name: str
    mass: float
    mass_center: np.ndarray
    inertia: np.ndarray  # 3x3 about COM, body frame

    @property
    def inertia_moments_products(self) -> list[float]:
        i = self.inertia
        return [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]


@dataclasses.dataclass(frozen=True)
class OffsetFrame:
    name: str
    parent: str  # body name or "ground"
    translation: np.ndarray
    orientation: np.ndarray

    @property
    def rotation(self) -> np.ndarray:
        return body_fixed_xyz(self.orientation)


@dataclasses.dataclass(frozen=True)
class Coordinate:
    name: str
    joint: str
    default_value: float
    range: tuple[float, float]
    clamped: bool
    locked: bool
    prescribed: bool
    motion_type: str  # rotational | translational | coupled
    axis_in_parent_offset: list | None


@dataclasses.dataclass(frozen=True)
class TransformAxis:
    name: str
    axis: np.ndarray
    coordinates: tuple[str, ...]
    function: Function | None

    def value(self, q: dict):
        if self.function is None:
            return 0.0
        if self.function.kind == "Constant" or not self.coordinates:
            if self.function.kind == "MultiplierFunction" and self.function.params["function"].kind != "Constant":
                raise UnsupportedModelFeature("coordinate-free non-constant function")
            return self.function(0.0)
        if len(self.coordinates) != 1:
            raise UnsupportedModelFeature("multi-coordinate transform axis")
        return self.function(q[self.coordinates[0]])


@dataclasses.dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent_frame: OffsetFrame
    child_frame: OffsetFrame
    coordinates: tuple[str, ...]
    transform_axes: tuple[TransformAxis, ...] = ()

    @property
    def parent_body(self) -> str:
        return self.parent_frame.parent

    @property
    def child_body(self) -> str:
        return self.child_frame.parent

    def mobilizer(self, q: dict):
        """Return ``(R_FM, p_FM)`` for the joint's coordinates."""
        if self.kind == "WeldJoint":
            return np.eye(3), np.zeros(3)
        if self.kind == "PinJoint":
            return axis_rotation([0, 0, 1], q[self.coordinates[0]]), np.zeros(3)
        if self.kind == "UniversalJoint":
            q1, q2 = (q[c] for c in self.coordinates)
            return axis_rotation([1, 0, 0], q1) @ axis_rotation([0, 1, 0], q2), np.zeros(3)
        if self.kind == "CustomJoint":
            rot = np.eye(3)
            for ta in self.transform_axes[:3]:
                rot = rot @ axis_rotation(ta.axis, ta.value(q))
            pos = np.zeros(3, dtype=complex)
            for ta in self.transform_axes[3:]:
                pos = pos + ta.value(q) * (ta.axis / np.linalg.norm(ta.axis))
            return rot, pos
        raise UnsupportedModelFeature(self.kind)


@dataclasses.dataclass(frozen=True)
class CouplerConstraint:
    name: str
    independent: str
    dependent: str
    function: Function
    enforced: bool


@dataclasses.dataclass
class OsimModel:
    path: pathlib.Path
    sha256: str
    name: str
    opensim_document_version: str
    credits: str
    publications: str
    gravity: np.ndarray
    length_units: str
    force_units: str
    bodies: dict[str, Body]
    joints: list[Joint]  # topologically ordered (parent before child)
    coordinates: dict[str, Coordinate]
    constraints: list[CouplerConstraint]
    markers: list[dict]
    contact_geometry: list[dict]
    forces: list[dict]
    components: list[dict]
    fixed: dict[str, float] = dataclasses.field(default_factory=dict)
    """Coordinates held at a fixed value (a coordinate configuration, not a file edit)."""

    def with_fixed(self, values: dict[str, float]) -> OsimModel:
        """Copy of the model with ``values`` held fixed (e.g. a reduced coordinate set)."""
        unknown = set(values) - set(self.coordinates)
        if unknown:
            raise KeyError(f"unknown coordinates {sorted(unknown)}")
        dep = set(self.dependent_coordinates) & set(values)
        if dep:
            raise ValueError(f"cannot fix dependent coordinates {sorted(dep)}")
        return dataclasses.replace(self, fixed={**self.fixed, **{k: float(v) for k, v in values.items()}})

    @property
    def total_mass(self) -> float:
        return float(sum(b.mass for b in self.bodies.values()))

    @property
    def dependent_coordinates(self) -> dict[str, CouplerConstraint]:
        return {c.dependent: c for c in self.constraints if c.enforced}

    @property
    def independent_coordinates(self) -> list[str]:
        dep = self.dependent_coordinates
        return [c for c in self.coordinates if c not in dep and c not in self.fixed]

    def complete_coordinates(self, q_indep: dict) -> dict:
        """Fill defaults and evaluate coupled (dependent) coordinates."""
        q = {name: c.default_value for name, c in self.coordinates.items()}
        unknown = set(q_indep) - set(q)
        if unknown:
            raise KeyError(f"unknown coordinates {sorted(unknown)}")
        for name, value in q_indep.items():
            if name in self.fixed and np.real(value) != self.fixed[name]:
                raise ValueError(f"coordinate {name} is fixed at {self.fixed[name]}")
        q.update(q_indep)
        q.update(self.fixed)
        for name, con in self.dependent_coordinates.items():
            q[name] = con.function(q[con.independent])
        return q


def _offset_frame(fr: ET.Element) -> OffsetFrame:
    if fr.tag != "PhysicalOffsetFrame":
        raise UnsupportedModelFeature(f"joint frame type {fr.tag}")
    parent = fr.findtext("socket_parent").strip().split("/")[-1]
    return OffsetFrame(fr.get("name"), parent, _floats(fr.findtext("translation")), _floats(fr.findtext("orientation")))


def load_osim(path: str | pathlib.Path) -> OsimModel:
    path = pathlib.Path(path)
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    m = root.find("Model")

    bodies: dict[str, Body] = {}
    for b in m.find("BodySet/objects"):
        if b.tag != "Body":
            raise UnsupportedModelFeature(b.tag)
        ixx, iyy, izz, ixy, ixz, iyz = _floats(b.findtext("inertia"))
        inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        bodies[b.get("name")] = Body(b.get("name"), float(b.findtext("mass")), _floats(b.findtext("mass_center")), inertia)

    joints: list[Joint] = []
    coordinates: dict[str, Coordinate] = {}
    for j in m.find("JointSet/objects"):
        frames = {fr.get("name"): _offset_frame(fr) for fr in j.find("frames")}
        pf = frames[j.findtext("socket_parent_frame").strip()]
        cf = frames[j.findtext("socket_child_frame").strip()]
        coord_elems = list(j.iter("Coordinate"))
        tas: list[TransformAxis] = []
        st = j.find("SpatialTransform")
        if st is not None:
            for ta in st:
                coords = tuple((ta.findtext("coordinates") or "").split())
                tas.append(TransformAxis(ta.get("name"), _floats(ta.findtext("axis")), coords, _parse_function(_function_child(ta))))
        joint = Joint(j.get("name"), j.tag, pf, cf, tuple(c.get("name") for c in coord_elems), tuple(tas))
        if j.tag not in ("PinJoint", "WeldJoint", "UniversalJoint", "CustomJoint"):
            raise UnsupportedModelFeature(j.tag)
        joints.append(joint)
        for c in coord_elems:
            name = c.get("name")
            axis = None
            if j.tag == "PinJoint":
                motion, axis = "rotational", [0.0, 0.0, 1.0]
            elif j.tag == "UniversalJoint":
                motion = "rotational"
                axis = [1.0, 0.0, 0.0] if c is coord_elems[0] else [0.0, 1.0, 0.0]
            else:
                uses = [ta for ta in tas if name in ta.coordinates]
                kinds = {("rot" if ta.name.startswith("rotation") else "trans") for ta in uses}
                linear = all(ta.function is not None and ta.function.kind == "LinearFunction" for ta in uses)
                if len(uses) == 1 and linear:
                    motion = "rotational" if kinds == {"rot"} else "translational"
                    axis = uses[0].axis.tolist()
                else:
                    motion = "coupled"
            rng = _floats(c.findtext("range"))
            coordinates[name] = Coordinate(
                name=name,
                joint=j.get("name"),
                default_value=float(c.findtext("default_value") or 0.0),
                range=(float(rng[0]), float(rng[1])),
                clamped=(c.findtext("clamped") or "").strip() == "true",
                locked=(c.findtext("locked") or "").strip() == "true",
                prescribed=(c.findtext("prescribed") or "").strip() == "true",
                motion_type=motion,
                axis_in_parent_offset=axis,
            )

    # topological order
    ordered: list[Joint] = []
    placed = {"ground"}
    pending = list(joints)
    while pending:
        progress = False
        for jt in list(pending):
            if jt.parent_body in placed:
                ordered.append(jt)
                placed.add(jt.child_body)
                pending.remove(jt)
                progress = True
        if not progress:
            raise UnsupportedModelFeature("joint graph is not a tree rooted at ground")

    constraints = []
    cs = m.find("ConstraintSet/objects")
    for c in cs if cs is not None else []:
        if c.tag != "CoordinateCouplerConstraint":
            raise UnsupportedModelFeature(c.tag)
        indep = (c.findtext("independent_coordinate_names") or "").split()
        if len(indep) != 1:
            raise UnsupportedModelFeature("multi-coordinate coupler")
        fn = _parse_function(c.find("coupled_coordinates_function")[0])
        if fn.kind != "LinearFunction" or float(c.findtext("scale_factor") or 1.0) != 1.0:
            raise UnsupportedModelFeature("non-identity coupler scaling")
        constraints.append(
            CouplerConstraint(c.get("name"), indep[0], c.findtext("dependent_coordinate_name").strip(), fn,
                              (c.findtext("isEnforced") or "true").strip() == "true")
        )

    markers = []
    ms = m.find("MarkerSet/objects")
    for mk in ms if ms is not None else []:
        markers.append({
            "name": mk.get("name"),
            "body": mk.findtext("socket_parent_frame").strip().split("/")[-1],
            "location_m": _floats(mk.findtext("location")).tolist(),
            "fixed": (mk.findtext("fixed") or "").strip() == "true",
        })

    contact = []
    cg = m.find("ContactGeometrySet/objects")
    for g in cg if cg is not None else []:
        contact.append({
            "name": g.get("name"),
            "type": g.tag,
            "frame": g.findtext("socket_frame").strip().split("/")[-1],
            "location_m": _floats(g.findtext("location")).tolist(),
            "orientation_rad": _floats(g.findtext("orientation")).tolist(),
            "radius_m": float(g.findtext("radius")) if g.findtext("radius") else None,
        })

    forces = []
    for f in m.find("ForceSet/objects"):
        entry = {"name": f.get("name"), "type": f.tag}
        if f.findtext("coordinate"):
            entry["coordinate"] = f.findtext("coordinate").strip()
        if f.tag.endswith("Muscle"):
            entry["max_isometric_force_N"] = float(f.findtext("max_isometric_force"))
        forces.append(entry)
    components = []
    comp = m.find("components")
    for c in comp if comp is not None else []:
        entry = {"name": c.get("name"), "type": c.tag}
        if c.findtext("coordinate"):
            entry["coordinate"] = c.findtext("coordinate").strip()
        components.append(entry)

    return OsimModel(
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        name=m.get("name"),
        opensim_document_version=root.get("Version"),
        credits=(m.findtext("credits") or "").strip(),
        publications=(m.findtext("publications") or "").strip(),
        gravity=_floats(m.findtext("gravity")),
        length_units=(m.findtext("length_units") or "").strip(),
        force_units=(m.findtext("force_units") or "").strip(),
        bodies=bodies,
        joints=ordered,
        coordinates=coordinates,
        constraints=constraints,
        markers=markers,
        contact_geometry=contact,
        forces=forces,
        components=components,
    )


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------


def forward_kinematics(model: OsimModel, q: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Ground pose ``(R_OB, p_OB)`` of every body for complete coordinates ``q``.

    ``R_OB`` maps body-frame components to ground (model frame ``O``); ``p_OB``
    is the body-frame origin in ground. Complex-valued ``q`` is supported.
    """
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {"ground": (np.eye(3), np.zeros(3))}
    for jt in model.joints:
        r_p, p_p = poses[jt.parent_body]
        pf, cf = jt.parent_frame, jt.child_frame
        r_f = r_p @ pf.rotation
        p_f = p_p + r_p @ pf.translation
        r_fm, p_fm = jt.mobilizer(q)
        r_m = r_f @ r_fm
        p_m = p_f + r_f @ p_fm
        r_bm = cf.rotation  # child body -> M
        r_b = r_m @ r_bm.T
        p_b = p_m - r_b @ cf.translation
        poses[jt.child_body] = (r_b, p_b)
    del poses["ground"]
    return poses


@dataclasses.dataclass
class KinematicState:
    """Configuration-level kinematics with coordinate Jacobians.

    ``dR[b][j]`` and ``dp[b][j]`` are derivatives of ``R_OB`` and ``p_OB`` with
    respect to independent coordinate ``coords[j]`` (coupled coordinates
    differentiated through their constraint functions).
    """

    coords: list[str]
    q: dict
    R: dict[str, np.ndarray]
    p: dict[str, np.ndarray]
    dR: dict[str, np.ndarray]  # (n, 3, 3)
    dp: dict[str, np.ndarray]  # (n, 3)


def kinematic_state(model: OsimModel, q_indep: dict) -> KinematicState:
    coords = model.independent_coordinates
    q = model.complete_coordinates(q_indep)
    base = forward_kinematics(model, q)
    n = len(coords)
    dR = {b: np.zeros((n, 3, 3)) for b in base}
    dp = {b: np.zeros((n, 3)) for b in base}
    for j, name in enumerate(coords):
        qc = {k: complex(v) for k, v in q_indep.items()}
        qc[name] = complex(model.complete_coordinates(q_indep)[name]) + 1j * COMPLEX_STEP
        poses = forward_kinematics(model, model.complete_coordinates(qc))
        for b, (r, p) in poses.items():
            dR[b][j] = np.imag(r) / COMPLEX_STEP
            dp[b][j] = np.imag(p) / COMPLEX_STEP
    return KinematicState(coords, q, {b: np.real(v[0]) for b, v in base.items()},
                          {b: np.real(v[1]) for b, v in base.items()}, dR, dp)


def station_jacobian(ks: KinematicState, body: str, station_local) -> tuple[np.ndarray, np.ndarray]:
    """Ground position (3,) and Jacobian (3, n) of a body-fixed station."""
    s = np.asarray(station_local, dtype=float)
    x = ks.p[body] + ks.R[body] @ s
    jac = (ks.dp[body] + ks.dR[body] @ s).T
    return x, jac


def body_angular_velocity(ks: KinematicState, body: str, qdot: np.ndarray) -> np.ndarray:
    rdot = np.tensordot(qdot, ks.dR[body], axes=1)
    return _vee(rdot @ ks.R[body].T)


def angular_velocity_jacobian(ks: KinematicState, body: str) -> np.ndarray:
    """Ground-frame angular-velocity Jacobian (3, n) of ``body``."""
    return np.stack([_vee(ks.dR[body][j] @ ks.R[body].T) for j in range(len(ks.coords))], axis=1)


@dataclasses.dataclass
class MassState:
    """Human-body-only mass properties (no shoe mass; see Section 3)."""

    total_mass: float
    com: np.ndarray
    com_velocity: np.ndarray
    h_com: np.ndarray  # angular momentum about the human-only COM, ground components
    body_com: dict[str, np.ndarray]


def mass_state(model: OsimModel, ks: KinematicState, qdot: np.ndarray) -> MassState:
    m_tot = model.total_mass
    com = np.zeros(3)
    vcom = np.zeros(3)
    body_com, body_v, body_w = {}, {}, {}
    for name, b in model.bodies.items():
        x, jac = station_jacobian(ks, name, b.mass_center)
        body_com[name] = x
        body_v[name] = jac @ qdot
        body_w[name] = body_angular_velocity(ks, name, qdot)
        com += b.mass * x
        vcom += b.mass * body_v[name]
    com /= m_tot
    vcom /= m_tot
    h = np.zeros(3)
    for name, b in model.bodies.items():
        r = ks.R[name]
        h += r @ b.inertia @ r.T @ body_w[name] + b.mass * np.cross(body_com[name] - com, body_v[name] - vcom)
    return MassState(m_tot, com, vcom, h, body_com)


def sagittal_inertia_terms(model: OsimModel, ks: KinematicState, qdot: np.ndarray, root_rotation: str):
    """``I_eff`` and shape momentum ``h`` in ``H_z = I_eff * phi_dot + h`` (Section 4).

    ``root_rotation`` is the coordinate whose rate rotates the whole body about
    ground ``z`` (here the first ``groundPelvis`` rotation). ``I_eff`` is the
    ``z`` angular momentum per unit root rate with all other rates zero; ``h``
    is ``H_z`` with the root rate removed. Both are about the human-only COM.
    """
    j = ks.coords.index(root_rotation)
    unit = np.zeros(len(ks.coords))
    unit[j] = 1.0
    i_eff = mass_state(model, ks, unit).h_com[2]
    shape = np.array(qdot, dtype=float).copy()
    shape[j] = 0.0
    h = mass_state(model, ks, shape).h_com[2]
    return float(i_eff), float(h)


def sagittal_inertia_closed_form(model: OsimModel, ks: KinematicState) -> float:
    """Independent parallel-axis evaluation of ``I_eff`` about ground ``z``."""
    ms = mass_state(model, ks, np.zeros(len(ks.coords)))
    z = np.array([0.0, 0.0, 1.0])
    total = 0.0
    for name, b in model.bodies.items():
        r = ks.R[name]
        d = ms.body_com[name] - ms.com
        total += z @ (r @ b.inertia @ r.T) @ z + b.mass * (d[0] ** 2 + d[1] ** 2)
    return float(total)


def ordered_qdot(ks: KinematicState, qdot: dict) -> np.ndarray:
    return np.array([qdot.get(c, 0.0) for c in ks.coords], dtype=float)


def deg(x: float) -> float:
    return x * 180.0 / math.pi
