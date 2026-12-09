"""Minimal position-level forward kinematics of an OpenSim ``.osim`` model (BIO-02).

Used by the S2(i) marker-pair scaling (spec Section 35) to evaluate model
marker distances in the template's default pose, as OpenSim's ScaleTool does.
It is position-level only (no velocities or Jacobians) and supports exactly the
features of the approved template; anything else raises
:class:`UnsupportedModelFeature`:

* joints ``PinJoint``, ``WeldJoint``, ``UniversalJoint``, ``CustomJoint`` with
  ``PhysicalOffsetFrame`` parent/child frames on bodies or ground;
* transform-axis functions ``LinearFunction``, ``Constant``, ``SimmSpline``
  and ``MultiplierFunction``;
* ``CoordinateCouplerConstraint`` with a ``LinearFunction`` of one coordinate.

Conventions (OpenSim's): an offset-frame orientation ``(a, b, c)`` is the
body-fixed X-Y-Z sequence; a pin rotates about ``z`` of the parent offset
frame; a universal joint is ``Rx(q1) Ry(q2)``; a custom joint is the
body-fixed sequence of its three rotation axes followed by the translation
``sum_k f_k a_k`` in the parent offset frame. Results are in the model ground
frame (x forward, y up, z right), metres.

It is verified against OpenSim 4.6 and against the independent BIO-00
evaluator in ``tests/unit/test_bio02_marker_scaling.py``.
"""

from __future__ import annotations

import dataclasses
import math
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping

import numpy as np


class UnsupportedModelFeature(ValueError):
    """The model uses a feature this evaluator does not support."""


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(t) for t in (text or "").split()], dtype=float)


def _simm_spline_coefficients(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OpenSim ``SimmSpline`` (Forsythe-Malcolm-Moler cubic) coefficients ``(b, c, d)``.

    On interval ``k`` the spline is ``y_k + b_k dx + c_k dx^2 + d_k dx^3``
    (``dx = v - x_k``); outside ``[x_0, x_n]`` it is extrapolated linearly
    with slope ``b_0`` / ``b_n``.
    """
    n = len(x)
    if n < 4:
        raise UnsupportedModelFeature("SimmSpline with fewer than 4 knots")
    nm1 = n - 1
    b, c, d = np.zeros(n), np.zeros(n), np.zeros(n)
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


def _simm_spline(x: np.ndarray, y: np.ndarray) -> Callable[[float], float]:
    """OpenSim ``SimmSpline`` (Forsythe-Malcolm-Moler cubic, linear extrapolation)."""
    b, c, d = _simm_spline_coefficients(x, y)
    n = len(x)

    def f(v: float) -> float:
        if v < x[0]:
            return float(y[0] + (v - x[0]) * b[0])
        if v > x[-1]:
            return float(y[-1] + (v - x[-1]) * b[-1])
        k = min(max(int(np.searchsorted(x, v, side="right") - 1), 0), n - 2)
        dx = v - x[k]
        return float(y[k] + dx * (b[k] + dx * (c[k] + dx * d[k])))

    return f


def _simm_spline_derivative(x: np.ndarray, y: np.ndarray) -> Callable[[float], float]:
    """Analytic first derivative of :func:`_simm_spline` (same interval rule)."""
    b, c, d = _simm_spline_coefficients(x, y)
    n = len(x)

    def df(v: float) -> float:
        if v < x[0]:
            return float(b[0])
        if v > x[-1]:
            return float(b[-1])
        k = min(max(int(np.searchsorted(x, v, side="right") - 1), 0), n - 2)
        dx = v - x[k]
        return float(b[k] + dx * (2.0 * c[k] + 3.0 * dx * d[k]))

    return df


_FUNCTION_TAGS = ("LinearFunction", "Constant", "SimmSpline", "MultiplierFunction")


def _function(elem: ET.Element) -> Callable[[float], float]:
    tag = elem.tag
    if tag == "LinearFunction":
        a, b = _floats(elem.findtext("coefficients"))
        return lambda v: float(a * v + b)
    if tag == "Constant":
        value = float(elem.findtext("value") or "nan")
        return lambda v: value
    if tag == "SimmSpline":
        return _simm_spline(_floats(elem.findtext("x")), _floats(elem.findtext("y")))
    if tag == "MultiplierFunction":
        inner = elem.find("function")
        if inner is None or len(inner) != 1:
            raise UnsupportedModelFeature("MultiplierFunction without one inner function")
        g = _function(inner[0])
        k = float(elem.findtext("scale") or "nan")
        return lambda v: k * g(v)
    raise UnsupportedModelFeature(f"function type {tag}")


def _function_derivative(elem: ET.Element) -> Callable[[float], float]:
    """Analytic first derivative of the function parsed by :func:`_function`."""
    tag = elem.tag
    if tag == "LinearFunction":
        a, _ = _floats(elem.findtext("coefficients"))
        return lambda v: float(a)
    if tag == "Constant":
        return lambda v: 0.0
    if tag == "SimmSpline":
        return _simm_spline_derivative(_floats(elem.findtext("x")), _floats(elem.findtext("y")))
    if tag == "MultiplierFunction":
        inner = elem.find("function")
        if inner is None or len(inner) != 1:
            raise UnsupportedModelFeature("MultiplierFunction without one inner function")
        dg = _function_derivative(inner[0])
        k = float(elem.findtext("scale") or "nan")
        return lambda v: k * dg(v)
    raise UnsupportedModelFeature(f"function type {tag}")


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _xyz(angles: np.ndarray) -> np.ndarray:
    return _rot(np.array([1.0, 0, 0]), angles[0]) @ _rot(np.array([0, 1.0, 0]), angles[1]) @ _rot(
        np.array([0, 0, 1.0]), angles[2])


def _socket_body(text: str | None) -> str:
    p = (text or "").strip()
    parts = [x for x in p.split("/") if x and x != ".."]
    if parts == ["ground"]:
        return "ground"
    if len(parts) == 2 and parts[0] == "bodyset":
        return parts[1]
    if len(parts) == 1:
        return parts[0]
    raise UnsupportedModelFeature(f"frame path {p!r}")


@dataclasses.dataclass(frozen=True)
class _Frame:
    body: str
    translation: np.ndarray
    rotation: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Axis:
    axis: np.ndarray
    coordinate: str | None
    function: Callable[[float], float] | None
    derivative: Callable[[float], float] | None = None


@dataclasses.dataclass(frozen=True)
class _Joint:
    name: str
    kind: str
    parent: _Frame
    child: _Frame
    coordinates: tuple[str, ...]
    axes: tuple[_Axis, ...]


class OsimKinematics:
    """Position-level kinematics of a parsed ``.osim`` model."""

    def __init__(self, xml: bytes) -> None:
        root = ET.fromstring(xml)
        model = root.find("Model")
        if model is None:
            raise UnsupportedModelFeature("no <Model> element")
        self.defaults: dict[str, float] = {}
        self.ranges: dict[str, tuple[float, float]] = {}
        self.clamped: dict[str, bool] = {}
        self.coordinate_joint: dict[str, str] = {}
        joints: list[_Joint] = []
        for j in model.find("JointSet/objects") or []:
            if j.tag not in ("PinJoint", "WeldJoint", "UniversalJoint", "CustomJoint"):
                raise UnsupportedModelFeature(j.tag)
            frames = {}
            for fr in j.find("frames") or []:
                if fr.tag != "PhysicalOffsetFrame":
                    raise UnsupportedModelFeature(fr.tag)
                frames[fr.get("name")] = _Frame(_socket_body(fr.findtext("socket_parent")),
                                                _floats(fr.findtext("translation")),
                                                _xyz(_floats(fr.findtext("orientation"))))
            coords = tuple(c.get("name") or "" for c in j.iter("Coordinate"))
            for c in j.iter("Coordinate"):
                cname = c.get("name") or ""
                self.defaults[cname] = float(c.findtext("default_value") or 0.0)
                rng = _floats(c.findtext("range"))
                self.ranges[cname] = (float(rng[0]), float(rng[1])) if rng.size == 2 else (-math.inf, math.inf)
                self.clamped[cname] = (c.findtext("clamped") or "false").strip() == "true"
                self.coordinate_joint[cname] = j.get("name") or ""
            axes: list[_Axis] = []
            st = j.find("SpatialTransform")
            for ta in st if st is not None else []:
                names = (ta.findtext("coordinates") or "").split()
                if len(names) > 1:
                    raise UnsupportedModelFeature("multi-coordinate transform axis")
                fe = next((c for c in ta if c.tag in _FUNCTION_TAGS), None)
                if fe is None and any(c.tag.endswith(("Function", "Spline")) for c in ta):
                    raise UnsupportedModelFeature(f"{j.get('name')}: unsupported function")
                axes.append(_Axis(_floats(ta.findtext("axis")), names[0] if names else None,
                                  _function(fe) if fe is not None else None,
                                  _function_derivative(fe) if fe is not None else None))
            joints.append(_Joint(j.get("name") or "", j.tag,
                                 frames[(j.findtext("socket_parent_frame") or "").strip()],
                                 frames[(j.findtext("socket_child_frame") or "").strip()],
                                 coords, tuple(axes)))
        ordered, placed, pending = [], {"ground"}, list(joints)
        while pending:
            ready = [jt for jt in pending if jt.parent.body in placed]
            if not ready:
                raise UnsupportedModelFeature("joint graph is not a tree rooted at ground")
            for jt in ready:
                ordered.append(jt)
                placed.add(jt.child.body)
                pending.remove(jt)
        self.joints = tuple(ordered)
        self.couplers: dict[str, tuple[str, Callable[[float], float]]] = {}
        self.coupler_derivatives: dict[str, Callable[[float], float]] = {}
        for c in model.find("ConstraintSet/objects") or []:
            if c.tag != "CoordinateCouplerConstraint":
                raise UnsupportedModelFeature(c.tag)
            if (c.findtext("isEnforced") or "true").strip() != "true":
                continue
            ind = (c.findtext("independent_coordinate_names") or "").split()
            fn_elem = c.find("coupled_coordinates_function")
            if len(ind) != 1 or fn_elem is None or len(fn_elem) != 1 or fn_elem[0].tag != "LinearFunction":
                raise UnsupportedModelFeature("only one-coordinate LinearFunction couplers are supported")
            if float(c.findtext("scale_factor") or 1.0) != 1.0:
                raise UnsupportedModelFeature("non-identity coupler scale factor")
            dep_name = (c.findtext("dependent_coordinate_name") or "").strip()
            self.couplers[dep_name] = (ind[0], _function(fn_elem[0]))
            self.coupler_derivatives[dep_name] = _function_derivative(fn_elem[0])
        self.markers: dict[str, tuple[str, np.ndarray]] = {}
        for mk in model.find("MarkerSet/objects") or []:
            self.markers[mk.get("name") or ""] = (_socket_body(mk.findtext("socket_parent_frame")),
                                                  _floats(mk.findtext("location")))
        self.motion_types: dict[str, str] = {}
        for jt in self.joints:
            for cname in jt.coordinates:
                if jt.kind == "CustomJoint":
                    rot = [ax.coordinate for ax in jt.axes[:3]]
                    self.motion_types[cname] = "rotational" if cname in rot else "translational"
                else:
                    self.motion_types[cname] = "rotational"
        children: dict[str, list[str]] = {}
        for jt in self.joints:
            children.setdefault(jt.parent.body, []).append(jt.child.body)
        self._subtree: dict[str, frozenset[str]] = {}
        for jt in reversed(self.joints):
            sub = {jt.child.body}
            for c in children.get(jt.child.body, []):
                sub |= self._subtree[c]
            self._subtree[jt.child.body] = frozenset(sub)

    @property
    def independent_coordinates(self) -> tuple[str, ...]:
        """Coordinates in joint-tree order, excluding coupled (dependent) ones."""
        return tuple(c for jt in self.joints for c in jt.coordinates if c not in self.couplers)

    def _mobilizer(self, jt: _Joint, qc: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        r_fm, p_fm = np.eye(3), np.zeros(3)
        if jt.kind == "PinJoint":
            r_fm = _rot(np.array([0, 0, 1.0]), qc[jt.coordinates[0]])
        elif jt.kind == "UniversalJoint":
            r_fm = _rot(np.array([1.0, 0, 0]), qc[jt.coordinates[0]]) @ _rot(np.array([0, 1.0, 0]),
                                                                             qc[jt.coordinates[1]])
        elif jt.kind == "CustomJoint":
            vals = [0.0 if ax.function is None else ax.function(qc[ax.coordinate] if ax.coordinate else 0.0)
                    for ax in jt.axes]
            for ax, v in zip(jt.axes[:3], vals[:3], strict=True):
                r_fm = r_fm @ _rot(ax.axis, v)
            for ax, v in zip(jt.axes[3:], vals[3:], strict=True):
                p_fm = p_fm + v * ax.axis / np.linalg.norm(ax.axis)
        return r_fm, p_fm

    def complete(self, q: Mapping[str, float] | None = None) -> dict[str, float]:
        """Defaults overridden by ``q``; dependent (coupled) coordinates evaluated."""
        out = dict(self.defaults)
        for k, v in (q or {}).items():
            if k not in out:
                raise KeyError(f"unknown coordinate {k!r}")
            if k in self.couplers:
                raise ValueError(f"{k!r} is a dependent coordinate")
            out[k] = float(v)
        for dep, (ind, f) in self.couplers.items():
            out[dep] = f(out[ind])
        return out

    def body_poses(self, q: Mapping[str, float] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``{body: (R_OB, p_OB)}`` in ground for coordinates ``q`` (default pose if None)."""
        qc = self.complete(q)
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {"ground": (np.eye(3), np.zeros(3))}
        for jt in self.joints:
            r_p, p_p = poses[jt.parent.body]
            r_f = r_p @ jt.parent.rotation
            p_f = p_p + r_p @ jt.parent.translation
            r_fm, p_fm = self._mobilizer(jt, qc)
            r_b = r_f @ r_fm @ jt.child.rotation.T
            p_b = p_f + r_f @ p_fm - r_b @ jt.child.translation
            poses[jt.child.body] = (r_b, p_b)
        return poses

    def marker_positions(self, q: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
        """Ground positions (m) of every model marker for coordinates ``q``."""
        poses = self.body_poses(q)
        return {n: poses[b][1] + poses[b][0] @ loc for n, (b, loc) in self.markers.items()}

    def marker_jacobian(
        self, q: Mapping[str, float] | None, markers: tuple[str, ...], coordinates: tuple[str, ...],
        step: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ground positions ``(n, 3)`` of ``markers`` and their Jacobian ``(n, 3, k)``
        with respect to the independent ``coordinates`` (m per rad or m per m).

        Exact chain rule over the joint tree: a change of coordinate ``c`` moves
        every body downstream of a joint that uses ``c`` (or a coordinate coupled
        to it) rigidly, ``dx = w x (x - p_B) + dp_B``. Only each joint's own
        mobilizer transform (and the coupler function) is differentiated
        numerically, by central differences of step ``step``; truncation error is
        O(step^2), well below the solver tolerances. Verified against a full
        finite difference in ``tests/unit/test_bio03_inverse_kinematics.py``.
        """
        qc = self.complete(q)
        poses = {"ground": (np.eye(3), np.zeros(3))}
        frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for jt in self.joints:
            r_p, p_p = poses[jt.parent.body]
            r_f = r_p @ jt.parent.rotation
            p_f = p_p + r_p @ jt.parent.translation
            frames[jt.name] = (r_f, p_f)
            r_fm, p_fm = self._mobilizer(jt, qc)
            r_b = r_f @ r_fm @ jt.child.rotation.T
            poses[jt.child.body] = (r_b, p_f + r_f @ p_fm - r_b @ jt.child.translation)
        bodies = [self.markers[m][0] for m in markers]
        x = np.array([poses[b][1] + poses[b][0] @ self.markers[m][1] for m, b in zip(markers, bodies, strict=True)])
        jac = np.zeros((len(markers), 3, len(coordinates)))
        for k, c in enumerate(coordinates):
            if c in self.couplers:
                raise ValueError(f"{c!r} is a dependent coordinate")
            if c not in qc:
                raise KeyError(f"unknown coordinate {c!r}")
            affected = {c} | {d for d, (ind, _) in self.couplers.items() if ind == c}
            qp, qm = dict(qc), dict(qc)
            qp[c] += step
            qm[c] -= step
            for d, (ind, f) in self.couplers.items():
                if ind == c:
                    qp[d], qm[d] = f(qp[c]), f(qm[c])
            for jt in self.joints:
                if not affected.intersection(jt.coordinates) and not any(
                        ax.coordinate in affected for ax in jt.axes):
                    continue
                r_f, p_f = frames[jt.name]
                r_b, p_b = poses[jt.child.body]
                rp, pp = self._mobilizer(jt, qp)
                rm, pm = self._mobilizer(jt, qm)
                d_r = r_f @ ((rp - rm) / (2 * step)) @ jt.child.rotation.T
                d_p = r_f @ ((pp - pm) / (2 * step)) - d_r @ jt.child.translation
                w_hat = d_r @ r_b.T
                w = 0.5 * np.array([w_hat[2, 1] - w_hat[1, 2], w_hat[0, 2] - w_hat[2, 0], w_hat[1, 0] - w_hat[0, 1]])
                sub = self._subtree[jt.child.body]
                for i, b in enumerate(bodies):
                    if b in sub:
                        jac[i, :, k] += np.cross(w, x[i] - p_b) + d_p
        return x, jac
