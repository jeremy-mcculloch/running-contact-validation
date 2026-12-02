"""BIO-00: generate an OpenSim-computed kinematic reference for the candidate model.

Requires the OpenSim Python bindings (not a project dependency). This is the
independent check of ``scripts/bio00_osim_tools.py``: the committed JSON is
compared against the pure-NumPy evaluation in
``tests/unit/test_bio00_opensim_model.py``, which runs without OpenSim.

Example (scratch environment outside the project lock file)::

    uv venv -p 3.13 /tmp/osimenv
    uv pip install -p /tmp/osimenv/bin/python opensim==4.6 numpy
    /tmp/osimenv/bin/python scripts/bio00_opensim_reference.py

States are synthetic: deterministic pseudo-random coordinates inside each
coordinate's range and pseudo-random rates. No measured data are used.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = ROOT / "data" / "models" / "stingel2026" / "strong_mk15_rv1_dgf_kneedampremoved.osim"
OUT = ROOT / "data" / "models" / "stingel2026" / "opensim_reference_states.json"
SEED = 20261202
OUT_OF_PLANE = ("pelvis_list", "pelvis_rotation", "lumbar_bending", "lumbar_rotation")


def synthetic_states(coords: list[tuple[str, float, float, bool]], n: int):
    """Yield ``(label, q, qdot)``; coords = (name, lo, hi, dependent)."""
    rng = np.random.default_rng(SEED)
    indep = [c for c in coords if not c[3]]
    yield "default_pose_zero_rates", {}, {}
    for k in range(n):
        planar = k % 2 == 0
        q, qd = {}, {}
        for name, lo, hi, _ in indep:
            if name == "pelvis_tx":
                lo, hi = -1.0, 1.0
            elif name == "pelvis_ty":
                lo, hi = 0.8, 1.1
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            if planar and name in OUT_OF_PLANE:
                q[name], qd[name] = 0.0, 0.0
                continue
            q[name] = float(mid + 0.8 * half * rng.uniform(-1, 1))
            qd[name] = float(rng.normal(0.0, 3.0 if name not in ("pelvis_tx", "pelvis_ty") else 1.5))
        yield (f"synthetic_{k}_{'sagittal_only' if planar else 'with_out_of_plane'}", q, qd)


def main() -> None:
    import opensim as osim

    model = osim.Model(str(MODEL))
    state = model.initSystem()
    cs = model.getCoordinateSet()
    coords = []
    for i in range(cs.getSize()):
        c = cs.get(i)
        coords.append((c.getName(), c.getRangeMin(), c.getRangeMax(), bool(c.isDependent(state))))
    couplers = {}
    for i in range(model.getConstraintSet().getSize()):
        con = osim.CoordinateCouplerConstraint.safeDownCast(model.getConstraintSet().get(i))
        couplers[con.getDependentCoordinateName()] = con.getIndependentCoordinateNames().get(0)

    matter = model.getMatterSubsystem()
    stations = []
    cg = model.getContactGeometrySet()
    for i in range(cg.getSize()):
        g = cg.get(i)
        if g.getConcreteClassName() == "ContactSphere":
            stations.append((g.getName(), g.getFrame().getName(), g.get_location().to_numpy()))

    def set_state(q, qd):
        for name, *_ in coords:
            c = cs.get(name)
            c.setValue(state, q.get(name, c.getDefaultValue()), False)
            c.setSpeedValue(state, qd.get(name, 0.0))
        for dep, ind in couplers.items():  # identity LinearFunction couplers
            cs.get(dep).setValue(state, cs.get(ind).getValue(state), False)
            cs.get(dep).setSpeedValue(state, cs.get(ind).getSpeedValue(state))
        model.realizeVelocity(state)

    records = []
    for label, q, qd in synthetic_states(coords, 6):
        set_state(q, qd)
        bodies = {}
        for i in range(model.getBodySet().getSize()):
            b = model.getBodySet().get(i)
            tr = b.getTransformInGround(state)
            rot = tr.R().asMat33()
            bodies[b.getName()] = {
                "R_OB": [[rot.get(r, c) for c in range(3)] for r in range(3)],
                "p_OB_m": tr.p().to_numpy().tolist(),
                "omega_O_rad_s": b.getAngularVelocityInGround(state).to_numpy().tolist(),
            }
        st = {}
        for name, frame, loc in stations:
            f = model.getBodySet().get(frame)
            st[name] = {
                "body": frame,
                "location_m": loc.tolist(),
                "position_O_m": f.findStationLocationInGround(state, osim.Vec3(*loc)).to_numpy().tolist(),
                "velocity_O_m_s": f.findStationVelocityInGround(state, osim.Vec3(*loc)).to_numpy().tolist(),
            }
        mom = matter.calcSystemCentralMomentum(state)
        record = {
            "label": label,
            "q": {name: cs.get(name).getValue(state) for name, *_ in coords},
            "qdot": {name: cs.get(name).getSpeedValue(state) for name, *_ in coords},
            "com_O_m": model.calcMassCenterPosition(state).to_numpy().tolist(),
            "com_velocity_O_m_s": model.calcMassCenterVelocity(state).to_numpy().tolist(),
            "central_angular_momentum_O_kg_m2_s": mom.get(0).to_numpy().tolist(),
            "linear_momentum_O_kg_m_s": mom.get(1).to_numpy().tolist(),
            "bodies": bodies,
            "stations": st,
        }
        # I_eff: unit pelvis_tilt rate, all other rates zero (central momentum z).
        set_state(q, {"pelvis_tilt": 1.0})
        record["I_eff_pelvis_tilt_kg_m2"] = matter.calcSystemCentralMomentum(state).get(0).to_numpy()[2]
        records.append(record)

    out = {
        "generator": "scripts/bio00_opensim_reference.py",
        "opensim_version": osim.GetVersionAndDate(),
        "python": sys.version.split()[0],
        "model_file": MODEL.name,
        "seed": SEED,
        "total_mass_kg": model.getTotalMass(state),
        "num_coordinates": cs.getSize(),
        "num_bodies": model.getBodySet().getSize(),
        "num_joints": model.getJointSet().getSize(),
        "nq": state.getNQ(),
        "nu": state.getNU(),
        "dependent_coordinates": couplers,
        "frame": "OpenSim model ground O: x forward, y up, z right; SI units",
        "states": records,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(records)} states)")


if __name__ == "__main__":
    main()
