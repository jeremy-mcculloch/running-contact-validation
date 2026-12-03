"""BIO-01 unit tests: C3D reading via ezc3d (spec Section 34).

Synthetic C3D files are written with ezc3d and read back with ``read_c3d``.
The tests check marker values and the time base exactly, missing samples
(NaN and negative residual), unit handling, classification of force, moment,
angle and COP points, analog routing, and that force data never reach the
prediction input. All data are SYNTHETIC.
"""

import numpy as np
import pytest

ezc3d = pytest.importorskip("ezc3d")

from running_contact_validation.biomechanics.mocap import (
    FrameDeclaration,
    ProhibitedChannelError,
    SubjectAnthropometry,
    TrialMetadata,
    UnitError,
)
from running_contact_validation.biomechanics.mocap_adapters import (
    marker_trial_from_export,
    read_c3d,
)
from running_contact_validation.validation.force_data import (
    ValidationAccessError,
    validation_record_from_export,
)

RATE = 200.0
N = 12
META = TrialMetadata("SYN-C01", "SYN-S01", "treadmill", belt_speed_m_s=3.0)
ANTH = SubjectAnthropometry("SYN-S01", 70.0, None, "force_plate_static")
ZUP = FrameDeclaration("lab", ("forward", "left", "up"))
LABELS = ("RHEE", "LGroundReactionForce", "RTOE", "LAnkleMoment", "LKneeAngles", "LCOP")


def marker_values():
    """Known trajectories [mm] that are exactly representable in float32."""
    t = np.arange(N)
    rhee = np.stack([100.0 + 0.5 * t, 80.0 + 0.25 * t, 50.0 - 0.125 * t], -1)
    rtoe = np.stack([250.0 - t, 30.0 + 0.0625 * t, 40.0 + 2.0 * t], -1)
    return rhee, rtoe


def write_c3d(path, *, units=("mm",), residual_invalid=None, nan_sample=None):
    c = ezc3d.c3d()
    pg = c["parameters"]["POINT"]
    pg["RATE"]["value"] = [RATE]
    pg["LABELS"]["value"] = LABELS
    pg["UNITS"]["value"] = list(units)
    rhee, rtoe = marker_values()
    pts = np.ones((4, len(LABELS), N))
    pts[:3, 0, :] = rhee.T
    pts[:3, 2, :] = rtoe.T
    rng = np.random.default_rng(1)
    for i in (1, 3, 4, 5):
        pts[:3, i, :] = rng.integers(-500, 500, size=(3, N))
    if nan_sample is not None:
        pts[:3, nan_sample[1], nan_sample[0]] = np.nan
    c["data"]["points"] = pts
    if residual_invalid is not None:
        res = np.zeros((1, len(LABELS), N))
        res[0, residual_invalid[1], residual_invalid[0]] = -1.0
        c["data"]["meta_points"] = {"residuals": res}
    c.add_parameter("POINT", "FORCES", ["LGroundReactionForce"])
    c.add_parameter("POINT", "FORCE_UNITS", ["N"])
    c.add_parameter("POINT", "MOMENTS", ["LAnkleMoment"])
    c.add_parameter("POINT", "MOMENT_UNITS", ["Nmm"])
    c.add_parameter("POINT", "ANGLES", ["LKneeAngles"])
    ag = c["parameters"]["ANALOG"]
    ag["RATE"]["value"] = [RATE * 5]
    ag["LABELS"]["value"] = ("Fz1", "Fx1")
    ag["UNITS"]["value"] = ["N", "N"]
    c["data"]["analogs"] = rng.normal(size=(1, 2, N * 5))
    c.write(str(path))
    return pts


def test_c3d_markers_read_exactly_and_force_points_classified(tmp_path):
    p = tmp_path / "trial.c3d"
    write_c3d(p)
    exp = read_c3d(p)
    kinds = {c.label: (c.kind, c.unit) for c in exp.channels}
    assert kinds == {
        "RHEE": ("marker", "mm"),
        "LGroundReactionForce": ("force", "N"),
        "RTOE": ("marker", "mm"),
        "LAnkleMoment": ("moment", "Nmm"),
        "LKneeAngles": ("model_output", "unknown"),
        "LCOP": ("force", "unknown"),  # unlisted, force-like label
    }
    assert exp.source_kind == "c3d" and len(exp.source_sha256) == 64
    assert exp.timestamps.tobytes() == (np.arange(N) / RATE).tobytes()
    trial = marker_trial_from_export(exp, metadata=META, anthropometry=ANTH, frame=ZUP)
    assert trial.marker_labels == ("RHEE", "RTOE")
    rhee, rtoe = marker_values()
    np.testing.assert_array_equal(trial.marker("RHEE"), rhee)
    np.testing.assert_array_equal(trial.marker("RTOE"), rtoe)
    assert trial.position_unit == "mm" and trial.nominal_rate_hz == RATE
    assert trial.data_status().time_base == "uniform" and trial.data_status().complete
    ignored = dict(trial.provenance.ignored_channels)
    assert ignored == {
        "LGroundReactionForce": "force",
        "LAnkleMoment": "moment",
        "LKneeAngles": "model_output",
        "LCOP": "force",
        "<analog channels>": "analog",
    }


def test_c3d_missing_samples_from_nan_and_negative_residual(tmp_path):
    p = tmp_path / "m.c3d"
    write_c3d(p, residual_invalid=(3, 0), nan_sample=(7, 2))
    trial = marker_trial_from_export(
        read_c3d(p), metadata=META, anthropometry=ANTH, frame=ZUP
    )
    expected = np.zeros((N, 2), bool)
    expected[3, 0] = expected[7, 1] = True
    np.testing.assert_array_equal(trial.missing, expected)
    assert trial.data_status().missing_per_marker == {"RHEE": 1, "RTOE": 1}


def test_c3d_unit_rules(tmp_path):
    p = tmp_path / "u.c3d"
    write_c3d(p, units=())
    with pytest.raises(UnitError, match="no POINT:UNITS"):
        read_c3d(p)
    exp = read_c3d(p, marker_unit="m")
    assert {c.unit for c in exp.channels if c.kind == "marker"} == {"m"}
    write_c3d(p)
    with pytest.raises(UnitError, match="contradicts"):
        read_c3d(p, marker_unit="m")
    write_c3d(p, units=("inches",))
    with pytest.raises(UnitError):
        marker_trial_from_export(
            read_c3d(p), metadata=META, anthropometry=ANTH, frame=ZUP
        )


def test_c3d_point_kind_overrides(tmp_path):
    p = tmp_path / "o.c3d"
    write_c3d(p)
    exp = read_c3d(p, point_kinds={"RTOE": "virtual_marker", "LCOP": "cop"})
    kinds = {c.label: c.kind for c in exp.channels}
    assert kinds["RTOE"] == "virtual_marker" and kinds["LCOP"] == "cop"
    trial = marker_trial_from_export(exp, metadata=META, anthropometry=ANTH, frame=ZUP)
    assert trial.marker_labels == ("RHEE",)
    with pytest.raises(Exception, match="not in the file"):
        read_c3d(p, point_kinds={"NOPE": "marker"})
    # Forcing a force channel to be a marker is still refused by the schema.
    exp = read_c3d(p, point_kinds={"LGroundReactionForce": "marker"})
    with pytest.raises(ProhibitedChannelError):
        marker_trial_from_export(exp, metadata=META, anthropometry=ANTH, frame=ZUP)


def test_c3d_force_data_only_via_validation_record(tmp_path):
    p = tmp_path / "f.c3d"
    pts = write_c3d(p)
    exp = read_c3d(p)
    assert exp.analog.labels == ("Fz1", "Fx1") and exp.analog.rate_hz == RATE * 5
    assert exp.analog.data.shape == (N * 5, 2)
    trial = marker_trial_from_export(exp, metadata=META, anthropometry=ANTH, frame=ZUP)
    blob = trial.to_npz_bytes()
    assert exp.analog.data[:, 0].tobytes() not in blob
    rec = validation_record_from_export(exp, trial_id="SYN-C01", analog_labels=("Fz1",))
    assert set(rec.channel_labels) == {
        "LGroundReactionForce",
        "LAnkleMoment",
        "LCOP",
        "Fz1",
    }
    with pytest.raises(ValidationAccessError):
        rec.read("Fz1", purpose="prediction")
    _, _, grf = rec.read("LGroundReactionForce", purpose="validation")
    np.testing.assert_array_equal(grf, pts[:3, 1, :].T)
