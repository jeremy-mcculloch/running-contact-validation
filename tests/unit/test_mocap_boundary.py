"""BIO-01 unit tests: force/COP channels cannot be read through the prediction input.

Demonstrates spec Section 1 separation for the mocap ingestion layer:
(i) the prediction schema has no force fields and refuses force-like labels,
measurement names, header fields and serialized arrays; (ii) the prediction
adapter routes only marker channels and never touches analog data (a sentinel
raises on any access); (iii) force channels are reachable only through the
validation-only record, with an explicit purpose; (iv) no prediction-side
package imports the validation package. All data are SYNTHETIC.
"""

import ast
import dataclasses
import io
import json
from pathlib import Path

import numpy as np
import pytest

import running_contact_validation
from running_contact_validation.biomechanics import mocap
from running_contact_validation.biomechanics.mocap import (
    AnthropometricMeasurement,
    FrameDeclaration,
    MarkerTrial,
    ProhibitedChannelError,
    SubjectAnthropometry,
    TrialMetadata,
    looks_like_force_channel,
)
from running_contact_validation.biomechanics.mocap_adapters import (
    AnalogChannels,
    LabExport,
    PointChannel,
    marker_trial_from_export,
)
from running_contact_validation.validation.force_data import (
    VALIDATION_PURPOSES,
    ValidationAccessError,
    validation_record_from_export,
)

RATE = 100.0
META = TrialMetadata(
    "SYN-T02",
    "SYN-S01",
    "overground",
    nominal_speed_m_s=4.0,
    speed_source="timing_gates",
)
ANTH = SubjectAnthropometry("SYN-S01", 65.0, None, "scale")
FRAME = FrameDeclaration("lab", ("forward", "up", "right"))


class _Untouchable:
    """Sentinel: any attribute access, iteration or array conversion fails."""

    def __getattribute__(self, name):
        raise AssertionError(f"prediction path accessed analog data ({name})")


def c3d_like_export(analog=None, n=6):
    """Vicon/C3D-like content: markers plus force/moment/COP/model-output points."""
    chans = (
        PointChannel("RHEE", "marker", "mm"),
        PointChannel("LGroundReactionForce", "force", "N"),
        PointChannel("RTOE", "marker", "mm"),
        PointChannel("LAnkleMoment", "moment", "N.mm"),
        PointChannel("COP1", "cop", "mm"),
        PointChannel("LKneeAngles", "model_output", "deg"),
    )
    pts = np.random.default_rng(0).normal(size=(n, len(chans), 3))
    return LabExport(
        "c3d", "synthetic.c3d", None, RATE, np.arange(n) / RATE, chans, pts, analog
    )


def test_prediction_route_imports_only_markers_and_never_reads_analog():
    exp = c3d_like_export(analog=_Untouchable())
    trial = marker_trial_from_export(
        exp, metadata=META, anthropometry=ANTH, frame=FRAME
    )
    assert trial.marker_labels == ("RHEE", "RTOE")
    np.testing.assert_array_equal(trial.positions, exp.points[:, [0, 2], :])
    assert dict(trial.provenance.ignored_channels) == {
        "LGroundReactionForce": "force",
        "LAnkleMoment": "moment",
        "COP1": "cop",
        "LKneeAngles": "model_output",
        "<analog channels>": "analog",
    }
    # Ignored channels leave only names; none of their samples is in the trial.
    blob = trial.to_npz_bytes()
    for i in (1, 3, 4, 5):
        assert exp.points[:, i, :].tobytes() not in blob


def test_marker_trial_has_no_force_fields():
    names = {f.name for f in dataclasses.fields(MarkerTrial)}
    names |= {n for n in dir(MarkerTrial) if not n.startswith("_")}
    assert not [n for n in names if looks_like_force_channel(n)], names
    for cls in (TrialMetadata, SubjectAnthropometry, AnthropometricMeasurement):
        assert not [
            f.name for f in dataclasses.fields(cls) if looks_like_force_channel(f.name)
        ]


@pytest.mark.parametrize(
    "label",
    [
        "GRF",
        "L_GRF",
        "LGroundReactionForce",
        "Force.Fx1",
        "Fz2",
        "fx",
        "COP",
        "LCOP",
        "CentreOfPressure",
        "FP1",
        "Mz1",
        "LAnkleMoment",
        "RAnklePower",
        "FootStrike",
        "Event_TD",
        "ToeOff",
        "ForcePlate1",
    ],
)
def test_mislabelled_force_channel_as_marker_is_refused(label):
    exp = LabExport(
        "c3d",
        "x",
        None,
        RATE,
        np.arange(3) / RATE,
        (PointChannel("RHEE", "marker", "mm"), PointChannel(label, "marker", "mm")),
        np.zeros((3, 2, 3)),
    )
    with pytest.raises(ProhibitedChannelError):
        marker_trial_from_export(exp, metadata=META, anthropometry=ANTH, frame=FRAME)


@pytest.mark.parametrize(
    "label",
    [
        "RASI",
        "LASI",
        "RHEE",
        "RTOE",
        "LFOREARM",
        "C7",
        "T10",
        "STRN",
        "CLAV",
        "RFHD",
        "LKNE",
        "RANK",
        "RMT5",
        "LPSI",
    ],
)
def test_ordinary_marker_labels_are_accepted(label):
    assert not looks_like_force_channel(label)


def test_force_like_anthropometric_measurement_refused():
    with pytest.raises(ProhibitedChannelError):
        AnthropometricMeasurement("static_grf_weight", 650.0, "kg", "scale")


def test_serialized_force_array_and_header_field_refused():
    trial = marker_trial_from_export(
        c3d_like_export(), metadata=META, anthropometry=ANTH, frame=FRAME
    )
    buf = io.BytesIO()
    np.savez(
        buf,
        schema=np.array(json.dumps(trial.header_dict())),
        timestamps=trial.timestamps,
        positions=trial.positions,
        grf=np.zeros((trial.n_frames, 3)),
    )
    with pytest.raises(ProhibitedChannelError):
        MarkerTrial.from_npz_bytes(buf.getvalue())
    h = trial.header_dict()
    h["metadata"]["cop_x"] = [0.1]
    with pytest.raises(ProhibitedChannelError):
        MarkerTrial.from_header(h, trial.timestamps, trial.positions)


def test_validation_record_requires_explicit_purpose():
    analog = AnalogChannels(
        ("Fz1", "EMG1"), ("N", "V"), 1000.0, np.arange(20, dtype=float).reshape(10, 2)
    )
    exp = c3d_like_export(analog=analog)
    rec = validation_record_from_export(exp, trial_id="SYN-T02", analog_labels=("Fz1",))
    assert set(rec.channel_labels) == {
        "LGroundReactionForce",
        "LAnkleMoment",
        "COP1",
        "Fz1",
    }
    for bad in (
        "prediction",
        "initialization",
        "scaling",
        "inverse_kinematics",
        "",
        None,
    ):
        with pytest.raises(ValidationAccessError):
            rec.read("Fz1", purpose=bad)
    unit, rate, data = rec.read("Fz1", purpose=VALIDATION_PURPOSES[0])
    assert (unit, rate) == ("N", 1000.0)
    np.testing.assert_array_equal(data, analog.data[:, 0])
    _, _, cop = rec.read("COP1", purpose="reporting")
    np.testing.assert_array_equal(cop, exp.points[:, 4, :])
    with pytest.raises(ValueError):
        data[0] = 1.0
    assert "Fz1" in repr(rec) and "array" not in repr(rec)


PREDICTION_PACKAGES = ("biomechanics", "contact", "dynamics", "fe", "solvers")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    pkg_parts = path.relative_to(
        Path(running_contact_validation.__file__).parent
    ).parts[:-1]
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ["running_contact_validation", *pkg_parts]
                base = base[: len(base) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
                out.add(mod)
                out |= {f"{mod}.{a.name}" for a in node.names}
            else:
                out.add(node.module or "")
    return out


def test_prediction_packages_never_import_validation_package():
    root = Path(running_contact_validation.__file__).parent
    offenders = []
    files = [p for pkg in PREDICTION_PACKAGES for p in (root / pkg).rglob("*.py")]
    assert any(p.name == "mocap.py" for p in files)
    for p in files:
        for mod in _imports(p):
            if mod.startswith("running_contact_validation.validation"):
                offenders.append((str(p.relative_to(root)), mod))
    assert not offenders, offenders
    # The import scanner itself detects a relative import of the package.
    probe = root / "biomechanics" / "mocap_adapters.py"
    assert "running_contact_validation.biomechanics.mocap" in _imports(probe)


def test_mocap_module_has_no_force_vocabulary_in_public_api():
    public = set(mocap.__all__)
    assert not [
        n
        for n in public
        if looks_like_force_channel(n)
        and "Prohibited" not in n
        and n not in ("PROHIBITED_CHANNEL_TOKENS", "looks_like_force_channel")
    ]
