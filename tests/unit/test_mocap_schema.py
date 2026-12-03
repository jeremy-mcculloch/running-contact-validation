"""BIO-01 unit tests: motion-capture prediction-input schema and adapters.

Independent checks of (i) round-trip serialization of known synthetic marker
trajectories (native .npz and TRC), (ii) explicit, exact unit conversion,
(iii) frame re-expression against an independently written rotation matrix,
(iv) rejection or documented status of missing samples, duplicate/aliased
labels and non-monotonic or nonuniform timestamps, and (v) metadata
validation. All data are SYNTHETIC. Units: m, mm, cm, s, ms, kg.
"""

import dataclasses

import numpy as np
import pytest

from running_contact_validation.biomechanics.mocap import (
    PROJECT_FRAME,
    SCHEMA_VERSION,
    AnthropometricMeasurement,
    DataProvenance,
    DuplicateMarkerError,
    FrameDeclaration,
    MarkerAliasMap,
    MarkerTrial,
    MocapSchemaError,
    SubjectAnthropometry,
    TimestampError,
    TrialMetadata,
    UnitError,
    convert_length,
    convert_time,
)
from running_contact_validation.biomechanics.mocap_adapters import (
    LabExport,
    PointChannel,
    marker_trial_from_export,
    read_trc,
    write_trc,
)

LABELS = ("RASI", "LASI", "RHEE", "RTOE")
RATE = 200.0  # Hz


def known_positions_mm(t: np.ndarray) -> np.ndarray:
    """Analytic synthetic trajectories [mm]: offsets + phase-shifted sinusoids."""
    n = len(LABELS)
    base = np.array(
        [
            [100.0, 950.0, 120.0],
            [100.0, 950.0, -120.0],
            [-50.0, 80.0, 90.0],
            [150.0, 30.0, 95.0],
        ]
    )
    phase = np.linspace(0.0, np.pi, n)
    amp = np.array([12.5, 33.0, 7.25])
    w = 2.0 * np.pi * 1.4
    return base[None] + amp[None, None] * np.sin(
        w * t[:, None, None] + phase[None, :, None]
    )


def metadata(**kw):
    d = {
        "trial_id": "SYN-T01",
        "subject_id": "SYN-S01",
        "mode": "treadmill",
        "belt_speed_m_s": 3.5,
        "nominal_speed_m_s": 3.5,
        "speed_source": "treadmill_setting",
        "shoe_id": "SHOE-A",
        "capture_system": "synthetic",
    }
    d.update(kw)
    return TrialMetadata(**d)


def anthropometry(**kw):
    d = {
        "subject_id": "SYN-S01",
        "body_mass_kg": 70.0,
        "height_m": 1.78,
        "mass_source": "scale",
        "height_source": "stadiometer",
        "measurements": (AnthropometricMeasurement("leg_length_r", 0.92, "m", "tape"),),
    }
    d.update(kw)
    return SubjectAnthropometry(**d)


# Typical z-up capture frame: X forward, Y left, Z up (right-handed).
ZUP = FrameDeclaration("vicon_lab", ("forward", "left", "up"), "treadmill centre")


def make_trial(n=41, **kw):
    t = np.arange(n) / RATE
    d = {
        "metadata": metadata(),
        "anthropometry": anthropometry(),
        "frame": ZUP,
        "marker_labels": LABELS,
        "timestamps": t,
        "positions": known_positions_mm(t),
        "position_unit": "mm",
        "time_unit": "s",
        "nominal_rate_hz": RATE,
    }
    d.update(kw)
    return MarkerTrial(**d)


def assert_trials_identical(a: MarkerTrial, b: MarkerTrial):
    assert a.header_dict() == b.header_dict()
    assert a.timestamps.tobytes() == b.timestamps.tobytes()
    np.testing.assert_array_equal(a.positions, b.positions)  # NaN == NaN here
    assert np.array_equal(np.isnan(a.positions), np.isnan(b.positions))


# ---------------------------------------------------------------- round trip


def test_npz_round_trip_is_bitwise(tmp_path):
    trial = make_trial()
    path = tmp_path / "trial.npz"
    trial.save(path)
    back = MarkerTrial.load(path)
    assert_trials_identical(trial, back)
    assert back.content_sha256() == trial.content_sha256()
    assert back.schema_version == SCHEMA_VERSION
    # Raw samples equal the analytic generator exactly (nothing processed).
    np.testing.assert_array_equal(back.positions, known_positions_mm(trial.timestamps))


def test_npz_round_trip_preserves_missing_samples_and_nonuniform_time():
    t = np.array([0.0, 0.005, 0.010, 0.020, 0.025])  # one dropped frame
    p = known_positions_mm(t)
    p[1, 2, :] = np.nan
    p[:, 3, :] = np.nan  # fully missing marker
    trial = make_trial(timestamps=t, positions=p)
    back = MarkerTrial.from_npz_bytes(trial.to_npz_bytes())
    assert_trials_identical(trial, back)
    st = back.data_status()
    assert st.time_base == "nonuniform"
    assert st.irregular_intervals == (2,)
    assert st.missing_per_marker == {"RASI": 0, "LASI": 0, "RHEE": 1, "RTOE": 5}
    assert st.fully_missing_markers == ("RTOE",)
    assert st.n_missing_samples == 6 and not st.complete
    assert back.missing[1, 2] and not back.missing[0, 2]


def test_trc_round_trip_is_exact(tmp_path):
    t = np.arange(25) / RATE
    p = known_positions_mm(t)
    p[3, 0, :] = np.nan
    trial = make_trial(timestamps=t, positions=p)
    path = tmp_path / "trial.trc"
    write_trc(trial, path)
    exp = read_trc(path)
    assert exp.source_kind == "trc" and len(exp.source_sha256) == 64
    back = marker_trial_from_export(
        exp, metadata=trial.metadata, anthropometry=trial.anthropometry, frame=ZUP
    )
    assert back.marker_labels == LABELS
    assert back.position_unit == "mm" and back.nominal_rate_hz == RATE
    assert back.timestamps.tobytes() == t.tobytes()
    np.testing.assert_array_equal(back.positions, p)
    assert back.provenance.source_kind == "trc"
    assert back.provenance.ignored_channels == ()


def test_trc_hand_written_file_with_missing_fields(tmp_path):
    text = (
        "PathFileType\t4\t(X/Y/Z)\tx.trc\n"
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
        "OrigDataStartFrame\tOrigNumFrames\n"
        "100\t100\t3\t2\tm\t100\t1\t3\n"
        "Frame#\tTime\tA\t\t\tB\t\t\n"
        "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n"
        "\n"
        "1\t0.00\t1.0\t2.0\t3.0\t4.0\t5.0\t6.0\n"
        "2\t0.01\t1.5\t2.5\t3.5\t\t\t\n"
        "3\t0.02\t2.0\t3.0\t4.0\n"
    )
    path = tmp_path / "x.trc"
    path.write_text(text)
    exp = read_trc(path)
    assert [c.label for c in exp.channels] == ["A", "B"]
    np.testing.assert_array_equal(exp.timestamps, [0.0, 0.01, 0.02])
    np.testing.assert_array_equal(exp.points[0], [[1, 2, 3], [4, 5, 6]])
    assert np.isnan(exp.points[1, 1]).all() and np.isnan(exp.points[2, 1]).all()


def test_trc_rejects_invalid_unit(tmp_path):
    trial = make_trial(n=3)
    path = tmp_path / "t.trc"
    write_trc(trial, path)
    path.write_text(path.read_text().replace("\tmm\t", "\tinches\t"))
    with pytest.raises(UnitError):
        read_trc(path)


# ---------------------------------------------------------------- units


def test_unit_conversion_is_explicit_and_exact():
    trial = make_trial()
    with pytest.raises(UnitError):
        trial.require_si()
    si = trial.in_units("m", "s")
    assert si.require_si() is si
    assert trial.position_unit == "mm"  # original untouched
    # Independent reference: correctly rounded division by 1000.
    assert (
        si.positions.tobytes()
        == (known_positions_mm(trial.timestamps) / 1000.0).tobytes()
    )
    cm = trial.in_units("cm", "ms")
    np.testing.assert_allclose(cm.positions, trial.positions / 10.0, rtol=0, atol=0)
    np.testing.assert_array_equal(cm.timestamps, trial.timestamps * 1000.0)
    back = cm.in_units("mm", "s")
    np.testing.assert_allclose(back.positions, trial.positions, rtol=4e-16)
    np.testing.assert_allclose(back.timestamps, trial.timestamps, rtol=4e-16)
    # Status is computed in seconds regardless of the stored time unit.
    assert cm.data_status().nominal_period_s == pytest.approx(1 / RATE)
    assert cm.data_status().time_base == "uniform"


def test_unit_conversion_factors():
    np.testing.assert_array_equal(
        convert_length([1.0, 2.5], "m", "mm"), [1000.0, 2500.0]
    )
    np.testing.assert_array_equal(convert_length([1500.0], "mm", "m"), [1.5])
    np.testing.assert_array_equal(convert_length([150.0], "cm", "m"), [1.5])
    np.testing.assert_array_equal(convert_length([1.5], "cm", "mm"), [15.0])
    np.testing.assert_array_equal(convert_time([250.0], "ms", "s"), [0.25])
    assert np.isnan(convert_length([np.nan], "mm", "m")[0])


@pytest.mark.parametrize("unit", ["MM", "in", "meters", "", "um"])
def test_invalid_position_units_rejected(unit):
    with pytest.raises(UnitError):
        make_trial(position_unit=unit)
    with pytest.raises(UnitError):
        convert_length([1.0], unit, "m")


def test_invalid_time_unit_rejected():
    with pytest.raises(UnitError):
        make_trial(time_unit="frames")


def test_anthropometric_measurement_must_be_si():
    with pytest.raises(UnitError):
        AnthropometricMeasurement("leg_length_r", 920.0, "mm", "tape")


# ---------------------------------------------------------------- frames


def test_project_frame_re_expression_matches_rotation_matrix():
    trial = make_trial()
    lab = trial.in_project_frame()
    assert lab.frame.is_project_frame and lab.frame.origin == ZUP.origin
    # Independent mapping: source (X fwd, Y left, Z up) -> L (x fwd, y up, z right)
    R = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    np.testing.assert_array_equal(lab.positions, trial.positions @ R.T)
    assert np.array_equal(trial.frame.matrix_to_project(), R)
    # Applying it to a project-frame trial is the identity.
    assert lab.in_project_frame().positions.tobytes() == lab.positions.tobytes()


def test_backward_running_frame():
    # Overground run toward lab -X with Y up: X backward, Y up, Z left.
    f = FrameDeclaration("lab", ("backward", "up", "left"))
    p = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(f.matrix_to_project() @ p, [-1.0, 2.0, -3.0])


@pytest.mark.parametrize(
    "dirs",
    [
        ("forward", "up", "left"),  # left-handed
        ("forward", "forward", "up"),  # repeated
        ("forward", "backward", "up"),  # degenerate
        ("forward", "up"),  # too few
        ("north", "up", "right"),  # unknown word
    ],
)
def test_invalid_frames_rejected(dirs):
    with pytest.raises(MocapSchemaError):
        FrameDeclaration("bad", dirs)


def test_project_frame_constant():
    assert PROJECT_FRAME.is_project_frame
    np.testing.assert_array_equal(PROJECT_FRAME.matrix_to_project(), np.eye(3))


# ---------------------------------------------------------------- timestamps


@pytest.mark.parametrize(
    "t",
    [
        [0.0, 0.01, 0.01, 0.02],  # duplicate
        [0.0, 0.02, 0.01, 0.03],  # out of order
        [0.0, 0.01, np.nan, 0.03],  # missing timestamp
        [0.0, 0.01, np.inf, 0.03],
    ],
)
def test_non_monotonic_or_missing_timestamps_rejected(t):
    t = np.array(t)
    with pytest.raises(TimestampError):
        make_trial(timestamps=t, positions=np.zeros((t.size, len(LABELS), 3)))


def test_uniform_time_base_status_and_tolerance():
    trial = make_trial()
    st = trial.data_status()
    assert st.time_base == "uniform" and st.irregular_intervals == ()
    assert st.max_interval_deviation_s < 1e-15
    # Jitter of 1e-5 s at 200 Hz: uniform at rtol 1e-2, nonuniform at 1e-3.
    t = np.arange(10) / RATE
    t[5] += 1e-5
    j = make_trial(timestamps=t, positions=known_positions_mm(t))
    assert j.data_status(rtol=1e-2).time_base == "uniform"
    assert j.data_status().irregular_intervals == (4, 5)


def test_declared_rate_inconsistent_with_timestamps_is_flagged():
    trial = make_trial(nominal_rate_hz=100.0)
    st = trial.data_status()
    assert st.time_base == "nonuniform"
    assert len(st.irregular_intervals) == trial.n_frames - 1


def test_no_declared_rate_uses_median_interval():
    st = make_trial(nominal_rate_hz=None).data_status()
    assert st.time_base == "uniform" and st.nominal_period_s == pytest.approx(1 / RATE)


def test_single_frame_trial():
    st = make_trial(n=1).data_status()
    assert st.time_base == "single_frame"


# ---------------------------------------------------------------- missing samples


def test_partial_nan_sample_rejected():
    p = known_positions_mm(np.arange(5) / RATE)
    p[2, 1, 0] = np.nan
    with pytest.raises(MocapSchemaError, match="partially missing"):
        make_trial(n=5, positions=p)


def test_infinite_position_rejected():
    p = known_positions_mm(np.arange(5) / RATE)
    p[2, 1, 0] = np.inf
    with pytest.raises(MocapSchemaError):
        make_trial(n=5, positions=p)


def test_wrong_shape_rejected():
    with pytest.raises(MocapSchemaError):
        make_trial(n=5, positions=np.zeros((5, 3, 3)))


def test_arrays_are_read_only_copies():
    t = np.arange(5) / RATE
    p = known_positions_mm(t)
    trial = make_trial(timestamps=t, positions=p)
    p[0, 0, 0] = -1.0
    assert trial.positions[0, 0, 0] != -1.0
    with pytest.raises(ValueError):
        trial.positions[0, 0, 0] = 0.0
    with pytest.raises(ValueError):
        trial.marker("RASI")[0, 0] = 0.0


def test_unit_conversion_and_frame_keep_missing_flags():
    p = known_positions_mm(np.arange(5) / RATE)
    p[1, 0, :] = np.nan
    trial = make_trial(n=5, positions=p)
    for other in (trial.in_units("m"), trial.in_project_frame()):
        np.testing.assert_array_equal(other.missing, trial.missing)


# ---------------------------------------------------------------- labels


@pytest.mark.parametrize(
    "labels",
    [
        ("RASI", "LASI", "RHEE", "RASI"),
        ("RASI", "LASI", "RHEE", "rasi"),
    ],
)
def test_duplicate_labels_rejected(labels):
    with pytest.raises(DuplicateMarkerError):
        make_trial(marker_labels=labels)


@pytest.mark.parametrize("bad", ["", " RASI", "RASI "])
def test_empty_or_padded_labels_rejected(bad):
    with pytest.raises(MocapSchemaError):
        make_trial(marker_labels=("A", "B", "C", bad))


def _export(labels, kinds=None, unit="mm", n=4):
    kinds = kinds or ["marker"] * len(labels)
    t = np.arange(n) / RATE
    pts = np.arange(n * len(labels) * 3, dtype=float).reshape(n, len(labels), 3)
    return LabExport(
        "lab_export",
        "synthetic",
        None,
        RATE,
        t,
        tuple(PointChannel(lab, k, unit) for lab, k in zip(labels, kinds)),
        pts,
    )


def _from(export, **kw):
    return marker_trial_from_export(
        export, metadata=metadata(), anthropometry=anthropometry(), frame=ZUP, **kw
    )


def test_aliases_are_applied_and_recorded():
    exp = _export(["L.ASIS", "R.ASIS ", "RHEE"])
    trial = _from(exp, aliases=MarkerAliasMap({"L.ASIS": "LASI", "R.ASIS": "RASI"}))
    assert trial.marker_labels == ("LASI", "RASI", "RHEE")
    assert trial.provenance.label_aliases == (("L.ASIS", "LASI"), ("R.ASIS ", "RASI"))
    np.testing.assert_array_equal(trial.positions, exp.points)


def test_alias_collision_rejected():
    exp = _export(["LASI", "L.ASIS"])
    with pytest.raises(DuplicateMarkerError):
        _from(exp, aliases=MarkerAliasMap({"L.ASIS": "LASI"}))


def test_alias_chain_and_strict_mode():
    with pytest.raises(MocapSchemaError, match="chain"):
        MarkerAliasMap({"A": "B", "B": "C"})
    with pytest.raises(MocapSchemaError):
        MarkerAliasMap({"A": "B", " A": "C"})
    with pytest.raises(MocapSchemaError, match="not in the alias map"):
        _from(_export(["A", "Z"]), aliases=MarkerAliasMap({"A": "B"}, strict=True))


def test_marker_selection_and_mixed_units():
    exp = _export(["A", "B", "C"])
    trial = _from(exp, markers=["C", "A"])
    assert trial.marker_labels == ("A", "C")
    np.testing.assert_array_equal(trial.positions, exp.points[:, [0, 2], :])
    assert ("B", "marker") in trial.provenance.ignored_channels
    with pytest.raises(MocapSchemaError):
        _from(exp, markers=["Q"])
    mixed = LabExport(
        "lab_export",
        "s",
        None,
        RATE,
        exp.timestamps,
        (
            PointChannel("A", "marker", "mm"),
            PointChannel("B", "marker", "m"),
            PointChannel("C", "marker", "mm"),
        ),
        exp.points,
    )
    with pytest.raises(UnitError):
        _from(mixed)


# ---------------------------------------------------------------- metadata


def test_metadata_mode_rules():
    with pytest.raises(MocapSchemaError):
        metadata(belt_speed_m_s=None)  # treadmill without belt speed
    with pytest.raises(MocapSchemaError):
        metadata(mode="overground")  # overground with belt speed
    og = metadata(mode="overground", belt_speed_m_s=None, speed_source="timing_gates")
    assert og.belt_speed_m_s is None
    with pytest.raises(MocapSchemaError):
        metadata(belt_speed_m_s=-1.0)
    with pytest.raises(MocapSchemaError):
        metadata(speed_source=None)
    with pytest.raises(MocapSchemaError):
        metadata(speed_source="force_plate")
    with pytest.raises(MocapSchemaError):
        metadata(mode="running")
    with pytest.raises(MocapSchemaError):
        metadata(subject_id="Jane Doe")


def test_anthropometry_rules():
    with pytest.raises(MocapSchemaError):
        anthropometry(body_mass_kg=0.0)
    with pytest.raises(MocapSchemaError):
        anthropometry(mass_source="force_plate")  # dynamic / unspecified: refused


def test_static_force_plate_weighing_accepted_for_mass_only():
    # Spec Section 34: static standing force-plate weighing may give m_subject.
    a = anthropometry(mass_source="force_plate_static")
    assert a.mass_source == "force_plate_static"
    m = AnthropometricMeasurement("body_mass_repeat", 70.1, "kg", "force_plate_static")
    assert m.source == "force_plate_static"
    with pytest.raises(MocapSchemaError, match="masses only"):
        anthropometry(height_source="force_plate_static")
    with pytest.raises(MocapSchemaError, match="masses only"):
        AnthropometricMeasurement("leg_length_r", 0.9, "m", "force_plate_static")


def test_anthropometry_rules_height_and_subject():
    with pytest.raises(MocapSchemaError):
        anthropometry(height_source=None)
    a = anthropometry(height_m=None, height_source=None, measurements=())
    assert a.height_m is None
    with pytest.raises(MocapSchemaError):
        make_trial(anthropometry=anthropometry(subject_id="SYN-S02"))


def test_closed_header_schema_rejects_unknown_fields_and_versions():
    trial = make_trial(n=3)
    h = trial.header_dict()
    h["metadata"]["surface"] = "track"
    with pytest.raises(MocapSchemaError, match="unexpected fields"):
        MarkerTrial.from_header(h, trial.timestamps, trial.positions)
    h = trial.header_dict()
    h["schema_version"] = "rcv-mocap-input/0"
    with pytest.raises(MocapSchemaError, match="schema_version"):
        MarkerTrial.from_header(h, trial.timestamps, trial.positions)
    with pytest.raises(MocapSchemaError):
        dataclasses.replace(trial, schema_version="x")


def test_provenance_validation():
    with pytest.raises(MocapSchemaError):
        DataProvenance("csv")
    with pytest.raises(MocapSchemaError):
        DataProvenance("trc", source_sha256="abc")
