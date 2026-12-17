"""DATA-00 (issue #56): read-only technical C3D inventory. SYNTHETIC files only."""

from __future__ import annotations

import pytest

pytest.importorskip("ezc3d")

from data00_fixtures import write_synthetic_c3d

from running_contact_validation.datasets.fetch import sha256_file
from running_contact_validation.datasets.inventory import inventory_c3d, run_inventory
from running_contact_validation.datasets.manifest import (
    ManifestError,
    read_manifest,
    read_sidecar,
)


def test_inventory_reads_without_modifying(tmp_path):
    p = write_synthetic_c3d(tmp_path / "SYN_run.c3d", seed=3, n=30)
    before = (sha256_file(p), p.stat().st_mtime_ns, p.stat().st_size)
    e = inventory_c3d(p, dataset_id="syn", subject_id="SYN-S01", trial_id="SYN-T1", trial_type="running")
    assert (sha256_file(p), p.stat().st_mtime_ns, p.stat().st_size) == before
    r, tech = e.record, e.sidecar.technical
    assert r.sha256 == r.lfs_oid_sha256 == before[0][0] and r.size_bytes == before[2]
    assert r.raw_path == "raw_c3d/syn/SYN-S01/SYN_run.c3d"
    assert r.point_rate_hz == 200.0 and r.analog_rate_hz == 1000.0
    assert r.point_units == "mm" and r.analog_units == "mixed"
    assert r.review_status.value == "draft" and r.coordinate_frame_status.value == "unknown"
    assert tech.n_frames == 30 and tech.first_frame == 0
    assert tech.point_labels == ("RHEE", "RTOE", "LASI", "LGroundReactionForce")
    assert tech.point_kinds == ("marker", "marker", "marker", "force")
    assert tech.analog_labels == ("EMG1", "Fz1") and tech.analog_units == ("V", "N")
    # channel meaning is never inferred from labels
    assert e.sidecar.analog_channel_mapping == {"EMG1": None, "Fz1": None}
    assert {"coordinate_frame_unknown", "analog_channel_mapping_unknown"} <= set(e.flags)


def test_unknown_values_flagged_not_invented(tmp_path):
    p = write_synthetic_c3d(tmp_path / "nounits.c3d", units=None, prefix="Participant Name:")
    e = inventory_c3d(p, dataset_id="syn", subject_id="S1", trial_id="T1")
    assert e.record.point_units is None
    assert e.record.trial_type.value == "unknown"
    assert "point_units_not_declared" in e.flags and "trial_type_unknown" in e.flags
    assert any(f.startswith("label_prefix_removed:3") for f in e.flags)
    # the (potentially identifying) prefix is never written out
    assert "Participant" not in e.sidecar.to_json()
    assert e.sidecar.technical.point_units is None


def test_unreadable_file_flagged(tmp_path):
    p = tmp_path / "broken.c3d"
    p.write_bytes(b"\x02\x50" + b"\x00" * 600)
    e = inventory_c3d(p, dataset_id="syn", subject_id="S1", trial_id="T1")
    assert any(f.startswith("c3d_read_failed") for f in e.flags)
    assert e.record.point_rate_hz is None and e.record.sha256 == sha256_file(p)[0]


def test_run_inventory_outputs_and_mapping_checks(tmp_path):
    src = tmp_path / "src"
    write_synthetic_c3d(src / "A.c3d", seed=1)
    write_synthetic_c3d(src / "B.c3d", seed=2)
    mapping = tmp_path / "map.csv"
    mapping.write_text("filename,subject_id,trial_id,trial_type\nA.c3d,S1,S1-A,static_calibration\nB.c3d,S1,S1-B,\n")
    out = tmp_path / "out"
    res = run_inventory(src, mapping, dataset_id="syn", out_dir=out)
    m = read_manifest(out / "manifest_draft.csv")
    assert m == res.manifest and [t.trial_id for t in m.trials] == ["S1-A", "S1-B"]
    assert [t.trial_type.value for t in m.trials] == ["static_calibration", "unknown"]
    for t in m.trials:
        assert read_sidecar(out / t.metadata_sidecar).sha256 == t.sha256
    assert (out / "inventory_report.json").is_file()
    assert sorted(p.name for p in src.iterdir()) == ["A.c3d", "B.c3d"]  # nothing written to sources

    mapping.write_text("filename,subject_id,trial_id\nA.c3d,S1,S1-A\n")
    with pytest.raises(ManifestError, match="without a mapping row"):
        run_inventory(src, mapping, dataset_id="syn", out_dir=out)
    mapping.write_text("filename,subject_id,trial_id\nA.c3d,S1,S1-A\nB.c3d,S1,S1-A\n")
    with pytest.raises(ManifestError, match="duplicate trial ID"):
        run_inventory(src, mapping, dataset_id="syn", out_dir=out)
    with pytest.raises(ManifestError, match="inside the source"):
        run_inventory(src, mapping, dataset_id="syn", out_dir=src / "out")
