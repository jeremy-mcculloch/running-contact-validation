"""DATA-00 (issue #56): manifest schema, path safety, uniqueness and sidecars.

All data are SYNTHETIC. No network, credentials or private data are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from running_contact_validation.datasets.manifest import (
    MANIFEST_COLUMNS,
    DatasetManifest,
    ManifestError,
    TrialRecord,
    check_repo_relative_path,
    manifest_json_schema,
    read_manifest,
    read_sidecar,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "data" / "synthetic_dataset"
H1 = "a" * 64
H2 = "b" * 64
H3 = "c" * 64


def rec(**kw) -> dict:
    base = {
        "manifest_schema_version": "rcv-dataset-manifest/1",
        "dataset_id": "syn",
        "subject_id": "S01",
        "trial_id": "T01",
        "original_filename": "T01.c3d",
        "raw_path": "raw_c3d/syn/S01/T01.c3d",
        "lfs_oid_sha256": H1,
        "sha256": H1,
        "size_bytes": 100,
        "metadata_provenance": "synthetic",
    }
    base.update(kw)
    return base


def csv_of(*rows: dict) -> str:
    return DatasetManifest.of(TrialRecord.model_validate(r) for r in rows).to_csv()


def test_synthetic_example_validates_and_matches_files():
    m = read_manifest(EXAMPLE / "manifest.csv")
    assert len(m.trials) == 2
    for t in m.trials:
        assert t.dataset_id == "syn_demo" and t.subject_id.startswith("SYN-")
        sc = read_sidecar(EXAMPLE / t.metadata_sidecar)
        assert (sc.trial_id, sc.sha256) == (t.trial_id, t.sha256)
        assert sc.analog_channel_mapping == {lab: None for lab in sc.technical.analog_labels}
        import hashlib

        data = (EXAMPLE / t.raw_path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == t.sha256 and len(data) == t.size_bytes


def test_csv_round_trip_and_unknowns_stay_none():
    m = DatasetManifest.from_csv(csv_of(rec()))
    t = m.trials[0]
    assert t.point_rate_hz is None and t.point_units is None and t.analog_rate_hz is None
    assert t.trial_type.value == "unknown" and t.review_status.value == "draft"
    assert DatasetManifest.from_csv(m.to_csv()) == m


@pytest.mark.parametrize(
    "bad",
    [
        {"sha256": "A" * 64, "lfs_oid_sha256": "A" * 64},  # uppercase
        {"sha256": "a" * 63, "lfs_oid_sha256": "a" * 63},  # short
        {"sha256": "g" * 64, "lfs_oid_sha256": "g" * 64},  # not hex
        {"lfs_oid_sha256": H2},  # OID disagrees with sha256
        {"size_bytes": 0},
        {"size_bytes": 3 * 1000**3},  # above the 2 GB LFS object limit
        {"point_rate_hz": -1.0},
        {"trial_type": "sprint"},
        {"coordinate_frame_status": "verified"},  # no evidence
        {"review_status": "ok"},
        {"subject_id": "Jane Doe"},
        {"manifest_schema_version": "rcv-dataset-manifest/2"},
        {"supersedes": "T01"},
        {"metadata_sidecar": "metadata/syn/S01/OTHER.json"},
        {"unexpected": "x"},
    ],
)
def test_invalid_records_rejected(bad):
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError / ManifestError
        TrialRecord.model_validate(rec(**bad))


@pytest.mark.parametrize("missing", ["sha256", "lfs_oid_sha256", "size_bytes", "raw_path", "metadata_provenance"])
def test_missing_required_fields_rejected(missing):
    text = csv_of(rec())
    lines = text.splitlines()
    idx = MANIFEST_COLUMNS.index(missing)
    cells = lines[1].split(",")
    cells[idx] = ""
    with pytest.raises(ManifestError, match=missing):
        DatasetManifest.from_csv(lines[0] + "\n" + ",".join(cells) + "\n")


@pytest.mark.parametrize(
    "path",
    [
        "/raw_c3d/syn/S01/T01.c3d",
        "raw_c3d/../S01/T01.c3d",
        "raw_c3d/syn/../../etc/T01.c3d",
        "raw_c3d\\syn\\S01\\T01.c3d",
        "C:raw_c3d/syn/S01/T01.c3d",
        "other/syn/S01/T01.c3d",
        "raw_c3d/syn/S01/T01.txt",
        "raw_c3d/syn//T01.c3d",
        "raw_c3d/syn/S01/.T01.c3d",
        "raw_c3d/syn/S01/a,b.c3d",
        "raw_c3d/syn/S01/T0[1].c3d",
        " raw_c3d/syn/S01/T01.c3d",
    ],
)
def test_unsafe_paths_rejected(path):
    with pytest.raises(ManifestError):
        check_repo_relative_path(path, root="raw_c3d", suffix=".c3d")
    with pytest.raises(Exception):  # noqa: B017
        TrialRecord.model_validate(rec(raw_path=path))


def test_noncanonical_path_rejected():
    with pytest.raises(Exception, match="raw_path must be"):
        TrialRecord.model_validate(rec(raw_path="raw_c3d/syn/S02/T01.c3d"))


def test_bad_filenames_rejected():
    for name in ["T01.C3D", "T01.trc", "sub/T01.c3d", "..c3d", "a,b.c3d"]:
        with pytest.raises(Exception):  # noqa: B017
            TrialRecord.model_validate(rec(original_filename=name, raw_path=f"raw_c3d/syn/S01/{name}"))


def test_duplicates_rejected():
    a = rec()
    with pytest.raises(ManifestError, match="duplicate trial ID"):
        DatasetManifest.from_csv(csv_of(a)[:-1] + "\n" + csv_of(rec(sha256=H2, lfs_oid_sha256=H2, original_filename="X.c3d", raw_path="raw_c3d/syn/S01/X.c3d")).splitlines()[1] + "\n")
    rows = [a, rec(trial_id="T02", sha256=H2, lfs_oid_sha256=H2, original_filename="t01.c3d", raw_path="raw_c3d/syn/S01/t01.c3d")]
    with pytest.raises(ManifestError, match="duplicate raw_path"):
        DatasetManifest.of(TrialRecord.model_validate(r) for r in rows)
    rows = [a, rec(trial_id="T02", original_filename="T02.c3d", raw_path="raw_c3d/syn/S01/T02.c3d")]
    with pytest.raises(ManifestError, match="identical content"):
        DatasetManifest.of(TrialRecord.model_validate(r) for r in rows)


def test_same_trial_id_in_different_datasets_allowed_and_supersedes_checked():
    rows = [rec(), rec(dataset_id="syn2", raw_path="raw_c3d/syn2/S01/T01.c3d", sha256=H2, lfs_oid_sha256=H2)]
    DatasetManifest.of(TrialRecord.model_validate(r) for r in rows)
    v2 = rec(trial_id="T01v2", original_filename="T01_v2.c3d", raw_path="raw_c3d/syn/S01/T01_v2.c3d",
             sha256=H3, lfs_oid_sha256=H3, supersedes="T01")  # fmt: skip
    DatasetManifest.of(TrialRecord.model_validate(r) for r in [rec(), v2])
    with pytest.raises(ManifestError, match="supersedes unknown"):
        DatasetManifest.of([TrialRecord.model_validate(v2)])


def test_header_must_match_exactly():
    text = csv_of(rec()).replace("review_status", "status")
    with pytest.raises(ManifestError, match="header mismatch"):
        DatasetManifest.from_csv(text)


def test_selection():
    rows = [
        rec(),
        rec(trial_id="T02", original_filename="T02.c3d", raw_path="raw_c3d/syn/S01/T02.c3d", sha256=H2, lfs_oid_sha256=H2),
        rec(subject_id="S02", trial_id="T03", original_filename="T03.c3d", raw_path="raw_c3d/syn/S02/T03.c3d", sha256=H3, lfs_oid_sha256=H3),
    ]
    m = DatasetManifest.of(TrialRecord.model_validate(r) for r in rows)
    assert [t.trial_id for t in m.select(dataset="syn", subject="S01")] == ["T01", "T02"]
    assert [t.trial_id for t in m.select(dataset="syn", trials=["T03"])] == ["T03"]
    with pytest.raises(ManifestError, match="requires"):
        m.select()
    with pytest.raises(ManifestError, match="not in manifest"):
        m.select(dataset="syn", trials=["T99"])
    with pytest.raises(ManifestError, match="matches no"):
        m.select(dataset="other")


def test_sidecar_rejects_identifiers_and_unknown_mapping_labels(tmp_path):
    base = json.loads((EXAMPLE / "metadata/syn_demo/SYN-S01/SYN-S01-run01.json").read_text())
    for key in ("name", "date_of_birth", "email"):
        bad = dict(base, notes=None)
        bad["extra"] = {key: "x"}
        p = tmp_path / "s.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ManifestError, match="identifier"):
            read_sidecar(p)
    bad = dict(base, analog_channel_mapping={"NotAChannel": "soleus"})
    p.write_text(json.dumps(bad))
    with pytest.raises(ManifestError, match="unknown analog labels"):
        read_sidecar(p)


def test_json_schema_export():
    s = manifest_json_schema()
    assert set(s["manifest_row"]["properties"]) == set(MANIFEST_COLUMNS)
    assert "technical" in s["metadata_sidecar"]["properties"]
