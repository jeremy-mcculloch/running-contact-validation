"""Read-only technical inventory of local C3D files (researcher-run).

For each source file the inventory

* computes the SHA-256 and byte size of the **unmodified** bytes (the file is
  opened read-only; its hash and modification time are re-checked afterwards
  and any change aborts the inventory);
* reads technical metadata through the approved C3D reader
  :func:`~running_contact_validation.biomechanics.mocap_adapters.read_c3d`
  (spec Section 34 limits ``ezc3d`` use to that reader): point and analog
  rates, point/analog labels and units, frame count and first frame;
* emits a manifest draft (``review_status = draft``) plus one JSON sidecar
  per trial, with every unknown or ambiguous field left empty and listed in
  ``flags``.

It never infers anatomical marker meaning, trial type, coordinate-frame
status or channel-to-muscle mappings from labels. Vicon-style
``Subject:Marker`` label prefixes (which may contain a participant name) are
removed and flagged; the prefix itself is never written out. Analog sample
values and the ``EVENT`` section are never read into the outputs.

Identifiers (dataset, subject, trial) come from a researcher-supplied
mapping CSV with columns ``filename,subject_id,trial_id[,trial_type]``.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from ..biomechanics.mocap import MocapSchemaError, UnitError
from ..biomechanics.mocap_adapters import read_c3d
from .fetch import sha256_file
from .manifest import (
    LFS_MAX_OBJECT_BYTES,
    MANIFEST_SCHEMA_VERSION,
    SIDECAR_SCHEMA_VERSION,
    DatasetManifest,
    ManifestError,
    TechnicalMetadata,
    TrialMetadataSidecar,
    TrialRecord,
    TrialType,
    canonical_raw_path,
    canonical_sidecar_path,
)

__all__ = ["InventoryEntry", "InventoryResult", "inventory_c3d", "read_mapping", "run_inventory"]

INVENTORY_PROVENANCE = "rcv-inventory/1: technical fields read from the C3D header/parameters via read_c3d"
_MAPPING_REQUIRED = ("filename", "subject_id", "trial_id")


@dataclass
class InventoryEntry:
    record: TrialRecord
    sidecar: TrialMetadataSidecar
    source: Path
    flags: list[str] = field(default_factory=list)


@dataclass
class InventoryResult:
    entries: list[InventoryEntry]
    manifest: DatasetManifest

    def report(self) -> dict:
        return {
            "inventory": INVENTORY_PROVENANCE,
            "n_trials": len(self.entries),
            "total_bytes": sum(e.record.size_bytes for e in self.entries),
            "trials": [
                {
                    "dataset_id": e.record.dataset_id,
                    "subject_id": e.record.subject_id,
                    "trial_id": e.record.trial_id,
                    "original_filename": e.record.original_filename,
                    "size_bytes": e.record.size_bytes,
                    "sha256": e.record.sha256,
                    "flags": e.flags,
                }
                for e in self.entries
            ],
        }


def read_mapping(path: Path) -> dict[str, dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or ())
        missing = [c for c in _MAPPING_REQUIRED if c not in cols]
        if missing:
            raise ManifestError(f"{path.name}: mapping CSV lacks columns {missing}")
        out: dict[str, dict[str, str]] = {}
        for row in reader:
            name = (row.get("filename") or "").strip()
            if name in out:
                raise ManifestError(f"{path.name}: filename {name!r} listed twice")
            out[name] = {k: (v or "").strip() for k, v in row.items() if k}
        return out


def _strip_prefixes(labels: tuple[str, ...]) -> tuple[tuple[str, ...], int]:
    out, n = [], 0
    for lab in labels:
        if ":" in lab:
            out.append(lab.split(":", 1)[1])
            n += 1
        else:
            out.append(lab)
    return tuple(out), n


def inventory_c3d(
    path: Path, *, dataset_id: str, subject_id: str, trial_id: str, trial_type: str = "unknown"
) -> InventoryEntry:
    """Inventory one C3D file without modifying it."""
    path = Path(path)
    st0 = path.stat()
    digest0, size0 = sha256_file(path)
    flags: list[str] = []
    if size0 > LFS_MAX_OBJECT_BYTES:
        raise ManifestError(f"{path.name}: {size0} B exceeds the 2 GB Git LFS object limit")

    tech: dict = {}
    try:
        try:
            exp = read_c3d(path)
            declared = True
        except UnitError:
            # The file declares no POINT:UNITS. Read the structure with a
            # placeholder, but record the unit as unknown (never assumed).
            exp = read_c3d(path, marker_unit="m")
            declared = False
            flags.append("point_units_not_declared")
        labels, n_pref = _strip_prefixes(tuple(c.label for c in exp.channels))
        if n_pref:
            flags.append(f"label_prefix_removed:{n_pref}_labels_review_for_identifiers")
        marker_units = {c.unit for c in exp.channels if c.kind in ("marker", "virtual_marker")}
        point_units = marker_units.pop() if declared and len(marker_units) == 1 else None
        tech = {
            "point_rate_hz": exp.point_rate_hz,
            "n_frames": int(exp.points.shape[0]),
            "first_frame": round(float(exp.timestamps[0]) * exp.point_rate_hz) if exp.points.shape[0] else None,
            "point_units": point_units,
            "point_labels": labels,
            "point_kinds": tuple(c.kind for c in exp.channels),
        }
        if exp.analog is not None:
            a_labels, a_pref = _strip_prefixes(tuple(exp.analog.labels))
            if a_pref:
                flags.append(f"analog_label_prefix_removed:{a_pref}")
            rate = exp.analog.rate_hz
            tech["analog_rate_hz"] = rate if math.isfinite(rate) and rate > 0 else None
            tech["analog_labels"] = a_labels
            tech["analog_units"] = tuple(exp.analog.units)
            if tech["analog_rate_hz"] is None:
                flags.append("analog_rate_unknown")
            if any(u in ("", "unknown") for u in exp.analog.units):
                flags.append("analog_units_incomplete")
        else:
            flags.append("no_analog_channels")
    except (MocapSchemaError, UnitError, OSError, RuntimeError, ValueError) as exc:
        flags.append(f"c3d_read_failed:{type(exc).__name__}")
        tech = {}

    # Re-check that the source was not modified by reading it.
    st1 = path.stat()
    digest1, size1 = sha256_file(path)
    if (digest1, size1, st1.st_mtime_ns) != (digest0, size0, st0.st_mtime_ns):
        raise ManifestError(f"{path.name} changed while being inventoried; aborting")

    flags += [
        "force_platform_metadata_not_extracted",
        "coordinate_frame_unknown",
        "analog_channel_mapping_unknown",
    ]
    if trial_type == "unknown":
        flags.append("trial_type_unknown")
    analog_units = tech.get("analog_units") or ()
    uniq = sorted({u for u in analog_units if u and u != "unknown"})
    record = TrialRecord(
        manifest_schema_version=MANIFEST_SCHEMA_VERSION,
        dataset_id=dataset_id,
        subject_id=subject_id,
        trial_id=trial_id,
        original_filename=path.name,
        raw_path=canonical_raw_path(dataset_id, subject_id, path.name),
        lfs_oid_sha256=digest0,
        sha256=digest0,
        size_bytes=size0,
        point_rate_hz=tech.get("point_rate_hz"),
        analog_rate_hz=tech.get("analog_rate_hz"),
        point_units=tech.get("point_units"),
        analog_units=(uniq[0] if len(uniq) == 1 else ("mixed" if uniq else None)),
        trial_type=TrialType(trial_type),
        metadata_sidecar=canonical_sidecar_path(dataset_id, subject_id, trial_id),
        metadata_provenance=INVENTORY_PROVENANCE,
    )
    sidecar = TrialMetadataSidecar(
        sidecar_schema_version=SIDECAR_SCHEMA_VERSION,
        dataset_id=dataset_id,
        subject_id=subject_id,
        trial_id=trial_id,
        sha256=digest0,
        technical=TechnicalMetadata(**tech),
        analog_channel_mapping={lab: None for lab in tech.get("analog_labels", ())},
        flags=tuple(flags),
        provenance=INVENTORY_PROVENANCE,
    )
    return InventoryEntry(record, sidecar, path, flags)


def run_inventory(
    source_dir: Path, mapping_csv: Path, *, dataset_id: str, out_dir: Path
) -> InventoryResult:
    """Inventory every ``*.c3d`` in ``source_dir`` (non-recursive) listed in the mapping.

    Writes ``out_dir/manifest_draft.csv``, ``out_dir/metadata/...`` sidecars and
    ``out_dir/inventory_report.json``. ``out_dir`` must not be inside
    ``source_dir`` (sources are never written to).
    """
    source_dir = Path(source_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir == source_dir or out_dir.is_relative_to(source_dir):
        raise ManifestError("out_dir must not be inside the source directory")
    mapping = read_mapping(Path(mapping_csv))
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() == ".c3d")
    unmapped = [p.name for p in files if p.name not in mapping]
    if unmapped:
        raise ManifestError(f"C3D files without a mapping row: {unmapped}")
    absent = sorted(set(mapping) - {p.name for p in files})
    if absent:
        raise ManifestError(f"mapping rows without a C3D file: {absent}")
    entries = []
    for p in files:
        m = mapping[p.name]
        entries.append(
            inventory_c3d(
                p,
                dataset_id=dataset_id,
                subject_id=m["subject_id"],
                trial_id=m["trial_id"],
                trial_type=m.get("trial_type") or "unknown",
            )
        )
    manifest = DatasetManifest.of((e.record for e in entries), source="inventory")
    result = InventoryResult(entries, manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest_draft.csv").write_text(manifest.to_csv(), encoding="utf-8")
    for e in entries:
        assert e.record.metadata_sidecar is not None
        sc = out_dir / e.record.metadata_sidecar
        sc.parent.mkdir(parents=True, exist_ok=True)
        sc.write_text(e.sidecar.to_json(), encoding="utf-8")
    (out_dir / "inventory_report.json").write_text(
        json.dumps(result.report(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
