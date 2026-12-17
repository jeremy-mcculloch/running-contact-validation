"""Versioned dataset manifest (schema ``rcv-dataset-manifest/1``).

One CSV row per immutable original C3D file in the private data repository.
The full field table and the rules for adding trials are in
``docs/data_handling.md`` §3. Design rules:

* **No invented values.** Every technical field that cannot be read from the
  file is optional; an empty CSV cell means *unknown* and stays ``None``.
* **Pseudonymous identifiers only** (``[A-Za-z0-9][A-Za-z0-9_.-]*``). Names,
  dates of birth and contact details never belong in the manifest.
* **Safe, canonical paths.** ``raw_path`` must equal
  ``raw_c3d/<dataset_id>/<subject_id>/<original_filename>``; absolute paths,
  ``..``, backslashes, other extensions and anything escaping the data
  repository are rejected.
* **One hash.** Git LFS uses the SHA-256 of the file bytes as the pointer OID,
  so ``lfs_oid_sha256`` and the independently computed ``sha256`` must be
  equal; downloaded bytes must reproduce both.
* **Uniqueness.** ``(dataset_id, trial_id)``, ``raw_path`` (case-insensitive)
  and ``sha256`` are each unique in a manifest.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable, Sequence
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

__all__ = [
    "LFS_MAX_OBJECT_BYTES",
    "MANIFEST_COLUMNS",
    "MANIFEST_SCHEMA_VERSION",
    "SIDECAR_SCHEMA_VERSION",
    "CoordinateFrameStatus",
    "DatasetManifest",
    "ManifestError",
    "ReviewStatus",
    "TrialMetadataSidecar",
    "TrialRecord",
    "TrialType",
    "canonical_raw_path",
    "canonical_sidecar_path",
    "check_repo_relative_path",
    "manifest_json_schema",
    "read_manifest",
    "read_sidecar",
]

MANIFEST_SCHEMA_VERSION = "rcv-dataset-manifest/1"
SIDECAR_SCHEMA_VERSION = "rcv-trial-metadata/1"

#: GitHub's documented maximum Git LFS object size on Free/Pro plans (2 GB).
#: Larger files are rejected at inventory time rather than failing at push.
LFS_MAX_OBJECT_BYTES = 2 * 1000**3

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
_ID_RE = re.compile(ID_PATTERN)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# Filenames: no separators, no leading dot, no commas (git-lfs --include lists
# are comma-separated), no glob metacharacters, no whitespace at the ends.
_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.+()-]*\.c3d$")
_PATH_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.+()-]*$")

RAW_ROOT = "raw_c3d"
METADATA_ROOT = "metadata"


class ManifestError(ValueError):
    """The manifest or a sidecar violates the schema or a uniqueness rule."""


class TrialType(str, Enum):
    static_calibration = "static_calibration"
    running = "running"
    other = "other"
    unknown = "unknown"


class CoordinateFrameStatus(str, Enum):
    unknown = "unknown"
    unverified = "unverified"
    verified = "verified"


class ReviewStatus(str, Enum):
    """``draft``: machine-generated, not yet checked by the researcher.
    ``reviewed``: checked; ``approved``: approved for upload/use."""

    draft = "draft"
    reviewed = "reviewed"
    approved = "approved"


def check_repo_relative_path(path: str, *, root: str, suffix: str) -> PurePosixPath:
    """Validate a repository-relative POSIX path under ``root/`` ending in ``suffix``.

    Rejects absolute paths, drive letters, backslashes, empty, ``.`` or ``..``
    components, hidden components and characters outside the allowlist.
    """
    if not isinstance(path, str) or not path:
        raise ManifestError("path must be a non-empty string")
    if "\\" in path or ":" in path or path.startswith("/") or path != path.strip():
        raise ManifestError(f"unsafe path {path!r}: must be a relative POSIX path")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ManifestError(f"unsafe path {path!r}: empty, '.' or '..' component")
    if parts[0] != root:
        raise ManifestError(f"path {path!r} must be rooted under {root}/")
    for p in parts:
        if not _PATH_PART_RE.match(p):
            raise ManifestError(f"path {path!r}: component {p!r} has disallowed characters")
    if not path.endswith(suffix):
        raise ManifestError(f"path {path!r} must end with {suffix!r}")
    return PurePosixPath(path)


def canonical_raw_path(dataset_id: str, subject_id: str, original_filename: str) -> str:
    return f"{RAW_ROOT}/{dataset_id}/{subject_id}/{original_filename}"


def canonical_sidecar_path(dataset_id: str, subject_id: str, trial_id: str) -> str:
    return f"{METADATA_ROOT}/{dataset_id}/{subject_id}/{trial_id}.json"


def _id_field(description: str) -> Any:
    return Field(pattern=ID_PATTERN, min_length=1, max_length=64, description=description)


class TrialRecord(BaseModel):
    """One immutable original C3D file. Empty optional fields mean *unknown*."""

    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=False)

    manifest_schema_version: Literal["rcv-dataset-manifest/1"]
    dataset_id: str = _id_field("Pseudonymous dataset identifier.")
    subject_id: str = _id_field("Pseudonymous subject identifier (no names).")
    trial_id: str = _id_field("Stable trial identifier, unique within the dataset.")
    supersedes: str | None = Field(
        default=None,
        pattern=ID_PATTERN,
        description="trial_id of an earlier version this re-export replaces (originals are never overwritten).",
    )
    original_filename: str = Field(description="Filename as exported by the lab system (.c3d).")
    raw_path: str = Field(description="raw_c3d/<dataset_id>/<subject_id>/<original_filename>.")
    lfs_oid_sha256: str = Field(description="Git LFS pointer OID (SHA-256 of the file bytes).")
    sha256: str = Field(description="Independently computed SHA-256 of the original bytes.")
    size_bytes: int = Field(gt=0, le=LFS_MAX_OBJECT_BYTES)
    point_rate_hz: float | None = Field(default=None, gt=0)
    analog_rate_hz: float | None = Field(default=None, gt=0)
    point_units: str | None = Field(default=None, max_length=16)
    analog_units: str | None = Field(default=None, max_length=64)
    coordinate_frame_status: CoordinateFrameStatus = CoordinateFrameStatus.unknown
    coordinate_frame_evidence: str | None = Field(
        default=None, max_length=256, description="Reference to calibration evidence (required if verified)."
    )
    trial_type: TrialType = TrialType.unknown
    metadata_sidecar: str | None = Field(
        default=None, description="metadata/<dataset_id>/<subject_id>/<trial_id>.json"
    )
    metadata_provenance: str = Field(min_length=1, max_length=256)
    review_status: ReviewStatus = ReviewStatus.draft

    @field_validator("lfs_oid_sha256", "sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not isinstance(v, str) or not _HEX64.match(v):
            raise ValueError("must be 64 lowercase hexadecimal characters (SHA-256)")
        return v

    @field_validator("original_filename")
    @classmethod
    def _filename(cls, v: str) -> str:
        if not _FILENAME_RE.match(v):
            raise ValueError(
                "must be a bare .c3d filename (letters, digits, ' _.+()-'; no separators or commas)"
            )
        return v

    @field_validator("point_units", "analog_units", "coordinate_frame_evidence", "supersedes")
    @classmethod
    def _blank_is_none(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None

    @model_validator(mode="after")
    def _consistency(self) -> TrialRecord:
        if self.lfs_oid_sha256 != self.sha256:
            raise ValueError(
                "lfs_oid_sha256 and sha256 disagree; the LFS OID is the SHA-256 of the file bytes"
            )
        check_repo_relative_path(self.raw_path, root=RAW_ROOT, suffix=".c3d")
        expected = canonical_raw_path(self.dataset_id, self.subject_id, self.original_filename)
        if self.raw_path != expected:
            raise ValueError(f"raw_path must be {expected!r}, got {self.raw_path!r}")
        if self.metadata_sidecar is not None:
            check_repo_relative_path(self.metadata_sidecar, root=METADATA_ROOT, suffix=".json")
            exp = canonical_sidecar_path(self.dataset_id, self.subject_id, self.trial_id)
            if self.metadata_sidecar != exp:
                raise ValueError(f"metadata_sidecar must be {exp!r}")
        if (
            self.coordinate_frame_status is CoordinateFrameStatus.verified
            and not self.coordinate_frame_evidence
        ):
            raise ValueError("coordinate_frame_status 'verified' requires coordinate_frame_evidence")
        if self.supersedes is not None and self.supersedes == self.trial_id:
            raise ValueError("a trial cannot supersede itself")
        return self

    @property
    def key(self) -> tuple[str, str]:
        return (self.dataset_id, self.trial_id)


MANIFEST_COLUMNS: tuple[str, ...] = tuple(TrialRecord.model_fields)


class DatasetManifest(BaseModel):
    """A validated set of :class:`TrialRecord` rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trials: tuple[TrialRecord, ...]

    @model_validator(mode="after")
    def _unique(self) -> DatasetManifest:
        seen_keys: set[tuple[str, str]] = set()
        seen_paths: set[str] = set()
        seen_hash: dict[str, str] = {}
        keys = {t.key for t in self.trials}
        for t in self.trials:
            if t.key in seen_keys:
                raise ValueError(f"duplicate trial ID {t.dataset_id}/{t.trial_id}")
            seen_keys.add(t.key)
            p = t.raw_path.casefold()
            if p in seen_paths:
                raise ValueError(f"duplicate raw_path {t.raw_path!r} (compared case-insensitively)")
            seen_paths.add(p)
            if t.sha256 in seen_hash:
                raise ValueError(
                    f"trials {seen_hash[t.sha256]} and {t.trial_id} have identical content (sha256)"
                )
            seen_hash[t.sha256] = t.trial_id
            if t.supersedes is not None and (t.dataset_id, t.supersedes) not in keys:
                raise ValueError(f"{t.trial_id} supersedes unknown trial {t.supersedes!r}")
        return self

    # -- selection ---------------------------------------------------------
    def select(
        self,
        *,
        dataset: str | None = None,
        subject: str | None = None,
        trials: Sequence[str] = (),
    ) -> list[TrialRecord]:
        """Trials matching all given filters. Unknown IDs raise; nothing selects everything."""
        if dataset is None and subject is None and not trials:
            raise ManifestError("select requires --dataset, --subject and/or --trial")
        out = [
            t
            for t in self.trials
            if (dataset is None or t.dataset_id == dataset)
            and (subject is None or t.subject_id == subject)
            and (not trials or t.trial_id in trials)
        ]
        missing = set(trials) - {t.trial_id for t in out}
        if missing:
            raise ManifestError(f"trial(s) not in manifest for this selection: {sorted(missing)}")
        if not out:
            raise ManifestError("selection matches no trials in the manifest")
        return out

    # -- CSV I/O -----------------------------------------------------------
    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        for t in self.trials:
            row = t.model_dump(mode="json")
            w.writerow({k: "" if row[k] is None else row[k] for k in MANIFEST_COLUMNS})
        return buf.getvalue()

    @classmethod
    def from_csv(cls, text: str, *, source: str = "manifest") -> DatasetManifest:
        reader = csv.DictReader(io.StringIO(text))
        header = tuple(reader.fieldnames or ())
        if header != MANIFEST_COLUMNS:
            missing = [c for c in MANIFEST_COLUMNS if c not in header]
            extra = [c for c in header if c not in MANIFEST_COLUMNS]
            raise ManifestError(
                f"{source}: header mismatch (missing {missing}, unexpected {extra}); "
                f"expected exactly {list(MANIFEST_COLUMNS)} in order"
            )
        rows = []
        for i, raw in enumerate(reader, start=2):
            if None in raw:
                raise ManifestError(f"{source} line {i}: too many fields")
            row = {k: (None if v is None or v.strip() == "" else v.strip()) for k, v in raw.items()}
            row = {k: v for k, v in row.items() if v is not None}
            try:
                rows.append(TrialRecord.model_validate(row))
            except ValidationError as exc:
                raise ManifestError(f"{source} line {i}: {_fmt(exc)}") from None
        return cls.of(rows, source=source)

    @classmethod
    def of(cls, trials: Iterable[TrialRecord], *, source: str = "manifest") -> DatasetManifest:
        try:
            return cls(trials=tuple(trials))
        except ValidationError as exc:
            raise ManifestError(f"{source}: {_fmt(exc)}") from None


def _fmt(exc: ValidationError) -> str:
    parts = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "record"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


def read_manifest(path: str | Path) -> DatasetManifest:
    path = Path(path)
    return DatasetManifest.from_csv(path.read_text(encoding="utf-8"), source=path.name)


# --------------------------------------------------------------------------
# JSON metadata sidecars
# --------------------------------------------------------------------------

#: Keys that would hold direct identifiers. Refused anywhere in a sidecar.
IDENTIFIER_KEYS = frozenset(
    {
        "name", "first_name", "last_name", "full_name", "surname", "given_name",
        "participant_name", "subject_name", "dob", "date_of_birth", "birth_date",
        "birthdate", "email", "e_mail", "phone", "telephone", "address",
        "postcode", "zip", "mrn", "ssn", "contact",
    }
)  # fmt: skip


class TechnicalMetadata(BaseModel):
    """Technical C3D metadata read by the inventory. ``None`` means not read/unknown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    point_rate_hz: float | None = None
    analog_rate_hz: float | None = None
    n_frames: int | None = Field(default=None, ge=0)
    first_frame: int | None = Field(default=None, ge=0)
    point_units: str | None = None
    point_labels: tuple[str, ...] = ()
    point_kinds: tuple[str, ...] = ()
    analog_labels: tuple[str, ...] = ()
    analog_units: tuple[str, ...] = ()
    force_platform_count: int | None = None


class TrialMetadataSidecar(BaseModel):
    """``metadata/<dataset_id>/<subject_id>/<trial_id>.json``.

    Channel-to-muscle mappings are *not* inferred: ``analog_channel_mapping``
    maps analog labels to researcher-supplied meanings, or ``None`` (unknown).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sidecar_schema_version: Literal["rcv-trial-metadata/1"]
    dataset_id: str = _id_field("dataset")
    subject_id: str = _id_field("subject")
    trial_id: str = _id_field("trial")
    sha256: str
    technical: TechnicalMetadata
    analog_channel_mapping: dict[str, str | None] = Field(default_factory=dict)
    flags: tuple[str, ...] = ()
    provenance: str = Field(min_length=1)
    review_status: ReviewStatus = ReviewStatus.draft
    notes: str | None = None

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not _HEX64.match(v):
            raise ValueError("must be 64 lowercase hexadecimal characters")
        return v

    @model_validator(mode="before")
    @classmethod
    def _no_identifier_keys(cls, data: Any) -> Any:
        bad = sorted(_identifier_keys(data))
        if bad:
            raise ValueError(f"sidecar contains direct-identifier keys {bad}; use pseudonymous IDs only")
        return data

    @model_validator(mode="after")
    def _mapping_labels(self) -> TrialMetadataSidecar:
        unknown = set(self.analog_channel_mapping) - set(self.technical.analog_labels)
        if unknown:
            raise ValueError(f"analog_channel_mapping names unknown analog labels {sorted(unknown)}")
        return self

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def _identifier_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in IDENTIFIER_KEYS:
                found.add(k)
            found |= _identifier_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found |= _identifier_keys(v)
    return found


def read_sidecar(path: str | Path) -> TrialMetadataSidecar:
    path = Path(path)
    try:
        return TrialMetadataSidecar.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ManifestError(f"{path.name}: {_fmt(exc)}") from None


def manifest_json_schema() -> dict[str, Any]:
    """JSON Schema of one manifest row and of a metadata sidecar."""
    return {
        "manifest_row": TrialRecord.model_json_schema(),
        "metadata_sidecar": TrialMetadataSidecar.model_json_schema(),
    }
