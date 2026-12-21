"""Selective retrieval of named trials from the private Git LFS data repository.

Workflow (``docs/data_handling.md`` §4):

1. :meth:`DataRepository.sync` makes a shallow (depth 1), single-branch clone
   of the data repository under ``<cache>/repo`` with LFS smudging skipped, so
   only the manifest, sidecars and small pointer files are transferred.
2. The manifest is read from the committed ``HEAD`` (not the worktree) and
   validated; the caller selects trials by dataset / subject / trial ID.
3. For each selected trial the committed LFS pointer is read and checked
   against the manifest *before* any download.
4. ``git lfs fetch --include=<exact paths>`` downloads only those objects into
   the clone's LFS object store (never the whole dataset).
5. Each object is copied to a temporary file next to its destination while
   its SHA-256 and size are computed; only if both match the manifest and the
   pointer is it moved atomically (``os.replace``) to
   ``<cache>/files/<raw_path>`` and made read-only. On any failure the
   temporary file is removed and nothing is exposed.
6. An existing verified file is never overwritten: re-fetching is a no-op
   unless ``force=True``.

Every retrieval is appended to ``<cache>/access_log.jsonl`` (pseudonymous IDs
only), so a task can report which trials it accessed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .lfs import (
    ChecksumMismatchError,
    DataAccessError,
    GitRunner,
    LfsObjectMissingError,
    LfsPointer,
    UnsafeConfigurationError,
    check_repo_url,
    parse_lfs_pointer,
)
from .manifest import DatasetManifest, ManifestError, TrialRecord

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_REPO_URL",
    "DataRepository",
    "FetchResult",
    "VerifyResult",
    "sha256_file",
]

DEFAULT_REPO_URL = "https://github.com/jeremy-mcculloch/running-contact-validation-data"
DEFAULT_CACHE_DIR = Path(".cache/rcv-data")
MANIFEST_NAME = "manifest.csv"
_CHUNK = 1 << 20


def sha256_file(path: Path) -> tuple[str, int]:
    """(hex SHA-256, byte size) of a file, streamed."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


@dataclass(frozen=True)
class FetchResult:
    dataset_id: str
    subject_id: str
    trial_id: str
    path: str
    status: str  # "fetched" | "already_verified" | "refetched"
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class VerifyResult:
    dataset_id: str
    trial_id: str
    path: str
    status: str  # "ok" | "missing" | "size_mismatch" | "sha256_mismatch"
    detail: str = ""


class DataRepository:
    """A local, pointer-only clone of the data repository plus a verified file cache."""

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        *,
        repo_url: str = DEFAULT_REPO_URL,
        branch: str = "main",
        git: GitRunner | None = None,
    ) -> None:
        self.repo_url = check_repo_url(repo_url)
        self.branch = branch
        self.cache_dir = Path(cache_dir).resolve()
        self.clone_dir = self.cache_dir / "repo"
        self.files_dir = self.cache_dir / "files"
        self.log_path = self.cache_dir / "access_log.jsonl"
        self.git = git or GitRunner()
        self._manifest: DatasetManifest | None = None

    # -- clone / manifest ----------------------------------------------------
    def sync(self) -> None:
        """Clone or update the pointer-only shallow clone (no LFS objects)."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not (self.clone_dir / ".git").exists():
            if self.clone_dir.exists() and any(self.clone_dir.iterdir()):
                raise UnsafeConfigurationError(
                    f"{self.clone_dir} exists and is not a git clone",
                    hint="Remove it or choose another --cache-dir.",
                )
            self.git(
                "clone", "--depth", "1", "--single-branch", "--no-tags",
                "--branch", self.branch, self.repo_url, str(self.clone_dir),
                retry=True,
            )  # fmt: skip
        else:
            # The *configured* URL (``git remote get-url`` would expand
            # ``url.*.insteadOf`` rules, e.g. the cloud proxy's SSH -> HTTPS
            # rewrite, and spuriously report a different repository).
            url = self.git("config", "--get", "remote.origin.url", cwd=self.clone_dir).stdout.decode().strip()
            if url != self.repo_url:
                raise UnsafeConfigurationError(
                    f"cached clone points at a different repository ({url})",
                    hint="Use a separate --cache-dir per data repository.",
                )
            self.git("fetch", "--depth", "1", "--no-tags", "origin", self.branch, cwd=self.clone_dir, retry=True)
            self.git("reset", "--hard", "--quiet", "FETCH_HEAD", cwd=self.clone_dir)
        self._manifest = None

    def _require_clone(self) -> None:
        if not (self.clone_dir / ".git").exists():
            raise UnsafeConfigurationError(
                f"no data-repository clone in {self.clone_dir}",
                hint="Run `fetch_dataset.py list` (or fetch) first to create the pointer-only clone.",
            )

    def _show(self, path: str) -> bytes:
        return self.git("show", f"HEAD:{path}", cwd=self.clone_dir).stdout

    def manifest(self) -> DatasetManifest:
        if self._manifest is None:
            self._require_clone()
            try:
                text = self._show(MANIFEST_NAME).decode("utf-8")
            except DataAccessError as exc:
                raise ManifestError(f"the data repository has no committed {MANIFEST_NAME}: {exc.message}") from None
            self._manifest = DatasetManifest.from_csv(text, source=MANIFEST_NAME)
        return self._manifest

    def pointer(self, record: TrialRecord) -> LfsPointer:
        """The committed LFS pointer of ``record``, checked against the manifest."""
        blob = self._show(record.raw_path)
        ptr = parse_lfs_pointer(blob)
        if ptr is None:
            raise UnsafeConfigurationError(
                f"{record.raw_path} is committed as an ordinary git blob, not an LFS pointer",
                hint="C3D files must be tracked by Git LFS (.gitattributes); report this to the data owner.",
            )
        if ptr.oid_sha256 != record.lfs_oid_sha256 or ptr.size != record.size_bytes:
            raise ChecksumMismatchError(
                f"{record.trial_id}: LFS pointer (oid {ptr.oid_sha256[:12]}..., {ptr.size} B) disagrees "
                f"with the manifest (oid {record.lfs_oid_sha256[:12]}..., {record.size_bytes} B)"
            )
        return ptr

    def _lfs_object_path(self, oid: str) -> Path:
        out = self.git("lfs", "env", cwd=self.clone_dir).stdout.decode("utf-8", "replace")
        media = None
        for line in out.splitlines():
            if line.startswith("LocalMediaDir="):
                media = line.split("=", 1)[1].strip()
        if not media:
            media = str(self.clone_dir / ".git" / "lfs" / "objects")
        return Path(media) / oid[0:2] / oid[2:4] / oid

    def cached_path(self, record: TrialRecord) -> Path:
        p = (self.files_dir / record.raw_path).resolve()
        if not p.is_relative_to(self.files_dir):
            raise ManifestError(f"{record.raw_path} escapes the cache directory")
        return p

    # -- fetch -----------------------------------------------------------------
    def fetch(self, records: Sequence[TrialRecord], *, force: bool = False) -> list[FetchResult]:
        """Download and verify ``records``; return one result per record."""
        self._require_clone()
        results: dict[tuple[str, str], FetchResult] = {}
        todo: list[tuple[TrialRecord, LfsPointer]] = []
        for rec in records:
            dest = self.cached_path(rec)
            if dest.exists() and not force:
                digest, size = sha256_file(dest)
                if digest == rec.sha256 and size == rec.size_bytes:
                    results[rec.key] = self._result(rec, dest, "already_verified")
                    continue
                raise ChecksumMismatchError(
                    f"{rec.trial_id}: cached file {dest} does not match the manifest; it was not overwritten"
                )
            todo.append((rec, self.pointer(rec)))
        if todo:
            include = ",".join(rec.raw_path for rec, _ in todo)
            self.git("lfs", "fetch", f"--include={include}", "--exclude=", "origin", cwd=self.clone_dir, retry=True)
            for rec, ptr in todo:
                dest = self.cached_path(rec)
                existed = dest.exists()
                self._install(rec, ptr, dest)
                results[rec.key] = self._result(rec, dest, "refetched" if existed else "fetched")
        out = [results[r.key] for r in records]
        self._log("fetch", out)
        return out

    def _install(self, rec: TrialRecord, ptr: LfsPointer, dest: Path) -> None:
        src = self._lfs_object_path(ptr.oid_sha256)
        if not src.is_file():
            raise LfsObjectMissingError(f"{rec.trial_id}: LFS object {ptr.oid_sha256[:12]}... was not downloaded")
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".partial-", suffix=".c3d")
        tmp = Path(tmp_name)
        try:
            h = hashlib.sha256()
            n = 0
            with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
                while chunk := inp.read(_CHUNK):
                    h.update(chunk)
                    n += len(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            digest = h.hexdigest()
            if n != rec.size_bytes or n != ptr.size:
                raise ChecksumMismatchError(
                    f"{rec.trial_id}: downloaded {n} B, manifest says {rec.size_bytes} B "
                    "(interrupted or corrupted transfer)"
                )
            if digest != rec.sha256 or digest != ptr.oid_sha256:
                raise ChecksumMismatchError(f"{rec.trial_id}: SHA-256 of downloaded bytes disagrees with the manifest")
            os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP)
            if dest.exists():
                os.chmod(dest, stat.S_IRUSR | stat.S_IWUSR)
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    # -- verify ----------------------------------------------------------------
    def verify(self, records: Iterable[TrialRecord]) -> list[VerifyResult]:
        """Check cached files against the manifest (no network)."""
        out = []
        for rec in records:
            dest = self.cached_path(rec)
            if not dest.is_file():
                out.append(VerifyResult(rec.dataset_id, rec.trial_id, str(dest), "missing"))
                continue
            digest, size = sha256_file(dest)
            if size != rec.size_bytes:
                out.append(
                    VerifyResult(rec.dataset_id, rec.trial_id, str(dest), "size_mismatch", f"{size} != {rec.size_bytes}")
                )
            elif digest != rec.sha256:
                out.append(VerifyResult(rec.dataset_id, rec.trial_id, str(dest), "sha256_mismatch"))
            else:
                out.append(VerifyResult(rec.dataset_id, rec.trial_id, str(dest), "ok"))
        self._log("verify", out)
        return out

    def downloaded_lfs_oids(self) -> set[str]:
        """OIDs present in the clone's LFS object store (to prove selectivity)."""
        root = self._lfs_object_path("0" * 64).parent.parent.parent
        if not root.is_dir():
            return set()
        return {p.name for p in root.glob("??/??/*") if p.is_file() and len(p.name) == 64}

    # -- helpers ---------------------------------------------------------------
    def _result(self, rec: TrialRecord, dest: Path, status: str) -> FetchResult:
        return FetchResult(rec.dataset_id, rec.subject_id, rec.trial_id, str(dest), status, rec.size_bytes, rec.sha256)

    def _log(self, action: str, items: Sequence[FetchResult | VerifyResult]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with open(self.log_path, "a", encoding="utf-8") as f:
            for it in items:
                d = asdict(it)
                d.pop("path", None)
                f.write(json.dumps({"time": now, "action": action, **d}, sort_keys=True) + "\n")


def remove_cache(cache_dir: Path) -> None:  # pragma: no cover - convenience
    """Delete a cache directory, including read-only files."""

    def onerror(func, path, _exc):  # type: ignore[no-untyped-def]
        os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
        func(path)

    shutil.rmtree(cache_dir, onerror=onerror)
