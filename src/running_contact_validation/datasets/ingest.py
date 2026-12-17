"""Guarded, researcher-run ingestion of original C3D files into the data repository.

Three separate, explicit steps (never part of list/fetch/tests):

1. :func:`stage` — validates a *reviewed* manifest draft, checks that the
   destination repository (every fetch and push URL of ``origin``) is not
   publicly visible, configures and verifies
   Git LFS tracking **before** adding any C3D, copies originals byte-for-byte
   (temporary file + SHA-256 check + atomic rename), refuses existing paths,
   verifies that every staged C3D is an LFS pointer with the manifest OID, and
   makes a local commit. ``dry_run=True`` performs every check and writes
   nothing.
2. :func:`push` — requires the exact ``owner/repo`` typed back and
   confirmation that the LFS budget was checked; re-checks visibility and
   that no C3D is an ordinary git blob, then ``git lfs push`` + ``git push``.
3. :func:`verify_remote` — from a fresh pointer-only clone, checks every
   committed pointer against the manifest and selectively downloads and
   verifies at least one trial, proving that unrelated objects are not fetched.

Each step returns a JSON-serializable report (pseudonymous IDs, hashes and
sizes only).

Remotes: the data repository's ``origin`` may be an HTTPS or an SSH GitHub
remote (``git@github.com:<owner>/<repo>.git`` or
``ssh://git@github.com/<owner>/<repo>.git``). The configured remote is never
rewritten: fetch, push and LFS transfers use ``origin`` exactly as configured
(HTTPS credential helper or local SSH agent on the researcher's workstation).
Only for the visibility guard is the URL normalized to ``owner/repo`` and
checked with an anonymous request to the canonical HTTPS REST endpoint.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .fetch import MANIFEST_NAME, DataRepository, sha256_file
from .lfs import (
    DataAccessError,
    GitRunner,
    UnsafeConfigurationError,
    github_api_url,
    github_repo_slug,
    parse_lfs_pointer,
    parse_remote,
)
from .manifest import (
    DatasetManifest,
    ManifestError,
    ReviewStatus,
    TrialRecord,
    read_manifest,
    read_sidecar,
)

__all__ = [
    "GITATTRIBUTES_RULE",
    "IngestRefused",
    "github_visibility_check",
    "lfs_usage_estimate",
    "push",
    "stage",
    "verify_remote",
]

GITATTRIBUTES_RULE = "raw_c3d/**/*.c3d filter=lfs diff=lfs merge=lfs -text"
LFS_INCLUDED_GIB = 10.0  # GitHub Free/Pro included storage and monthly bandwidth (GiB)

VisibilityCheck = Callable[[str], str]


class IngestRefused(RuntimeError):
    """A guard condition for ingestion is not met. Nothing was pushed."""


# --------------------------------------------------------------------------
# Visibility
# --------------------------------------------------------------------------


def github_visibility_check(remote_url: str, *, timeout: float = 20.0) -> str:
    """Refuse unless the GitHub repository is invisible to anonymous clients.

    ``remote_url`` may be any accepted GitHub remote (HTTPS, scp-style SSH or
    ``ssh://``); it is normalized to the canonical ``owner/repo`` and checked
    with an unauthenticated ``GET https://api.github.com/repos/{owner}/{repo}``,
    which returns 200 for a public repository and 404 for a private one. No
    credential is sent. Everything except an anonymous 404 refuses (fail
    closed): a public repository, any other status, an unexpected body and any
    network/API error.
    """
    try:
        slug = github_repo_slug(remote_url)
    except UnsafeConfigurationError as exc:
        raise IngestRefused(
            f"origin is not a supported GitHub remote ({exc.message}); expected "
            "https://github.com/<owner>/<repo>, git@github.com:<owner>/<repo>.git or "
            "ssh://git@github.com/<owner>/<repo>.git"
        ) from None
    req = urllib.request.Request(
        github_api_url(slug), headers={"Accept": "application/vnd.github+json", "User-Agent": "rcv-ingest"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return f"{slug}: not visible anonymously (private)"
        raise IngestRefused(f"could not verify repository visibility (HTTP {exc.code}); not proceeding") from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise IngestRefused(
            f"could not verify repository visibility ({type(exc).__name__}: {exc}); not proceeding"
        ) from None
    if not isinstance(data, dict):
        raise IngestRefused("could not verify repository visibility (unexpected API response); not proceeding")
    if data.get("private") is not True:
        raise IngestRefused(f"{slug} is PUBLIC. Raw C3D files must never be uploaded to a public repository.")
    raise IngestRefused("unexpected anonymous access to a private repository; not proceeding")


def lfs_usage_estimate(total_bytes: int, *, full_downloads: int = 5) -> dict:
    gib = total_bytes / 1024**3
    return {
        "storage_gib": round(gib, 3),
        "included_storage_gib": LFS_INCLUDED_GIB,
        "bandwidth_gib_per_full_download": round(gib, 3),
        f"bandwidth_gib_for_{full_downloads}_full_downloads": round(full_downloads * gib, 3),
        "included_bandwidth_gib_per_month": LFS_INCLUDED_GIB,
        "note": "Upload (push) does not count toward bandwidth; every download does. Check the owner's "
        "billing page for the actual plan allowance and budget before pushing.",
    }


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _origin(repo: Path, git: GitRunner) -> str:
    return git("remote", "get-url", "origin", cwd=repo).stdout.decode().strip()


def _origin_urls(repo: Path, git: GitRunner) -> list[str]:
    """The fetch URL and every push URL of ``origin`` (read only, never rewritten).

    Each must be an acceptable remote and all must name the same repository,
    so that the visibility guard covers wherever ``git push origin`` goes.
    """
    urls = [_origin(repo, git)]
    pushes = git("remote", "get-url", "--push", "--all", "origin", cwd=repo).stdout.decode().splitlines()
    urls += [u.strip() for u in pushes if u.strip() and u.strip() not in urls]
    try:
        remotes = [parse_remote(u) for u in urls]
    except UnsafeConfigurationError as exc:
        raise IngestRefused(f"origin is not an acceptable remote: {exc.message}") from None
    if len({r.github_slug or r.url for r in remotes}) != 1:
        raise IngestRefused("origin's fetch and push URLs point at different repositories; not proceeding")
    return urls


def _repo_identity(url: str) -> str:
    try:
        return github_repo_slug(url)
    except UnsafeConfigurationError:
        return url


def _require_worktree(repo: Path, git: GitRunner) -> None:
    top = Path(git("rev-parse", "--show-toplevel", cwd=repo).stdout.decode().strip()).resolve()
    if top != repo.resolve():
        raise IngestRefused(f"{repo} is not the top level of a git working tree")
    if git("status", "--porcelain", cwd=repo).stdout.strip():
        raise IngestRefused(f"{repo} has uncommitted changes; commit or stash them first")
    if not git("config", "--get", "filter.lfs.clean", cwd=repo).stdout.strip():
        raise IngestRefused("Git LFS filters are not configured; run `git lfs install` first")


def _in_head(repo: Path, path: str, git: GitRunner) -> bool:
    try:
        git("cat-file", "-e", f"HEAD:{path}", cwd=repo)
        return True
    except DataAccessError:
        return False


def _has_head(repo: Path, git: GitRunner) -> bool:
    try:
        git("rev-parse", "--verify", "--quiet", "HEAD", cwd=repo)
        return True
    except DataAccessError:
        return False


def _gitattributes_ok(repo: Path) -> bool:
    ga = repo / ".gitattributes"
    return ga.is_file() and GITATTRIBUTES_RULE in [ln.strip() for ln in ga.read_text().splitlines()]


def _check_attr_lfs(repo: Path, paths: list[str], git: GitRunner) -> None:
    for p in paths:
        out = git("check-attr", "filter", "--", p, cwd=repo).stdout.decode().strip()
        if not out.endswith(": filter: lfs"):
            raise IngestRefused(f"{p} would not be tracked by Git LFS ({out!r}); fix .gitattributes")


def _c3d_blobs_are_pointers(repo: Path, git: GitRunner, *, ref: str) -> list[str]:
    """All ``*.c3d`` in ``ref`` (``HEAD`` or ``:`` for the index); raise if any is not a pointer."""
    if ref == ":":
        names = git("ls-files", "-z", cwd=repo).stdout.decode().split("\0")
    else:
        names = git("ls-tree", "-r", "-z", "--name-only", ref, cwd=repo).stdout.decode().split("\0")
    c3d = [n for n in names if n.lower().endswith(".c3d")]
    for n in c3d:
        spec = f":{n}" if ref == ":" else f"{ref}:{n}"
        if parse_lfs_pointer(git("cat-file", "-p", spec, cwd=repo).stdout) is None:
            raise IngestRefused(f"{n} is an ordinary git blob, not an LFS pointer; do not push")
    return c3d


def _copy_verified(src: Path, dest: Path, rec: TrialRecord) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".partial-")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        digest, size = sha256_file(Path(tmp))
        if (digest, size) != (rec.sha256, rec.size_bytes):
            raise IngestRefused(f"{rec.trial_id}: copy does not match the source hash; aborted")
        if dest.exists():
            raise IngestRefused(f"{dest} appeared during staging; refusing to overwrite")
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------


def stage(
    data_repo: Path,
    draft_manifest: Path,
    source_dir: Path,
    *,
    metadata_dir: Path | None = None,
    confirm_private: bool,
    confirm_policy: bool,
    dry_run: bool = True,
    git: GitRunner | None = None,
    visibility_check: VisibilityCheck = github_visibility_check,
) -> dict:
    """Stage reviewed trials into the local data-repository clone and commit locally."""
    git = git or GitRunner()
    if not confirm_private:
        raise IngestRefused("confirm that the destination repository is private (--confirm-private)")
    if not confirm_policy:
        raise IngestRefused("confirm that the data policy authorizes this upload (--confirm-data-policy)")
    data_repo = Path(data_repo).resolve()
    source_dir = Path(source_dir).resolve()
    metadata_dir = Path(metadata_dir).resolve() if metadata_dir else Path(draft_manifest).resolve().parent
    if source_dir == data_repo or source_dir.is_relative_to(data_repo):
        raise IngestRefused("source directory must be outside the data repository")
    _require_worktree(data_repo, git)
    urls = _origin_urls(data_repo, git)
    origin = urls[0]
    visibility = "; ".join(dict.fromkeys(visibility_check(u) for u in urls))

    draft = read_manifest(draft_manifest)
    unreviewed = [t.trial_id for t in draft.trials if t.review_status is ReviewStatus.draft]
    if unreviewed:
        raise IngestRefused(f"manifest rows still in review_status=draft (researcher review required): {unreviewed}")

    existing_path = data_repo / MANIFEST_NAME
    existing = read_manifest(existing_path) if existing_path.is_file() else DatasetManifest(trials=())
    try:
        merged = DatasetManifest.of([*existing.trials, *draft.trials], source="existing+draft manifest")
    except ManifestError as exc:
        raise IngestRefused(f"draft conflicts with the existing manifest (no overwriting): {exc}") from None

    has_head = _has_head(data_repo, git)
    plan = []
    for rec in draft.trials:
        src = source_dir / rec.original_filename
        if not src.is_file():
            raise IngestRefused(f"{rec.trial_id}: source file {rec.original_filename} not found")
        digest, size = sha256_file(src)
        if (digest, size) != (rec.sha256, rec.size_bytes):
            raise IngestRefused(f"{rec.trial_id}: source bytes do not match the manifest draft")
        dest = data_repo / rec.raw_path
        if dest.exists() or (has_head and _in_head(data_repo, rec.raw_path, git)):
            raise IngestRefused(f"{rec.raw_path} already exists in the data repository; originals are immutable")
        sidecar_src = None
        if rec.metadata_sidecar:
            sidecar_src = metadata_dir / rec.metadata_sidecar
            sc = read_sidecar(sidecar_src)
            if (sc.dataset_id, sc.subject_id, sc.trial_id, sc.sha256) != (
                rec.dataset_id, rec.subject_id, rec.trial_id, rec.sha256
            ):  # fmt: skip
                raise IngestRefused(f"{rec.trial_id}: sidecar identifiers/hash disagree with the manifest")
            if (data_repo / rec.metadata_sidecar).exists():
                raise IngestRefused(f"{rec.metadata_sidecar} already exists in the data repository")
        plan.append((rec, src, dest, sidecar_src))

    ga_needed = not _gitattributes_ok(data_repo)
    report: dict = {
        "step": "stage",
        "time": _now(),
        "dry_run": dry_run,
        "origin": origin,
        "visibility": visibility,
        "gitattributes_rule_added": ga_needed,
        "n_trials": len(plan),
        "total_bytes": sum(r.size_bytes for r, *_ in plan),
        "lfs_estimate": lfs_usage_estimate(sum(r.size_bytes for r in merged.trials)),
        "trials": [
            {"dataset_id": r.dataset_id, "subject_id": r.subject_id, "trial_id": r.trial_id,
             "raw_path": r.raw_path, "size_bytes": r.size_bytes, "sha256": r.sha256}
            for r, *_ in plan
        ],
    }  # fmt: skip
    if dry_run:
        report["result"] = "dry run: all checks passed; nothing written"
        return report

    # 1) LFS tracking first, verified before any C3D is added.
    if ga_needed:
        ga = data_repo / ".gitattributes"
        text = ga.read_text() if ga.is_file() else ""
        if text and not text.endswith("\n"):
            text += "\n"
        ga.write_text(text + GITATTRIBUTES_RULE + "\n")
    git("add", ".gitattributes", cwd=data_repo)
    _check_attr_lfs(data_repo, [r.raw_path for r, *_ in plan], git)

    # 2) Copy originals byte-for-byte, then sidecars and the merged manifest.
    for rec, src, dest, sidecar_src in plan:
        _copy_verified(src, dest, rec)
        if sidecar_src is not None and rec.metadata_sidecar:
            sc_dest = data_repo / rec.metadata_sidecar
            sc_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sidecar_src, sc_dest)
    existing_path.write_text(merged.to_csv(), encoding="utf-8")
    paths = [r.raw_path for r, *_ in plan] + [r.metadata_sidecar for r, *_ in plan if r.metadata_sidecar]
    git("add", "--", MANIFEST_NAME, *paths, cwd=data_repo)

    # 3) Every staged C3D must be an LFS pointer carrying the manifest OID.
    for rec, *_ in plan:
        ptr = parse_lfs_pointer(git("cat-file", "-p", f":{rec.raw_path}", cwd=data_repo).stdout)
        if ptr is None or ptr.oid_sha256 != rec.sha256 or ptr.size != rec.size_bytes:
            raise IngestRefused(f"{rec.raw_path} was not staged as the expected LFS pointer; nothing committed")
    _c3d_blobs_are_pointers(data_repo, git, ref=":")
    datasets = sorted({r.dataset_id for r, *_ in plan})
    git("commit", "--quiet", "-m", f"Add {len(plan)} original C3D trial(s) ({', '.join(datasets)})", cwd=data_repo)
    report["commit"] = git("rev-parse", "HEAD", cwd=data_repo).stdout.decode().strip()
    report["result"] = "staged and committed locally; not pushed"
    return report


# --------------------------------------------------------------------------
# push and verify
# --------------------------------------------------------------------------


def push(
    data_repo: Path,
    *,
    confirm_repo: str,
    confirm_lfs_budget: bool,
    branch: str = "main",
    git: GitRunner | None = None,
    visibility_check: VisibilityCheck = github_visibility_check,
) -> dict:
    """Push the committed originals after explicit confirmation."""
    git = git or GitRunner()
    data_repo = Path(data_repo).resolve()
    _require_worktree(data_repo, git)
    urls = _origin_urls(data_repo, git)
    origin = urls[0]
    expected = _repo_identity(origin)
    if confirm_repo != expected:
        raise IngestRefused(f"--confirm-repo must be exactly {expected!r} to push")
    if not confirm_lfs_budget:
        raise IngestRefused("confirm that LFS storage/bandwidth quota and the spending limit were checked")
    visibility = "; ".join(dict.fromkeys(visibility_check(u) for u in urls))
    c3d = _c3d_blobs_are_pointers(data_repo, git, ref="HEAD")
    manifest = read_manifest(data_repo / MANIFEST_NAME)
    in_manifest = {t.raw_path for t in manifest.trials}
    stray = sorted(set(c3d) - in_manifest)
    if stray:
        raise IngestRefused(f"C3D files not listed in manifest.csv: {stray}")
    git("lfs", "push", "origin", branch, cwd=data_repo, retry=True)
    git("push", "origin", branch, cwd=data_repo, retry=True)
    return {
        "step": "push",
        "time": _now(),
        "origin": origin,
        "visibility": visibility,
        "branch": branch,
        "commit": git("rev-parse", "HEAD", cwd=data_repo).stdout.decode().strip(),
        "n_c3d": len(c3d),
        "lfs_estimate": lfs_usage_estimate(sum(t.size_bytes for t in manifest.trials)),
    }


def verify_remote(
    repo_url: str,
    *,
    branch: str = "main",
    sample_trials: tuple[tuple[str, str], ...] = (),
    work_dir: Path | None = None,
    git: GitRunner | None = None,
) -> dict:
    """Verify all committed pointers and selectively download >= 1 trial."""
    git = git or GitRunner()
    tmp = None
    if work_dir is None:
        tmp = tempfile.mkdtemp(prefix="rcv-verify-")
        work_dir = Path(tmp)
    try:
        repo = DataRepository(work_dir, repo_url=repo_url, branch=branch, git=git)
        repo.sync()
        manifest = repo.manifest()
        if not _gitattributes_ok(repo.clone_dir):
            raise IngestRefused(f".gitattributes lacks the rule {GITATTRIBUTES_RULE!r}")
        c3d = _c3d_blobs_are_pointers(repo.clone_dir, git, ref="HEAD")
        stray = sorted(set(c3d) - {t.raw_path for t in manifest.trials})
        if stray:
            raise IngestRefused(f"C3D files not listed in manifest.csv: {stray}")
        for rec in manifest.trials:
            repo.pointer(rec)  # raises on any manifest/pointer disagreement
        if sample_trials:
            picks = [t for t in manifest.trials if t.key in set(sample_trials)]
        else:
            picks = list(manifest.trials[:1])
        if not picks:
            raise IngestRefused("no trial available for the selective download test")
        fetched = repo.fetch(picks)
        oids = repo.downloaded_lfs_oids()
        selective = oids == {p.sha256 for p in picks}
        if not selective:
            raise IngestRefused("selective download fetched unexpected LFS objects")
        return {
            "step": "verify-remote",
            "time": _now(),
            "repo_url": repo_url,
            "n_trials_in_manifest": len(manifest.trials),
            "pointers_verified": len(manifest.trials),
            "downloaded": [{"dataset_id": f.dataset_id, "trial_id": f.trial_id, "status": f.status} for f in fetched],
            "lfs_objects_downloaded": len(oids),
            "selective": selective,
        }
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, onerror=lambda f, p, e: (os.chmod(p, 0o700), f(p)))
