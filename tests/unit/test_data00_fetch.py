"""DATA-00 (issue #56): selective Git LFS retrieval, verified cache, CLI.

Integration tests against a *local* bare repository with real git and git-lfs
(``file://`` remote; no network, credentials or private data). They are
skipped, and reported as skipped, if git-lfs is not installed. Server-side
conditions that cannot be produced locally (quota, denied access) are
exercised through the CLI with a fake git runner.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from data00_fixtures import GITATTR, git, have_git_lfs

from running_contact_validation.datasets import cli
from running_contact_validation.datasets.fetch import DataRepository, sha256_file
from running_contact_validation.datasets.lfs import (
    ChecksumMismatchError,
    GitRunner,
    LfsObjectMissingError,
    UnsafeConfigurationError,
)
from running_contact_validation.datasets.manifest import (
    MANIFEST_SCHEMA_VERSION,
    DatasetManifest,
    TrialRecord,
)

needs_lfs = pytest.mark.skipif(not have_git_lfs(), reason="git-lfs not installed")


@pytest.fixture
def git_env(tmp_path, monkeypatch):
    """Isolated git config with LFS filters; no system config, no token."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("RCV_DATA_TOKEN", raising=False)
    if have_git_lfs():
        git(home, "lfs", "install", "--skip-repo")
    for k, v in [("user.name", "Synthetic"), ("user.email", "synthetic@example.invalid"),
                 ("init.defaultBranch", "main"), ("protocol.file.allow", "always")]:  # fmt: skip
        git(home, "config", "--global", k, v)
    return home


def record(ds: str, subj: str, trial: str, fname: str, data: bytes) -> TrialRecord:
    import hashlib

    h = hashlib.sha256(data).hexdigest()
    return TrialRecord(
        manifest_schema_version=MANIFEST_SCHEMA_VERSION,
        dataset_id=ds, subject_id=subj, trial_id=trial, original_filename=fname,
        raw_path=f"raw_c3d/{ds}/{subj}/{fname}", lfs_oid_sha256=h, sha256=h,
        size_bytes=len(data), metadata_provenance="synthetic test", trial_type="running",
    )  # fmt: skip


TRIALS = [
    ("syn", "S01", "S01-run01", "S01 run01.c3d", b"C3D-SYNTHETIC-1" * 300),
    ("syn", "S01", "S01-run02", "S01_run02.c3d", b"C3D-SYNTHETIC-2" * 400),
    ("syn", "S02", "S02-run01", "S02_run01.c3d", b"C3D-SYNTHETIC-3" * 500),
]


def make_remote(tmp_path: Path, *, manifest_override: list[TrialRecord] | None = None, lfs: bool = True):
    bare = tmp_path / "remote.git"
    work = tmp_path / "work"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    git(tmp_path, "init", "-q", str(work))
    if lfs:
        (work / ".gitattributes").write_text(GITATTR)
    recs = []
    for ds, subj, trial, fname, data in TRIALS:
        p = work / "raw_c3d" / ds / subj / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        recs.append(record(ds, subj, trial, fname, data))
    manifest = DatasetManifest.of(manifest_override or recs)
    (work / "manifest.csv").write_text(manifest.to_csv())
    git(work, "add", "-A")
    git(work, "commit", "-qm", "synthetic")
    git(work, "remote", "add", "origin", bare.as_uri())
    git(work, "push", "-q", "origin", "main")
    return bare.as_uri(), DatasetManifest.of(recs), bare


@pytest.fixture
def remote(tmp_path, git_env):
    if not have_git_lfs():
        pytest.skip("git-lfs not installed")
    return make_remote(tmp_path)


def repo_for(tmp_path, url, **kw) -> DataRepository:
    return DataRepository(tmp_path / "cache", repo_url=url, git=GitRunner(sleep=lambda s: None, **kw))


@needs_lfs
def test_sync_fetches_pointers_only(tmp_path, remote):
    url, manifest, _ = remote
    repo = repo_for(tmp_path, url)
    repo.sync()
    assert repo.manifest() == manifest
    assert repo.downloaded_lfs_oids() == set()
    # worktree holds pointers, never C3D bytes
    for t in manifest.trials:
        assert (repo.clone_dir / t.raw_path).stat().st_size < 200
        assert repo.pointer(t).oid_sha256 == t.sha256


@needs_lfs
def test_selected_trial_only_and_verified(tmp_path, remote):
    url, _manifest, _ = remote
    repo = repo_for(tmp_path, url)
    repo.sync()
    [t] = repo.manifest().select(dataset="syn", trials=["S01-run01"])
    [res] = repo.fetch([t])
    assert res.status == "fetched"
    assert repo.downloaded_lfs_oids() == {t.sha256}  # no unrelated LFS object
    dest = Path(res.path)
    assert dest == repo.files_dir / t.raw_path
    assert sha256_file(dest) == (t.sha256, t.size_bytes)
    assert not (dest.stat().st_mode & 0o222)  # exposed read-only
    assert not list(dest.parent.glob(".partial-*"))
    log = [json.loads(x) for x in repo.log_path.read_text().splitlines()]
    assert log[-1]["trial_id"] == "S01-run01" and log[-1]["action"] == "fetch"


@needs_lfs
def test_subject_selection(tmp_path, remote):
    url, _manifest, _ = remote
    repo = repo_for(tmp_path, url)
    repo.sync()
    sel = repo.manifest().select(dataset="syn", subject="S01")
    out = repo.fetch(sel)
    assert [r.trial_id for r in out] == ["S01-run01", "S01-run02"]
    assert repo.downloaded_lfs_oids() == {t.sha256 for t in sel}


@needs_lfs
def test_refetch_idempotent_and_no_silent_overwrite(tmp_path, remote):
    url, manifest, _ = remote
    repo = repo_for(tmp_path, url)
    repo.sync()
    t = manifest.trials[0]
    dest = Path(repo.fetch([t])[0].path)
    st = dest.stat()
    calls = len(repo.git.attempts)
    assert repo.fetch([t])[0].status == "already_verified"
    assert dest.stat().st_mtime_ns == st.st_mtime_ns and dest.stat().st_ino == st.st_ino
    assert not any("lfs fetch" in a for a in repo.git.attempts[calls:])
    # A cached file that no longer matches is reported, not overwritten.
    os.chmod(dest, 0o644)
    dest.write_bytes(b"tampered")
    with pytest.raises(ChecksumMismatchError, match="not overwritten"):
        repo.fetch([t])
    assert dest.read_bytes() == b"tampered"
    assert [v.status for v in repo.verify([t])] == ["size_mismatch"]
    # --force replaces it after verification.
    assert repo.fetch([t], force=True)[0].status == "refetched"
    assert sha256_file(dest) == (t.sha256, t.size_bytes)
    assert [v.status for v in repo.verify(manifest.trials)] == ["ok", "missing", "missing"]


@needs_lfs
def test_interrupted_or_corrupted_transfer_exposes_nothing(tmp_path, remote, monkeypatch):
    url, manifest, _ = remote
    repo = repo_for(tmp_path, url)
    repo.sync()
    t = manifest.trials[1]
    real = repo._lfs_object_path

    def truncated(oid):  # simulate a partially transferred object
        src = real(oid)
        part = tmp_path / "partial.bin"
        part.write_bytes(src.read_bytes()[:100])
        return part

    monkeypatch.setattr(repo, "_lfs_object_path", truncated)
    with pytest.raises(ChecksumMismatchError, match="interrupted or corrupted"):
        repo.fetch([t])
    dest = repo.files_dir / t.raw_path
    assert not dest.exists() and not list(dest.parent.glob(".partial-*"))

    def corrupted(oid):  # same size, different bytes
        src = real(oid)
        bad = tmp_path / "bad.bin"
        data = bytearray(src.read_bytes())
        data[0] ^= 0xFF
        bad.write_bytes(bytes(data))
        return bad

    monkeypatch.setattr(repo, "_lfs_object_path", corrupted)
    with pytest.raises(ChecksumMismatchError, match="SHA-256"):
        repo.fetch([t])
    assert not dest.exists() and not list(dest.parent.glob(".partial-*"))


@needs_lfs
def test_manifest_pointer_disagreement_blocks_download(tmp_path, git_env):
    import hashlib

    bad = []
    for ds, subj, trial, fname, data in TRIALS:
        r = record(ds, subj, trial, fname, data)
        if trial == "S02-run01":
            h = hashlib.sha256(b"something else").hexdigest()
            r = r.model_copy(update={"sha256": h, "lfs_oid_sha256": h})
        bad.append(r)
    url, _, _ = make_remote(tmp_path, manifest_override=bad)
    repo = repo_for(tmp_path, url)
    repo.sync()
    t = repo.manifest().select(dataset="syn", trials=["S02-run01"])
    with pytest.raises(ChecksumMismatchError, match="disagrees with the manifest"):
        repo.fetch(t)
    assert repo.downloaded_lfs_oids() == set()
    assert not (repo.files_dir / t[0].raw_path).exists()


@needs_lfs
def test_missing_lfs_object_on_server(tmp_path, remote):
    url, manifest, bare = remote
    t = manifest.trials[2]
    obj = bare / "lfs" / "objects" / t.sha256[:2] / t.sha256[2:4] / t.sha256
    assert obj.is_file()
    obj.unlink()
    repo = repo_for(tmp_path, url, retries=1)
    repo.sync()
    with pytest.raises(LfsObjectMissingError):
        repo.fetch([t])
    assert not (repo.files_dir / t.raw_path).exists()


@needs_lfs
def test_c3d_committed_as_plain_blob_is_rejected(tmp_path, git_env):
    url, manifest, _ = make_remote(tmp_path, lfs=False)
    repo = repo_for(tmp_path, url)
    repo.sync()
    with pytest.raises(UnsafeConfigurationError, match="ordinary git blob"):
        repo.fetch([manifest.trials[0]])


@needs_lfs
def test_cli_end_to_end(tmp_path, remote, capsys):
    url, _manifest, _ = remote
    base = ["--cache-dir", str(tmp_path / "c"), "--repo-url", url]
    assert cli.fetch_main(["list", *base]) == 0
    assert "3 trial(s); no LFS objects downloaded" in capsys.readouterr().out
    assert cli.fetch_main(["fetch", *base, "--dataset", "syn"]) == 2  # whole dataset needs explicit flag
    assert cli.fetch_main(["fetch", *base, "--dataset", "syn", "--subject", "S01", "--max-bytes", "10"]) == 2
    assert cli.fetch_main(["fetch", *base, "--dataset", "syn", "--trial", "S02-run01"]) == 0
    out = capsys.readouterr().out
    assert "accessed trial IDs: syn/S02-run01" in out
    assert cli.fetch_main(["fetch", *base, "--dataset", "syn", "--trial", "S02-run01"]) == 0
    assert "already_verified" in capsys.readouterr().out
    assert cli.fetch_main(["verify", *base, "--dataset", "syn"]) == 0
    assert cli.fetch_main(["fetch", *base, "--dataset", "syn", "--trial", "nope"]) == 2


class _FakeGit:
    def __init__(self, stderr: str):
        self.stderr = stderr
        self.argv: list[list[str]] = []

    def __call__(self, argv, cwd, env):
        self.argv.append(list(argv))
        return subprocess.CompletedProcess(argv, 128, b"", self.stderr.encode())


@pytest.mark.parametrize(
    ("stderr", "expect"),
    [
        ("remote: Repository not found.\nfatal: repository 'https://github.com/o/r/' not found", "grant read access"),
        ("fatal: could not read Username for 'https://github.com': terminal prompts disabled", "No usable credential"),
        ("batch response: This repository is over its data quota.", "quota"),
    ],
)
def test_cli_access_errors_are_actionable_and_redacted(tmp_path, monkeypatch, capsys, stderr, expect):
    token = "github_pat_SYNTHETIC0123456789abcdefghij"
    monkeypatch.setenv("RCV_DATA_TOKEN", token)
    fake = _FakeGit(stderr + f"\nhttps://x-access-token:{token}@github.com")
    orig = GitRunner.__init__

    def init(self, **kw):
        orig(self, run=fake, sleep=lambda s: None, **kw)

    monkeypatch.setattr(GitRunner, "__init__", init)
    rc = cli.fetch_main(["list", "--cache-dir", str(tmp_path / "c")])
    err = capsys.readouterr().err
    assert rc == 3 and expect in err
    assert token not in err
    assert all(token not in a for argv in fake.argv for a in argv)
    assert len(fake.argv) == 1  # not retried
