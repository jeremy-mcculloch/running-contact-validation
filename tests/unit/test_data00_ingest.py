"""DATA-00 (issue #56): guarded researcher-run ingestion (stage / push / verify-remote).

Runs against a local bare repository (``file://``) with real git and git-lfs.
The GitHub visibility check is replaced by a stub; its own logic is tested
with a mocked HTTP response. SYNTHETIC files only; no network.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip("ezc3d")

from data00_fixtures import git, have_git_lfs, write_synthetic_c3d

from running_contact_validation.datasets import ingest
from running_contact_validation.datasets.ingest import IngestRefused
from running_contact_validation.datasets.inventory import run_inventory
from running_contact_validation.datasets.manifest import (
    DatasetManifest,
    ReviewStatus,
    read_manifest,
)

pytestmark = pytest.mark.skipif(not have_git_lfs(), reason="git-lfs not installed")


def private_stub(url: str) -> str:
    return "stub: private"


@pytest.fixture
def git_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("RCV_DATA_TOKEN", raising=False)
    git(home, "lfs", "install", "--skip-repo")
    for k, v in [("user.name", "Synthetic"), ("user.email", "synthetic@example.invalid"),
                 ("init.defaultBranch", "main"), ("protocol.file.allow", "always")]:  # fmt: skip
        git(home, "config", "--global", k, v)
    return home


@pytest.fixture
def setup(tmp_path, git_env):
    """Empty 'private' data repo (bare remote + clone) and a reviewed synthetic draft."""
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    data_repo = tmp_path / "data-repo"
    git(tmp_path, "clone", "-q", bare.as_uri(), str(data_repo))
    (data_repo / "README.md").write_text("synthetic data repo\n")
    git(data_repo, "add", "README.md")
    git(data_repo, "commit", "-qm", "init")
    git(data_repo, "push", "-q", "origin", "main")
    src = tmp_path / "src"
    for i, name in enumerate(["SYN_static.c3d", "SYN_run01.c3d", "SYN_run02.c3d"]):
        write_synthetic_c3d(src / name, seed=10 + i)
    mapping = tmp_path / "map.csv"
    mapping.write_text(
        "filename,subject_id,trial_id,trial_type\n"
        "SYN_static.c3d,SYN-S01,SYN-static,static_calibration\n"
        "SYN_run01.c3d,SYN-S01,SYN-run01,running\nSYN_run02.c3d,SYN-S02,SYN-run02,running\n"
    )
    draft_dir = tmp_path / "draft"
    run_inventory(src, mapping, dataset_id="syn", out_dir=draft_dir)
    draft = draft_dir / "manifest_draft.csv"
    return bare, data_repo, src, draft


def mark_reviewed(draft: Path, keep: int | None = None) -> None:
    m = read_manifest(draft)
    rows = [t.model_copy(update={"review_status": ReviewStatus.reviewed}) for t in m.trials][:keep]
    draft.write_text(DatasetManifest.of(rows).to_csv())


def stage(data_repo, draft, src, **kw):
    kw.setdefault("confirm_private", True)
    kw.setdefault("confirm_policy", True)
    kw.setdefault("visibility_check", private_stub)
    return ingest.stage(data_repo, draft, src, **kw)


def test_guards_before_anything_is_written(setup):
    _bare, repo, src, draft = setup
    head = git(repo, "rev-parse", "HEAD")
    with pytest.raises(IngestRefused, match="review"):
        stage(repo, draft, src, dry_run=False)  # draft not yet reviewed
    mark_reviewed(draft)
    with pytest.raises(IngestRefused, match="private"):
        stage(repo, draft, src, confirm_private=False, dry_run=False)
    with pytest.raises(IngestRefused, match="data policy"):
        stage(repo, draft, src, confirm_policy=False, dry_run=False)

    def public(url):
        raise IngestRefused("repo is PUBLIC")

    with pytest.raises(IngestRefused, match="PUBLIC"):
        stage(repo, draft, src, visibility_check=public, dry_run=False)
    with pytest.raises(IngestRefused, match="outside the data repository"):
        stage(repo, draft, repo, dry_run=False)
    (src / "SYN_run01.c3d").write_bytes(b"changed")
    with pytest.raises(IngestRefused, match="do not match"):
        stage(repo, draft, src, dry_run=False)
    assert git(repo, "rev-parse", "HEAD") == head and git(repo, "status", "--porcelain") == ""


def test_dry_run_writes_nothing(setup):
    _bare, repo, src, draft = setup
    mark_reviewed(draft)
    rep = stage(repo, draft, src)  # dry_run defaults to True
    assert rep["dry_run"] and rep["n_trials"] == 3 and rep["gitattributes_rule_added"]
    assert rep["lfs_estimate"]["included_storage_gib"] == 10.0
    assert git(repo, "status", "--porcelain") == "" and not (repo / "raw_c3d").exists()


def test_stage_push_verify(setup, tmp_path):
    bare, repo, src, draft = setup
    mark_reviewed(draft)
    rep = stage(repo, draft, src, dry_run=False)
    assert rep["result"].startswith("staged and committed")
    # LFS rule present, every C3D committed as an LFS pointer, bytes preserved.
    assert ingest.GITATTRIBUTES_RULE in (repo / ".gitattributes").read_text()
    m = read_manifest(repo / "manifest.csv")
    for t in m.trials:
        ptr = git(repo, "cat-file", "-p", f"HEAD:{t.raw_path}")
        assert ptr.startswith("version https://git-lfs.github.com/spec/v1") and t.sha256 in ptr
        assert (repo / t.raw_path).read_bytes() == (src / t.original_filename).read_bytes()
        assert (repo / t.metadata_sidecar).is_file()
    assert "origin/main" not in git(repo, "branch", "-r", "--contains", "HEAD")  # not pushed

    with pytest.raises(IngestRefused, match="confirm-repo"):
        ingest.push(repo, confirm_repo="someone/else", confirm_lfs_budget=True, visibility_check=private_stub)
    with pytest.raises(IngestRefused, match="spending limit"):
        ingest.push(repo, confirm_repo=bare.as_uri(), confirm_lfs_budget=False, visibility_check=private_stub)
    prep = ingest.push(repo, confirm_repo=bare.as_uri(), confirm_lfs_budget=True, visibility_check=private_stub)
    assert prep["n_c3d"] == 3

    vrep = ingest.verify_remote(bare.as_uri(), sample_trials=(("syn", "SYN-run02"),))
    assert vrep["pointers_verified"] == 3 and vrep["selective"] and vrep["lfs_objects_downloaded"] == 1
    assert vrep["downloaded"] == [{"dataset_id": "syn", "trial_id": "SYN-run02", "status": "fetched"}]

    # Re-staging the same trials is refused: originals are immutable.
    with pytest.raises(IngestRefused, match="existing manifest|already exists"):
        stage(repo, draft, src, dry_run=False)


def test_incremental_stage_merges_manifest(setup):
    _bare, repo, src, draft = setup
    full = read_manifest(draft)
    mark_reviewed(draft, keep=1)
    first = read_manifest(draft).trials[0].trial_id
    stage(repo, draft, src, dry_run=False)
    rest = [t.model_copy(update={"review_status": ReviewStatus.reviewed}) for t in full.trials if t.trial_id != first]
    draft.write_text(DatasetManifest.of(rest).to_csv())
    stage(repo, draft, src, dry_run=False)
    merged = read_manifest(repo / "manifest.csv")
    assert sorted(t.trial_id for t in merged.trials) == sorted(t.trial_id for t in full.trials)


def test_plain_blob_c3d_blocks_push(setup):
    bare, repo, _src, _draft = setup
    p = repo / "raw_c3d" / "syn" / "X" / "plain.c3d"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not lfs")
    (repo / "manifest.csv").write_text(DatasetManifest(trials=()).to_csv())
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "oops")
    with pytest.raises(IngestRefused, match="ordinary git blob"):
        ingest.push(repo, confirm_repo=bare.as_uri(), confirm_lfs_budget=True, visibility_check=private_stub)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_github_visibility_check(monkeypatch):
    url = "https://github.com/someone/somerepo"
    monkeypatch.setattr(ingest.urllib.request, "urlopen",
                        lambda req, timeout: _Resp(json.dumps({"private": False}).encode()))  # fmt: skip
    with pytest.raises(IngestRefused, match="PUBLIC"):
        ingest.github_visibility_check(url)

    def not_found(req, timeout):
        assert "Authorization" not in req.headers  # anonymous request
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(ingest.urllib.request, "urlopen", not_found)
    assert "private" in ingest.github_visibility_check(url)

    def boom(req, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(ingest.urllib.request, "urlopen", boom)
    with pytest.raises(IngestRefused, match="could not verify"):
        ingest.github_visibility_check(url)
    with pytest.raises(IngestRefused, match="not a supported GitHub remote"):
        ingest.github_visibility_check("file:///tmp/x.git")
