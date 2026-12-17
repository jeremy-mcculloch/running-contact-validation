"""DATA-00 (issue #56): the public repository holds no real C3D data.

Every tracked ``*.c3d`` must be one of the SYNTHETIC example files listed,
with matching SHA-256, in ``data/synthetic_dataset/manifest.csv``; the local
cache and data-repository clones must be git-ignored.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from running_contact_validation.datasets.manifest import read_manifest

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "data" / "synthetic_dataset"


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def tracked() -> list[str]:
    if shutil.which("git") is None or _git("rev-parse", "--git-dir").returncode:
        pytest.skip("not a git checkout")
    return _git("ls-files", "-z").stdout.split("\0")


def test_only_synthetic_c3d_tracked(tracked):
    c3d = [p for p in tracked if p.lower().endswith(".c3d")]
    manifest = read_manifest(SYN / "manifest.csv")
    allowed = {f"data/synthetic_dataset/{t.raw_path}": t for t in manifest.trials}
    for p in c3d:
        assert p in allowed, f"{p}: only synthetic example C3D files may be committed to the public repository"
        t = allowed[p]
        assert t.subject_id.startswith("SYN-") and t.dataset_id.startswith("syn")
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == t.sha256


def test_no_real_manifest_or_credentials_tracked(tracked):
    for p in tracked:
        name = Path(p).name
        if name == "manifest.csv":
            assert p == "data/synthetic_dataset/manifest.csv", f"{p}: real manifests belong in the private repo"
        assert not name.endswith((".token", ".pem", ".key")) and name not in (".rcv-data.env", ".netrc")
        assert not p.startswith(".cache/")


@pytest.mark.parametrize(
    "path",
    [".cache/rcv-data/files/raw_c3d/x/y/z.c3d", "running-contact-validation-data/raw_c3d/a.c3d", ".rcv-data.env"],
)
def test_cache_and_clones_ignored(tracked, path):
    assert _git("check-ignore", "-q", "--no-index", path).returncode == 0, f"{path} is not git-ignored"
