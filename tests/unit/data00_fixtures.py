"""DATA-00 test helpers: SYNTHETIC C3D files and isolated local git/LFS repositories.

Nothing here touches the network or the private data repository: remotes are
local bare repositories reached through ``file://`` URLs.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

GITATTR = "raw_c3d/**/*.c3d filter=lfs diff=lfs merge=lfs -text\n"


def write_synthetic_c3d(
    path: Path, *, seed: int = 0, units: tuple[str, ...] | None = ("mm",), prefix: str = "", n: int = 20
) -> Path:
    """A small SYNTHETIC C3D: 3 markers, one force point, 2 analog channels."""
    import ezc3d

    c = ezc3d.c3d()
    pg = c["parameters"]["POINT"]
    pg["RATE"]["value"] = [200.0]
    labels = [f"{prefix}RHEE", f"{prefix}RTOE", f"{prefix}LASI", "LGroundReactionForce"]
    pg["LABELS"]["value"] = labels
    if units is not None:
        pg["UNITS"]["value"] = list(units)
    rng = np.random.default_rng(seed)
    pts = np.ones((4, len(labels), n))
    pts[:3] = rng.integers(-500, 500, size=(3, len(labels), n))
    c["data"]["points"] = pts
    c.add_parameter("POINT", "FORCES", ["LGroundReactionForce"])
    c.add_parameter("POINT", "FORCE_UNITS", ["N"])
    ag = c["parameters"]["ANALOG"]
    ag["RATE"]["value"] = [1000.0]
    ag["LABELS"]["value"] = ("EMG1", "Fz1")
    ag["UNITS"]["value"] = ["V", "N"]
    c["data"]["analogs"] = rng.normal(size=(1, 2, n * 5))
    path.parent.mkdir(parents=True, exist_ok=True)
    c.write(str(path))
    return path


def git(cwd: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if out.returncode:
        raise AssertionError(f"git {' '.join(args)} failed: {out.stderr}")
    return out.stdout


def have_git_lfs() -> bool:
    if shutil.which("git") is None:
        return False
    return subprocess.run(["git", "lfs", "version"], capture_output=True, check=False).returncode == 0
