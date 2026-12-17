"""Regenerate the SYNTHETIC example dataset in ``data/synthetic_dataset/`` (DATA-00, issue #56).

Writes two small synthetic C3D files (random-integer marker coordinates,
no participant data) and runs the inventory on them, producing the example
``manifest.csv`` (review_status ``draft``) and JSON sidecars that the public
repository may contain. Requires ``ezc3d``. The C3D bytes depend on the ezc3d
version, so regenerate the manifest together with the files.

Usage: ``uv run python scripts/data00_make_synthetic_dataset.py``
"""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

from data00_fixtures import write_synthetic_c3d

from running_contact_validation.datasets.inventory import run_inventory

OUT = ROOT / "data" / "synthetic_dataset"
DATASET = "syn_demo"
SUBJECT = "SYN-S01"
FILES = {
    "SYN-S01_static.c3d": ("SYN-S01-static", "static_calibration", 1),
    "SYN-S01_run01.c3d": ("SYN-S01-run01", "running", 2),
}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "src"
        for name, (_, _, seed) in FILES.items():
            write_synthetic_c3d(src / name, seed=seed, prefix=f"{SUBJECT}:")
        mapping = pathlib.Path(tmp) / "mapping.csv"
        mapping.write_text(
            "filename,subject_id,trial_id,trial_type\n"
            + "".join(f"{n},{SUBJECT},{t},{ty}\n" for n, (t, ty, _) in FILES.items())
        )
        if OUT.exists():
            shutil.rmtree(OUT)
        run_inventory(src, mapping, dataset_id=DATASET, out_dir=OUT)
        (OUT / "manifest_draft.csv").rename(OUT / "manifest.csv")
        raw = OUT / "raw_c3d" / DATASET / SUBJECT
        raw.mkdir(parents=True)
        for name in FILES:
            shutil.copyfile(src / name, raw / name)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
