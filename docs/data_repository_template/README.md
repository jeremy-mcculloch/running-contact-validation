# running-contact-validation-data (PRIVATE)

Private Git LFS storage of the **original, immutable** C3D files for
[`running-contact-validation`](https://github.com/jeremy-mcculloch/running-contact-validation).
The schema, tools and rules are documented in that repository's
`docs/data_handling.md`.

- Visibility must stay **Private**. Never make this repository public, and never add broad collaborators or integrations.
- `raw_c3d/<dataset_id>/<subject_id>/<original_filename>.c3d`: originals, tracked by Git LFS (`.gitattributes`). Never overwrite or rewrite them. A corrected export is a new trial.
- `manifest.csv`: schema `rcv-dataset-manifest/1`, with one row per original (SHA-256 = LFS OID, size, rates, units, status).
- `metadata/<dataset_id>/<subject_id>/<trial_id>.json`: technical sidecars (`rcv-trial-metadata/1`).
- Pseudonymous IDs only. No names, dates of birth or contact details. The re-identification key is kept outside GitHub.
- No derived results here.

Add trials only with `scripts/ingest_dataset.py` (inventory → review → stage → push → verify-remote).
Retrieve selectively with `scripts/fetch_dataset.py fetch --dataset ... --trial ...`.

LFS usage: about 2 GB of storage for the initial ~40 files. Each full download uses about 2 GB of bandwidth (the included quota is 10 GiB/month on Free/Pro). The Git LFS budget is capped. See `docs/data_handling.md` §5.
