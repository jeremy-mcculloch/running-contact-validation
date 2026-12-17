# Experimental data handling (DATA-00)

**Status:** implementation of issue #56, with SSH remote support from issue #58 (DATA-01). This document defines how the experimental C3D dataset is stored, described, retrieved and verified. It adds no physics and changes no approved scientific decision.

Code: `src/running_contact_validation/datasets/` (`manifest.py`, `lfs.py`, `fetch.py`, `inventory.py`, `ingest.py`, `cli.py`); CLIs `scripts/fetch_dataset.py` and `scripts/ingest_dataset.py`; synthetic example `data/synthetic_dataset/` (regenerate with `scripts/data00_make_synthetic_dataset.py`); data-repository templates `docs/data_repository_template/`.

Tests: `tests/unit/test_data00_*.py`. They use synthetic data, local `file://` git remotes and fake git runners only. They need no credentials, no network and no private data.

## 1. Repository boundaries

| Public software repository (`running-contact-validation`) | Private data repository (`running-contact-validation-data`) |
|---|---|
| Manifest schema, retrieval/verification code, inventory and ingestion tools | `manifest.csv` (the real trial manifest) |
| Synthetic manifest, synthetic sidecars and synthetic C3D fixtures only (`SYN-` IDs) | `metadata/<dataset_id>/<subject_id>/<trial_id>.json` sidecars |
| Documentation and agent instructions | `raw_c3d/<dataset_id>/<subject_id>/<original_filename>.c3d`, tracked by Git LFS |
| Tests that run without credentials or data | `.gitattributes`, `README.md` (templates in `docs/data_repository_template/`) |

The public repository must **never** contain original or processed participant C3D files, the real manifest or sidecars, a re-identification key, direct identifiers, or credentials. `tests/unit/test_data00_public_repo_guard.py` fails if a tracked `*.c3d` is not one of the synthetic examples, if a `manifest.csv` exists outside `data/synthetic_dataset/`, or if the cache or a data-repository clone is not git-ignored.

**Raw, derived and validation data.** The data repository holds only immutable *raw* originals and the non-identifying metadata needed to locate and verify them. *Derived* data (filtered marker trajectories, IK results, processed EMG, ...) must not be stored next to the originals. They belong in a separately approved output location or a clearly versioned derived-data area. *Validation* data (force-plate GRFs, moments, COP, force-derived events) stay inside the same raw C3D files. They are separated at read time by `read_c3d` (spec Section 34) and must never reach prediction-side calculations (spec Section 1). Dynamic force and EMG channels are never used as prediction inputs.

The re-identification key (pseudonymous ID → person) stays outside GitHub, under the researcher's institutional data-management arrangements.

## 2. Data-repository layout and Git LFS

```text
running-contact-validation-data/
├── .gitattributes          # raw_c3d/**/*.c3d filter=lfs diff=lfs merge=lfs -text
├── README.md
├── manifest.csv
├── metadata/<dataset_id>/<subject_id>/<trial_id>.json
└── raw_c3d/<dataset_id>/<subject_id>/<original_filename>.c3d
```

* Every C3D is stored as a Git LFS object. The commit contains only a pointer (`version` / `oid sha256:<hex>` / `size`). No C3D may be an ordinary git blob. `ingest.stage` checks this before committing, `ingest.push` checks it before pushing, `ingest.verify_remote` checks it after pushing, and `fetch` refuses such a file.
* Originals are **immutable**. A corrected or re-exported file is a new trial with a new `trial_id` and filename. It may name the earlier trial in `supersedes`. Ingestion refuses an existing path, an existing `(dataset_id, trial_id)` and identical content.
* GitHub Free/Pro (current documentation): the maximum LFS object size is 2 GB. The inventory rejects larger files. 10 GiB of storage and 10 GiB of bandwidth per month are included.

## 3. Manifest schema `rcv-dataset-manifest/1`

`manifest.csv` has exactly these columns, in this order. An empty cell means **unknown**. Values are never invented.

| Column | Rule |
|---|---|
| `manifest_schema_version` | `rcv-dataset-manifest/1` |
| `dataset_id`, `subject_id`, `trial_id` | Pseudonymous, `[A-Za-z0-9][A-Za-z0-9_.-]*`, max. 64 characters. `(dataset_id, trial_id)` is unique |
| `supersedes` | Optional `trial_id` in the same dataset that this re-export replaces |
| `original_filename` | Bare filename ending in `.c3d` (letters, digits, space, `_.+()-`). No separators, commas or glob characters |
| `raw_path` | Exactly `raw_c3d/<dataset_id>/<subject_id>/<original_filename>`. Unique, compared case-insensitively |
| `lfs_oid_sha256`, `sha256` | 64 lowercase hex characters. They must be **equal**, because the LFS OID is the SHA-256 of the bytes. `sha256` is unique |
| `size_bytes` | Integer, 0 < size ≤ 2 GB |
| `point_rate_hz`, `analog_rate_hz` | > 0 or empty |
| `point_units`, `analog_units` | As declared in the file (`analog_units` = the single unit, `mixed`, or empty) |
| `coordinate_frame_status` | `unknown` / `unverified` / `verified`. `verified` requires `coordinate_frame_evidence` (a reference to calibration evidence) |
| `trial_type` | `static_calibration` / `running` / `other` / `unknown` |
| `metadata_sidecar` | Empty or exactly `metadata/<dataset_id>/<subject_id>/<trial_id>.json` |
| `metadata_provenance` | Non-empty: where the metadata came from |
| `review_status` | `draft` (machine-generated) / `reviewed` / `approved`. Ingestion refuses `draft` rows |

Path rules (all paths): relative POSIX paths only. Absolute paths, drive letters, backslashes, empty, `.` or `..` components, hidden components, other roots, other extensions and paths escaping the repository or cache are rejected.

**Sidecar** `rcv-trial-metadata/1` (`TrialMetadataSidecar`) holds the IDs, `sha256`, the technical metadata read by the inventory (rates, frame count, first frame, point/analog labels, kinds and units), `analog_channel_mapping` (analog label → researcher-supplied meaning, or `null` = unknown; it is never inferred), `flags`, `provenance`, `review_status` and `notes`. Keys that would hold direct identifiers (`name`, `date_of_birth`, `email`, `phone`, `address`, ...) are rejected anywhere in a sidecar. `manifest_json_schema()` exports the JSON Schema of both.

### Adding trials

1. Run the inventory (§7) on the new files with a mapping CSV.
2. Review the draft. Fill in what is known (trial type, coordinate-frame status with evidence, channel mappings) and leave the rest empty. Set `review_status` to `reviewed` or `approved`.
3. Stage, push and verify (§7). The new rows are merged into `manifest.csv`. Conflicts with existing rows are refused.

## 4. Selective retrieval

```bash
uv run python scripts/fetch_dataset.py list                                    # manifest only, no LFS download
uv run python scripts/fetch_dataset.py fetch --dataset van_hooren --trial LR_01_Asics
uv run python scripts/fetch_dataset.py fetch --dataset van_hooren --subject LR_01
uv run python scripts/fetch_dataset.py verify --dataset van_hooren             # no network
```

1. `list`/`fetch` keep a shallow (`--depth 1`), single-branch clone with LFS smudging skipped (`GIT_LFS_SKIP_SMUDGE=1`) in `<cache>/repo`. It contains the manifest, sidecars and pointers, but no C3D bytes.
2. The manifest is read from the committed `HEAD` and validated, and the selection is resolved. `--dataset` alone is refused unless `--entire-dataset` is given. A selection larger than `--max-bytes` (default 1 GiB) is refused to protect the bandwidth quota.
3. Each selected trial's committed pointer must agree with the manifest (OID and size) **before** anything is downloaded.
4. `git lfs fetch --include=<exact raw paths> origin` downloads only those objects.
5. Each object is copied to `.partial-*` in the destination directory while the SHA-256 and size are computed. Only if both match the manifest and the pointer is the copy made read-only and moved atomically (`os.replace`) to `<cache>/files/<raw_path>`. On failure the temporary file is deleted and nothing is exposed.
6. An existing file that verifies is left untouched (`already_verified`, no download). A cached file that does not verify is reported and **not** overwritten. `--force` re-fetches it and replaces it after verification.
7. Every fetch and verify is appended to `<cache>/access_log.jsonl` (pseudonymous IDs, hashes, status). `fetch` prints `accessed trial IDs: ...`.

The cache defaults to `.cache/rcv-data/` (`--cache-dir`). It is git-ignored. Downstream analysis reads only files under `<cache>/files/`.

**Errors** (exit code 3, always with an actionable hint, never with credentials): missing credentials (`CredentialsMissingError`), denied or not-visible repository (`AccessDeniedError`), missing LFS object (`LfsObjectMissingError`), quota/bandwidth/budget exhausted (`QuotaExceededError`), interrupted transfer (`TransferInterruptedError`, retried 3 times with exponential backoff, the only retried error), checksum or size mismatch (`ChecksumMismatchError`).

## 5. LFS usage and cost controls

Estimate for the initial dataset (~40 files × ~50 MB ≈ 2 GB):

| Quantity | Estimate | Included (Free/Pro) |
|---|---|---|
| Storage | ≈ 2 GB (1.9 GiB) | 10 GiB |
| Bandwidth per full download | ≈ 2 GB | 10 GiB / month |
| Five full downloads | ≈ 10 GB, at the monthly limit | |
| One trial | ≈ 50 MB | |

Uploads do not count toward bandwidth. Every download does, including CI, cloud sessions and the post-push verification (which downloads one trial). Re-exported versions add their full size to storage.

Before the bulk upload, the researcher:
1. Checks the data-repository owner's plan allowance under *Settings → Billing and licensing → Usage* (Git LFS storage/bandwidth).
2. Sets the Git LFS budget to **$0 with "stop usage when budget limit is reached"** (or another explicitly approved cap) and enables the budget usage alerts.
3. Confirms both by passing `--confirm-lfs-budget-checked` to `ingest_dataset.py push`. The stage/push reports include the storage/bandwidth estimate.

Monitoring: the same billing page shows usage per month. Prefer `fetch --trial/--subject` to whole-dataset retrieval. Reuse the local cache, which never re-downloads a verified file.

## 6. Access, credentials and least privilege

Preferred order:
1. **Claude GitHub integration.** Grant the Claude GitHub App access to `running-contact-validation-data` only, with read-only *Contents* if the installation allows it, and attach the repository to the cloud environment/session. Git then authenticates through the environment's git proxy. No token is visible to the code.
   *Accepted by the owner (PR #57, review 6385364407):* the integration's permission on the data repository does not have to be read-only; the current installation grants push/admin. This relaxes only the credential's scope. Agents still never write to, push to or upload into the data repository (see the agent rule below and `docs/AGENTS.md`).
2. **Fallback: fine-grained token.** A fine-grained personal access token limited to `running-contact-validation-data`, with *Contents: Read-only* and a short expiry (≤ 30 days, rotated). Store it only in the Claude cloud environment's secret manager as `RCV_DATA_TOKEN`. Never put it in files, issues, PRs, workflow logs or ordinary config. The tool passes it to git only through `GIT_CONFIG_*` environment entries (`http.https://github.com/.extraheader`), never on the command line or in a URL. This path is unit-tested for non-disclosure, but it has **not** been exercised against GitHub.
3. If neither is available, the agent reports the access blocker and continues work that needs no data. Broad classic PATs, passwords, SSH private keys and organization-wide tokens are not acceptable in Claude Code cloud or for agents.

### Remote URLs and local authentication (DATA-01, issue #58)

Accepted remotes (for `--repo-url` and for the data clone's `origin` used by `ingest_dataset.py stage/push`):

| Form | Example |
|---|---|
| HTTPS | `https://github.com/<owner>/<repo>`, with optional `.git` and/or trailing `/` |
| SCP-style SSH | `git@github.com:<owner>/<repo>.git` |
| SSH URL | `ssh://git@github.com/<owner>/<repo>.git` |
| Local mirrors and tests | `file://...` or a local path |

SSH remotes must use user exactly `git` and host exactly `github.com`. The tools reject a password, an explicit port, a query or fragment, a path other than exactly `<owner>/<repo>[.git]` (traversal, extra segments, escapes), and any other host or user. They also reject HTTPS URLs with embedded credentials, every other scheme or transport (`http`, `git`, `git+ssh`, `ext::`, ...), values starting with `-` and control characters. Error messages never echo the URL.

**The configured remote is never rewritten.** Retrieval clones the URL exactly as given. Ingestion pushes to the remote *name* `origin` (`git lfs push origin <branch>`, `git push origin <branch>`), so fetch, push and LFS all use the researcher's own configuration (`git remote -v` is unchanged). The cached retrieval clone is compared with the configured `remote.origin.url`, not with the `insteadOf`-expanded URL.

**Privacy guard.** Only for the visibility check, each GitHub remote is normalized to the canonical `owner/repo`. The tools then send the same **unauthenticated** `GET https://api.github.com/repos/{owner}/{repo}` for every form: no token, no cookie and no SSH. Only the anonymous 404 that GitHub returns for a private repository lets ingestion proceed. A public repository (200 with `private` not `true`), any other status, an unexpected body and any network or API error all refuse (fail closed). `stage` and `push` check the fetch URL **and every push URL** of `origin` (`git remote get-url [--push --all] origin`, which applies `insteadOf`/`pushInsteadOf`). All of them must be acceptable and name the same repository. `--confirm-repo` is always the canonical `owner/repo`, also for an SSH origin.

**Local workstation** (the researcher's machine only):
* **HTTPS:** `gh auth login && gh auth setup-git`, or another credential helper.
* **SSH:** a **preconfigured local SSH agent** (`ssh-add`, or the OS keychain/agent that sets `SSH_AUTH_SOCK`), with the public key registered on the researcher's GitHub account and github.com's host key in `~/.ssh/known_hosts`, verified against GitHub's published fingerprints. The tools pass the inherited `SSH_AUTH_SOCK`, which is only a socket path, to git. They never read, copy, upload or log a private key. git and git-lfs run `ssh -o BatchMode=yes` (`lfs.SSH_COMMAND`), so there are no passphrase, password or host-key prompts, and an unknown host key fails closed. Caller-supplied `GIT_SSH`, `GIT_SSH_COMMAND` and `GIT_SSH_VARIANT` are dropped and replaced by that fixed command, which also takes precedence over `core.sshCommand`. Put host-specific choices (`IdentityFile`, `IdentityAgent`, `UseKeychain`) in `~/.ssh/config`. `SSH_ASKPASS*` and `GIT_ASKPASS` are removed. Check the setup with `ssh-add -l` and `ssh -T git@github.com`.

**Claude Code cloud:** use the GitHub integration/proxy (preferred) or the read-only fine-grained token fallback above. Do **not** assume that a local SSH agent or private key exists there, and never create, upload or commit one. The cloud environment may rewrite `git@github.com:`/`ssh://git@github.com/` URLs to HTTPS through `url.*.insteadOf` so that they go through the proxy. In that case the SSH form still works for retrieval, but SSH itself is not used. SSH-agent authentication has not been tested against GitHub in cloud sessions, and it is not a supported cloud access path.

**Never commit, upload or paste SSH private keys** (or any token) into either repository, an issue, a PR, a log or a URL.

Safeguards in code: URLs with embedded credentials and unsupported schemes or hosts are rejected (`lfs.parse_remote`). `GIT_TRACE*`, `GIT_CURL_VERBOSE`, `GIT_ASKPASS`, `SSH_ASKPASS*` and `GIT_SSH*` are removed from git's environment, and `GIT_SSH_COMMAND` is pinned to `ssh -o BatchMode=yes`. Terminal prompts are disabled. Every error message passes through `redact()`, which removes URL userinfo and passwords, GitHub tokens, `Authorization` headers, private-key blocks and the configured token value.

Verify that private data-repository access is not implicitly granted to all workflows or third-party integrations. Revoking access means: remove the repository from the GitHub App installation, or delete the fine-grained token on GitHub and remove the secret from the environment. Rotate immediately if a token may have been exposed.

**Agent rule.** Normal code tasks never fetch experimental data. Retrieval happens only when the task or issue names a dataset/trial or the researcher requests it, and the task then reports the accessed pseudonymous trial IDs (printed by `fetch` and logged in `access_log.jsonl`).

**CI.** The default workflow (`.github/workflows/tests.yml`) runs only the synthetic tests. It has no data-repository credential, never authenticates to or downloads from the private repository, and must never upload raw files as artifacts. Full-dataset processing is a separately authorized local/cloud activity, not a PR check.

## 7. Initial ingestion (researcher-run only)

Claude must not create the private repository or upload real data. These steps are performed and approved by the researcher.

1. **Create** `jeremy-mcculloch/running-contact-validation-data` with visibility **Private**, and check it under *Settings → General → Danger zone*. Copy `docs/data_repository_template/{README.md,.gitattributes}` into it, commit and push.
2. **Budget**: §5.
3. **Inventory** (read-only, never modifies the sources):
   ```bash
   uv run python scripts/ingest_dataset.py inventory --source-dir /path/to/c3d --mapping mapping.csv \
       --dataset van_hooren --out-dir /path/to/draft
   ```
   `mapping.csv` has the columns `filename,subject_id,trial_id[,trial_type]`. Every C3D in the folder must be mapped and vice versa. Outputs: `manifest_draft.csv`, `metadata/...` sidecars and `inventory_report.json` (per-trial flags). Technical metadata are read through `read_c3d`, the only approved use of `ezc3d` (spec Section 34): rates, frame count, labels and units. Force-platform parameters are not extracted (flag `force_platform_metadata_not_extracted`). Labels are never interpreted. Vicon-style `Subject:` label prefixes are removed and flagged, because they may contain a participant name.
4. **Review** the draft (§3, Adding trials). Check filenames and labels for identifiers.
5. **Stage**, first as a dry run (the default), then for real:
   ```bash
   uv run python scripts/ingest_dataset.py stage --data-repo ../running-contact-validation-data \
       --manifest-draft /path/to/draft/manifest_draft.csv --source-dir /path/to/c3d \
       --confirm-private --confirm-data-policy [--execute] --report stage_report.json
   ```
   `origin` may be the researcher's HTTPS or SSH remote (§6). Checks: anonymous GitHub API visibility of every fetch and push URL of `origin` (a public repository is refused), clean worktree, LFS filters installed, reviewed rows only, no overlap with the existing manifest, source hashes. It writes the `.gitattributes` rule and verifies `git check-attr` **before** adding any C3D. Copies are verified byte-for-byte. Staged pointers are checked, and the commit is local only.
6. **Push** (explicit confirmation):
   ```bash
   uv run python scripts/ingest_dataset.py push --data-repo ../running-contact-validation-data \
       --confirm-repo jeremy-mcculloch/running-contact-validation-data --confirm-lfs-budget-checked
   ```
7. **Verify** from a fresh clone: every pointer against the manifest, and a selective download and checksum test of at least one trial (only that object is downloaded):
   ```bash
   uv run python scripts/ingest_dataset.py verify-remote --sample van_hooren/LR_01_Asics --report verify_report.json
   ```

## 8. Recovery and troubleshooting

* **Interrupted fetch:** re-run the same command. Nothing unverified was exposed, and `.partial-*` files are removed on failure. A leftover `.partial-*` from a killed process can be deleted.
* **Interrupted push:** re-run `push`. `git lfs push` uploads only missing objects. Then run `verify-remote`.
* **Missing LFS object** on the server: run `git lfs push --all origin` from the researcher's clone that still has the object, then `verify-remote`.
* **Checksum mismatch:** do not edit the manifest to match. Re-fetch with `--force`. If it persists, the stored object or manifest is wrong: compare with the original file and add a corrected re-export as a new trial.
* **Quota exhausted:** wait for the monthly reset, or have the owner approve a budget change. Fetch fewer trials.
* **Stale clone:** delete `<cache>/repo`. It is re-created on the next `list`/`fetch`. Verified files in `<cache>/files` are kept.
