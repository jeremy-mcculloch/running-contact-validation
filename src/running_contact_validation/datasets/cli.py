"""Command-line entry points used by ``scripts/fetch_dataset.py`` and ``scripts/ingest_dataset.py``.

Error messages pass through :func:`~.lfs.redact`; credentials are never
printed. Exit codes: 0 success, 1 verification failure, 2 usage/guard error,
3 data-access error.

Remotes may be HTTPS or GitHub SSH (``git@github.com:<owner>/<repo>.git``,
``ssh://git@github.com/<owner>/<repo>.git``); see :data:`AUTH_HELP`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .fetch import DEFAULT_CACHE_DIR, DEFAULT_REPO_URL, DataRepository
from .lfs import DEFAULT_TOKEN_ENV, DataAccessError, GitRunner, redact
from .manifest import ManifestError

DEFAULT_MAX_BYTES = 1024**3  # per fetch invocation; protects the LFS bandwidth quota

REPO_URL_HELP = (
    "data repository remote, used verbatim (never rewritten): https://github.com/<owner>/<repo>[.git], "
    "git@github.com:<owner>/<repo>.git or ssh://git@github.com/<owner>/<repo>.git; no credentials in it "
    "(default: %(default)s)"
)

AUTH_HELP = """\
authentication (git's own mechanisms; nothing is passed on the command line):
  local workstation, HTTPS remote:  gh auth login && gh auth setup-git (or another credential helper)
  local workstation, SSH remote:    a preconfigured local SSH agent (ssh-add; SSH_AUTH_SOCK). The key
                                    stays in the agent; it is never read, copied or logged. ssh runs
                                    with BatchMode=yes (no prompts); GIT_SSH/GIT_SSH_COMMAND overrides
                                    are ignored.
  Claude Code cloud:                the GitHub integration/proxy (HTTPS) or the read-only fine-grained
                                    token fallback (--token-env). There is no SSH agent or private key
                                    in the cloud; never upload or commit SSH private keys.
See docs/data_handling.md section 6."""

_AUTH_KW: dict = {"epilog": AUTH_HELP, "formatter_class": argparse.RawDescriptionHelpFormatter}


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="local cache (default .cache/rcv-data)")
    p.add_argument("--repo-url", default=DEFAULT_REPO_URL, help=REPO_URL_HELP)
    p.add_argument("--branch", default="main")
    p.add_argument("--token-env", default=DEFAULT_TOKEN_ENV, help="env var with a fallback read-only token")


def _select(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset")
    p.add_argument("--subject")
    p.add_argument("--trial", action="append", default=[], help="trial ID (repeatable)")


def fetch_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fetch_dataset.py",
        description="Selective, verified retrieval of trials from the private data repository.",
        epilog=AUTH_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="sync the pointer-only clone and list manifest trials (no LFS download)", **_AUTH_KW)
    _common(p_list)
    p_list.add_argument("--dataset")
    p_list.add_argument("--offline", action="store_true", help="use the existing clone without syncing")
    p_fetch = sub.add_parser("fetch", help="download and verify selected trials", **_AUTH_KW)
    _common(p_fetch)
    _select(p_fetch)
    p_fetch.add_argument("--entire-dataset", action="store_true", help="allow --dataset alone (all its trials)")
    p_fetch.add_argument("--force", action="store_true", help="re-fetch and replace even verified cached files")
    p_fetch.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    p_fetch.add_argument("--offline-manifest", action="store_true", help="do not sync the clone first")
    p_ver = sub.add_parser("verify", help="verify cached files against the manifest (no network)")
    _common(p_ver)
    _select(p_ver)
    args = ap.parse_args(argv)

    try:
        repo = DataRepository(
            args.cache_dir, repo_url=args.repo_url, branch=args.branch, git=GitRunner(token_env=args.token_env)
        )
        if args.cmd == "list":
            if not args.offline:
                repo.sync()
            rows = [t for t in repo.manifest().trials if args.dataset in (None, t.dataset_id)]
            print(f"{'dataset':<16} {'subject':<12} {'trial':<24} {'type':<18} {'MB':>8} review")
            for t in rows:
                print(
                    f"{t.dataset_id:<16} {t.subject_id:<12} {t.trial_id:<24} {t.trial_type.value:<18} "
                    f"{t.size_bytes / 1e6:8.1f} {t.review_status.value}"
                )
            print(f"{len(rows)} trial(s); no LFS objects downloaded")
            return 0
        if args.cmd == "fetch":
            if args.dataset and not (args.subject or args.trial) and not args.entire_dataset:
                print("error: --dataset alone selects every trial; add --subject/--trial or --entire-dataset",
                      file=sys.stderr)  # fmt: skip
                return 2
            if not args.offline_manifest:
                repo.sync()
            sel = repo.manifest().select(dataset=args.dataset, subject=args.subject, trials=args.trial)
            total = sum(t.size_bytes for t in sel)
            if total > args.max_bytes:
                print(f"error: selection is {total / 1e6:.1f} MB > --max-bytes {args.max_bytes / 1e6:.1f} MB "
                      "(LFS bandwidth protection)", file=sys.stderr)  # fmt: skip
                return 2
            results = repo.fetch(sel, force=args.force)
            for r in results:
                print(f"{r.status:<17} {r.dataset_id}/{r.subject_id}/{r.trial_id} -> {r.path}")
            print("accessed trial IDs: " + ", ".join(f"{r.dataset_id}/{r.trial_id}" for r in results))
            return 0
        # verify
        manifest = repo.manifest()
        sel = (
            manifest.select(dataset=args.dataset, subject=args.subject, trials=args.trial)
            if (args.dataset or args.subject or args.trial)
            else list(manifest.trials)
        )
        results = repo.verify(sel)
        bad = 0
        for v in results:
            print(f"{v.status:<16} {v.dataset_id}/{v.trial_id} {v.detail}")
            bad += v.status not in ("ok", "missing")
        return 1 if bad else 0
    except (DataAccessError, ManifestError) as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 3 if isinstance(exc, DataAccessError) else 2


def ingest_main(argv: Sequence[str] | None = None) -> int:
    from . import ingest, inventory

    ap = argparse.ArgumentParser(
        prog="ingest_dataset.py",
        description="Researcher-run inventory and guarded upload of original C3D files. Never run by CI or agents.\n"
        "The data repository's origin may be an HTTPS or GitHub SSH remote; it is used as configured.\n"
        "Its privacy is checked anonymously against https://api.github.com/repos/<owner>/<repo>.",
        epilog=AUTH_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_inv = sub.add_parser("inventory", help="read-only technical inventory -> manifest draft + sidecars")
    p_inv.add_argument("--source-dir", type=Path, required=True)
    p_inv.add_argument("--mapping", type=Path, required=True, help="CSV: filename,subject_id,trial_id[,trial_type]")
    p_inv.add_argument("--dataset", required=True)
    p_inv.add_argument("--out-dir", type=Path, required=True)

    p_stage = sub.add_parser("stage", help="copy reviewed trials into the local data-repo clone and commit", **_AUTH_KW)
    p_stage.add_argument("--data-repo", type=Path, required=True)
    p_stage.add_argument("--manifest-draft", type=Path, required=True)
    p_stage.add_argument("--metadata-dir", type=Path, help="root holding metadata/... (default: draft's directory)")
    p_stage.add_argument("--source-dir", type=Path, required=True)
    p_stage.add_argument("--confirm-private", action="store_true")
    p_stage.add_argument("--confirm-data-policy", action="store_true")
    p_stage.add_argument("--execute", action="store_true", help="write and commit (default is a dry run)")
    p_stage.add_argument("--report", type=Path)

    p_push = sub.add_parser("push", help="push committed originals (explicit confirmation required)", **_AUTH_KW)
    p_push.add_argument("--data-repo", type=Path, required=True)
    p_push.add_argument("--confirm-repo", required=True, help="type the exact canonical owner/repo (also for SSH origins)")
    p_push.add_argument("--confirm-lfs-budget-checked", action="store_true")
    p_push.add_argument("--branch", default="main")
    p_push.add_argument("--report", type=Path)

    p_ver = sub.add_parser(
        "verify-remote", help="check all pointers and selectively download >= 1 trial", **_AUTH_KW
    )
    p_ver.add_argument("--repo-url", default=DEFAULT_REPO_URL, help=REPO_URL_HELP)
    p_ver.add_argument("--branch", default="main")
    p_ver.add_argument("--sample", action="append", default=[], metavar="DATASET/TRIAL")
    p_ver.add_argument("--report", type=Path)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "inventory":
            res = inventory.run_inventory(args.source_dir, args.mapping, dataset_id=args.dataset, out_dir=args.out_dir)
            report = res.report()
            print(f"inventoried {report['n_trials']} file(s), {report['total_bytes'] / 1e6:.1f} MB -> {args.out_dir}")
            for t in report["trials"]:
                print(f"  {t['trial_id']}: flags={','.join(t['flags'])}")
            return 0
        if args.cmd == "stage":
            report = ingest.stage(
                args.data_repo, args.manifest_draft, args.source_dir, metadata_dir=args.metadata_dir,
                confirm_private=args.confirm_private, confirm_policy=args.confirm_data_policy,
                dry_run=not args.execute,
            )  # fmt: skip
        elif args.cmd == "push":
            report = ingest.push(
                args.data_repo, confirm_repo=args.confirm_repo,
                confirm_lfs_budget=args.confirm_lfs_budget_checked, branch=args.branch,
            )  # fmt: skip
        else:
            samples = tuple(tuple(s.split("/", 1)) for s in args.sample)
            report = ingest.verify_remote(args.repo_url, branch=args.branch, sample_trials=samples)  # type: ignore[arg-type]
        text = json.dumps(report, indent=2, sort_keys=True)
        print(text)
        if args.report:
            args.report.write_text(text + "\n", encoding="utf-8")
        return 0
    except ingest.IngestRefused as exc:
        print(f"refused: {redact(str(exc))}", file=sys.stderr)
        return 2
    except (DataAccessError, ManifestError) as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 3 if isinstance(exc, DataAccessError) else 2
