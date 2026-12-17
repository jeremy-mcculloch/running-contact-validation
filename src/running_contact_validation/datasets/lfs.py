"""Git / Git LFS plumbing for the private data repository.

* :func:`parse_lfs_pointer` parses an LFS pointer file (spec v1).
* :class:`GitRunner` runs ``git`` with a sanitized environment: no terminal
  prompts, no trace/verbose variables that could print credentials, and every
  message passed through :func:`redact`. Credentials are never placed in
  command arguments or URLs (:func:`check_repo_url`).
* :func:`classify_git_failure` maps git/LFS stderr to one of the actionable
  :class:`DataAccessError` subclasses. Only :class:`TransferInterruptedError`
  is retried.

Authentication is delegated to git's own credential mechanisms (the Claude
Code cloud GitHub integration/proxy, a credential helper, or ``gh auth
setup-git``). As the documented fallback, a fine-grained read-only token may
be supplied through an environment variable (default ``RCV_DATA_TOKEN``,
e.g. from the cloud environment's secret store); it is passed to git only via
``GIT_CONFIG_*`` environment entries, never on the command line.
"""

from __future__ import annotations

import base64
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "AccessDeniedError",
    "ChecksumMismatchError",
    "CredentialsMissingError",
    "DataAccessError",
    "GitRunner",
    "LfsObjectMissingError",
    "LfsPointer",
    "QuotaExceededError",
    "TransferInterruptedError",
    "UnsafeConfigurationError",
    "check_repo_url",
    "classify_git_failure",
    "parse_lfs_pointer",
    "redact",
]

LFS_SPEC = "https://git-lfs.github.com/spec/v1"
DEFAULT_TOKEN_ENV = "RCV_DATA_TOKEN"


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class DataAccessError(RuntimeError):
    """Base class. ``hint`` says what the user can do about it."""

    hint = ""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        self.message = redact(message)
        if hint is not None:
            self.hint = hint
        super().__init__(f"{self.message}\n  -> {self.hint}" if self.hint else self.message)


class CredentialsMissingError(DataAccessError):
    hint = (
        "No usable credential for the private data repository. In Claude Code cloud, "
        "attach running-contact-validation-data to the session (GitHub integration); "
        "locally, run `gh auth login && gh auth setup-git` or configure a credential "
        "helper; fallback: put a fine-grained read-only token in the environment "
        f"variable {DEFAULT_TOKEN_ENV} via a secret manager. See docs/data_handling.md §6."
    )


class AccessDeniedError(DataAccessError):
    hint = (
        "The credential was refused or the repository is not visible to it (GitHub "
        "reports private repositories you cannot read as 'not found'). Ask the data "
        "owner to grant read access to running-contact-validation-data for this "
        "account/integration. See docs/data_handling.md §6."
    )


class LfsObjectMissingError(DataAccessError):
    hint = (
        "The LFS object referenced by the manifest/pointer is not on the server. The "
        "upload may be incomplete: re-run the ingestion verification "
        "(scripts/ingest_dataset.py verify-remote) on the researcher's machine."
    )


class QuotaExceededError(DataAccessError):
    hint = (
        "GitHub LFS storage/bandwidth quota or the spending budget is exhausted. "
        "Check Settings -> Billing -> Git LFS usage of the account owning the data "
        "repository; do not raise the budget without the owner's approval. Retry "
        "after the monthly reset or fetch fewer trials. See docs/data_handling.md §5."
    )


class TransferInterruptedError(DataAccessError):
    hint = (
        "The transfer was interrupted (network). It is retried automatically; if it "
        "keeps failing, re-run the same command later. Nothing unverified was exposed."
    )


class ChecksumMismatchError(DataAccessError):
    hint = (
        "The bytes do not match the manifest/LFS pointer. The file was NOT exposed. "
        "Re-run with --force to re-fetch; if it persists, report it to the data owner "
        "(the manifest or the stored object may be wrong). Never edit the manifest to match."
    )


class UnsafeConfigurationError(DataAccessError):
    hint = "Fix the configuration; see docs/data_handling.md."


# --------------------------------------------------------------------------
# Redaction and URL checks
# --------------------------------------------------------------------------

_SECRET_PATTERNS = [
    (re.compile(r"(?i)(https?://)[^/\s@]+@"), r"\1<redacted>@"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,})"), "<redacted-token>"),
    (re.compile(r"(?i)(authorization:\s*)(\S+\s+)?\S+"), r"\1<redacted>"),
    (re.compile(r"(?i)(x-access-token:)\S+"), r"\1<redacted>"),
]


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove credentials (URL userinfo, GitHub tokens, auth headers, known secrets)."""
    for s in secrets:
        if s:
            text = text.replace(s, "<redacted>")
    for pat, rep in _SECRET_PATTERNS:
        text = pat.sub(rep, text)
    return text


def check_repo_url(url: str) -> str:
    """Accept https://, file:// or local paths without embedded credentials."""
    if "://" not in url:
        return url  # local path (tests, researcher mirrors)
    parts = urlsplit(url)
    if parts.username or parts.password or "@" in parts.netloc:
        raise UnsafeConfigurationError(
            "the data-repository URL contains credentials",
            hint="Remove user:token@ from the URL; use a credential helper or the token environment variable.",
        )
    if parts.scheme not in ("https", "file"):
        raise UnsafeConfigurationError(
            f"unsupported URL scheme {parts.scheme!r}",
            hint="Use https:// (SSH private keys are not an approved credential method).",
        )
    return url


# --------------------------------------------------------------------------
# LFS pointers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LfsPointer:
    oid_sha256: str
    size: int


_POINTER_RE = re.compile(
    rb"\Aversion https://git-lfs\.github\.com/spec/v1\n"
    rb"(?:[a-z0-9.-]+ [^\n]*\n)*?"
    rb"oid sha256:([0-9a-f]{64})\n"
    rb"size (0|[1-9][0-9]*)\n"
    rb"(?:[a-z0-9.-]+ [^\n]*\n)*\Z"
)


def parse_lfs_pointer(blob: bytes) -> LfsPointer | None:
    """Parse an LFS pointer; ``None`` if ``blob`` is not one (e.g. a real C3D blob)."""
    if len(blob) > 1024:
        return None
    m = _POINTER_RE.match(blob)
    if m is None:
        return None
    return LfsPointer(m.group(1).decode(), int(m.group(2)))


# --------------------------------------------------------------------------
# Failure classification
# --------------------------------------------------------------------------

_RULES: list[tuple[type[DataAccessError], re.Pattern[str]]] = [
    (
        QuotaExceededError,
        re.compile(
            r"(?i)over (its|your) data quota|exceeded (its|your) (lfs )?budget|"
            r"bandwidth (limit|quota)|quota exceeded|\[507\]|insufficient storage"
        ),
    ),
    (
        CredentialsMissingError,
        re.compile(
            r"(?i)could not read (username|password)|terminal prompts disabled|"
            r"no credentials|credential helper .* not found"
        ),
    ),
    (
        AccessDeniedError,
        re.compile(
            r"(?i)authentication failed|repository not found|permission denied|"
            r"access denied|\b403\b|\b401\b|not authorized|requested url returned error: 40[134]"
        ),
    ),
    (
        LfsObjectMissingError,
        re.compile(
            r"(?i)object does not exist|\[404\] object|missing object|"
            r"error downloading object|smudge error|does not exist on the server"
        ),
    ),
    (
        TransferInterruptedError,
        re.compile(
            r"(?i)connection (reset|refused|timed out|closed)|unexpected eof|early eof|"
            r"timed? ?out|rpc failed|could not resolve host|network is unreachable|"
            r"broken pipe|tls handshake|transfer closed|curl \d+|\b50[0234]\b|temporarily unavailable"
        ),
    ),
]


def classify_git_failure(stderr: str, *, command: str) -> DataAccessError:
    """Map a failed git/LFS command's stderr to an actionable error (redacted)."""
    text = redact(stderr).strip()
    tail = "\n".join(text.splitlines()[-6:])
    for cls, pat in _RULES:
        if pat.search(text):
            return cls(f"`{command}` failed: {tail}")
    return DataAccessError(f"`{command}` failed: {tail}", hint="See docs/data_handling.md §8 (troubleshooting).")


# --------------------------------------------------------------------------
# Git runner
# --------------------------------------------------------------------------

#: Environment variables removed before running git: they could print
#: credentials or headers to stderr/logs, or prompt interactively.
_UNSAFE_ENV = re.compile(r"^(GIT_TRACE.*|GIT_CURL_VERBOSE|GIT_ASKPASS|SSH_ASKPASS|GIT_SSH.*|GCM_TRACE.*)$")

RunFn = Callable[[Sequence[str], Path | None, Mapping[str, str]], "subprocess.CompletedProcess[bytes]"]


def _default_run(
    args: Sequence[str], cwd: Path | None, env: Mapping[str, str]
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(list(args), cwd=cwd, env=dict(env), capture_output=True, check=False)


class GitRunner:
    """Run git commands with a sanitized environment, redaction and retries.

    Parameters
    ----------
    token_env
        Name of an environment variable holding a fine-grained read-only token
        (fallback mechanism). Ignored if unset or empty.
    retries, backoff_s
        Retries of :class:`TransferInterruptedError` only.
    run
        Injectable process runner (tests).
    """

    def __init__(
        self,
        *,
        token_env: str = DEFAULT_TOKEN_ENV,
        retries: int = 3,
        backoff_s: float = 2.0,
        run: RunFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._token = os.environ.get(token_env) or ""
        self.retries = retries
        self.backoff_s = backoff_s
        self._run = run or _default_run
        self._sleep = sleep
        self.attempts: list[str] = []  # redacted command log (tests/diagnostics)

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not _UNSAFE_ENV.match(k)}
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_LFS_SKIP_SMUDGE"] = "1"  # never smudge in the data clone's worktree
        env["GCM_INTERACTIVE"] = "never"
        if self._token:
            basic = base64.b64encode(f"x-access-token:{self._token}".encode()).decode()
            n = int(env.get("GIT_CONFIG_COUNT", "0") or 0)
            env["GIT_CONFIG_COUNT"] = str(n + 1)
            env[f"GIT_CONFIG_KEY_{n}"] = "http.https://github.com/.extraheader"
            env[f"GIT_CONFIG_VALUE_{n}"] = f"Authorization: Basic {basic}"
        return env

    def __call__(
        self, *args: str, cwd: Path | None = None, retry: bool = False
    ) -> subprocess.CompletedProcess[bytes]:
        argv = ["git", *args]
        shown = redact(" ".join(argv), [self._token])
        attempts = 1 + (self.retries if retry else 0)
        last: DataAccessError | None = None
        for k in range(attempts):
            self.attempts.append(shown)
            try:
                proc = self._run(argv, cwd, self.env())
            except FileNotFoundError:
                raise UnsafeConfigurationError(
                    "git is not installed", hint="Install git and git-lfs (https://git-lfs.com)."
                ) from None
            if proc.returncode == 0:
                return proc
            stderr = proc.stderr.decode("utf-8", "replace") + proc.stdout.decode("utf-8", "replace")
            if "is not a git command" in stderr and "lfs" in args[:1]:
                raise UnsafeConfigurationError(
                    "git-lfs is not installed", hint="Install git-lfs (https://git-lfs.com) and run `git lfs install`."
                )
            last = classify_git_failure(redact(stderr, [self._token]), command=shown)
            if not isinstance(last, TransferInterruptedError) or k == attempts - 1:
                raise last
            self._sleep(self.backoff_s * (2**k))
        assert last is not None
        raise last
