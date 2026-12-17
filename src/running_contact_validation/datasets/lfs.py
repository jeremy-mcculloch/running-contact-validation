"""Git / Git LFS plumbing for the private data repository.

* :func:`parse_lfs_pointer` parses an LFS pointer file (spec v1).
* :func:`parse_remote` / :func:`check_repo_url` accept only credential-free
  remotes: ``https://`` (no userinfo), ``file://``/local paths (tests,
  mirrors), and the two GitHub SSH forms ``git@github.com:<owner>/<repo>.git``
  and ``ssh://git@github.com/<owner>/<repo>.git`` (user exactly ``git``, host
  exactly ``github.com``, no password, port, query, fragment or traversal).
  :func:`github_repo_slug` normalizes every accepted GitHub form to the
  canonical ``owner/repo`` used for the anonymous visibility check. The
  remote URL itself is never rewritten.
* :class:`GitRunner` runs ``git`` with a sanitized environment: no terminal
  prompts, no trace/verbose variables that could print credentials, no
  caller-supplied ``GIT_SSH*`` overrides, and every message passed through
  :func:`redact`. Credentials are never placed in command arguments or URLs.
* :func:`classify_git_failure` maps git/LFS stderr to one of the actionable
  :class:`DataAccessError` subclasses. Only :class:`TransferInterruptedError`
  is retried.

Authentication is delegated to git's own credential mechanisms: in Claude
Code cloud, the GitHub integration/proxy (HTTPS); on the researcher's local
workstation, a credential helper / ``gh auth setup-git`` (HTTPS) or an
already-running local SSH agent (``SSH_AUTH_SOCK``; SSH remotes). The SSH
agent is used through the system ``ssh`` with ``BatchMode=yes`` (no passphrase
or host-key prompts); this module never reads, copies or logs private keys and
does not assume an SSH agent exists in Claude Code cloud. As the documented
fallback, a fine-grained read-only token may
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
    "SSH_COMMAND",
    "AccessDeniedError",
    "ChecksumMismatchError",
    "CredentialsMissingError",
    "DataAccessError",
    "GitRemote",
    "GitRunner",
    "LfsObjectMissingError",
    "LfsPointer",
    "QuotaExceededError",
    "SshHostKeyError",
    "TransferInterruptedError",
    "UnsafeConfigurationError",
    "check_repo_url",
    "classify_git_failure",
    "github_api_url",
    "github_repo_slug",
    "parse_lfs_pointer",
    "parse_remote",
    "redact",
]

LFS_SPEC = "https://git-lfs.github.com/spec/v1"
DEFAULT_TOKEN_ENV = "RCV_DATA_TOKEN"
#: The only SSH command git/git-lfs are allowed to use. Any caller-supplied
#: ``GIT_SSH``/``GIT_SSH_COMMAND`` (and ``core.sshCommand``, which the
#: environment variable takes precedence over) is replaced by it. ``BatchMode``
#: forbids passphrase/password/host-key prompts, so authentication can only
#: come from an already-running SSH agent (or keys usable without a prompt as
#: configured in ``~/.ssh/config``); unknown host keys fail closed.
SSH_COMMAND = "ssh -o BatchMode=yes"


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
        "attach running-contact-validation-data to the session (GitHub integration; there "
        "is no SSH agent in the cloud, so use the https:// URL); on your local workstation, "
        "either run `gh auth login && gh auth setup-git` (https:// remote) or load your key "
        "into the local SSH agent (`ssh-add`; git@github.com: remote); fallback: put a "
        "fine-grained read-only token in the environment variable "
        f"{DEFAULT_TOKEN_ENV} via a secret manager. See docs/data_handling.md §6."
    )


class AccessDeniedError(DataAccessError):
    hint = (
        "The credential was refused or the repository is not visible to it (GitHub "
        "reports private repositories you cannot read as 'not found'). For an SSH remote, "
        "check that the local SSH agent is running and holds a key registered with this "
        "GitHub account (`ssh-add -l`, `ssh -T git@github.com`). Ask the data owner to grant "
        "read access to running-contact-validation-data for this account/integration. "
        "See docs/data_handling.md §6."
    )


class SshHostKeyError(DataAccessError):
    hint = (
        "SSH could not verify github.com's host key (prompts are disabled). Add GitHub's "
        "published host key to ~/.ssh/known_hosts after checking its fingerprint against "
        "GitHub's documentation, then retry. See docs/data_handling.md §6."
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
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.DOTALL),
        "<redacted-private-key>",
    ),
    (re.compile(r"(?i)(https?://)[^/\s@]+@"), r"\1<redacted>@"),
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]*):[^/\s@]+@"), r"\1:<redacted>@"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,})"), "<redacted-token>"),
    (re.compile(r"(?i)(authorization:\s*)(\S+\s+)?\S+"), r"\1<redacted>"),
    (re.compile(r"(?i)(x-access-token:)\S+"), r"\1<redacted>"),
]


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove credentials (URL userinfo/passwords, GitHub tokens, auth headers,
    private-key blocks, known secrets)."""
    for s in secrets:
        if s:
            text = text.replace(s, "<redacted>")
    for pat, rep in _SECRET_PATTERNS:
        text = pat.sub(rep, text)
    return text


@dataclass(frozen=True)
class GitRemote:
    """A validated remote. ``url`` is the caller's URL, verbatim (never rewritten)."""

    url: str
    transport: str  # "https" | "ssh" | "file" | "local"
    github_slug: str | None  # canonical "owner/repo" for GitHub remotes, else None


_OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\Z")
_REPO_RE = re.compile(r"[A-Za-z0-9_.][A-Za-z0-9_.-]{0,99}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_DRIVE_RE = re.compile(r"[A-Za-z]:[\\/]")
_SUPPORTED = (
    "https://github.com/<owner>/<repo>[.git], git@github.com:<owner>/<repo>.git or "
    "ssh://git@github.com/<owner>/<repo>.git"
)


def _unsafe(message: str, hint: str | None = None) -> UnsafeConfigurationError:
    return UnsafeConfigurationError(message, hint=hint or f"Use a credential-free remote: {_SUPPORTED}.")


def _owner_repo(path: str, *, allow_trailing_slash: bool) -> str:
    """``owner/repo[.git]`` -> canonical ``owner/repo``; raise on anything else."""
    if allow_trailing_slash and path.endswith("/"):
        path = path[:-1]
    path = path.removesuffix(".git")
    parts = path.split("/")
    if len(parts) != 2:
        raise _unsafe("the GitHub remote path must be exactly <owner>/<repo>")
    owner, repo = parts
    if not _OWNER_RE.match(owner) or not _REPO_RE.match(repo) or set(repo) <= {"."}:
        raise _unsafe("the GitHub remote has an invalid <owner>/<repo> path")
    return f"{owner}/{repo}"


def parse_remote(url: str) -> GitRemote:
    """Validate a data-repository remote without changing it.

    Accepted: ``https://`` without userinfo (GitHub URLs must have an exact
    ``owner/repo`` path, optionally with ``.git`` and/or a trailing slash),
    ``file://`` URLs and local paths, ``git@github.com:<owner>/<repo>[.git]``
    and ``ssh://git@github.com/<owner>/<repo>[.git]``. Rejected: embedded
    credentials, SSH users other than ``git``, SSH hosts other than exactly
    ``github.com``, explicit ports, query strings/fragments, traversal or
    malformed GitHub paths, option-like (``-...``) values, control characters
    and every other scheme (``http``, ``git``, ``ext::``, ...). Error messages
    never echo the URL.
    """
    if not url or _CONTROL_RE.search(url):
        raise _unsafe("the data-repository URL is empty or contains control characters")
    if url.startswith("-"):
        raise _unsafe("the data-repository URL must not start with '-'")
    if "://" in url:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme in ("https", "ssh") and "@" in parts.netloc and (scheme == "https" or parts.password is not None):
            raise _unsafe(
                "the data-repository URL contains credentials",
                hint="Remove user:token@ from the URL; use a credential helper, a local SSH agent or the "
                "token environment variable.",
            )
        if scheme not in ("https", "ssh", "file"):
            raise _unsafe(f"unsupported URL scheme {scheme!r}")
        if parts.query or parts.fragment or "?" in url or "#" in url:
            raise _unsafe("the data-repository URL must not contain a query string or fragment")
        if scheme == "file":
            return GitRemote(url, "file", None)
        if scheme == "ssh":
            if parts.netloc != "git@github.com":
                raise _unsafe(
                    "SSH remotes must use user 'git', host exactly 'github.com' and no password or port"
                )
            return GitRemote(url, "ssh", _owner_repo(parts.path[1:], allow_trailing_slash=False))
        # https
        if parts.netloc.lower() == "github.com":
            if parts.netloc != "github.com" or url[: len("https://")] != "https://":
                raise _unsafe("GitHub HTTPS remotes must start with exactly 'https://github.com/'")
            return GitRemote(url, "https", _owner_repo(parts.path[1:], allow_trailing_slash=True))
        if ":" in parts.netloc.rsplit("]", 1)[-1]:
            raise _unsafe("the data-repository URL must not specify a port")
        if any(seg in ("..", ".") for seg in parts.path.split("/")) or "%" in parts.path:
            raise _unsafe("the data-repository URL path must not contain traversal or escapes")
        return GitRemote(url, "https", None)
    # No scheme: git treats "<x>:<y>" with no '/' before the first ':' as an
    # scp-like SSH address (and "<transport>::<addr>" as a remote helper).
    colon, slash = url.find(":"), url.find("/")
    if colon != -1 and (slash == -1 or colon < slash) and not _DRIVE_RE.match(url):
        prefix = "git@github.com:"
        if not url.startswith(prefix):
            raise _unsafe("SSH remotes must be exactly git@github.com:<owner>/<repo>.git (user 'git', host 'github.com')")
        return GitRemote(url, "ssh", _owner_repo(url[len(prefix) :], allow_trailing_slash=False))
    return GitRemote(url, "local", None)  # local path (tests, researcher mirrors)


def check_repo_url(url: str) -> str:
    """Validate ``url`` with :func:`parse_remote` and return it unchanged."""
    return parse_remote(url).url


def github_repo_slug(url: str) -> str:
    """Canonical ``owner/repo`` of an accepted GitHub HTTPS or SSH remote."""
    slug = parse_remote(url).github_slug
    if slug is None:
        raise _unsafe("not a GitHub remote")
    return slug


def github_api_url(slug: str) -> str:
    """The canonical (HTTPS) REST endpoint for ``owner/repo``."""
    owner, repo = slug.split("/")
    return f"https://api.github.com/repos/{owner}/{repo}"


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
        SshHostKeyError,
        re.compile(r"(?i)host key verification failed|remote host identification has changed"),
    ),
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
            r"no credentials|credential helper .* not found|"
            r"could not open a connection to your authentication agent|"
            r"error connecting to agent|agent refused operation|"
            r"permission denied \(publickey\)"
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
#: ``SSH_AUTH_SOCK`` (the local agent's socket path, not key material) is kept
#: so that a running SSH agent can authenticate; ``GIT_SSH*`` overrides are
#: replaced by :data:`SSH_COMMAND`.
_UNSAFE_ENV = re.compile(r"^(GIT_TRACE.*|GIT_CURL_VERBOSE|GIT_ASKPASS|SSH_ASKPASS.*|GIT_SSH.*|GCM_TRACE.*)$")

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
        env["GIT_SSH_COMMAND"] = SSH_COMMAND
        env["GIT_SSH_VARIANT"] = "ssh"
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
