"""DATA-00 (issue #56): LFS pointers, error classification, redaction, retries.

A fake process runner stands in for git, so these tests need no git, network
or credentials. The fake token below is synthetic.
"""

from __future__ import annotations

import base64
import subprocess

import pytest

from running_contact_validation.datasets.lfs import (
    AccessDeniedError,
    CredentialsMissingError,
    DataAccessError,
    GitRunner,
    LfsObjectMissingError,
    QuotaExceededError,
    TransferInterruptedError,
    UnsafeConfigurationError,
    check_repo_url,
    classify_git_failure,
    parse_lfs_pointer,
    redact,
)

TOKEN = "github_pat_SYNTHETICfakeTOKEN0123456789abcdef"
OID = "4aa9d71becfdce81f0cff506ec61bad36e50b36023281c04ad5739d9ccd090be"


def pointer(oid=OID, size=4000, extra=b""):
    return b"version https://git-lfs.github.com/spec/v1\n" + extra + f"oid sha256:{oid}\nsize {size}\n".encode()


def test_pointer_parsing():
    p = parse_lfs_pointer(pointer())
    assert p is not None and p.oid_sha256 == OID and p.size == 4000
    assert parse_lfs_pointer(pointer(extra=b"ext-0-foo sha256:00\n")) is not None
    assert parse_lfs_pointer(b"\x00C3D binary payload" * 10) is None
    assert parse_lfs_pointer(pointer(oid="A" * 64)) is None
    assert parse_lfs_pointer(pointer(size="01")) is None  # type: ignore[arg-type]
    assert parse_lfs_pointer(pointer() + b"x" * 2000) is None


@pytest.mark.parametrize(
    ("stderr", "cls"),
    [
        (("batch response: This repository is over its data quota. Account responsible for LFS bandwidth "
         "should purchase more data packs to restore access."), QuotaExceededError),
        ("batch response: This repository exceeded its LFS budget.", QuotaExceededError),
        ("fatal: could not read Username for 'https://github.com': terminal prompts disabled",
         CredentialsMissingError),
        ("remote: Repository not found.\nfatal: repository 'https://github.com/o/r/' not found",
         AccessDeniedError),
        ("fatal: Authentication failed for 'https://github.com/o/r/'", AccessDeniedError),
        ("The requested URL returned error: 403", AccessDeniedError),
        ("[4aa9d71b] Object does not exist on the server: [404] Object does not exist on the server",
         LfsObjectMissingError),
        ("error: RPC failed; curl 18 transfer closed with outstanding read data remaining", TransferInterruptedError),
        ("fatal: early EOF", TransferInterruptedError),
        ("Could not resolve host: github.com", TransferInterruptedError),
        ("LFS: read tcp: connection reset by peer", TransferInterruptedError),
        ("something entirely unexpected", DataAccessError),
    ],
)  # fmt: skip
def test_classification(stderr, cls):
    err = classify_git_failure(stderr, command="git x")
    assert type(err) is cls
    assert err.hint  # actionable


def test_redaction():
    text = (
        f"fatal: unable to access 'https://x-access-token:{TOKEN}@github.com/o/r/': 403\n"
        f"Authorization: Basic {base64.b64encode(b'u:p').decode()}\n"
        f"token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345 and {TOKEN}"
    )
    out = redact(text)
    assert TOKEN not in out and "ghp_ABC" not in out and "dTpw" not in out
    assert redact("secret-value here", ["secret-value"]) == "<redacted> here"


def test_repo_url_checks():
    assert check_repo_url("https://github.com/o/r") == "https://github.com/o/r"
    assert check_repo_url("file:///tmp/r.git")
    # SSH GitHub remotes are accepted since DATA-01 (issue #58); see test_data01_ssh_remotes.py.
    assert check_repo_url("ssh://git@github.com/o/r") == "ssh://git@github.com/o/r"
    for bad in (f"https://x:{TOKEN}@github.com/o/r", "https://user@github.com/o/r", "ssh://git@example.com/o/r"):
        with pytest.raises(UnsafeConfigurationError) as ei:
            check_repo_url(bad)
        assert TOKEN not in str(ei.value)


class FakeRun:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, argv, cwd, env):
        self.calls.append((list(argv), dict(env)))
        rc, err = self.outcomes.pop(0)
        return subprocess.CompletedProcess(argv, rc, b"ok", err.encode())


def test_retry_only_transient(monkeypatch):
    run = FakeRun([(128, "fatal: early EOF"), (128, "connection reset by peer"), (0, "")])
    sleeps = []
    g = GitRunner(run=run, sleep=sleeps.append, retries=3, backoff_s=1.0)
    assert g("lfs", "fetch", retry=True).returncode == 0
    assert len(run.calls) == 3 and sleeps == [1.0, 2.0]

    run = FakeRun([(128, "fatal: early EOF")] * 4)
    g = GitRunner(run=run, sleep=lambda s: None, retries=3)
    with pytest.raises(TransferInterruptedError):
        g("lfs", "fetch", retry=True)
    assert len(run.calls) == 4

    for msg, cls in [("Repository not found", AccessDeniedError), ("over its data quota", QuotaExceededError),
                     ("Object does not exist on the server", LfsObjectMissingError)]:  # fmt: skip
        run = FakeRun([(2, msg)] * 4)
        with pytest.raises(cls):
            GitRunner(run=run, sleep=lambda s: None)("lfs", "fetch", retry=True)
        assert len(run.calls) == 1  # never retried


def test_token_never_in_argv_or_errors_and_env_sanitized(monkeypatch):
    monkeypatch.setenv("RCV_DATA_TOKEN", TOKEN)
    monkeypatch.setenv("GIT_TRACE", "1")
    monkeypatch.setenv("GIT_CURL_VERBOSE", "1")
    monkeypatch.setenv("GIT_TRACE_CURL", "1")
    run = FakeRun([(128, f"fatal: Authentication failed for 'https://x-access-token:{TOKEN}@github.com/o/r/'\n{TOKEN}")])
    g = GitRunner(run=run)
    with pytest.raises(AccessDeniedError) as ei:
        g("clone", "https://github.com/o/r", "dest")
    argv, env = run.calls[0]
    assert all(TOKEN not in a for a in argv)
    assert TOKEN not in str(ei.value) and TOKEN not in repr(ei.value)
    assert all(TOKEN not in a for a in g.attempts)
    assert "GIT_TRACE" not in env and "GIT_CURL_VERBOSE" not in env and "GIT_TRACE_CURL" not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0" and env["GIT_LFS_SKIP_SMUDGE"] == "1"
    # the token reaches git only through a GIT_CONFIG_* environment header
    # (pre-existing GIT_CONFIG_* entries of the environment are preserved)
    keys = [k for k in env if k.startswith("GIT_CONFIG_KEY_") and env[k].endswith("extraheader")]
    assert len(keys) == 1 and env[keys[0]] == "http.https://github.com/.extraheader"
    assert int(env["GIT_CONFIG_COUNT"]) > int(keys[0].rsplit("_", 1)[1])
    header = env[keys[0].replace("KEY", "VALUE")]
    assert base64.b64decode(header.split()[-1]).decode() == f"x-access-token:{TOKEN}"


def test_no_token_means_no_auth_header(monkeypatch):
    monkeypatch.delenv("RCV_DATA_TOKEN", raising=False)
    env = GitRunner().env()
    assert not any(k.startswith("GIT_CONFIG_KEY_") and env[k].endswith("extraheader") for k in env)


def test_missing_git_lfs_is_actionable():
    run = FakeRun([(1, "git: 'lfs' is not a git command. See 'git --help'.")])
    with pytest.raises(UnsafeConfigurationError, match="git-lfs is not installed"):
        GitRunner(run=run)("lfs", "fetch")
