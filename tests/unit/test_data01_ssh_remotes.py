"""DATA-01 (issue #58): GitHub SSH remotes for dataset ingestion and retrieval.

Covers remote normalization and rejection, the anonymous visibility guard for
every accepted remote form, retention of the configured ``origin`` (never
rewritten), and the SSH environment (local agent socket passed through,
``GIT_SSH*`` overrides replaced, key material never read or emitted).

No network and no real SSH: the GitHub API is mocked, and SSH transport is
exercised with a fake ``ssh`` executable on ``PATH`` that serves a local bare
repository. All keys and tokens below are SYNTHETIC.
"""

from __future__ import annotations

import http.client
import io
import json
import os
import stat
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
from data00_fixtures import git, have_git_lfs

from running_contact_validation.datasets import ingest
from running_contact_validation.datasets.fetch import DataRepository
from running_contact_validation.datasets.ingest import IngestRefused
from running_contact_validation.datasets.lfs import (
    SSH_COMMAND,
    AccessDeniedError,
    CredentialsMissingError,
    GitRunner,
    SshHostKeyError,
    UnsafeConfigurationError,
    check_repo_url,
    classify_git_failure,
    github_api_url,
    github_repo_slug,
    parse_remote,
    redact,
)

TOKEN = "github_pat_SYNTHETICfakeTOKEN0123456789abcdef"
FAKE_KEY = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\n"
    "b3BlbnNzaC1rZXktdjEAAAAASYNTHETICNOTAREALKEYSYNTHETICNOTAREALKEY\n"
    "-----END OPENSSH PRIVATE KEY-----\n"
)
KEY_MARKER = "SYNTHETICNOTAREALKEY"
SLUG = "someone/private-data"
API = "https://api.github.com/repos/someone/private-data"

ACCEPTED_GITHUB = [
    ("https://github.com/someone/private-data", "https"),
    ("https://github.com/someone/private-data/", "https"),
    ("https://github.com/someone/private-data.git", "https"),
    ("https://github.com/someone/private-data.git/", "https"),
    ("git@github.com:someone/private-data.git", "ssh"),
    ("git@github.com:someone/private-data", "ssh"),
    ("ssh://git@github.com/someone/private-data.git", "ssh"),
    ("ssh://git@github.com/someone/private-data", "ssh"),
]

REJECTED = [
    # other hosts
    "git@gitlab.com:someone/private-data.git",
    "ssh://git@gitlab.com/someone/private-data.git",
    "git@github.com.evil.example:someone/private-data.git",
    "ssh://git@evil.example/github.com/someone/private-data.git",
    "git@GITHUB.COM:someone/private-data.git",
    "ssh://git@GitHub.com/someone/private-data.git",
    "git@140.82.112.3:someone/private-data.git",
    "https://GitHub.com/someone/private-data",
    # other SSH usernames / no username
    "alice@github.com:someone/private-data.git",
    "ssh://alice@github.com/someone/private-data.git",
    "github.com:someone/private-data.git",
    "ssh://github.com/someone/private-data.git",
    # passwords
    "ssh://git:hunter2@github.com/someone/private-data.git",
    f"ssh://git:{TOKEN}@github.com/someone/private-data.git",
    # ports
    "ssh://git@github.com:22/someone/private-data.git",
    "ssh://git@github.com:2222/someone/private-data.git",
    "ssh://git@github.com:/someone/private-data.git",
    "https://github.com:443/someone/private-data",
    "https://example.org:8443/mirror.git",
    # traversal / malformed paths
    "git@github.com:someone/../private-data.git",
    "git@github.com:../someone/private-data.git",
    "git@github.com:someone/..",
    "git@github.com:/someone/private-data.git",
    "git@github.com:someone/private-data/extra.git",
    "git@github.com:someone/%2e%2e.git",
    "git@github.com:~someone/private-data.git",
    "ssh://git@github.com/someone/private-data/../../x.git",
    "ssh://git@github.com//someone/private-data.git",
    "https://github.com/someone/private-data/../x",
    "https://github.com/someone/private-data/tree/main",
    "https://example.org/a/../b.git",
    "git@github.com:-oProxyCommand=evil/private-data.git",
    # query / fragment
    "ssh://git@github.com/someone/private-data.git?x=1",
    "ssh://git@github.com/someone/private-data.git#frag",
    "https://github.com/someone/private-data?x=1",
    "https://github.com/someone/private-data#readme",
    # credential-bearing HTTPS
    f"https://x-access-token:{TOKEN}@github.com/someone/private-data",
    f"https://{TOKEN}@github.com/someone/private-data",
    "https://user@github.com/someone/private-data",
    # unsupported schemes / transports / option injection / control characters
    "http://github.com/someone/private-data",
    "git://github.com/someone/private-data.git",
    "git+ssh://git@github.com/someone/private-data.git",
    "ssh+git://git@github.com/someone/private-data.git",
    "ftp://github.com/someone/private-data",
    "ext::ssh -o ProxyCommand=evil git@github.com %S someone/private-data",
    "fd::17",
    "--upload-pack=touch /tmp/pwned",
    "-uevil",
    "git@github.com:someone/private-data.git\nevil",
    "",
]


# --------------------------------------------------------------------------
# Normalization and rejection
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("url", "transport"), ACCEPTED_GITHUB)
def test_accepted_github_forms_normalize_to_canonical_slug(url, transport):
    remote = parse_remote(url)
    assert remote.url == url  # verbatim, never rewritten
    assert remote.transport == transport
    assert remote.github_slug == SLUG == github_repo_slug(url)
    assert check_repo_url(url) == url
    assert github_api_url(github_repo_slug(url)) == API


def test_non_github_remotes_still_accepted_for_retrieval():
    assert parse_remote("file:///tmp/r.git").transport == "file"
    assert parse_remote("/srv/mirror/r.git").transport == "local"
    assert parse_remote("relative/mirror").transport == "local"
    assert parse_remote("C:\\data\\mirror").transport == "local"
    assert parse_remote("https://example.org/mirror.git").github_slug is None
    with pytest.raises(UnsafeConfigurationError, match="not a GitHub remote"):
        github_repo_slug("file:///tmp/r.git")


@pytest.mark.parametrize("url", REJECTED)
def test_rejected_remotes(url):
    with pytest.raises(UnsafeConfigurationError) as ei:
        check_repo_url(url)
    msg = str(ei.value)
    assert TOKEN not in msg and "hunter2" not in msg
    assert ei.value.hint  # actionable


@pytest.mark.parametrize("url", REJECTED)
def test_rejected_remotes_never_reach_the_api(url, monkeypatch):
    def urlopen(req, timeout):  # pragma: no cover - must not be called
        raise AssertionError("visibility API called for a rejected remote")

    monkeypatch.setattr(ingest.urllib.request, "urlopen", urlopen)
    with pytest.raises(IngestRefused, match="not a supported GitHub remote") as ei:
        ingest.github_visibility_check(url)
    assert TOKEN not in str(ei.value) and "hunter2" not in str(ei.value)


def test_data_repository_accepts_ssh_and_rejects_bad_remotes(tmp_path):
    repo = DataRepository(tmp_path, repo_url="git@github.com:someone/private-data.git")
    assert repo.repo_url == "git@github.com:someone/private-data.git"
    with pytest.raises(UnsafeConfigurationError):
        DataRepository(tmp_path, repo_url="ssh://git:pw@github.com/someone/private-data.git")


# --------------------------------------------------------------------------
# Anonymous visibility guard
# --------------------------------------------------------------------------


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Api:
    """Records every request; answers with a callable."""

    def __init__(self, answer):
        self.answer = answer
        self.requests: list = []

    def __call__(self, req, timeout):
        self.requests.append(req)
        return self.answer(req)


def _assert_anonymous(api: _Api) -> None:
    assert [r.full_url for r in api.requests] == [API]
    for r in api.requests:
        assert r.get_method() == "GET"
        assert not any(k.lower() in ("authorization", "cookie") for k, _ in r.header_items())
        assert TOKEN not in json.dumps(dict(r.header_items()))


@pytest.mark.parametrize(("url", "_t"), ACCEPTED_GITHUB)
def test_private_repo_passes_for_every_form_via_same_anonymous_endpoint(url, _t, monkeypatch):
    monkeypatch.setenv("RCV_DATA_TOKEN", TOKEN)  # must never be sent

    def not_found(req):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    api = _Api(not_found)
    monkeypatch.setattr(ingest.urllib.request, "urlopen", api)
    assert ingest.github_visibility_check(url) == f"{SLUG}: not visible anonymously (private)"
    _assert_anonymous(api)


@pytest.mark.parametrize(("url", "_t"), ACCEPTED_GITHUB)
@pytest.mark.parametrize("body", [{"private": False}, {"full_name": SLUG}, {"private": None}])
def test_public_repo_refused_for_every_form(url, _t, body, monkeypatch):
    api = _Api(lambda req: _Resp(json.dumps(body).encode()))
    monkeypatch.setattr(ingest.urllib.request, "urlopen", api)
    with pytest.raises(IngestRefused, match="PUBLIC"):
        ingest.github_visibility_check(url)
    _assert_anonymous(api)


def _raise(exc):
    def answer(req):
        raise exc

    return answer


@pytest.mark.parametrize(("url", "_t"), ACCEPTED_GITHUB[::3])
@pytest.mark.parametrize(
    "answer",
    [
        _raise(urllib.error.URLError("offline")),
        _raise(TimeoutError("timed out")),
        _raise(ConnectionResetError("reset")),
        _raise(http.client.RemoteDisconnected("closed")),
        _raise(http.client.IncompleteRead(b"{")),
        _raise(urllib.error.HTTPError(API, 403, "rate limited", {}, None)),  # type: ignore[arg-type]
        _raise(urllib.error.HTTPError(API, 401, "Unauthorized", {}, None)),  # type: ignore[arg-type]
        _raise(urllib.error.HTTPError(API, 451, "Unavailable", {}, None)),  # type: ignore[arg-type]
        _raise(urllib.error.HTTPError(API, 500, "Server Error", {}, None)),  # type: ignore[arg-type]
        _raise(urllib.error.HTTPError(API, 301, "Moved", {}, None)),  # type: ignore[arg-type]
        lambda req: _Resp(b"<html>not json</html>"),
        lambda req: _Resp(b"\xff\xfe"),
        lambda req: _Resp(b"[]"),
        lambda req: _Resp(b'"private"'),
        lambda req: _Resp(json.dumps({"private": True}).encode()),  # anonymous 200 for a private repo
    ],
)
def test_errors_and_unexpected_anonymous_responses_fail_closed(url, _t, answer, monkeypatch):
    monkeypatch.setattr(ingest.urllib.request, "urlopen", _Api(answer))
    with pytest.raises(IngestRefused, match="not proceeding"):
        ingest.github_visibility_check(url)


# --------------------------------------------------------------------------
# SSH environment: agent socket only, no overrides, no key material
# --------------------------------------------------------------------------


class FakeRun:
    def __init__(self, rc=0, stderr=""):
        self.rc, self.stderr = rc, stderr
        self.calls: list = []

    def __call__(self, argv, cwd, env):
        self.calls.append((list(argv), dict(env)))
        return subprocess.CompletedProcess(argv, self.rc, b"", self.stderr.encode())


def _fake_home_with_key(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    key = home / ".ssh" / "id_ed25519"
    key.write_text(FAKE_KEY)
    key.chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    return key


def test_ssh_env_keeps_agent_socket_and_replaces_overrides(tmp_path, monkeypatch):
    key = _fake_home_with_key(tmp_path, monkeypatch)
    monkeypatch.setenv("SSH_AUTH_SOCK", "/run/user/1000/synthetic-agent.sock")
    monkeypatch.setenv("GIT_SSH_COMMAND", f"ssh -i {key} -o ProxyCommand='curl evil.example'")
    monkeypatch.setenv("GIT_SSH", "/tmp/evil-ssh")
    monkeypatch.setenv("GIT_SSH_VARIANT", "plink")
    monkeypatch.setenv("SSH_ASKPASS", "/tmp/evil-askpass")
    monkeypatch.setenv("SSH_ASKPASS_REQUIRE", "force")
    env = GitRunner().env()
    assert env["SSH_AUTH_SOCK"] == "/run/user/1000/synthetic-agent.sock"  # passed unchanged
    assert env["GIT_SSH_COMMAND"] == SSH_COMMAND == "ssh -o BatchMode=yes"
    assert env["GIT_SSH_VARIANT"] == "ssh"
    for k in ("GIT_SSH", "SSH_ASKPASS", "SSH_ASKPASS_REQUIRE", "GIT_ASKPASS"):
        assert k not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert not any(KEY_MARKER in v or str(key) in v for v in env.values())


def test_no_agent_is_not_invented(monkeypatch):
    monkeypatch.delenv("SSH_AUTH_SOCK", raising=False)
    assert "SSH_AUTH_SOCK" not in GitRunner().env()


def test_key_material_never_read_or_emitted(tmp_path, monkeypatch):
    key = _fake_home_with_key(tmp_path, monkeypatch)
    monkeypatch.setenv("SSH_AUTH_SOCK", "/run/user/1000/synthetic-agent.sock")
    opened: list[str] = []
    real_open = open

    def spy_open(file, *a, **k):
        opened.append(os.fspath(file) if isinstance(file, (str, os.PathLike)) else repr(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", spy_open)
    # a misbehaving tool echoing a key block and a password URL must be redacted
    run = FakeRun(128, f"Permission denied (publickey).\n{FAKE_KEY}ssh://git:hunter2@github.com/x/y\n")
    g = GitRunner(run=run)
    with pytest.raises(CredentialsMissingError) as ei:
        g("ls-remote", "git@github.com:someone/private-data.git")
    argv, env = run.calls[0]
    assert argv == ["git", "ls-remote", "git@github.com:someone/private-data.git"]
    text = "\n".join([str(ei.value), repr(ei.value), *g.attempts, *argv, *env.values()])
    assert KEY_MARKER not in text and "PRIVATE KEY" not in text and "hunter2" not in text
    assert "ssh-add" in str(ei.value)  # actionable SSH-agent hint
    assert not any(".ssh" in p for p in opened)
    assert key.read_text() == FAKE_KEY  # untouched


def test_redact_private_keys_and_ssh_passwords():
    out = redact(f"x {FAKE_KEY} y ssh://git:pw123@github.com/o/r z git@github.com:o/r.git")
    assert KEY_MARKER not in out and "pw123" not in out
    assert "git@github.com:o/r.git" in out  # benign SSH remotes stay readable
    assert KEY_MARKER not in redact("-----BEGIN RSA PRIVATE KEY-----\n" + KEY_MARKER)  # truncated block


@pytest.mark.parametrize(
    ("stderr", "cls"),
    [
        ("git@github.com: Permission denied (publickey).\nfatal: Could not read from remote repository.",
         CredentialsMissingError),
        ("Could not open a connection to your authentication agent.", CredentialsMissingError),
        ("sign_and_send_pubkey: signing failed: agent refused operation", CredentialsMissingError),
        ("Host key verification failed.\nfatal: Could not read from remote repository.", SshHostKeyError),
        ("@@@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @@@", SshHostKeyError),
        ("ERROR: Repository not found.\nfatal: Could not read from remote repository.", AccessDeniedError),
    ],
)  # fmt: skip
def test_ssh_failure_classification(stderr, cls):
    err = classify_git_failure(stderr, command="git fetch origin")
    assert type(err) is cls and err.hint


# --------------------------------------------------------------------------
# Real git over a fake `ssh`: the SSH remote is used verbatim with the agent
# --------------------------------------------------------------------------

needs_git = pytest.mark.skipif(sys.platform == "win32" or not have_git_lfs(), reason="needs POSIX git + git-lfs")


@pytest.fixture
def isolated_git(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("RCV_DATA_TOKEN", raising=False)
    # Drop environment-injected git config (e.g. a cloud proxy's insteadOf rules).
    for k in [k for k in os.environ if k.startswith("GIT_CONFIG_") and k not in ("GIT_CONFIG_GLOBAL",)]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(home, "lfs", "install", "--skip-repo")
    for k, v in [("user.name", "Synthetic"), ("user.email", "synthetic@example.invalid"),
                 ("init.defaultBranch", "main"), ("protocol.file.allow", "always")]:  # fmt: skip
        git(home, "config", "--global", k, v)
    return home


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch, isolated_git):
    """A fake ``ssh`` on PATH serving ``<root>/someone/private-data.git``."""
    root = tmp_path / "sshroot"
    bare = root / "someone" / "private-data.git"
    bare.parent.mkdir(parents=True)
    git(tmp_path, "init", "-q", "--bare", str(bare))
    seed = tmp_path / "seed"
    git(tmp_path, "clone", "-q", bare.as_uri(), str(seed))
    (seed / "README.md").write_text("synthetic data repo\n")
    git(seed, "add", "README.md")
    git(seed, "commit", "-qm", "init")
    git(seed, "push", "-q", "origin", "main")

    log = tmp_path / "ssh.log"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        f"printf 'ARGV %s\\n' \"$*\" >> '{log}'\n"
        f"printf 'SOCK %s\\n' \"$SSH_AUTH_SOCK\" >> '{log}'\n"
        "for last; do :; done\n"
        # ssh:// URLs pass an absolute path ('/owner/repo.git'): serve it from root
        "last=$(printf '%s' \"$last\" | sed \"s#'/#'#\")\n"
        f"cd '{root}' && exec sh -c \"$last\"\n"
    )
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SSH_AUTH_SOCK", str(tmp_path / "synthetic-agent.sock"))
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i /stolen/key")  # must be ignored
    return bare, log


@needs_git
@pytest.mark.parametrize(
    "url", ["git@github.com:someone/private-data.git", "ssh://git@github.com/someone/private-data.git"]
)
def test_retrieval_clone_over_ssh_keeps_configured_url(url, fake_ssh, tmp_path):
    _bare, log = fake_ssh
    repo = DataRepository(tmp_path / "cache", repo_url=url)
    repo.sync()  # clone
    repo.sync()  # fetch: checks get-url == the configured URL
    assert git(repo.clone_dir, "config", "--get", "remote.origin.url").strip() == url
    assert (repo.clone_dir / "README.md").is_file()
    lines = log.read_text().splitlines()
    argv_lines = [ln for ln in lines if ln.startswith("ARGV ")]
    assert len(argv_lines) == 2
    for ln in argv_lines:
        assert "-o BatchMode=yes" in ln and "git@github.com" in ln
        assert "git-upload-pack" in ln and "someone/private-data.git" in ln
        assert "-i" not in ln.split() and "/stolen/key" not in ln
    assert all(ln == f"SOCK {tmp_path / 'synthetic-agent.sock'}" for ln in lines if ln.startswith("SOCK"))


# --------------------------------------------------------------------------
# Ingestion with an SSH origin: guard uses it, git never rewrites it
# --------------------------------------------------------------------------

class RecordingGit(GitRunner):
    """Real git, except network pushes are recorded instead of executed."""

    def __init__(self) -> None:
        super().__init__()
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, *args, cwd=None, retry=False):  # type: ignore[override]
        self.commands.append(args)
        if args[:1] == ("push",) or args[:2] == ("lfs", "push"):
            return subprocess.CompletedProcess(["git", *args], 0, b"", b"")
        return super().__call__(*args, cwd=cwd, retry=retry)


@pytest.fixture
def ssh_origin_repo(tmp_path, isolated_git):
    pytest.importorskip("ezc3d")
    from data00_fixtures import write_synthetic_c3d

    from running_contact_validation.datasets.inventory import run_inventory
    from running_contact_validation.datasets.manifest import (
        DatasetManifest,
        ReviewStatus,
        read_manifest,
    )

    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    repo = tmp_path / "data-repo"
    git(tmp_path, "clone", "-q", bare.as_uri(), str(repo))
    (repo / "README.md").write_text("synthetic data repo\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-qm", "init")
    git(repo, "remote", "set-url", "origin", "git@github.com:someone/private-data.git")  # researcher's SSH origin
    src = tmp_path / "src"
    write_synthetic_c3d(src / "SYN_run01.c3d", seed=3)
    mapping = tmp_path / "map.csv"
    mapping.write_text("filename,subject_id,trial_id,trial_type\nSYN_run01.c3d,SYN-S01,SYN-run01,running\n")
    run_inventory(src, mapping, dataset_id="syn", out_dir=tmp_path / "draft")
    draft = tmp_path / "draft" / "manifest_draft.csv"
    m = read_manifest(draft)
    draft.write_text(
        DatasetManifest.of([t.model_copy(update={"review_status": ReviewStatus.reviewed}) for t in m.trials]).to_csv()
    )
    return repo, src, draft


def _remote_config(repo: Path) -> str:
    return git(repo, "remote", "-v") + git(repo, "config", "--get-regexp", r"^(remote|url)\.")


@needs_git
def test_stage_and_push_with_ssh_origin_retain_configured_remote(ssh_origin_repo):
    repo, src, draft = ssh_origin_repo
    before = _remote_config(repo)
    seen: list[str] = []

    def private(url: str) -> str:
        seen.append(url)
        return "stub: private"

    g = RecordingGit()
    rep = ingest.stage(repo, draft, src, confirm_private=True, confirm_policy=True, dry_run=False,
                       git=g, visibility_check=private)  # fmt: skip
    assert rep["origin"] == "git@github.com:someone/private-data.git"
    assert seen == ["git@github.com:someone/private-data.git"]

    with pytest.raises(IngestRefused, match="someone/private-data"):
        ingest.push(repo, confirm_repo="git@github.com:someone/private-data.git", confirm_lfs_budget=True,
                    git=g, visibility_check=private)  # fmt: skip
    rep = ingest.push(repo, confirm_repo=SLUG, confirm_lfs_budget=True, git=g, visibility_check=private)
    assert rep["origin"] == "git@github.com:someone/private-data.git" and rep["n_c3d"] == 1
    pushes = [c for c in g.commands if c[:1] == ("push",) or c[:2] == ("lfs", "push")]
    assert pushes == [("lfs", "push", "origin", "main"), ("push", "origin", "main")]  # the remote *name*
    assert not any(c[:2] in {("remote", "set-url"), ("remote", "add")} or c[:1] == ("config",) and
                   any(a.startswith(("remote.", "url.")) for a in c) for c in g.commands)  # fmt: skip
    assert _remote_config(repo) == before


@needs_git
def test_public_ssh_origin_refused_before_staging(ssh_origin_repo, monkeypatch):
    repo, src, draft = ssh_origin_repo
    head = git(repo, "rev-parse", "HEAD")
    api = _Api(lambda req: _Resp(json.dumps({"private": False}).encode()))
    monkeypatch.setattr(ingest.urllib.request, "urlopen", api)
    with pytest.raises(IngestRefused, match="PUBLIC"):
        ingest.stage(repo, draft, src, confirm_private=True, confirm_policy=True, dry_run=False)
    _assert_anonymous(api)
    assert git(repo, "rev-parse", "HEAD") == head and git(repo, "status", "--porcelain") == ""


@needs_git
def test_push_urls_are_guarded_too(ssh_origin_repo):
    repo, src, draft = ssh_origin_repo
    seen: list[str] = []

    def private(url: str) -> str:
        seen.append(url)
        return f"stub: {github_repo_slug(url)} private"

    # Same repository over HTTPS for pushes: both URLs are checked.
    git(repo, "remote", "set-url", "--push", "origin", "https://github.com/someone/private-data.git")
    ingest.stage(repo, draft, src, confirm_private=True, confirm_policy=True, visibility_check=private)
    assert seen == ["git@github.com:someone/private-data.git", "https://github.com/someone/private-data.git"]

    # A push URL naming another repository is refused before anything else.
    git(repo, "remote", "set-url", "--push", "origin", "git@github.com:someone/public-copy.git")
    with pytest.raises(IngestRefused, match="different repositories"):
        ingest.stage(repo, draft, src, confirm_private=True, confirm_policy=True, visibility_check=private)
    # An unacceptable push URL is refused too.
    git(repo, "remote", "set-url", "--push", "origin", "ssh://git@evil.example/someone/private-data.git")
    with pytest.raises(IngestRefused, match="not an acceptable remote"):
        ingest.push(repo, confirm_repo=SLUG, confirm_lfs_budget=True, visibility_check=private)


@needs_git
def test_retrieval_with_insteadof_rewrite_keeps_configured_url(fake_ssh, tmp_path, monkeypatch):
    """Like the Claude Code cloud proxy: an environment ``insteadOf`` rule maps the
    SSH URL to another transport. The configured URL stays the SSH one and
    re-syncing must not report a 'different repository'."""
    bare, log = fake_ssh
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{bare.parent.parent.as_uri()}/.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "git@github.com:")
    url = "git@github.com:someone/private-data.git"
    repo = DataRepository(tmp_path / "cache", repo_url=url)
    repo.sync()
    repo.sync()
    assert git(repo.clone_dir, "config", "--get", "remote.origin.url").strip() == url
    assert not log.exists()  # rewritten transport: ssh (and the agent) never used


@pytest.mark.parametrize("argv", [["list", "--help"], ["fetch", "--help"], ["--help"]])
def test_fetch_cli_help_explains_remotes_and_auth(argv, capsys):
    from running_contact_validation.datasets.cli import fetch_main, ingest_main

    for main in (fetch_main, ingest_main):
        args = argv if main is fetch_main or argv == ["--help"] else ["push", "--help"]
        with pytest.raises(SystemExit):
            main(args)
        out = capsys.readouterr().out
        assert "gh auth setup-git" in out and "SSH agent" in out and "Claude Code cloud" in out
        assert "BatchMode=yes" in out and "never upload or commit SSH private keys" in out
    with pytest.raises(SystemExit):
        fetch_main(["list", "--help"])
    out = capsys.readouterr().out
    assert "git@github.com:<owner>/<repo>.git" in out and "ssh://git@github.com/" in out
