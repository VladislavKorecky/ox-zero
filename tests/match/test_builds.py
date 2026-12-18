"""Engines named by git refs: resolving them to commits and installing those commits
(docs/design/match-runner.md#engines)."""

import os
import subprocess
from pathlib import Path

import pytest

from ox_zero_match.builds import BuildError, RefError, install, resolve, uncommitted_head

PYPROJECT = """\
[project]
name = "fake-ox-zero"
version = "1.0"
requires-python = ">=3.15"

[project.scripts]
ox-zero = "fake_ox_zero:main"

[build-system]
requires = ["uv_build>=0.13.5,<0.14.0"]
build-backend = "uv_build"
"""

# The fixture's own git calls ignore the developer's config (signing, hooks, default branch).
GIT_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], env=GIT_ENV, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def write_engine(repo: Path, answer: str) -> None:
    """A package whose `ox-zero` command prints `answer`."""
    package = repo / "src" / "fake_ox_zero"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(f"def main():\n    print({answer!r})\n")


def commit_all(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def repo(tmp_path_factory) -> dict:
    """A repository with two engine commits, `old` tagged v1 (annotated) and `new` on main."""
    path = tmp_path_factory.mktemp("repo")
    git(path, "init", "-q", "-b", "main")
    (path / "pyproject.toml").write_text(PYPROJECT)
    write_engine(path, "old engine")
    subprocess.run(["uv", "lock", "-q"], cwd=path, check=True, env=_uv_env())
    old = commit_all(path, "old")
    git(path, "tag", "-a", "v1", "-m", "v1")
    write_engine(path, "new engine")
    new = commit_all(path, "new")
    return {"path": path, "old": old, "new": new}


def _uv_env() -> dict:
    """The environment without the test run's own virtual environment, so uv uses the project's."""
    return {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV",)}


def run(executable: Path) -> str:
    return subprocess.run([executable], capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.parametrize(
    ("ref", "which"),
    [("HEAD", "new"), ("main", "new"), ("v1", "old"), ("HEAD~1", "old"), ("refs/tags/v1", "old")],
)
def test_names_resolve_to_commits(repo, ref, which) -> None:
    assert resolve(repo["path"], ref) == repo[which]


def test_an_annotated_tag_resolves_to_its_commit_not_the_tag_object(repo) -> None:
    tag_object = git(repo["path"], "rev-parse", "v1")
    assert tag_object != repo["old"]
    assert resolve(repo["path"], "v1") == repo["old"]


def test_full_and_short_hashes_resolve(repo) -> None:
    assert resolve(repo["path"], repo["old"]) == repo["old"]
    assert resolve(repo["path"], repo["old"][:10]) == repo["old"]


@pytest.mark.parametrize("ref", ["v9", "no-such-branch", "", "-h", "HEAD~99", "v1..main"])
def test_unknown_names_are_ref_errors(repo, ref) -> None:
    with pytest.raises(RefError):
        resolve(repo["path"], ref)


def test_a_name_that_is_both_a_tag_and_a_branch_is_ambiguous(tmp_path, repo) -> None:
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    git(clone, "branch", "v1", repo["new"])
    with pytest.raises(RefError, match="ambiguous"):
        resolve(clone, "v1")
    assert resolve(clone, "refs/tags/v1") == repo["old"]


def test_ambiguity_is_caught_even_when_git_is_told_not_to_warn(tmp_path, repo) -> None:
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    git(clone, "branch", "v1", repo["new"])
    git(clone, "config", "core.warnAmbiguousRefs", "false")
    with pytest.raises(RefError, match="ambiguous"):
        resolve(clone, "v1")


def test_installs_each_commit_as_it_was_committed(tmp_path, repo) -> None:
    builds = tmp_path / "builds"
    old = install(repo["path"], repo["old"], builds)
    new = install(repo["path"], repo["new"], builds)
    assert run(old) == "old engine"
    assert run(new) == "new engine"
    assert old.is_relative_to(builds / repo["old"])


def test_a_second_install_reuses_the_build(tmp_path, repo) -> None:
    builds = tmp_path / "builds"
    first = install(repo["path"], repo["new"], builds)
    marker = builds / repo["new"] / "marker"
    marker.write_text("")
    assert install(repo["path"], repo["new"], builds) == first
    assert marker.exists()
    assert run(first) == "new engine"


def test_uncommitted_changes_never_reach_a_build(tmp_path, repo) -> None:
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    write_engine(clone, "uncommitted engine")
    assert run(install(clone, repo["new"], tmp_path / "builds")) == "new engine"


def test_a_commit_without_the_command_is_a_build_error(tmp_path, repo) -> None:
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    text = (clone / "pyproject.toml").read_text().replace("ox-zero = ", "other = ")
    (clone / "pyproject.toml").write_text(text)
    subprocess.run(["uv", "lock", "-q"], cwd=clone, check=True, env=_uv_env())
    commit = commit_all(clone, "no command")
    with pytest.raises(BuildError, match="ox-zero"):
        install(clone, commit, tmp_path / "builds")


def test_a_commit_whose_lockfile_is_stale_is_a_build_error(tmp_path, repo) -> None:
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    text = (clone / "pyproject.toml").read_text().replace('version = "1.0"', 'version = "2.0"')
    (clone / "pyproject.toml").write_text(text)
    commit = commit_all(clone, "stale lock")
    with pytest.raises(BuildError):
        install(clone, commit, tmp_path / "builds")


def test_a_commit_missing_from_the_repo_is_a_build_error(tmp_path, repo) -> None:
    with pytest.raises(BuildError, match="git archive failed"):
        install(repo["path"], "0" * 40, tmp_path / "builds")
    assert list((tmp_path / "builds").iterdir()) == []


def test_an_unsafe_archive_fails_instead_of_hanging(tmp_path, repo) -> None:
    import threading

    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    (clone / "a_link").symlink_to("/etc/passwd")  # refused by the tar data filter
    (clone / "z_big").write_bytes(os.urandom(1 << 20))  # more than a pipe holds
    commit = commit_all(clone, "unsafe")
    raised: list[BaseException] = []

    def attempt() -> None:
        try:
            install(clone, commit, tmp_path / "builds")
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=attempt, daemon=True)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive(), "install hung"
    assert len(raised) == 1 and isinstance(raised[0], BuildError)
    assert "a_link" in str(raised[0])  # the filter's reason, not git's broken pipe


def test_a_failed_build_leaves_no_partial_source_behind(tmp_path, repo, monkeypatch) -> None:
    import ox_zero_match.builds as builds_module

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(builds_module, "_extract", broken)
    with pytest.raises(BuildError, match="disk full"):
        install(repo["path"], repo["new"], tmp_path / "builds")
    assert list((tmp_path / "builds").iterdir()) == []


def test_uncommitted_head_names_head_only_when_the_tree_has_changes(tmp_path, repo) -> None:
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo["path"]), str(clone))
    assert uncommitted_head(clone) is None
    write_engine(clone, "uncommitted engine")
    assert uncommitted_head(clone) == repo["new"]
    git(clone, "checkout", "-q", "--", ".")
    (clone / "new_file.py").write_text("")
    assert uncommitted_head(clone) == repo["new"]
