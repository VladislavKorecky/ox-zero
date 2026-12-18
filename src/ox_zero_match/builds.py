"""Engines named by git refs: resolving a ref to a commit and installing that commit's
`ox-zero` into a build folder of its own (docs/design/match-runner.md#engines)."""

import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

# git's messages in English, and its ambiguity warning on whatever the user's config says.
_GIT = ["git", "-c", "core.warnAmbiguousRefs=true"]
_GIT_ENV = {**os.environ, "LC_ALL": "C"}


class BuildError(Exception):
    """A commit couldn't be installed as an engine."""


class RefError(BuildError):
    """A ref doesn't name exactly one commit."""


def repo_root(path: Path) -> Path | None:
    """The top folder of the git checkout holding `path`, or None outside one."""
    done = _git(path, "rev-parse", "--show-toplevel")
    return Path(done.stdout.strip()) if done is not None and done.returncode == 0 else None


def resolve(repo: Path, ref: str) -> str:
    """The full hash of the commit `ref` names in `repo`, as git reads it: a tag, branch,
    hash or expression such as HEAD~1.

    Raises RefError if git can't resolve it, or if it is ambiguous, such as a tag and a branch
    of the same name: git would pick one, and a match must not silently test the other.
    """
    done = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    if done is None:
        raise RefError("git could not be run")
    if done.returncode != 0:
        raise RefError(f"{ref!r} names no commit")
    if "ambiguous" in done.stderr:
        raise RefError(f"{ref!r} is ambiguous; write it in full, such as refs/tags/{ref}")
    return done.stdout.strip()


def uncommitted_head(repo: Path) -> str | None:
    """HEAD's commit if the working tree has uncommitted changes, untracked files included, as
    such changes don't reach a build of HEAD; otherwise None."""
    status = _git(repo, "status", "--porcelain")
    if status is None or status.returncode != 0 or not status.stdout.strip():
        return None
    head = _git(repo, "rev-parse", "HEAD")
    return head.stdout.strip() if head is not None and head.returncode == 0 else None


def install(repo: Path, commit: str, builds: Path) -> Path:
    """Install `commit` from `repo` into builds/<commit> and return its `ox-zero` program.

    The commit's files are exported from git, so uncommitted changes never reach a build, and
    its dependencies come from its own lockfile. A build already there is reused: syncing it
    again costs little and repairs an interrupted install.

    Raises BuildError if the files can't be exported or installed, or the commit has no
    `ox-zero` command.
    """
    folder = builds / commit
    if not folder.exists():
        try:
            builds.mkdir(parents=True, exist_ok=True)
            # Export next to the final folder and rename, so a failed export leaves nothing.
            with tempfile.TemporaryDirectory(dir=builds, prefix=".export-") as temporary:
                source = Path(temporary) / "source"
                _extract(repo, commit, source)
                try:
                    source.rename(folder)
                except OSError:
                    if not folder.exists():  # another runner may have exported it meanwhile
                        raise
        except OSError as error:
            raise BuildError(f"could not export {commit}: {error}") from error
    # The test run's or user's active environment must not stand in for the build's own.
    env = {
        k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    }
    try:
        done = subprocess.run(
            ["uv", "sync", "--locked", "--no-dev", "--no-editable", "--quiet"],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as error:
        raise BuildError(f"could not run uv: {error}") from error
    if done.returncode != 0:
        raise BuildError(f"uv sync failed: {done.stderr.strip()}")
    program = folder / ".venv" / "bin" / "ox-zero"
    if not program.exists():
        raise BuildError(f"commit {commit} has no ox-zero command")
    return program


def _extract(repo: Path, commit: str, destination: Path) -> None:
    """Write the files of `commit` into `destination`, which must not exist yet."""
    with subprocess.Popen(
        [*_GIT, "-C", str(repo), "archive", "--format=tar", commit],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_GIT_ENV,
    ) as process:
        assert process.stdout is not None
        destination.mkdir()
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                archive.extractall(destination, filter="data")
        except tarfile.TarError as error:
            unreadable: tarfile.TarError | None = error
        else:
            unreadable = None
        if unreadable is None:
            process.stdout.read()  # the padding git writes after the end-of-archive marker
        # After a failure, unread output would leave git blocked on a full pipe; closing it
        # lets git exit. After a success, git has written everything, so closing is harmless.
        process.stdout.close()
        stderr = process.stderr.read().decode(errors="replace") if process.stderr else ""
    # git's message explains its own failure; a silent git died of the pipe closed above.
    if process.returncode != 0 and (stderr.strip() or unreadable is None):
        raise OSError(f"git archive failed: {stderr.strip()}")
    if unreadable is not None:
        raise OSError(f"could not unpack the archive: {unreadable}")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    """Run a git command in `repo`, or None if git can't be started."""
    try:
        return subprocess.run(
            [*_GIT, "-C", str(repo), *args],
            capture_output=True,
            text=True,
            errors="replace",
            env=_GIT_ENV,
        )
    except OSError:
        return None
