"""Released engines: installing the wheel of a GitHub release into a cache folder of its own,
so the TUI can analyse with an older build (docs/design/tui.md#starting-it)."""

import fcntl
import os
import re
import shutil
import subprocess
from pathlib import Path

RELEASE_URL = (
    "https://github.com/VladislavKorecky/ox-zero/releases/download/"
    "v{version}/ox_zero-{version}-py3-none-any.whl"
)
"""Where each release's wheel is, with `{version}` such as 0.2.0."""

_VERSION = re.compile(r"v?(\d+\.\d+\.\d+)")
_INSTALLED = ".installed"  # written last, so a folder without it is an interrupted install


class ReleaseError(Exception):
    """A release couldn't be installed."""


def release_version(text: str) -> str | None:
    """The version `text` names, such as 0.2.0 for `0.2.0` or `v0.2.0`, or None if it isn't one."""
    match = _VERSION.fullmatch(text)
    return match.group(1) if match else None


def cache_folder() -> Path:
    """Where installed releases are kept: ox-zero/releases in $XDG_CACHE_HOME, or in ~/.cache
    without it. Deleting it costs only a download on next use."""
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "ox-zero" / "releases"


def is_installed(version: str, cache: Path) -> bool:
    """Whether the release is fully installed in the cache and still runnable: its install
    finished, and its program and the Python it runs on, which lives outside the cache and
    can be removed or upgraded away, still exist."""
    folder = cache / version
    return all(
        path.exists()  # follows symlinks, so a dangling one counts as missing
        for path in (
            folder / _INSTALLED,
            folder / "bin" / "ox-zero",
            folder / "tools" / "ox-zero" / "bin" / "python",
        )
    )


def install_release(version: str, cache: Path, url: str = RELEASE_URL) -> Path:
    """The `ox-zero` program of a release, installed into cache/<version> first if needed.

    uv installs the wheel as a tool of its own, which picks a Python the release supports.
    A leftover of an interrupted install, or an install whose Python is gone, is removed and
    installed again. A lock file per version keeps two TUIs from installing it at once.

    Raises ReleaseError if uv is missing or the release can't be downloaded or installed.
    """
    folder = cache / version
    program = folder / "bin" / "ox-zero"
    if is_installed(version, cache):
        return program
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / f"{version}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes
            if not is_installed(version, cache):  # another TUI may have installed it meanwhile
                _install(version, folder, url)
    except OSError as error:
        raise ReleaseError(f"could not install release {version} in {cache}: {error}") from error
    return program


def _install(version: str, folder: Path, url: str) -> None:
    """Install the release into `folder` afresh, marking it installed once it is complete.

    Raises ReleaseError if uv is missing or the install fails.
    """
    program = folder / "bin" / "ox-zero"
    shutil.rmtree(folder, ignore_errors=True)
    env = {
        **os.environ,
        "UV_TOOL_DIR": str(folder / "tools"),
        "UV_TOOL_BIN_DIR": str(folder / "bin"),
    }
    env.pop("VIRTUAL_ENV", None)
    try:
        done = subprocess.run(
            ["uv", "tool", "install", "--quiet", url.format(version=version)],
            # Not the user's current folder: a project's uv settings there must not apply.
            cwd=folder.parent,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as error:
        raise ReleaseError(
            f"releases are installed with uv, which can't be run: {error}"
        ) from error
    if done.returncode != 0 or not program.exists():
        shutil.rmtree(folder, ignore_errors=True)
        raise ReleaseError(f"could not install release {version}: {done.stderr.strip()}")
    (folder / _INSTALLED).write_text("")
