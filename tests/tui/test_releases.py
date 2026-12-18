"""Installing released engines for the TUI (docs/design/tui.md#starting-it)."""

import subprocess
from pathlib import Path

import pytest

from ox_zero_tui.releases import (
    RELEASE_URL,
    ReleaseError,
    cache_folder,
    install_release,
    is_installed,
    release_version,
)

PYPROJECT = """\
[project]
name = "ox-zero"
version = "{version}"
requires-python = ">=3.15"

[project.scripts]
ox-zero = "ox_zero:main"

[build-system]
requires = ["uv_build>=0.13.5,<0.14.0"]
build-backend = "uv_build"
"""


@pytest.fixture(scope="module")
def releases(tmp_path_factory) -> str:
    """A local stand-in for the GitHub releases: a URL template, laid out like RELEASE_URL,
    under which release 9.9.9 has a wheel whose `ox-zero` prints `fake 9.9.9`."""
    root = tmp_path_factory.mktemp("releases")
    package = root / "package"
    (package / "src" / "ox_zero").mkdir(parents=True)
    (package / "pyproject.toml").write_text(PYPROJECT.format(version="9.9.9"))
    (package / "src" / "ox_zero" / "__init__.py").write_text(
        "def main():\n    print('fake 9.9.9')\n"
    )
    subprocess.run(
        ["uv", "build", "-q", "--wheel", "-o", str(root / "v9.9.9")], cwd=package, check=True
    )
    return f"file://{root}/v{{version}}/ox_zero-{{version}}-py3-none-any.whl"


def run(program: Path) -> str:
    return subprocess.run([program], capture_output=True, text=True, check=True).stdout.strip()


def test_the_release_url_points_at_the_wheel_attached_to_the_github_release() -> None:
    assert RELEASE_URL.format(version="0.2.0") == (
        "https://github.com/VladislavKorecky/ox-zero/releases/download/v0.2.0/"
        "ox_zero-0.2.0-py3-none-any.whl"
    )


@pytest.mark.parametrize(
    ("text", "version"),
    [("0.2.0", "0.2.0"), ("v0.2.0", "0.2.0"), ("10.20.30", "10.20.30")],
)
def test_versions_are_read_with_or_without_v(text: str, version: str) -> None:
    assert release_version(text) == version


@pytest.mark.parametrize("text", ["0.2", "latest", "v", "0.2.0.1", "ox-zero", " 0.2.0", ""])
def test_other_text_is_not_a_version(text: str) -> None:
    assert release_version(text) is None


def test_the_cache_is_under_home_or_xdg_cache_home(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cache_folder() == tmp_path / ".cache" / "ox-zero" / "releases"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_folder() == tmp_path / "xdg" / "ox-zero" / "releases"


def test_installs_a_release_into_its_own_folder(tmp_path, releases) -> None:
    assert not is_installed("9.9.9", tmp_path)
    program = install_release("9.9.9", tmp_path, releases)
    assert program.is_relative_to(tmp_path / "9.9.9")
    assert run(program) == "fake 9.9.9"
    assert is_installed("9.9.9", tmp_path)


def test_an_installed_release_is_reused_without_downloading(tmp_path, releases) -> None:
    first = install_release("9.9.9", tmp_path, releases)
    unreachable = "file:///no/such/folder/v{version}/x.whl"
    assert install_release("9.9.9", tmp_path, unreachable) == first


def test_an_interrupted_install_is_redone(tmp_path, releases) -> None:
    (tmp_path / "9.9.9" / "bin").mkdir(parents=True)
    (tmp_path / "9.9.9" / "leftover").write_text("")
    assert not is_installed("9.9.9", tmp_path)
    program = install_release("9.9.9", tmp_path, releases)
    assert run(program) == "fake 9.9.9"
    assert not (tmp_path / "9.9.9" / "leftover").exists()


def test_a_release_whose_python_is_gone_is_reinstalled(tmp_path, releases) -> None:
    program = install_release("9.9.9", tmp_path, releases)
    python = tmp_path / "9.9.9" / "tools" / "ox-zero" / "bin" / "python"
    python.unlink()
    python.symlink_to(tmp_path / "no-such-python")  # as after the interpreter was removed
    assert not is_installed("9.9.9", tmp_path)
    assert install_release("9.9.9", tmp_path, releases) == program
    assert run(program) == "fake 9.9.9"


def test_concurrent_first_installs_both_succeed(tmp_path, releases) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        programs = list(pool.map(lambda _: install_release("9.9.9", tmp_path, releases), range(4)))
    assert len(set(programs)) == 1
    assert run(programs[0]) == "fake 9.9.9"


def test_an_unknown_release_is_an_error_naming_it(tmp_path, releases) -> None:
    with pytest.raises(ReleaseError, match="1.2.3"):
        install_release("1.2.3", tmp_path, releases)
    assert not is_installed("1.2.3", tmp_path)


def test_without_uv_the_error_says_uv_is_needed(tmp_path, releases, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(ReleaseError, match="uv"):
        install_release("9.9.9", tmp_path, releases)


def test_a_cache_that_cannot_be_created_is_a_release_error(tmp_path, releases) -> None:
    (tmp_path / "file").write_text("")
    with pytest.raises(ReleaseError, match="9.9.9"):
        install_release("9.9.9", tmp_path / "file" / "cache", releases)


def test_a_marker_that_cannot_be_written_is_a_release_error(tmp_path, releases, monkeypatch):
    import ox_zero_tui.releases as module

    real = Path.write_text

    def full_disk(path, *args, **kwargs):
        if path.name == ".installed":
            raise OSError("No space left on device")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(module.Path, "write_text", full_disk)
    with pytest.raises(ReleaseError, match="No space left"):
        install_release("9.9.9", tmp_path, releases)


def test_project_settings_where_the_tui_starts_do_not_apply(tmp_path, releases, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "uv.toml").write_text("this is = not valid toml [")
    monkeypatch.chdir(project)
    assert run(install_release("9.9.9", tmp_path / "cache", releases)) == "fake 9.9.9"
