"""Entry point tests. Expected behaviour comes from docs/design/tui.md#starting-it."""

import sys
from pathlib import Path

import pytest

import ox_zero_tui.__main__ as entry
from ox_zero_tui.__main__ import engine_command, main
from ox_zero_tui.releases import ReleaseError


@pytest.fixture
def installs(monkeypatch, tmp_path) -> list:
    """Release installs, recorded instead of run: each gives a program path in the cache."""
    calls: list = []
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def install(version: str, cache: Path) -> Path:
        calls.append((version, cache))
        if version == "6.6.6":
            raise ReleaseError("no release 6.6.6")
        return cache / version / "bin" / "ox-zero"

    monkeypatch.setattr(entry, "install_release", install)
    return calls


def executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_without_engine_it_runs_ox_zero_from_the_path(installs) -> None:
    assert engine_command([]) == ["ox-zero"]
    assert installs == []


def test_an_existing_file_is_run_as_the_engine(tmp_path, monkeypatch, installs) -> None:
    program = executable(tmp_path / "my-build")
    monkeypatch.chdir(tmp_path)
    assert engine_command(["--engine", "my-build"]) == [str(program)]
    assert engine_command(["--engine", "./my-build"]) == [str(program)]
    assert engine_command(["--engine", str(program)]) == [str(program)]
    assert installs == []


def test_a_path_is_taken_as_written_not_split(tmp_path, monkeypatch, installs) -> None:
    program = executable(tmp_path / "my build")
    monkeypatch.chdir(tmp_path)
    assert engine_command(["--engine", "my build"]) == [str(program)]


def test_a_file_wins_over_a_release_of_the_same_name(tmp_path, monkeypatch, installs) -> None:
    program = executable(tmp_path / "0.2.0")
    monkeypatch.chdir(tmp_path)
    assert engine_command(["--engine", "0.2.0"]) == [str(program)]
    assert installs == []


def test_a_file_that_is_not_executable_is_a_usage_error(tmp_path, capsys, installs) -> None:
    (tmp_path / "notes.txt").write_text("")
    with pytest.raises(SystemExit) as exit_:
        engine_command(["--engine", str(tmp_path / "notes.txt")])
    assert exit_.value.code == 2
    assert "not executable" in capsys.readouterr().err


@pytest.mark.parametrize("text", ["0.2.0", "v0.2.0"])
def test_a_version_runs_that_release_from_the_cache(text, tmp_path, installs) -> None:
    cache = tmp_path / "cache" / "ox-zero" / "releases"
    assert engine_command(["--engine", text]) == [str(cache / "0.2.0" / "bin" / "ox-zero")]
    assert installs == [("0.2.0", cache)]


def test_installing_a_release_says_so_first(capsys, installs) -> None:
    engine_command(["--engine", "0.2.0"])
    assert "installing ox-zero 0.2.0" in capsys.readouterr().err


def test_a_release_that_cannot_be_installed_exits_with_1(capsys, installs) -> None:
    with pytest.raises(SystemExit) as exit_:
        engine_command(["--engine", "6.6.6"])
    assert exit_.value.code == 1
    assert "no release 6.6.6" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text", ["", "   ", "latest", "uvx ox-zero@0.2.0", "no/such/file", "~nosuchuser/ox-zero"]
)
def test_neither_a_file_nor_a_version_is_a_usage_error(text, capsys, installs) -> None:
    with pytest.raises(SystemExit) as exit_:
        engine_command(["--engine", text])
    assert exit_.value.code == 2
    assert "neither an existing file nor a version" in capsys.readouterr().err


def test_unknown_flags_are_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exit_:
        engine_command(["--engin", "ox-zero"])
    assert exit_.value.code == 2


def test_without_textual_it_explains_how_to_install_it(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "textual", None)  # makes `import textual` fail
    monkeypatch.delitem(sys.modules, "ox_zero_tui.app", raising=False)
    with pytest.raises(SystemExit) as exit_:
        main([])
    assert exit_.value.code == 1
    assert "ox-zero[tui]" in capsys.readouterr().err


def test_other_import_errors_are_not_blamed_on_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ox_zero_tui.board", None)  # a broken TUI module
    monkeypatch.delitem(sys.modules, "ox_zero_tui.app", raising=False)
    with pytest.raises(ImportError):
        main([])
