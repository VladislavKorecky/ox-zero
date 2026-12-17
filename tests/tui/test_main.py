"""Entry point tests. Expected behaviour comes from docs/design/tui.md#starting-it."""

import sys

import pytest

from ox_zero_tui.__main__ import engine_command, main


def test_the_engine_command_defaults_to_ox_zero() -> None:
    assert engine_command([]) == ["ox-zero"]


def test_the_engine_command_is_split_like_a_shell_line() -> None:
    line = "uvx --from 'git+https://example.com/ox zero@v0.2.0' ox-zero"
    assert engine_command(["--engine", line]) == [
        "uvx",
        "--from",
        "git+https://example.com/ox zero@v0.2.0",
        "ox-zero",
    ]


@pytest.mark.parametrize("line", ["", "   ", "uvx 'unclosed"])
def test_an_empty_or_malformed_engine_command_is_a_usage_error(line: str, capsys) -> None:
    with pytest.raises(SystemExit) as exit_:
        engine_command(["--engine", line])
    assert exit_.value.code == 2
    assert "--engine" in capsys.readouterr().err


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
