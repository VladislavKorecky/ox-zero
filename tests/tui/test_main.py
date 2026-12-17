"""Entry point tests. Expected behaviour comes from docs/design/tui.md#boundary."""

import sys

import pytest

from ox_zero_tui.__main__ import main


def test_without_textual_it_explains_how_to_install_it(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "textual", None)  # makes `import textual` fail
    monkeypatch.delitem(sys.modules, "ox_zero_tui.app", raising=False)
    with pytest.raises(SystemExit) as exit_:
        main()
    assert exit_.value.code == 1
    assert "ox-zero[tui]" in capsys.readouterr().err


def test_other_import_errors_are_not_blamed_on_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ox_zero_tui.board", None)  # a broken TUI module
    monkeypatch.delitem(sys.modules, "ox_zero_tui.app", raising=False)
    with pytest.raises(ImportError):
        main()
