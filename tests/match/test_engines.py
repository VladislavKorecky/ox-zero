"""Talking to engines through their commands (docs/design/cli.md)."""

import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from ox_zero.game import empty_position, play
from ox_zero_match.engines import (
    Budget,
    Engine,
    EngineError,
    ask_move,
    engine_version,
    move_command,
)

FAKE = (sys.executable, str(Path(__file__).with_name("fake_engine.py")))
OX_ZERO = (sys.executable, "-c", "from ox_zero.cli import main; raise SystemExit(main())")
OPENED = play(play(empty_position(12), 0), 1)  # X 0,0 and O 0,1


def fake(mode: str) -> Engine:
    return Engine("A", (*FAKE, mode), Budget(time=50), f"fake {mode}")


def test_move_command_sends_the_board_and_asks_for_a_bare_json_move() -> None:
    board = "XO" + "_" * 142
    assert move_command(("eng", "--x"), OPENED, 42, Budget(sims=5)) == [
        "eng", "--x", "move", "--position", board, "--seed", "42",
        "--sims", "5", "--format", "json", "--verbosity", "0",
    ]  # fmt: skip


def test_move_command_passes_both_limits_when_both_are_set() -> None:
    assert move_command(("eng",), OPENED, 0, Budget(time=50, sims=5))[6:10] == [
        "--sims", "5", "--time", "50",
    ]  # fmt: skip


def test_plays_the_real_engine() -> None:
    assert 2 <= ask_move(Engine("A", OX_ZERO, Budget(sims=1), "dev"), OPENED, seed=1) < 144


def test_reads_the_version() -> None:
    real = Engine("A", OX_ZERO, Budget(sims=1), "dev")
    assert engine_version(real) == f"ox-zero {version('ox-zero')}"
    assert engine_version(fake("first")) == "fake 1.0"


def test_a_build_without_version_has_none() -> None:
    assert engine_version(fake("crash")) is None


def test_fake_first_mode_works() -> None:
    assert ask_move(fake("first"), OPENED, seed=0) == 2


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("error", "illegal_move: nope"),
        ("crash", "exit code 1"),
        ("garbage", "hello"),
        ("offboard", "12,0"),
    ],
)
def test_failures_name_the_engine_and_its_label(mode: str, message: str) -> None:
    with pytest.raises(EngineError) as raised:
        ask_move(fake(mode), OPENED, seed=0)
    text = str(raised.value)
    assert text.startswith(f"engine A (fake {mode})")
    assert message in text


def test_a_command_that_cannot_start_is_an_engine_error() -> None:
    engine = Engine("B", ("no-such-ox-zero-binary",), Budget(sims=1), "v9 at 0000000")
    assert engine_version(engine) is None
    with pytest.raises(EngineError, match=r"engine B \(v9 at 0000000\)"):
        ask_move(engine, OPENED, seed=0)


def test_output_that_is_not_utf8_is_an_engine_error() -> None:
    script = "import sys; sys.stdout.buffer.write(b'\\xe9')"
    engine = Engine("A", (sys.executable, "-c", script), Budget(sims=1), "dev")
    assert engine_version(engine) == "�"
    with pytest.raises(EngineError, match="engine A"):
        ask_move(engine, OPENED, seed=0)


def test_a_multi_line_version_keeps_its_first_line() -> None:
    script = "print(); print('ox-zero 9.9.9'); print('built from abc123')"
    engine = Engine("A", (sys.executable, "-c", script + " #"), Budget(sims=1), "dev")
    assert engine_version(engine) == "ox-zero 9.9.9"
