"""Talking to engines through their commands (docs/design/cli.md)."""

import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from ox_zero.game import empty_position, play
from ox_zero_match.engines import (
    Budget,
    BuildInfo,
    Engine,
    EngineError,
    ask_move,
    build_info,
    move_command,
)

FAKE = (sys.executable, str(Path(__file__).with_name("fake_engine.py")))
OX_ZERO = (sys.executable, "-c", "from ox_zero.cli import main; raise SystemExit(main())")
OPENED = play(play(empty_position(12), 0), 1)  # X 0,0 and O 0,1


def engine(command: tuple[str, ...], name: str = "fake-1", label: str = "dev") -> Engine:
    return Engine("A", command, name, Budget(sims=1), label)


def fake(mode: str) -> Engine:
    return engine((*FAKE, mode), label=f"fake {mode}")


def test_move_command_names_the_engine_and_asks_for_a_bare_json_move() -> None:
    board = "XO" + "_" * 142
    contestant = Engine("A", ("eng", "--x"), "large-2", Budget(sims=5), "dev")
    assert move_command(contestant, OPENED, 42) == [
        "eng", "--x", "move", "--engine", "large-2", "--position", board, "--seed", "42",
        "--sims", "5", "--format", "json", "--verbosity", "0",
    ]  # fmt: skip


def test_move_command_passes_both_limits_when_both_are_set() -> None:
    contestant = Engine("A", ("eng",), "large-2", Budget(time=50, sims=5), "dev")
    assert move_command(contestant, OPENED, 0)[8:12] == ["--sims", "5", "--time", "50"]


def test_plays_the_real_engine() -> None:
    assert 2 <= ask_move(engine(OX_ZERO, "mcts-1"), OPENED, seed=1) < 144


def test_reads_the_build_info() -> None:
    real = build_info(engine(OX_ZERO, "mcts-1"))
    assert real.version == version("ox-zero")
    assert "mcts-1" in real.engines
    assert build_info(fake("first")) == BuildInfo("1.0.0", ("fake-1",))


def test_a_build_from_before_info_is_an_engine_error() -> None:
    with pytest.raises(EngineError, match="no `info`"):
        build_info(fake("old"))


@pytest.mark.parametrize(
    "script",
    [
        'print(\'{"final": true, "version": 1, "engines": []}\')',  # version isn't text
        'print(\'{"final": true, "version": "1.0.0", "engines": "x"}\')',  # engines isn't a list
        'print(\'{"final": true, "version": "1.0.0"}\')',  # engines missing
        "print('hello')",
    ],
)
def test_info_of_the_wrong_shape_is_an_engine_error(script: str) -> None:
    with pytest.raises(EngineError, match="engine A"):
        build_info(engine((sys.executable, "-c", script + " #")))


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
    contestant = engine(("no-such-ox-zero-binary",), label="v9 at 0000000")
    with pytest.raises(EngineError, match=r"engine A \(v9 at 0000000\)"):
        build_info(contestant)
    with pytest.raises(EngineError, match=r"engine A \(v9 at 0000000\)"):
        ask_move(contestant, OPENED, seed=0)


def test_output_that_is_not_utf8_is_an_engine_error() -> None:
    script = "import sys; sys.stdout.buffer.write(b'\\xe9')"
    contestant = engine((sys.executable, "-c", script + " #"))
    with pytest.raises(EngineError, match="engine A"):
        build_info(contestant)
    with pytest.raises(EngineError, match="engine A"):
        ask_move(contestant, OPENED, seed=0)
