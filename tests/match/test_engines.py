"""Talking to engines through their commands (docs/design/cli.md)."""

import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from ox_zero_match.engines import Budget, CommandEngine, EngineError, move_command

FAKE = (sys.executable, str(Path(__file__).with_name("fake_engine.py")))
OX_ZERO = (sys.executable, "-c", "from ox_zero.cli import main; raise SystemExit(main())")


def fake(mode: str) -> CommandEngine:
    return CommandEngine("A", (*FAKE, mode), Budget.time(50), 12)


def test_move_command_asks_for_a_bare_json_move() -> None:
    assert move_command(["eng", "--x"], (0, 13), 12, 42, Budget.sims(5)) == [
        "eng", "--x", "move", "--moves", "0,0", "1,1", "--seed", "42",
        "--sims", "5", "--format", "json", "--verbosity", "0",
    ]  # fmt: skip
    assert move_command(["eng"], (143,), 12, 0, Budget.time(1000))[-6:-4] == ["--time", "1000"]


def test_plays_the_real_engine() -> None:
    engine = CommandEngine("A", OX_ZERO, Budget.sims(1), 12)
    move = engine.move((0, 1), seed=1)
    assert 2 <= move < 144


def test_reads_the_version() -> None:
    assert CommandEngine("A", OX_ZERO, Budget.sims(1), 12).version() == (
        f"ox-zero {version('ox-zero')}"
    )
    assert fake("first").version() == "fake 1.0"


def test_a_build_without_version_has_none() -> None:
    assert fake("crash").version() is None


def test_fake_first_mode_works() -> None:
    assert fake("first").move((0, 1), seed=0) == 2


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("error", "illegal_move: nope"),
        ("crash", "exit code 1"),
        ("garbage", "hello"),
        ("offboard", "12,0"),
    ],
)
def test_failures_name_the_engine_and_command(mode: str, message: str) -> None:
    with pytest.raises(EngineError) as raised:
        fake(mode).move((0, 1), seed=0)
    text = str(raised.value)
    assert text.startswith("engine A")
    assert mode in text  # the command is part of the message
    assert message in text


def test_a_command_that_cannot_start_is_an_engine_error() -> None:
    engine = CommandEngine("B", ("no-such-ox-zero-binary",), Budget.sims(1), 12)
    assert engine.version() is None
    with pytest.raises(EngineError, match="engine B .*no-such-ox-zero-binary"):
        engine.move((0, 1), seed=0)


def test_output_that_is_not_utf8_is_an_engine_error() -> None:
    engine = CommandEngine(
        "A", (sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xe9')"),
        Budget.sims(1), 12,
    )  # fmt: skip
    assert engine.version() == "�"
    with pytest.raises(EngineError, match="engine A"):
        engine.move((0, 1), seed=0)
