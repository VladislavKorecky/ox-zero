"""CLI tests for `move`, `info` and engine choice. Expected values come from docs/cli.md."""

import importlib.metadata
import json
from dataclasses import dataclass

import pytest
from cli_requests import with_engine
from random_engine import RandomEngine

from ox_zero.ai import Snapshot
from ox_zero.cli import main

WON_BY_O = "XOX/O__/___"  # O moved last and the board has a pattern.
DRAW = "XXX/XXO/OOO"  # Full, without a pattern.


def run(capsys, *argv: str, engine=None) -> tuple[int, str]:
    """Answer the request with `engine` (a RandomEngine by default) registered as `test`."""
    engines = {"test": RandomEngine() if engine is None else engine}
    code = main(with_engine(argv), engines=engines)
    return code, capsys.readouterr().out


def run_json(capsys, *argv: str, engine=None) -> tuple[int, dict]:
    code, out = run(capsys, *argv, "--format", "json", engine=engine)
    lines = out.splitlines()
    assert len(lines) == 1
    return code, json.loads(lines[0])


def error_code(capsys, *argv: str) -> tuple[int, str]:
    code, answer = run_json(capsys, *argv)
    assert answer["final"] is True
    return code, answer["error"]["code"]


# --- Help and usage ------------------------------------------------------------------------


def test_bare_command_prints_help_to_stderr(capsys) -> None:
    assert main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage" in captured.err


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["move", "--help"], ["info", "-h"]])
def test_help_prints_to_stdout(capsys, argv) -> None:
    assert main(argv) == 0
    assert "usage" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--version"], ["--version", "--format", "json"]])
def test_version_prints_name_and_version_to_stdout(capsys, argv) -> None:
    assert main(argv) == 0
    assert capsys.readouterr().out == f"ox-zero {importlib.metadata.version('ox-zero')}\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["move", "--version"],  # --version stands alone, before any command
        ["info", "--version"],
        ["play"],  # unknown command
        ["status"],  # removed in 1.0.0: the rules come from oxox-lib
        ["info", "--sims", "5"],  # flag the command doesn't take
        ["info", "--verbosity", "1"],
        ["info", "--moves", "5,5"],
        ["info", "--engine", "test"],
        ["move", "--interval", "5"],
        ["move", "--mov", "5,5"],  # abbreviations aren't flags
        ["move", "--sims", "0"],
        ["move", "--time", "0"],
        ["move", "--sims", "x"],
        ["move", "--verbosity", "3"],
        ["move", "--seed", "x"],
        ["move", "--moves", "5,5", "-x"],  # a token starting with - and no digit is a flag
        ["move", "stray"],
        ["move", "--moves", "5,5", "--moves", "6,6"],  # every flag at most once
        ["move", "--position", "_" * 9, "--position", "_" * 9],
        ["move", "--engine", "test", "--engine", "test"],
        ["move", "--engine"],  # the flag needs a name
        ["move", "--sims", "5", "--sims", "6"],
        ["move", "--format", "json", "--format", "json"],
    ],
)
def test_usage_errors(capsys, argv) -> None:
    assert error_code(capsys, *argv) == (2, "usage_error")


def test_usage_error_in_text(capsys) -> None:
    code, out = run(capsys, "info", "--sims", "5")
    assert code == 2
    assert out.startswith("? usage_error: ")
    assert out.endswith("\n\n")
    assert out.count("\n") == 2


def test_invalid_format_gets_a_text_error(capsys) -> None:
    code, out = run(capsys, "info", "--format", "xml")
    assert code == 2
    assert out.startswith("? usage_error: ")


# --- Positions and moves -------------------------------------------------------------------


@pytest.mark.parametrize("position", ["X_O", "XX" + "_" * 7, "O" + "_" * 8])
def test_invalid_positions(capsys, position) -> None:
    assert error_code(capsys, "move", "--position", position) == (3, "invalid_position")


@pytest.mark.parametrize(
    "moves",
    [
        ["5,5", "5,5"],  # occupied
        ["05,5"],  # malformed
        ["12,0"],  # off the board
        ["1,-3"],  # negative, off the board
        ["-1,3"],  # a token starting with - and a digit is a move
    ],
)
def test_illegal_moves(capsys, moves) -> None:
    assert error_code(capsys, "move", "--moves", *moves) == (4, "illegal_move")


def test_move_after_the_end_is_illegal(capsys) -> None:
    assert error_code(capsys, "move", "--position", WON_BY_O, "--moves", "2,2") == (
        4,
        "illegal_move",
    )


def test_illegal_move_error_names_the_move(capsys) -> None:
    _, answer = run_json(capsys, "move", "--position", WON_BY_O, "--moves", "2,2")
    assert "2,2" in answer["error"]["message"]


def test_check_order_usage_before_position(capsys) -> None:
    assert error_code(capsys, "move", "--position", "X", "--sims", "0") == (2, "usage_error")


def test_check_order_position_before_moves(capsys) -> None:
    assert error_code(capsys, "move", "--position", "X", "--moves", "x") == (
        3,
        "invalid_position",
    )


# --- Engines -------------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["move", "analyse"])
def test_without_engine_is_a_usage_error(capsys, command) -> None:
    code = main([command, "--format", "json"], engines={"test": RandomEngine()})
    answer = json.loads(capsys.readouterr().out)
    assert (code, answer["error"]["code"]) == (2, "usage_error")
    assert "--engine" in answer["error"]["message"]


def test_an_unknown_engine_is_a_usage_error_naming_the_engines(capsys) -> None:
    code, answer = run_json(capsys, "move", "--engine", "large-9")
    assert (code, answer["error"]["code"]) == (2, "usage_error")
    assert "large-9" in answer["error"]["message"]
    assert "test" in answer["error"]["message"]


def test_the_named_engine_answers(capsys) -> None:
    engines = {"plus": FixedEngine(0.5), "minus": FixedEngine(-0.5)}
    for name, expected in [("plus", 0.5), ("minus", -0.5)]:
        code = main(["move", "--engine", name, "--format", "json"], engines=engines)
        assert code == 0
        assert json.loads(capsys.readouterr().out)["eval"] == expected


# --- info ----------------------------------------------------------------------------------


def test_info_names_the_version_and_engines(capsys) -> None:
    engines = {"b-1": RandomEngine(), "a-2": RandomEngine()}
    code = main(["info", "--format", "json"], engines=engines)
    assert code == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer == {
        "final": True,
        "version": importlib.metadata.version("ox-zero"),
        "engines": ["a-2", "b-1"],
    }


def test_info_in_text(capsys) -> None:
    code = main(["info"], engines={"b-1": RandomEngine(), "a-2": RandomEngine()})
    assert code == 0
    version = importlib.metadata.version("ox-zero")
    assert capsys.readouterr().out == f"= {version}\n  engines a-2 b-1\n\n"


def test_the_shipped_build_lists_its_engines(capsys) -> None:
    assert main(["info", "--format", "json"]) == 0
    assert "mcts-1" in json.loads(capsys.readouterr().out)["engines"]


# --- move ----------------------------------------------------------------------------------


def text_fields(out: str) -> tuple[str, list[str]]:
    """The head line's value and the names of the further fields of a single text block."""
    assert out.endswith("\n\n")
    lines = out[:-2].split("\n")
    assert lines[0].startswith("= ")
    return lines[0][2:], [line.split(" ")[2] for line in lines[1:]]


def test_move_verbosity_0(capsys) -> None:
    code, out = run(capsys, "move", "--verbosity", "0", "--position", "XXX/XOO/O__")
    assert code == 0
    assert out in ("= 2,1\n\n", "= 2,2\n\n")


def test_move_verbosity_1_is_the_default(capsys) -> None:
    code, out = run(capsys, "move", "--seed", "1")
    best, fields = text_fields(out)
    assert code == 0
    assert fields == ["eval", "status"]
    assert out == f"= {best}\n  eval +0.00\n  status ongoing\n\n"


def test_move_verbosity_2(capsys) -> None:
    code, answer = run_json(capsys, "move", "--verbosity", "2", "--position", "XXX/XOO/O__")
    assert code == 0
    assert list(answer) == ["final", "best", "eval", "status", "line", "sims", "time", "moves"]
    assert answer["sims"] == 800
    assert isinstance(answer["time"], int)
    assert answer["line"][0] == answer["best"]
    # Every legal move, most visited first, ties in flat-index order.
    other = [2, 2] if answer["best"] == [2, 1] else [2, 1]
    assert answer["moves"] == [
        {"move": answer["best"], "prob": 0.5, "visits": 800},
        {"move": other, "prob": 0.5, "visits": 0},
    ]


def test_move_verbosity_2_in_text(capsys) -> None:
    code, out = run(capsys, "move", "--verbosity", "2", "--sims", "3", "--seed", "4")
    best, fields = text_fields(out)
    assert code == 0
    assert fields == ["eval", "status", "line", "sims", "time"] + ["move"] * 144
    assert f"\n  line {best}\n  sims 3\n" in out
    assert f"\n  move {best} prob 0.007 visits 3\n" in out


def test_formats_carry_the_same_fields(capsys) -> None:
    _, out = run(capsys, "move", "--verbosity", "2", "--seed", "9")
    _, answer = run_json(capsys, "move", "--verbosity", "2", "--seed", "9")
    best, fields = text_fields(out)
    assert best == ",".join(map(str, answer["best"]))
    # The text head is the best move, and the text repeats `move` once per entry of `moves`.
    text_names = ["best", *dict.fromkeys(fields)]
    json_names = [key for key in answer if key != "final"]
    assert text_names == [*json_names[:-1], "move"]
    assert json_names[-1] == "moves"


def test_sims_limit(capsys) -> None:
    _, answer = run_json(capsys, "move", "--verbosity", "2", "--sims", "5")
    assert answer["sims"] == 5


def test_time_limit_still_runs_a_simulation(capsys) -> None:
    _, answer = run_json(capsys, "move", "--verbosity", "2", "--time", "1")
    assert answer["sims"] >= 1


def test_first_limit_reached_wins(capsys) -> None:
    _, answer = run_json(capsys, "move", "--verbosity", "2", "--sims", "3", "--time", "100000")
    assert answer["sims"] == 3


def test_same_seed_same_answer(capsys) -> None:
    first = run(capsys, "move", "--seed", "42", "--moves", "5,5")
    assert run(capsys, "move", "--seed", "42", "--moves", "5,5") == first


@pytest.mark.parametrize(
    ("verbosity", "expected"),
    [
        ("0", "= o_wins\n\n"),
        ("1", "= o_wins\n  eval -1.00\n\n"),
        ("2", "= o_wins\n  eval -1.00\n\n"),
    ],
)
def test_move_in_a_finished_game(capsys, verbosity, expected) -> None:
    code, out = run(capsys, "move", "--position", WON_BY_O, "--verbosity", verbosity)
    assert (code, out) == (0, expected)


def test_move_in_a_finished_game_in_json(capsys) -> None:
    _, answer = run_json(capsys, "move", "--position", DRAW)
    assert answer == {"final": True, "status": "draw", "eval": 0.0}


# --- Engines behind the interface ----------------------------------------------------------


@dataclass
class FixedSearch:
    """Always answers the first legal move with the given value for the side to move."""

    best: int
    value: float
    simulations: int = 0

    def step(self) -> None:
        self.simulations += 1

    def snapshot(self) -> Snapshot:
        return Snapshot(self.best, self.value, {self.best: 1.0}, {self.best: 1}, (), 1)


class FixedEngine:
    def __init__(self, value: float) -> None:
        self.value = value

    def start(self, position, seed):
        return FixedSearch(position.cells.index(0), self.value)


@pytest.mark.parametrize(
    ("moves", "value", "expected"),
    # X to move, then O to move; an even position is +0.00 either way, never -0.00.
    [([], 0.5, "+0.50"), (["5,5"], 0.5, "-0.50"), (["5,5"], 0.0, "+0.00")],
)
def test_evaluation_is_from_x_perspective(capsys, moves, value, expected) -> None:
    _, out = run(capsys, "move", "--moves", *moves, engine=FixedEngine(value))
    assert f"  eval {expected}\n" in out


def test_engine_bug_is_an_internal_error(capsys) -> None:
    class BrokenEngine:
        def start(self, position, seed):
            raise RuntimeError("boom")

    code, out = run(capsys, "move", "--format", "json", engine=BrokenEngine())
    assert code == 1
    assert json.loads(out)["error"]["code"] == "internal_error"


# --- Review regressions --------------------------------------------------------------------


def test_text_error_never_contains_a_blank_line(capsys) -> None:
    code, out = run(capsys, "move", "stray\n\nx")
    assert code == 2
    assert out.endswith("\n\n")
    assert out.count("\n") == 2


def test_near_even_evaluation_is_not_negative_zero() -> None:
    from ox_zero.cli.answers import Answer, Eval, render

    assert render(Answer((("eval", Eval(-0.004)),)), "text") == "= +0.00\n\n"


def test_subclassed_errors_keep_their_code(capsys, monkeypatch) -> None:
    import sys

    cli_main = sys.modules["ox_zero.cli.main"]  # the package exports main the function
    from oxox import InvalidPositionError

    class TooSmallError(InvalidPositionError):
        pass

    def raise_too_small(text):
        raise TooSmallError("too small")

    monkeypatch.setattr(cli_main, "parse_position", raise_too_small)
    assert error_code(capsys, "move", "--position", "X") == (3, "invalid_position")


def test_shipped_engine_takes_an_immediate_win(capsys) -> None:
    # X at 5,6 and O at 5,7: X wins at once with 5,8 (X O X), and no other move wins.
    code = main(
        ["move", "--engine", "mcts-1", "--moves", "5,6", "5,7", "--seed", "0", "--verbosity", "0"]
    )
    assert code == 0
    assert capsys.readouterr().out == "= 5,8\n\n"


# --- Engines that can't play ---------------------------------------------------------------


class _Refusing:
    """An engine whose start raises the given error."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def start(self, position, seed):
        raise self.error


def test_unavailable_weights(capsys) -> None:
    from ox_zero.ai.weights import WeightsUnavailable

    engine = _Refusing(WeightsUnavailable("cannot download weights abc: no network"))
    code, answer = run_json(capsys, "move", engine=engine)
    assert (code, answer["error"]["code"]) == (5, "weights_unavailable")
    assert "no network" in answer["error"]["message"]


def test_unsupported_board(capsys) -> None:
    from ox_zero.ai.engine import UnsupportedBoardError

    engine = _Refusing(UnsupportedBoardError("test plays only 12×12 boards, not 3×3"))
    code, answer = run_json(capsys, "move", "--position", "_" * 9, engine=engine)
    assert (code, answer["error"]["code"]) == (6, "unsupported_board")


def test_a_finished_game_needs_no_engine(capsys) -> None:
    from ox_zero.ai.weights import WeightsUnavailable

    engine = _Refusing(WeightsUnavailable("must not be asked"))
    code, answer = run_json(capsys, "move", "--position", WON_BY_O, engine=engine)
    assert code == 0
    assert answer["status"] == "o_wins"
