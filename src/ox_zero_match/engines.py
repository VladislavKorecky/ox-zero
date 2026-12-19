"""Engines as commands: asking a build for moves through the CLI protocol (docs/design/cli.md)."""

import json
import subprocess
from dataclasses import dataclass

from ox_zero.game import IllegalMoveError, Mark, Position, parse_move


class EngineError(Exception):
    """An engine failed to answer: it crashed, reported an error or answered nonsense."""


@dataclass(frozen=True)
class Budget:
    """What each move may cost: `time` milliseconds, `sims` simulations, or both, in which
    case the engine stops at whichever it reaches first. None means no such limit."""

    time: int | None = None
    sims: int | None = None


@dataclass(frozen=True)
class Engine:
    """One contestant: a name for reports (A or B), the command that runs its build, the
    engine it plays in that build, its budget per move and a label saying which build and
    engine it is, such as `v1.0.0:mcts-1 at 21d9c59`."""

    name: str
    command: tuple[str, ...]
    engine_name: str
    budget: Budget
    label: str


@dataclass(frozen=True)
class BuildInfo:
    """What a build's `info` answers: its version and the engines it ships."""

    version: str
    engines: tuple[str, ...]


_CELL_TEXT = {Mark.X: "X", Mark.O: "O", Mark.EMPTY: "_"}


def move_command(engine: Engine, position: Position, seed: int) -> list[str]:
    """The command line asking an engine for its move in a position, as a bare JSON answer."""
    board = "".join(_CELL_TEXT[cell] for cell in position.cells)
    budget = engine.budget
    limits = [
        *(["--sims", str(budget.sims)] if budget.sims is not None else []),
        *(["--time", str(budget.time)] if budget.time is not None else []),
    ]
    return [
        *engine.command,
        "move", "--engine", engine.engine_name, "--position", board, "--seed", str(seed),
        *limits, "--format", "json", "--verbosity", "0",
    ]  # fmt: skip


def ask_move(engine: Engine, position: Position, seed: int) -> int:
    """The engine's move in an ongoing position, as a flat index on the board.

    Raises EngineError if the engine doesn't answer with an on-board move. Whether the cell
    is free is for the referee to check.
    """
    # TODO: no timeout, so a hung engine hangs the match until Ctrl-C; add one if it bites.
    try:
        done = subprocess.run(
            move_command(engine, position, seed),
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as error:
        raise engine_error(engine, f"could not be started: {error}") from error
    lines = done.stdout.strip().splitlines()
    try:
        answer = json.loads(lines[-1]) if lines else None
    except ValueError:  # malformed JSON, or an integer too long to read
        answer = None
    if isinstance(answer, dict) and isinstance(answer.get("error"), dict):
        error = answer["error"]
        raise engine_error(engine, f"answered {error.get('code')}: {error.get('message')}")
    if done.returncode != 0:
        problem = f"exited with exit code {done.returncode}: {done.stderr.strip()}"
        raise engine_error(engine, problem)
    if not isinstance(answer, dict) or not _is_move(answer.get("best")):
        problem = f"answered something other than a move: {done.stdout.strip()!r}"
        raise engine_error(engine, problem)
    row, col = answer["best"]
    try:
        return parse_move(f"{row},{col}", position.n)
    except IllegalMoveError as error:
        raise engine_error(engine, f"answered {row},{col}: {error}") from error


def build_info(engine: Engine) -> BuildInfo:
    """What the engine's build answers to `info`.

    Raises EngineError if it can't: a build from before 1.0.0 has no `info`.
    """
    try:
        done = subprocess.run(
            [*engine.command, "info", "--format", "json"],
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as error:
        raise engine_error(engine, f"could not be started: {error}") from error
    if done.returncode != 0:
        raise engine_error(engine, "has no `info`: it is a build from before ox-zero 1.0.0")
    lines = done.stdout.strip().splitlines()
    try:
        answer = json.loads(lines[-1]) if lines else None
    except ValueError:  # malformed JSON, or an integer too long to read
        answer = None
    found = answer if isinstance(answer, dict) else {}
    version, engines = found.get("version"), found.get("engines")
    if not (
        isinstance(version, str)
        and isinstance(engines, list)
        and all(isinstance(name, str) for name in engines)
    ):
        raise engine_error(engine, f"answered `info` with {done.stdout.strip()!r}")
    return BuildInfo(version, tuple(engines))


def engine_error(engine: Engine, problem: str) -> EngineError:
    """An EngineError naming the engine and its build."""
    return EngineError(f"engine {engine.name} ({engine.label}) {problem}")


def _is_move(value: object) -> bool:
    """Whether a JSON value is a move: a list of two integers."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    )
