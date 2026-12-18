"""Engines as commands: asking a build for moves through the CLI protocol (docs/design/cli.md)."""

import json
import subprocess
from collections.abc import Sequence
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
    """One contestant: a name for reports, the command that runs it, its budget per move and
    a label saying which build it is, such as `v0.3.0 at 21d9c59`."""

    name: str
    command: tuple[str, ...]
    budget: Budget
    label: str


_CELL_TEXT = {Mark.X: "X", Mark.O: "O", Mark.EMPTY: "_"}


def move_command(
    command: Sequence[str], position: Position, seed: int, budget: Budget
) -> list[str]:
    """The command line asking an engine for its move in a position, as a bare JSON answer."""
    board = "".join(_CELL_TEXT[cell] for cell in position.cells)
    limits = [
        *(["--sims", str(budget.sims)] if budget.sims is not None else []),
        *(["--time", str(budget.time)] if budget.time is not None else []),
    ]
    return [
        *command,
        "move", "--position", board, "--seed", str(seed),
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
            move_command(engine.command, position, seed, engine.budget),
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


def engine_version(engine: Engine) -> str | None:
    """The first line the engine's `--version` prints, or None if the build doesn't answer it."""
    try:
        done = subprocess.run(
            [*engine.command, "--version"], capture_output=True, text=True, errors="replace"
        )
    except OSError:
        return None
    lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    return lines[0] if done.returncode == 0 and lines else None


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
