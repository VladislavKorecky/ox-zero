"""Engines as commands: asking a build for moves through the CLI protocol (docs/design/cli.md)."""

import json
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

from ox_zero.game import IllegalMoveError, parse_move, to_row_col


class EngineError(Exception):
    """An engine failed to answer: it crashed, reported an error or answered nonsense."""


@dataclass(frozen=True)
class Budget:
    """What each move may cost: `--time` milliseconds or `--sims` simulations."""

    flag: str
    value: int

    @staticmethod
    def time(ms: int) -> Budget:
        """A time limit per move, in milliseconds."""
        return Budget("--time", ms)

    @staticmethod
    def sims(count: int) -> Budget:
        """A simulation limit per move."""
        return Budget("--sims", count)


def move_command(
    command: Sequence[str], moves: Sequence[int], n: int, seed: int, budget: Budget
) -> list[str]:
    """The command line asking an engine for its move after `moves`, as a bare JSON answer."""
    played = [",".join(map(str, to_row_col(move, n))) for move in moves]
    return [
        *command,
        "move", "--moves", *played, "--seed", str(seed),
        budget.flag, str(budget.value), "--format", "json", "--verbosity", "0",
    ]  # fmt: skip


@dataclass(frozen=True)
class CommandEngine:
    """One contestant: a name for reports, the command that runs it, its budget per move and
    the board size n. Games start from the protocol's default position, the empty board."""

    name: str
    command: tuple[str, ...]
    budget: Budget
    n: int

    def move(self, moves: Sequence[int], seed: int) -> int:
        """The engine's move after `moves`, as a flat index on the board.

        Raises EngineError if the engine doesn't answer with an on-board move. Whether the
        cell is free is for the caller to check.
        """
        # TODO: no timeout, so a hung engine hangs the match until Ctrl-C; add one if it bites.
        try:
            done = subprocess.run(
                move_command(self.command, moves, self.n, seed, self.budget),
                capture_output=True,
                text=True,
                errors="replace",
            )
        except OSError as error:
            raise self._error(f"could not be started: {error}") from error
        lines = done.stdout.strip().splitlines()
        try:
            answer = json.loads(lines[-1]) if lines else None
        except ValueError:  # malformed JSON, or an integer too long to read
            answer = None
        if isinstance(answer, dict) and isinstance(answer.get("error"), dict):
            error = answer["error"]
            raise self._error(f"answered {error.get('code')}: {error.get('message')}")
        if done.returncode != 0:
            raise self._error(f"exited with exit code {done.returncode}: {done.stderr.strip()}")
        if not isinstance(answer, dict) or not _is_move(answer.get("best")):
            raise self._error(f"answered something other than a move: {done.stdout.strip()!r}")
        row, col = answer["best"]
        try:
            return parse_move(f"{row},{col}", self.n)
        except IllegalMoveError as error:
            raise self._error(f"answered {row},{col}: {error}") from error

    def version(self) -> str | None:
        """What `--version` prints, or None if the build doesn't answer it."""
        try:
            done = subprocess.run(
                [*self.command, "--version"], capture_output=True, text=True, errors="replace"
            )
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None

    def _error(self, problem: str) -> EngineError:
        """An EngineError naming this engine and its command."""
        return EngineError(f"engine {self.name} ({shlex.join(self.command)}) {problem}")


def _is_move(value: object) -> bool:
    """Whether a JSON value is a move: a list of two integers."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    )
