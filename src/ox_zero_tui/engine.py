"""Talks to the engine by running `ox-zero` commands, as described in docs/design/cli.md."""

import asyncio
import contextlib
import json
from dataclasses import dataclass

from ox_zero_tui.history import Move


class EngineError(Exception):
    """The engine answered with an error, or could not be run or understood."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Status:
    """The engine's answer to `status`: the result, the side to move and the legal moves."""

    result: str
    """`ongoing`, `x_wins`, `o_wins` or `draw`."""
    to_move: str | None
    """`x` or `o`, or None once the game has ended."""
    legal: frozenset[Move]


@dataclass(frozen=True)
class EngineClient:
    """Runs one `ox-zero` process per request.

    `command` is the program and any leading arguments, such as `["uvx", "ox-zero@0.2.0"]`,
    so older builds can be used.
    """

    command: list[str]

    async def status(self, moves: tuple[Move, ...]) -> Status:
        """Ask for the status of the position reached by playing `moves` on the empty board."""
        answer = await self._request("status", moves)
        keys = ("status", "to_move", "legal")
        result, to_move, legal = (answer.get(key) for key in keys)
        if not (
            all(key in answer for key in keys)
            and isinstance(result, str)
            and to_move in ("x", "o", None)
            and isinstance(legal, list)
            and all(_is_move(move) for move in legal)
        ):
            raise EngineError("bad_answer", f"unexpected status answer: {answer}")
        return Status(result, to_move, frozenset((row, col) for row, col in legal))

    async def _request(self, command: str, moves: tuple[Move, ...]) -> dict:
        """Run one request in JSON format and return its final answer, raising its error."""
        argv = [*self.command, command, "--format", "json"]
        if moves:
            argv += ["--moves", *(f"{row},{col}" for row, col in moves)]
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise EngineError("not_started", f"cannot run {argv[0]!r}: {error}") from error
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            # The process may have exited between the cancel and the kill.
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await asyncio.shield(process.wait())
            raise
        return _final_answer(
            stdout.decode(errors="replace"), stderr.decode(errors="replace"), process.returncode
        )


def _final_answer(stdout: str, stderr: str, exit_code: int | None) -> dict:
    """Pick the final answer out of the engine's JSON Lines output, raising its error."""
    for line in stdout.splitlines():
        try:
            answer = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(answer, dict) and answer.get("final") is True:
            if "error" in answer:
                error = answer["error"]
                code = error.get("code") if isinstance(error, dict) else None
                message = error.get("message") if isinstance(error, dict) else None
                if not (isinstance(code, str) and isinstance(message, str)):
                    raise EngineError("bad_answer", f"unexpected error answer: {answer}")
                raise EngineError(code, message)
            return answer
    detail = (stderr.strip() or stdout.strip()).splitlines()
    reason = detail[-1] if detail else "no output"
    raise EngineError("no_answer", f"the engine gave no answer (exit code {exit_code}): {reason}")


def _is_move(value: object) -> bool:
    """Whether a JSON value is a move: a list of two integers."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(coordinate) is int for coordinate in value)
    )
