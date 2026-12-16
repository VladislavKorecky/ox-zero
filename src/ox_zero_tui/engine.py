"""Talks to the engine by running `ox-zero` commands, as described in docs/design/cli.md."""

import asyncio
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
        try:
            return Status(
                result=str(answer["status"]),
                to_move=answer["to_move"],
                legal=frozenset((int(row), int(col)) for row, col in answer["legal"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise EngineError("bad_answer", f"unexpected status answer: {answer}") from error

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
                if not isinstance(error, dict):
                    raise EngineError("bad_answer", f"unexpected error answer: {answer}")
                raise EngineError(str(error.get("code")), str(error.get("message")))
            return answer
    detail = (stderr.strip() or stdout.strip()).splitlines()
    reason = detail[-1] if detail else "no output"
    raise EngineError("no_answer", f"the engine gave no answer (exit code {exit_code}): {reason}")
