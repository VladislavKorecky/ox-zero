"""Talks to the engine by running `ox-zero` commands, as described in docs/design/cli.md."""

import asyncio
import contextlib
import json
import math
import os
import signal
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import NoReturn

from ox_zero_tui.history import Move

LINE_LIMIT = 1 << 20
"""Longest output line read from the engine, in bytes. A verbosity-2 report on a 12×12 board
is about 10 KB, above asyncio's default of 64 KiB only for boards over 30×30 or so."""


STDERR_WAIT = 1.0
"""Seconds to wait for the rest of stderr after the engine has exited without an answer."""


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
class MoveStat:
    """One legal move in an analysis report: its share of the visits and its visit count."""

    move: Move
    prob: float
    visits: int


@dataclass(frozen=True)
class Report:
    """One report of `analyse` at verbosity 2: a progress report, or the final answer.

    The search fields are None or empty when the game has ended, as the engine then answers
    at once with only the status and the exact evaluation.
    """

    final: bool
    status: str
    eval: float
    """Expected score in -1 … +1 from X's perspective."""
    best: Move | None
    line: tuple[Move, ...]
    sims: int | None
    time: int | None
    """Milliseconds of searching."""
    moves: tuple[MoveStat, ...]
    """Every legal move, most visited first."""


@dataclass(frozen=True)
class EngineClient:
    """Runs one `ox-zero` process per request.

    `command` is the program and any leading arguments, such as the `ox-zero` of a release
    installed in the cache, so older builds can be used. Each process gets a process group of
    its own, and a cancelled request kills the whole group, so a wrapper's engine child goes
    with it.
    """

    command: list[str]

    async def version(self) -> str | None:
        """The last line the engine's `--version` prints, skipping any wrapper output before
        it, or None if it fails or prints nothing, as builds before the flag existed do."""
        try:
            process = await self._start([*self.command, "--version"])
        except EngineError:
            return None
        try:
            stdout, _ = await process.communicate()
        finally:
            await _kill(process)
        lines = stdout.decode(errors="replace").strip().splitlines()
        return lines[-1].strip() if process.returncode == 0 and lines else None

    async def status(self, moves: tuple[Move, ...]) -> Status:
        """Ask for the status of the position reached by playing `moves` on the empty board."""
        process = await self._spawn("status", moves)
        try:
            stdout, stderr = await process.communicate()
        finally:
            await _kill(process)
        answer = _final_answer(
            stdout.decode(errors="replace"), stderr.decode(errors="replace"), process.returncode
        )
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

    async def analyse(self, moves: tuple[Move, ...], on_report: Callable[[Report], None]) -> None:
        """Analyse the position reached by `moves`, passing every report to `on_report`.

        Runs until cancelled, which kills the engine. Returns after the final answer, which
        comes at once for a finished game; raises the engine's error.
        """
        process = await self._spawn("analyse", moves, "--verbosity", "2")
        assert process.stdout is not None and process.stderr is not None
        # Read stderr alongside stdout, so the engine never blocks on a full stderr pipe.
        stderr = asyncio.create_task(process.stderr.read())
        output: list[str] = []
        try:
            async for raw in _lines(process.stdout):
                line = raw.decode(errors="replace")
                output.append(line)
                answer = _parse(line)
                if answer is None:
                    continue
                _raise_error(answer)
                on_report(_report(answer))
                if answer["final"] is True:
                    return
            await process.wait()
            # A process left in the group, such as a wrapper's engine child, can hold stderr
            # open, so the error doesn't wait for it for long.
            try:
                detail = await asyncio.wait_for(asyncio.shield(stderr), STDERR_WAIT)
            except TimeoutError:
                detail = b""
            _no_answer("".join(output), detail.decode(errors="replace"), process.returncode)
        finally:
            stderr.cancel()
            await _kill(process)

    async def _spawn(
        self, command: str, moves: tuple[Move, ...], *flags: str
    ) -> asyncio.subprocess.Process:
        """Start one request in JSON format, in a process group of its own."""
        argv = [*self.command, command, "--format", "json", *flags]
        if moves:
            argv += ["--moves", *(f"{row},{col}" for row, col in moves)]
        return await self._start(argv)

    async def _start(self, argv: list[str]) -> asyncio.subprocess.Process:
        """Start `argv` with piped output, in a process group of its own."""
        try:
            return await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                limit=LINE_LIMIT,
            )
        except OSError as error:
            raise EngineError("not_started", f"cannot run {argv[0]!r}: {error}") from error


async def _lines(stream: asyncio.StreamReader) -> AsyncIterator[bytes]:
    """The stream's lines, raising `bad_answer` for one longer than `LINE_LIMIT`."""
    while True:
        try:
            line = await stream.readline()
        except ValueError as error:  # asyncio's error for a line over the limit
            raise EngineError("bad_answer", f"an output line is over {LINE_LIMIT} bytes") from error
        if not line:
            return
        yield line


async def _kill(process: asyncio.subprocess.Process) -> None:
    """Kill the process's whole group while its leader is unreaped, and wait for the process.

    The group's id is the leader's pid, which can't be reused while the leader is unreaped,
    so the kill can't reach an unrelated process. Once the leader has been reaped, the group
    is left alone, as its id may then belong to another process.

    TODO: a wrapper that exits before its engine child leaves the child running until its
    next write to the abandoned pipe; with the pipe buffer full it blocks there instead.
    Wrappers such as `uvx` wait for their child, so this needs a wrapper that doesn't. A
    pidfd (Linux) or keeping the leader unreaped until the group is killed would close it.

    SIGKILL rather than the engine's graceful SIGTERM: nobody reads the final answer of a
    replaced request, and a killed process can't block on writing it.
    """
    # asyncio reaps in a watcher thread and sets returncode shortly after, so the check can
    # lag behind the reap by a moment: a small window this accepts.
    if process.returncode is None:
        # The group may have ended between the check and the kill. macOS reports a group
        # that holds only the exited, not yet reaped leader as EPERM rather than ESRCH.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    await asyncio.shield(process.wait())


def _parse(line: str) -> dict | None:
    """The JSON object on an output line, or None if the line holds none."""
    try:
        answer = json.loads(line)
    except ValueError:  # JSONDecodeError, or an integer too long to convert
        return None
    return answer if isinstance(answer, dict) else None


def _raise_error(answer: dict) -> None:
    """Raise the error an answer carries, if any."""
    if "error" not in answer:
        return
    error = answer["error"]
    code = error.get("code") if isinstance(error, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if not (isinstance(code, str) and isinstance(message, str)):
        raise EngineError("bad_answer", f"unexpected error answer: {answer}")
    raise EngineError(code, message)


def _final_answer(stdout: str, stderr: str, exit_code: int | None) -> dict:
    """Pick the final answer out of the engine's JSON Lines output, raising its error."""
    for line in stdout.splitlines():
        answer = _parse(line)
        if answer is not None and answer.get("final") is True:
            _raise_error(answer)
            return answer
    _no_answer(stdout, stderr, exit_code)


def _no_answer(stdout: str, stderr: str, exit_code: int | None) -> NoReturn:
    """Raise the error for output without a final answer, quoting its last line."""
    detail = (stderr.strip() or stdout.strip()).splitlines()
    reason = detail[-1] if detail else "no output"
    raise EngineError("no_answer", f"the engine gave no answer (exit code {exit_code}): {reason}")


def _report(answer: dict) -> Report:
    """Read an analysis report, raising `bad_answer` if its fields have the wrong shape."""
    final, status, value = answer.get("final"), answer.get("status"), answer.get("eval")
    best, line = answer.get("best"), answer.get("line", [])
    sims, time, moves = answer.get("sims"), answer.get("time"), answer.get("moves", [])
    if not (
        isinstance(final, bool)
        and isinstance(status, str)
        and _is_number(value)
        and (best is None or _is_move(best))
        and isinstance(line, list)
        and all(_is_move(move) for move in line)
        and (sims is None or type(sims) is int)
        and (time is None or type(time) is int)
        and isinstance(moves, list)
        and all(_is_move_stat(stat) for stat in moves)
    ):
        raise EngineError("bad_answer", f"unexpected analysis report: {answer}")
    return Report(
        final=final,
        status=status,
        eval=float(value),
        best=None if best is None else (best[0], best[1]),
        line=tuple((row, col) for row, col in line),
        sims=sims,
        time=time,
        moves=tuple(
            MoveStat((stat["move"][0], stat["move"][1]), float(stat["prob"]), stat["visits"])
            for stat in moves
        ),
    )


def _is_move(value: object) -> bool:
    """Whether a JSON value is a move: a list of two integers."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(coordinate) is int for coordinate in value)
    )


def _is_number(value: object) -> bool:
    """Whether a JSON value is a finite float-sized number: an int or float but no bool, NaN,
    infinity or integer too large for a float."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _is_move_stat(value: object) -> bool:
    """Whether a JSON value is an entry of `moves`: a move, its probability and visits."""
    return (
        isinstance(value, dict)
        and _is_move(value.get("move"))
        and _is_number(value.get("prob"))
        and type(value.get("visits")) is int
    )
