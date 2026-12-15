"""The `ox-zero` command: one request, one answer (docs/design/cli.md)."""

import os
import secrets
import sys
import time
import traceback
from argparse import Namespace
from contextlib import ExitStack

from ox_zero.ai import Engine, RandomEngine, Snapshot
from ox_zero.cli.answers import Answer, Error, Eval, Move, MoveStats, render
from ox_zero.cli.args import UsageError, build_parser, parse, read_format
from ox_zero.cli.stopping import StopRequest, stop_signals
from ox_zero.game import (
    IllegalMoveError,
    InvalidPositionError,
    Position,
    Result,
    empty_position,
    legal_moves,
    parse_move,
    parse_position,
    play,
    to_move,
    to_row_col,
)

DEFAULT_SIZE = 12
DEFAULT_SIMS = 800

# One engine per build (docs/design/architecture.md#ai-interface).
ENGINE: Engine = RandomEngine()

_ERRORS: dict[type[Exception], tuple[str, int]] = {
    UsageError: ("usage_error", 2),
    InvalidPositionError: ("invalid_position", 3),
    IllegalMoveError: ("illegal_move", 4),
}
_RESULT_VALUES = {Result.X_WINS: 1.0, Result.O_WINS: -1.0, Result.DRAW: 0.0}


def main(argv: list[str] | None = None, engine: Engine = ENGINE) -> int:
    """Answer one request and return the exit code."""
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        build_parser().print_help(sys.stderr)
        return 2
    output_format = read_format(argv)
    # Searches keep handling stop signals until their answer is written (cli.md#stopping).
    with ExitStack() as signal_handling:
        try:
            request = parse(argv)
            stop = StopRequest()
            if request.command in _SEARCHES:
                stop = signal_handling.enter_context(stop_signals())
            answer = _COMMANDS[request.command](request, engine, stop)
        except SystemExit as exit_:  # argparse has printed help
            return _write("", exit_.code if isinstance(exit_.code, int) else 0)
        except BrokenPipeError:  # the reader left while argparse printed help
            _silence_stdout()
            return 0
        except tuple(_ERRORS) as error:
            code, exit_code = next(
                mapped for kind, mapped in _ERRORS.items() if isinstance(error, kind)
            )
            return _write(render(Error(code, str(error)), output_format), exit_code)
        except Exception as error:
            traceback.print_exc()
            return _write(render(Error("internal_error", repr(error)), output_format), 1)
        return _write(render(answer, output_format), 0)


def _status(request: Namespace, engine: Engine, stop: StopRequest) -> Answer:
    """Answer `status`: the game status, the side to move and the legal moves. No search."""
    position = _position(request)
    mover = to_move(position)
    return Answer(
        (
            ("status", position.result.value),
            ("to_move", None if mover is None else mover.name.lower()),
            ("legal", tuple(_move(move, position.n) for move in legal_moves(position))),
        )
    )


def _search(request: Namespace, engine: Engine, stop: StopRequest) -> Answer:
    """Answer `move` or `analyse`: search, then report what the verbosity asks for.

    `move` stops at its limits, `analyse` prints a progress report every interval, and both
    stop at a stop signal. Every search completes at least one simulation.
    """
    position = _position(request)
    if position.result is not Result.ONGOING:
        return _finished(position, request.verbosity)

    if request.command == "move":
        no_limit = request.sims is None and request.time is None
        sims_limit, time_limit = (DEFAULT_SIMS if no_limit else request.sims), request.time
        interval = None
    else:
        sims_limit, time_limit, interval = None, None, request.interval
    seed = secrets.randbits(64) if request.seed is None else request.seed

    search = engine.start(position, seed)
    started = time.monotonic()  # the clocks count searching, not the engine's startup
    simulations = 0
    next_report = interval
    while True:
        search.step()
        simulations += 1
        elapsed_ms = (time.monotonic() - started) * 1000
        if stop.requested or _reached(simulations, sims_limit) or _reached(elapsed_ms, time_limit):
            break
        if _reached(elapsed_ms, next_report):
            report = _answer(search.snapshot(), position, request.verbosity, elapsed_ms, False)
            if not _print(render(report, request.format)):
                break  # the reader has gone; the final answer goes nowhere, quietly
            if stop.requested:
                break  # a signal arrived while reporting; don't start another simulation
            # Reports keep to the interval's grid; ones a slow simulation skipped are dropped.
            next_report = (elapsed_ms // interval + 1) * interval
    return _answer(search.snapshot(), position, request.verbosity, elapsed_ms)


_COMMANDS = {"move": _search, "analyse": _search, "status": _status}
_SEARCHES = ("move", "analyse")


def _answer(
    snapshot: Snapshot, position: Position, verbosity: int, elapsed_ms: float, final: bool = True
) -> Answer:
    """A search's answer or progress report: the fields its verbosity asks for."""
    n = position.n
    fields = [("best", _move(snapshot.best, n))]
    if verbosity < 1:
        return Answer(tuple(fields), final)

    # The engine evaluates for the side to move; X and O are +1 and −1. Adding 0.0 turns
    # the −0.0 that negating an even evaluation gives into 0.0, which JSON shows too.
    fields.append(("eval", Eval(snapshot.value * to_move(position) + 0.0)))
    fields.append(("status", position.result.value))
    if verbosity < 2:
        return Answer(tuple(fields), final)

    fields.append(("line", tuple(_move(move, n) for move in snapshot.line)))
    fields.append(("sims", snapshot.simulations))
    fields.append(("time", int(elapsed_ms)))
    fields.append(("moves", _move_stats(snapshot, position)))
    return Answer(tuple(fields), final)


def _finished(position: Position, verbosity: int) -> Answer:
    """Answer a search request on a finished game at once: its result and exact evaluation."""
    fields = [("status", position.result.value)]
    if verbosity >= 1:
        fields.append(("eval", Eval(_RESULT_VALUES[position.result])))
    return Answer(tuple(fields))


def _move_stats(snapshot: Snapshot, position: Position) -> tuple[MoveStats, ...]:
    """Every legal move with its probability and visits, most visited first.

    Ties stay in flat-index order, because sorted() is stable and legal_moves is ascending.
    """
    legal = sorted(legal_moves(position), key=lambda move: -snapshot.visits.get(move, 0))
    return tuple(
        MoveStats(
            _move(move, position.n),
            snapshot.probabilities.get(move, 0.0),
            snapshot.visits.get(move, 0),
        )
        for move in legal
    )


def _position(request: Namespace) -> Position:
    """The starting position with the moves played on it, checked in that order."""
    position = empty_position(DEFAULT_SIZE)
    if request.position is not None:
        position = parse_position(request.position)
    for number, text in enumerate(request.moves, start=1):
        try:
            position = play(position, parse_move(text, position.n))
        except IllegalMoveError as error:
            raise IllegalMoveError(f"move {number}: {error}") from error
    return position


def _reached(value: float, limit: float | None) -> bool:
    """Whether a search has reached a limit; None means no limit."""
    return limit is not None and value >= limit


def _move(move: int, n: int) -> Move:
    """A flat index as the row and column the output shows."""
    return Move(*to_row_col(move, n))


def _write(text: str, exit_code: int) -> int:
    """Print the answer and pass the exit code through; if the reader has gone, stay quiet."""
    _print(text)
    return exit_code


def _print(text: str) -> bool:
    """Print and flush. If the reader has gone, silence stdout and return False."""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_stdout()
        return False
    return True


def _silence_stdout() -> None:
    """Point stdout at devnull so the interpreter's own flush at exit doesn't fail too."""
    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
