"""The `python -m ox_zero_match` command: run a match, record it and report the result."""

import argparse
import json
import math
import random
import secrets
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TextIO

from ox_zero.game import SCORE_FOR_X, to_row_col
from ox_zero_match.engines import Budget, Engine, EngineError, engine_version
from ox_zero_match.games import BOARD_SIZE, Game, play_match
from ox_zero_match.openings import draw_openings
from ox_zero_match.stats import Summary, summarise

DEFAULT_TIME_MS = 1000


def main(argv: list[str] | None = None) -> int:
    """Run a match and return the exit code: 0 when it finishes, 1 when an engine fails or the
    record can't be written, and 130 when it is interrupted."""
    parser = _parser()
    args = parser.parse_args(argv)
    budget = Budget("--sims", args.sims) if args.sims is not None else Budget("--time", args.time)
    a = Engine("A", _command(parser, "--engine-a", args.engine_a), budget)
    b = Engine("B", _command(parser, "--engine-b", args.engine_b), budget)
    seed = secrets.randbits(63) if args.seed is None else args.seed
    rng = random.Random(seed)
    try:
        openings = draw_openings(BOARD_SIZE, args.pairs, rng.getrandbits(63))
    except ValueError as error:
        parser.error(f"--pairs: {error}")
    game_seeds = [rng.getrandbits(63) for _ in range(2 * args.pairs)]
    out = args.out or Path("matches") / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
    if out.exists():
        parser.error(f"--out: {out} already exists")
    try:
        header = _header(a, b, budget, seed, args.pairs)  # before the record file dirties the tree
    except KeyboardInterrupt:
        print("match aborted: interrupted", file=sys.stderr)
        return 130
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        records = out.open("x")
    except OSError as error:
        parser.error(f"--out: {error}")

    scores: list[float] = []  # A's score in each finished game
    started = time.monotonic()
    with records:
        try:
            _write(records, header)
            for number, game in enumerate(play_match(a, b, openings, game_seeds)):
                _write(records, _game_record(game, number // 2))
                scores.append(_score_for_a(game))
                _progress(number + 1, 2 * args.pairs, game, started)
        except (EngineError, OSError, KeyboardInterrupt) as error:
            stopped = "interrupted" if isinstance(error, KeyboardInterrupt) else str(error)
            print(f"match aborted: {stopped}", file=sys.stderr)
            _report(a, b, summarise(scores), out, sys.stdout)
            return 130 if isinstance(error, KeyboardInterrupt) else 1
    _report(a, b, summarise(scores), out, sys.stdout)
    return 0


def _command(parser: argparse.ArgumentParser, flag: str, text: str) -> tuple[str, ...]:
    """An engine's command line split like a shell line; a usage error if malformed or empty."""
    try:
        command = tuple(shlex.split(text))
    except ValueError as error:
        parser.error(f"{flag}: {error}")
    if not command:
        parser.error(f"{flag}: the command is empty")
    return command


def _score_for_a(game: Game) -> float:
    """Engine A's score in a game: 1 for a win, ½ for a draw, 0 for a loss."""
    x_score = (SCORE_FOR_X[game.result] + 1) / 2
    return x_score if game.x == "A" else 1 - x_score


def _parser() -> argparse.ArgumentParser:
    """The runner's flags (docs/design/match-runner.md#usage)."""
    parser = argparse.ArgumentParser(
        prog="python -m ox_zero_match", description="Play two engine builds against each other."
    )
    parser.add_argument("--engine-a", required=True, metavar="CMD", help="engine A's command")
    parser.add_argument("--engine-b", required=True, metavar="CMD", help="engine B's command")
    parser.add_argument("--pairs", required=True, type=_positive, help="openings to play twice")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--time",
        type=_positive,
        default=DEFAULT_TIME_MS,
        metavar="MS",
        help=f"milliseconds per move (default {DEFAULT_TIME_MS})",
    )
    budget.add_argument("--sims", type=_positive, metavar="K", help="simulations per move")
    parser.add_argument("--seed", type=_non_negative, help="match seed (default random)")
    parser.add_argument("--out", type=Path, help="record file (default matches/<time>.jsonl)")
    return parser


def _non_negative(text: str) -> int:
    """An argparse type for seeds, which must be at least 0: Random seeds from |seed|."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be at least 0, got {value}")
    return value


def _positive(text: str) -> int:
    """An argparse type for counts that must be at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _header(a: Engine, b: Engine, budget: Budget, seed: int, pairs: int) -> dict:
    """The match record's first line: everything needed to reproduce and identify the match."""
    return {
        "type": "match",
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "engines": {
            engine.name: {"command": list(engine.command), "version": engine_version(engine)}
            for engine in (a, b)
        },
        "runner": _runner_commit(),
        "budget": {budget.flag.removeprefix("--"): budget.value},
        "seed": seed,
        "pairs": pairs,
    }


def _game_record(game: Game, pair: int) -> dict:
    """One finished game as a record line, moves written [row, col]."""
    return {
        "type": "game",
        "pair": pair,
        "x": game.x,
        "o": game.o,
        "opening": [list(to_row_col(move, BOARD_SIZE)) for move in game.opening],
        "seed": game.seed,
        "moves": [list(to_row_col(move, BOARD_SIZE)) for move in game.moves],
        "seeds": list(game.seeds),
        "result": game.result.value,
    }


def _runner_commit() -> dict:
    """The git commit the runner's source is at, and whether the source it runs (src/, which
    holds the runner and the game rules it imports) has uncommitted changes.

    Both are None when the runner isn't running from a git checkout or git is missing, and
    dirty alone when git can't read the status.
    """
    source = Path(__file__).parent.parent

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True)
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None}
    status = git("status", "--porcelain", "--", ".")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _write(records: TextIO, record: dict) -> None:
    """Append a record line and flush it, so an interrupted match keeps its finished games."""
    records.write(json.dumps(record) + "\n")
    records.flush()


def _progress(done: int, total: int, game: Game, started: float) -> None:
    """Report a finished game on stderr, with an estimate of the time left."""
    left = (time.monotonic() - started) / done * (total - done)
    print(
        f"game {done}/{total}: {game.x} (X) vs {game.o} (O), {game.result.value}, "
        f"about {timedelta(seconds=round(left))} left",
        file=sys.stderr,
    )


def _report(a: Engine, b: Engine, summary: Summary, out: Path, to: TextIO) -> None:
    """Print the match result from A's point of view."""
    lines = [f"A: {shlex.join(a.command)}", f"B: {shlex.join(b.command)}"]
    lines.append(f"A won {summary.wins}, drew {summary.draws}, lost {summary.losses}")
    lines.append(
        "pairs by A's points (0, ½, 1, 1½, 2): " + ", ".join(map(str, summary.pentanomial))
    )
    if summary.score is not None:
        lines.append(f"A's score {summary.score:.3f}, Elo {_elo(summary.elo)}")
    if summary.elo_interval is not None:
        low, high = summary.elo_interval
        lines.append(f"95% interval {_elo(low)} … {_elo(high)}")
    lines.append(f"record {out}")
    print("\n".join(lines), file=to)


def _elo(value: float) -> str:
    """An Elo difference, signed, with infinities spelled out."""
    if math.isinf(value):
        return "+∞" if value > 0 else "−∞"
    # Adding 0.0 turns the −0.0 of an even score into 0.0, so it prints as +0.0.
    return f"{value + 0.0:+.1f}".replace("-", "−")
