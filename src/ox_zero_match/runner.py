"""The `python -m ox_zero_match` command: run a match, record it and report the result."""

import argparse
import json
import os
import random
import secrets
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TextIO

from oxox import SCORE_FOR_X, to_row_col

from ox_zero_match.builds import BuildError, RefError, install, repo_root, resolve, uncommitted_head
from ox_zero_match.engines import Budget, BuildInfo, Engine, EngineError, build_info
from ox_zero_match.games import BOARD_SIZE, Game, play_match
from ox_zero_match.openings import draw_openings
from ox_zero_match.report import progress_line, summary_text
from ox_zero_match.stats import summarise

DEFAULT_TIME_MS = 1000


def main(argv: list[str] | None = None) -> int:
    """Run a match and return the exit code: 0 when it finishes, 1 when an engine can't be
    built or fails or the record can't be written, and 130 when it is interrupted."""
    parser = _parser()
    args = parser.parse_args(argv)
    no_limit = args.time is None and args.sims is None
    budget = Budget(DEFAULT_TIME_MS if no_limit else args.time, args.sims)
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
    specs = {"A": args.engine_a, "B": args.engine_b}  # (ref, engine name) each
    refs = {name: ref for name, (ref, _) in specs.items()}
    engine_names = {name: engine_name for name, (_, engine_name) in specs.items()}
    repo, commits = _resolve_refs(parser, refs)
    labels = {name: f"{refs[name]}:{engine_names[name]} at {commits[name][:7]}" for name in refs}
    for name, label in labels.items():
        print(f"engine {name}: {label}", file=sys.stderr)
    _warn_about_uncommitted_changes(repo, commits)
    try:
        a, b = (
            _built_engine(repo, name, commits[name], engine_names[name], budget, labels[name])
            for name in "AB"
        )
        infos = {engine.name: _checked_info(engine) for engine in (a, b)}
        # The header comes before the record file exists, so the file can't dirty the tree.
        header = _header(a, b, refs, commits, infos, budget, seed, args.pairs)
    except (BuildError, EngineError) as error:
        print(f"match aborted: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("match aborted: interrupted", file=sys.stderr)
        return 130
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        records = out.open("x")
    except OSError as error:
        parser.error(f"--out: {error}")

    versions = {name: f"ox-zero {info.version}" for name, info in infos.items()}
    scores: list[float] = []  # A's score in each finished game
    started = time.monotonic()
    with records:
        try:
            _write(records, header)
            for number, game in enumerate(play_match(a, b, openings, game_seeds)):
                _write(records, _game_record(game, number // 2))
                scores.append(_score_for_a(game))
                elapsed = time.monotonic() - started
                _show_progress(
                    progress_line(len(scores), 2 * args.pairs, summarise(scores), elapsed)
                )
        except (EngineError, OSError, KeyboardInterrupt) as error:
            _end_progress(drawn=bool(scores))
            stopped = "interrupted" if isinstance(error, KeyboardInterrupt) else str(error)
            print(f"match aborted: {stopped}", file=sys.stderr)
            print(summary_text(a, b, versions, summarise(scores), args.pairs, out), end="")
            return 130 if isinstance(error, KeyboardInterrupt) else 1
    _end_progress(drawn=bool(scores))
    print(summary_text(a, b, versions, summarise(scores), args.pairs, out), end="")
    return 0


def _resolve_refs(
    parser: argparse.ArgumentParser, refs: dict[str, str]
) -> tuple[Path, dict[str, str]]:
    """The git checkout the runner runs from, and the commit each engine's ref names in it.

    A runner outside a git checkout, or a ref that names no single commit, is a usage error.
    """
    repo = repo_root(Path(__file__).parent)
    if repo is None:
        parser.error("the match runner must run from a git checkout of ox-zero")
    commits = {}
    for name, ref in refs.items():
        try:
            commits[name] = resolve(repo, ref)
        except RefError as error:
            parser.error(f"--engine-{name.lower()}: {error}")
    return repo, commits


def _warn_about_uncommitted_changes(repo: Path, commits: dict[str, str]) -> None:
    """Warn about each engine that is the checked-out commit while the working tree has
    uncommitted changes, as only the commit plays."""
    head = uncommitted_head(repo)
    for name, commit in commits.items():
        if commit == head:
            print(
                f"warning: engine {name} is the checked-out commit; "
                "uncommitted changes don't play in the match",
                file=sys.stderr,
            )


def _built_engine(
    repo: Path, name: str, commit: str, engine_name: str, budget: Budget, label: str
) -> Engine:
    """The contestant `name`, playing `engine_name` in its commit's build from the
    checkout's builds folder.

    Raises BuildError, naming the contestant, if the commit can't be installed.
    """
    try:
        program = install(repo, commit, repo / "builds")
    except BuildError as error:
        raise BuildError(f"engine {name} ({label}) could not be built: {error}") from error
    return Engine(name, (str(program),), engine_name, budget, label)


def _checked_info(engine: Engine) -> BuildInfo:
    """The contestant's build info, once it is known to ship the contestant's engine.

    Raises EngineError for a build without `info` or without the engine. A build of another
    major version than the runner's gets a warning but plays: retiring an engine is a major
    version, and old engines against new ones is what matches are for.
    """
    info = build_info(engine)
    if engine.engine_name not in info.engines:
        shipped = ", ".join(info.engines) or "none"
        raise EngineError(
            f"engine {engine.name} ({engine.label}) has no engine {engine.engine_name!r}; "
            f"the build ships: {shipped}"
        )
    if _major(info.version) != _major(version("ox-zero")):
        print(
            f"warning: engine {engine.name} is ox-zero {info.version}, and this runner is "
            f"ox-zero {version('ox-zero')}; a different major version may not answer as expected",
            file=sys.stderr,
        )
    return info


def _major(text: str) -> str:
    """The major part of a version such as 1.4.0."""
    return text.partition(".")[0]


def _score_for_a(game: Game) -> float:
    """Engine A's score in a game: 1 for a win, ½ for a draw, 0 for a loss."""
    x_score = (SCORE_FOR_X[game.result] + 1) / 2
    return x_score if game.x == "A" else 1 - x_score


def _parser() -> argparse.ArgumentParser:
    """The runner's flags (docs/match-runner.md#usage)."""
    parser = argparse.ArgumentParser(
        prog="python -m ox_zero_match", description="Play two engine builds against each other."
    )
    for name in "ab":
        parser.add_argument(
            f"--engine-{name}",
            required=True,
            type=_contestant,
            metavar="REF:ENGINE",
            help=f"engine {name.upper()}: a git ref and an engine of its build, e.g. HEAD:mcts-1",
        )
    parser.add_argument("--pairs", required=True, type=_positive, help="openings to play twice")
    parser.add_argument(
        "--time",
        type=_positive,
        metavar="MS",
        help=f"milliseconds per move ({DEFAULT_TIME_MS} when no limit is given)",
    )
    parser.add_argument("--sims", type=_positive, metavar="K", help="simulations per move")
    parser.add_argument("--seed", type=_non_negative, help="match seed (default random)")
    parser.add_argument("--out", type=Path, help="record file (default matches/<time>.jsonl)")
    return parser


def _contestant(text: str) -> tuple[str, str]:
    """An argparse type for contestants: a git ref and an engine name, `REF:ENGINE`.

    Git revisions can contain colons, such as `main@{2026-12-01 10:00}`, but engine names
    can't, so the last colon separates the two.
    """
    ref, colon, engine = text.rpartition(":")
    if not (ref and colon and engine):
        raise argparse.ArgumentTypeError(f"expected REF:ENGINE, such as HEAD:mcts-1, got {text!r}")
    return ref, engine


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


def _header(
    a: Engine,
    b: Engine,
    refs: dict[str, str],
    commits: dict[str, str],
    infos: dict[str, BuildInfo],
    budget: Budget,
    seed: int,
    pairs: int,
) -> dict:
    """The match record's first line: everything needed to reproduce and identify the match.

    refs, commits and infos map each contestant's name to the ref it was given as, the
    commit that ref named and what that build's `info` answered."""
    return {
        "type": "match",
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "engines": {
            engine.name: {
                "ref": refs[engine.name],
                "commit": commits[engine.name],
                "engine": engine.engine_name,
                "version": infos[engine.name].version,
            }
            for engine in (a, b)
        },
        "runner": _runner_commit(),
        "budget": {
            name: limit
            for name, limit in (("time", budget.time), ("sims", budget.sims))
            if limit is not None
        },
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
    """What referees the match: the git commit the runner's source is at, whether what it
    runs has uncommitted changes, and the version of oxox-lib, whose rules it plays by.

    The dirty check covers src/, which holds the runner, and pyproject.toml and uv.lock,
    which pin oxox-lib. commit and dirty are None when the runner isn't running from a git
    checkout or git is missing, and dirty alone when git can't read the status.
    """
    source = Path(__file__).parent.parent
    rules = version("oxox-lib")

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True)
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None, "oxox_lib": rules}
    status = git("status", "--porcelain", "--", ".", "../pyproject.toml", "../uv.lock")
    return {"commit": commit, "dirty": None if status is None else bool(status), "oxox_lib": rules}


def _write(records: TextIO, record: dict) -> None:
    """Append a record line and flush it, so an interrupted match keeps its finished games."""
    records.write(json.dumps(record) + "\n")
    records.flush()


def _show_progress(line: str) -> None:
    """Redraw the progress line on stderr, only when stderr is a terminal.

    The line is cut to the terminal's width, because a wrapped line can't be redrawn in place.
    """
    if sys.stderr.isatty():
        try:
            width = os.get_terminal_size(sys.stderr.fileno()).columns - 1
        except OSError:
            width = 79
        sys.stderr.write("\r" + line[:width] + "\033[K")  # \033[K clears what a longer line left
        sys.stderr.flush()


def _end_progress(drawn: bool) -> None:
    """Move past the progress line, if one was drawn, so what follows starts on a fresh line."""
    if drawn and sys.stderr.isatty():
        sys.stderr.write("\n")
        sys.stderr.flush()
