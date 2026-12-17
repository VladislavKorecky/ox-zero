"""What the runner shows: a progress line while the match runs and a summary at the end
(docs/design/match-runner.md#output). Results are from engine A's point of view."""

import math
import shlex
from collections.abc import Mapping
from pathlib import Path

from ox_zero_match.engines import Budget, Engine
from ox_zero_match.stats import Summary

BAR_WIDTH = 20


def progress_line(done: int, total: int, summary: Summary, elapsed: float) -> str:
    """One line: a bar, the games played, A's wins–draws–losses, the Elo so far and an
    estimate of the time left from the average game so far."""
    filled = BAR_WIDTH * done // total
    bar = "█" * filled + "░" * (BAR_WIDTH - filled)
    elo = "–" if summary.elo is None else _elo(summary.elo, decimals=0)
    left = _duration(elapsed / done * (total - done))
    tally = f"A {summary.wins}–{summary.draws}–{summary.losses}"
    return f"[{bar}]  {done}/{total} games  {tally}  Elo {elo}  ~{left} left"


def verdict(summary: Summary) -> str:
    """Which engine is stronger, read from whether the 95% interval, rounded as the summary
    shows it, excludes 0."""
    if summary.elo_interval is None:
        return "too few pairs to tell"
    low, high = (round(end, 1) for end in summary.elo_interval)
    if low > 0:
        return "A is stronger"
    if high < 0:
        return "B is stronger"
    return "no clear difference"


def summary_text(
    a: Engine,
    b: Engine,
    versions: Mapping[str, str | None],
    summary: Summary,
    pairs: int,
    record: Path,
) -> str:
    """The final summary: the engines, the games played, the result and the record's path.

    versions maps each engine's name to what its --version printed; pairs is how many pairs
    the match was to play.
    """
    games = summary.wins + summary.draws + summary.losses
    budget = _budget(a.budget)
    played = f"{games}" if games == 2 * pairs else f"{games} of {2 * pairs}"
    result = ", ".join(
        [
            _count(summary.wins, "win", "wins"),
            _count(summary.draws, "draw", "draws"),
            _count(summary.losses, "loss", "losses"),
        ]
    )
    if games:
        # Per game, so an unpaired last game counts here, as it does in the tally.
        result += f"  (score {(summary.wins + summary.draws / 2) / games:.3f})"
    if summary.elo is None:
        elo = "–"
    elif summary.elo_interval is None:
        elo = f"{_elo(summary.elo)}   (too few pairs for an interval)"
    else:
        low, high = summary.elo_interval
        elo = f"{_elo(summary.elo)}   95% interval {_elo(low)} … {_elo(high)}"
    lines = [
        *(
            f"{engine.name:<8} {versions[engine.name] or 'unknown'}  ({shlex.join(engine.command)})"
            for engine in (a, b)
        ),
        "",
        f"{'Games':<8} {played} ({games // 2} pairs), {budget}",
        f"{'A':<8} {result}",
        f"{'Elo':<8} {elo}",
        f"{'Verdict':<8} {verdict(summary)}",
        "",
        f"{'Record':<8} {record}",
    ]
    return "\n".join(lines) + "\n"


def _budget(budget: Budget) -> str:
    """The limit per move, in words."""
    limits = [
        *([f"{budget.sims} sims"] if budget.sims is not None else []),
        *([f"{budget.time} ms"] if budget.time is not None else []),
    ]
    first = ", whichever comes first" if len(limits) == 2 else ""
    return f"{' or '.join(limits)} per move{first}"


def _count(number: int, one: str, many: str) -> str:
    """A number with its noun, singular or plural."""
    return f"{number} {one if number == 1 else many}"


def _duration(seconds: float) -> str:
    """A rough duration: seconds under a minute, minutes under an hour, else hours and minutes."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h{minutes % 60:02d}m"


def _elo(value: float, decimals: int = 1) -> str:
    """An Elo difference, signed with a true minus, with infinities spelled out."""
    if math.isinf(value):
        return "+∞" if value > 0 else "−∞"
    # Adding 0.0 turns the −0.0 that rounding a small negative gives into 0.0, shown as +0.
    return f"{round(value, decimals) + 0.0:+.{decimals}f}".replace("-", "−")
