"""How an analysis report is written in the side panel."""

from ox_zero_tui.engine import Report
from ox_zero_tui.history import Move

TOP_MOVES = 5
"""How many of the most visited moves the panel lists."""


def describe(report: Report) -> str:
    """The panel text for a report: evaluation, search size, top moves and expected line.

    A finished game has only its exact evaluation.
    """
    lines = [f"{report.eval:+.2f}"]
    if report.sims is not None:
        seconds = "" if report.time is None else f" · {report.time / 1000:.1f} s"
        lines.append(f"{report.sims} sims{seconds}")
    if report.moves:
        lines.append("")
        lines += [f"{_format(stat.move):<7}{stat.prob:>6.1%}" for stat in report.moves[:TOP_MOVES]]
    if report.line:
        lines += ["", "line " + " ".join(_format(move) for move in report.line)]
    return "\n".join(lines)


def _format(move: Move) -> str:
    """A move as `row,col`, as the CLI writes it."""
    return f"{move[0]},{move[1]}"
