"""Analysis panel text tests. Expected layout comes from docs/design/tui.md#layout."""

from ox_zero_tui.analysis import LINE_MOVES, describe
from ox_zero_tui.engine import MoveStat, Report


def report(line_length: int) -> Report:
    line = tuple((0, col) for col in range(line_length))
    return Report(
        final=False,
        status="ongoing",
        eval=0.25,
        best=(0, 0),
        line=line,
        sims=1500,
        time=2400,
        moves=(MoveStat((0, 0), 0.5, 750), MoveStat((1, 1), 0.25, 375)),
    )


def test_a_report_shows_eval_search_size_top_moves_and_line() -> None:
    assert describe(report(2)).splitlines() == [
        "+0.25",
        "1500 sims · 2.4 s",
        "",
        "0,0     50.0%",
        "1,1     25.0%",
        "",
        "line 0,0 0,1",
    ]


def test_a_long_line_is_cut_with_an_ellipsis() -> None:
    last = describe(report(LINE_MOVES + 3)).splitlines()[-1]
    assert last.split()[1:] == [f"0,{col}" for col in range(LINE_MOVES)] + ["…"]


def test_a_line_that_fits_has_no_ellipsis() -> None:
    assert "…" not in describe(report(LINE_MOVES))
