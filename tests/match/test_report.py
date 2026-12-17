"""What the runner shows: the progress line and the final summary
(docs/design/match-runner.md#output)."""

import math
from pathlib import Path

from ox_zero_match.engines import Budget, Engine
from ox_zero_match.report import progress_line, summary_text, verdict
from ox_zero_match.stats import Summary

A = Engine("A", ("ox-zero",), Budget("--time", 1000))
B = Engine("B", ("uvx", "--from", "x y", "ox-zero"), Budget("--time", 1000))


def summary(elo=79.8, interval=(40.1, 121.5), score=0.613) -> Summary:
    return Summary(118, 9, 73, score, elo, interval)


def test_progress_line_shows_bar_tally_elo_and_time_left() -> None:
    line = progress_line(74, 200, Summary(41, 5, 28, 0.6, 62.0, None), elapsed=640.0)
    # 74/200 of 20 cells is 7.4, so 7 are filled; 640 s for 74 games leaves 126 × 8.65 s.
    assert line == "[███████░░░░░░░░░░░░░]  74/200 games  A 41–5–28  Elo +62  ~18m left"


def test_progress_line_before_any_pair() -> None:
    line = progress_line(1, 4, Summary(1, 0, 0, None, None, None), elapsed=5.0)
    assert line == "[█████░░░░░░░░░░░░░░░]  1/4 games  A 1–0–0  Elo –  ~15s left"


def test_time_left_in_hours() -> None:
    assert progress_line(1, 1000, summary(), elapsed=10.0).endswith("~2h46m left")


def test_verdict_reads_the_interval() -> None:
    assert verdict(summary(interval=(40.1, 121.5))) == "A is stronger"
    assert verdict(summary(interval=(-90.0, -3.0))) == "B is stronger"
    assert verdict(summary(interval=(-10.0, 30.0))) == "no clear difference"
    assert verdict(summary(interval=(0.0, 0.0))) == "no clear difference"
    assert verdict(summary(interval=(math.inf, math.inf))) == "A is stronger"
    assert verdict(Summary(1, 0, 0, 0.75, 190.8, None)) == "too few pairs to tell"


def test_summary_text() -> None:
    text = summary_text(A, B, {"A": "ox-zero 0.3.0", "B": None}, summary(), 100, Path("m.jsonl"))
    assert text == (
        "A        ox-zero 0.3.0  (ox-zero)\n"
        "B        unknown  (uvx --from 'x y' ox-zero)\n"
        "\n"
        "Games    200 (100 pairs), 1000 ms per move\n"
        "A        118 wins, 9 draws, 73 losses  (score 0.613)\n"
        "Elo      +79.8   95% interval +40.1 … +121.5\n"
        "Verdict  A is stronger\n"
        "\n"
        "Record   m.jsonl\n"
    )


def test_summary_of_an_unfinished_match_with_sims() -> None:
    a = Engine("A", ("ox-zero",), Budget("--sims", 800))
    partial = Summary(1, 0, 0, None, None, None)
    text = summary_text(a, B, {"A": None, "B": None}, partial, 100, Path("m.jsonl"))
    assert "Games    1 of 200 (0 pairs), 800 sims per move\n" in text
    assert "A        1 win, 0 draws, 0 losses\n" in text
    assert "Elo      –\n" in text
    assert "Verdict  too few pairs to tell\n" in text


def test_elo_has_a_true_minus_and_an_even_score_is_plus_zero() -> None:
    text = summary_text(A, B, {"A": None, "B": None}, summary(-0.0, (-115.24, 0.0)), 100, Path("m"))
    assert "Elo      +0.0   95% interval −115.2 … +0.0\n" in text
