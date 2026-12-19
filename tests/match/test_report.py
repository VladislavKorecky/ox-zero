"""What the runner shows: the progress line and the final summary
(docs/design/match-runner.md#output)."""

import math
from pathlib import Path

from ox_zero_match.engines import Budget, Engine
from ox_zero_match.report import progress_line, summary_text, verdict
from ox_zero_match.stats import Summary

A = Engine("A", ("ox-zero",), "mcts-1", Budget(time=1000), "HEAD:mcts-1 at 5568d98")
B = Engine("B", ("ox-zero",), "mcts-1", Budget(time=1000), "v1.0.0:mcts-1 at 2dd0edc")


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
        "A        ox-zero 0.3.0  (HEAD:mcts-1 at 5568d98)\n"
        "B        unknown  (v1.0.0:mcts-1 at 2dd0edc)\n"
        "\n"
        "Games    200 (100 pairs), 1000 ms per move\n"
        "A        118 wins, 9 draws, 73 losses  (score 0.613)\n"
        "Elo      +79.8   95% interval +40.1 … +121.5\n"
        "Verdict  A is stronger\n"
        "\n"
        "Record   m.jsonl\n"
    )


def test_summary_of_an_unfinished_match_with_sims() -> None:
    a = Engine("A", ("ox-zero",), "mcts-1", Budget(sims=800), "HEAD:mcts-1 at 5568d98")
    partial = Summary(1, 0, 0, None, None, None)
    text = summary_text(a, B, {"A": None, "B": None}, partial, 100, Path("m.jsonl"))
    assert "Games    1 of 200 (0 pairs), 800 sims per move\n" in text
    assert "A        1 win, 0 draws, 0 losses  (score 1.000)\n" in text
    assert "Elo      –\n" in text
    assert "Verdict  too few pairs to tell\n" in text


def test_elo_has_a_true_minus_and_an_even_score_is_plus_zero() -> None:
    text = summary_text(A, B, {"A": None, "B": None}, summary(-0.0, (-115.24, 0.0)), 100, Path("m"))
    assert "Elo      +0.0   95% interval −115.2 … +0.0\n" in text


def test_the_shown_score_covers_every_game_listed() -> None:
    # Three games scored 1, 0, 1: one pair at ½ plus an unpaired win; per game it is 2/3.
    partial = Summary(2, 0, 1, 0.5, 0.0, None)
    text = summary_text(A, B, {"A": None, "B": None}, partial, 100, Path("m"))
    assert "A        2 wins, 0 draws, 1 loss  (score 0.667)\n" in text


def test_elo_that_rounds_to_zero_is_plus_zero() -> None:
    line = progress_line(4, 8, Summary(2, 0, 2, 0.5, -0.4, None), elapsed=1.0)
    assert "Elo +0 " in line
    text = summary_text(A, B, {"A": None, "B": None}, summary(-0.04, (-0.03, 0.04)), 100, Path("m"))
    assert "Elo      +0.0   95% interval +0.0 … +0.0\n" in text


def test_verdict_agrees_with_the_interval_as_shown() -> None:
    assert verdict(summary(interval=(0.03, 80.0))) == "no clear difference"  # shown as +0.0


def test_infinite_elo_is_spelled_out() -> None:
    sweep = Summary(6, 0, 0, 1.0, math.inf, (math.inf, math.inf))
    assert "Elo +∞ " in progress_line(6, 6, sweep, elapsed=1.0)
    text = summary_text(A, B, {"A": None, "B": None}, sweep, 3, Path("m"))
    assert "Elo      +∞   95% interval +∞ … +∞\n" in text
    lost = summary(-math.inf, (-math.inf, -50.0))
    assert "Elo      −∞   95% interval −∞ … −50.0\n" in summary_text(
        A, B, {"A": None, "B": None}, lost, 100, Path("m")
    )


def test_summary_names_both_limits() -> None:
    a = Engine("A", ("ox-zero",), "mcts-1", Budget(time=1000, sims=800), "HEAD:mcts-1 at 5568d98")
    text = summary_text(a, B, {"A": None, "B": None}, summary(), 100, Path("m"))
    assert "Games    200 (100 pairs), 800 sims or 1000 ms per move, whichever comes first\n" in text
