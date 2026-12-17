"""Pentanomial statistics. Expected values are worked out by hand from the formulas in
docs/design/match-runner.md#statistics."""

import math

import pytest

from ox_zero_match.stats import summarise


def test_mixed_pairs() -> None:
    # A's pair points 1½, 1½, ½, 1½ → pair scores .75 .75 .25 .75: mean .625, sample
    # variance .0625, standard error .25/√4 = .125, interval .625 ± .245 = .380 … .870.
    summary = summarise([1, 0.5, 1, 0.5, 0, 0.5, 1, 0.5])
    assert (summary.wins, summary.draws, summary.losses) == (3, 4, 1)
    assert summary.pentanomial == (0, 1, 0, 3, 0)
    assert summary.score == pytest.approx(0.625)
    assert summary.elo == pytest.approx(88.74, abs=0.01)  # −400·log10(1/.625 − 1)
    assert summary.elo_interval == pytest.approx((-85.04, 330.23), abs=0.01)


def test_pairs_that_all_split_give_a_zero_width_interval() -> None:
    summary = summarise([1, 0] * 100)
    assert (summary.wins, summary.draws, summary.losses) == (100, 0, 100)
    assert summary.pentanomial == (0, 0, 100, 0, 0)
    assert summary.elo == pytest.approx(0)
    assert summary.elo_interval == pytest.approx((0, 0))


def test_a_clean_sweep_is_infinitely_stronger() -> None:
    summary = summarise([1, 1] * 3)
    assert summary.elo == math.inf
    assert summary.elo_interval == (math.inf, math.inf)


def test_an_interval_past_the_score_range_is_unbounded() -> None:
    # Pair scores 1 and 0: mean .5, sample variance .5, standard error .5, interval .5 ± .98.
    summary = summarise([1, 1, 0, 0])
    assert summary.elo == pytest.approx(0)
    assert summary.elo_interval == (-math.inf, math.inf)


def test_one_pair_has_no_interval() -> None:
    summary = summarise([1, 0.5])
    assert summary.elo == pytest.approx(-400 * math.log10(1 / 0.75 - 1))
    assert summary.elo_interval is None


def test_no_pairs_has_no_score() -> None:
    summary = summarise([])
    assert summary.score is None and summary.elo is None and summary.elo_interval is None


def test_a_game_without_its_pair_counts_only_in_the_tally() -> None:
    summary = summarise([1, 0.5, 1, 0.5, 0])
    assert (summary.wins, summary.draws, summary.losses) == (2, 2, 1)
    assert summary.pentanomial == (0, 0, 0, 2, 0)
    assert summary.score == pytest.approx(0.75)
