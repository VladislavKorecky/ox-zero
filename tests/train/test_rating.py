"""Rating tests. Expected behaviour comes from #16: one Bradley–Terry fit over every evaluation
game, on the Elo scale (P(i beats j) = 1 / (1 + 10^((R_j − R_i) / 400))), with generation 0 at
0 and one virtual draw per pairing as a prior that keeps sweeps finite."""

import math

import pytest

from ox_zero_train.rating import Outcome, fit


def elo(score: float) -> float:
    return 400 * math.log10(score / (1 - score))


def games(a: int, b: int, wins: int, draws: int, losses: int) -> list[Outcome]:
    """Games of a against b with a's scores."""
    return (
        [Outcome(a, b, 1.0)] * wins + [Outcome(a, b, 0.5)] * draws + [Outcome(a, b, 0.0)] * losses
    )


def test_two_players_rate_at_their_smoothed_score() -> None:
    # With two players the fit reproduces the score, smoothed by one virtual draw:
    # (30 + ½) / (40 + 1).
    ratings = fit(games(1, 0, 30, 0, 10))
    assert ratings[0].elo == 0
    assert ratings[1].elo == pytest.approx(elo(30.5 / 41), abs=0.01)


def test_a_sweep_stays_finite() -> None:
    ratings = fit(games(1, 0, 50, 0, 0))
    assert ratings[1].elo == pytest.approx(elo(50.5 / 51), abs=0.01)  # about +802


def test_order_of_players_in_a_game_does_not_matter() -> None:
    a = fit(games(1, 0, 7, 2, 3))
    b = fit(games(0, 1, 3, 2, 7))
    assert a[1].elo == pytest.approx(b[1].elo, abs=1e-6)


def test_ratings_chain_through_intermediate_players() -> None:
    # 1 beats 0 at 3:1 and 2 beats 1 at 3:1, never meeting: 2 sits about twice as far up.
    ratings = fit(games(1, 0, 300, 0, 100) + games(2, 1, 300, 0, 100))
    assert ratings[1].elo == pytest.approx(elo(300.5 / 401), abs=1)
    assert ratings[2].elo == pytest.approx(2 * ratings[1].elo, abs=2)


def test_intervals_contain_the_rating_and_shrink_with_more_games() -> None:
    few = fit(games(1, 0, 6, 0, 4))[1]
    many = fit(games(1, 0, 600, 0, 400))[1]
    for rating in (few, many):
        assert rating.low < rating.elo < rating.high
    assert many.high - many.low < (few.high - few.low) / 5


def test_generation_zero_has_no_interval() -> None:
    zero = fit(games(1, 0, 6, 0, 4))[0]
    assert zero.low == zero.high == 0
