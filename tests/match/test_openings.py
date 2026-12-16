"""Openings: two fixed moves, excluding those X can win at once (issue #13)."""

import pytest

from ox_zero.game import Result, empty_position, legal_moves, play
from ox_zero_match.openings import allowed_openings, draw_openings


def test_twelve_by_twelve_allows_19712_of_20592_openings() -> None:
    assert 144 * 143 == 20592
    assert len(allowed_openings(12)) == 19712


@pytest.mark.parametrize("n", [3, 4, 5])
def test_excludes_exactly_the_openings_x_wins_at_once(n: int) -> None:
    def x_wins_at_once(x: int, o: int) -> bool:
        position = play(play(empty_position(n), x), o)
        return any(play(position, m).result is Result.X_WINS for m in legal_moves(position))

    expected = {
        (x, o)
        for x in range(n * n)
        for o in range(n * n)
        if x != o and not x_wins_at_once(x, o)
    }
    assert set(allowed_openings(n)) == expected


def test_draw_is_distinct_allowed_and_seeded() -> None:
    drawn = draw_openings(12, 50, seed=7)
    assert len(drawn) == len(set(drawn)) == 50
    assert set(drawn) <= set(allowed_openings(12))
    assert draw_openings(12, 50, seed=7) == drawn
    assert draw_openings(12, 50, seed=8) != drawn


def test_cannot_draw_more_openings_than_exist() -> None:
    with pytest.raises(ValueError):
        draw_openings(3, len(allowed_openings(3)) + 1, seed=0)
