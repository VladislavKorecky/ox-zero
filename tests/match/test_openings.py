"""Openings: two fixed moves, one per board symmetry class, excluding those X can win at once
(docs/design/match-runner.md#games)."""

import pytest

from ox_zero.game import Result, empty_position, legal_moves, play
from ox_zero_match.openings import allowed_openings, draw_openings


def images(opening: tuple[int, int], n: int) -> set[tuple[int, int]]:
    """The opening under the 8 symmetries of the square: 4 rotations, each also mirrored."""

    def rotate(cell: tuple[int, int]) -> tuple[int, int]:
        row, col = cell
        return col, n - 1 - row

    found = set()
    cells = [divmod(move, n) for move in opening]
    for _ in range(4):
        cells = [rotate(cell) for cell in cells]
        for image in (cells, [(row, n - 1 - col) for row, col in cells]):
            found.add(tuple(row * n + col for row, col in image))
    return found


def x_wins_at_once(opening: tuple[int, int], n: int) -> bool:
    position = play(play(empty_position(n), opening[0]), opening[1])
    return any(play(position, m).result is Result.X_WINS for m in legal_moves(position))


@pytest.mark.parametrize("n", [3, 4, 5])
def test_one_opening_per_symmetry_class_of_those_x_cannot_win_at_once(n: int) -> None:
    every = {(x, o) for x in range(n * n) for o in range(n * n) if x != o}
    allowed = {opening for opening in every if not x_wins_at_once(opening, n)}
    chosen = allowed_openings(n)
    assert set().union(*(images(opening, n) for opening in chosen)) == allowed
    assert sum(len(images(opening, n) & set(chosen)) for opening in chosen) == len(chosen)


def test_twelve_by_twelve_has_2492_openings() -> None:
    assert len(allowed_openings(12)) == 2492


def test_draw_is_distinct_classes_in_random_orientations_and_seeded() -> None:
    chosen = set(allowed_openings(12))
    drawn = draw_openings(12, 50, seed=7)
    classes = [images(opening, 12) & chosen for opening in drawn]
    assert all(len(found) == 1 for found in classes)
    assert len(set().union(*classes)) == 50  # no class twice
    assert not set(drawn) <= chosen  # not always the canonical orientation
    assert draw_openings(12, 50, seed=7) == drawn
    assert draw_openings(12, 50, seed=8) != drawn


def test_cannot_draw_more_openings_than_exist() -> None:
    with pytest.raises(ValueError):
        draw_openings(3, len(allowed_openings(3)) + 1, seed=0)
