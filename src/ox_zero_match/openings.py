"""Openings: the first two moves of a game pair, X's then O's, as flat indices."""

import random
from collections.abc import Callable

from ox_zero.game import from_row_col, to_row_col

Opening = tuple[int, int]
Symmetry = Callable[[int, int, int], tuple[int, int]]  # (row, col, n) → (row, col)

# The 8 symmetries of the square: the identity, 3 rotations and 4 reflections.
SYMMETRIES: tuple[Symmetry, ...] = (
    lambda r, c, n: (r, c),
    lambda r, c, n: (c, n - 1 - r),
    lambda r, c, n: (n - 1 - r, n - 1 - c),
    lambda r, c, n: (n - 1 - c, r),
    lambda r, c, n: (r, n - 1 - c),
    lambda r, c, n: (n - 1 - r, c),
    lambda r, c, n: (c, r),
    lambda r, c, n: (n - 1 - c, n - 1 - r),
)


def allowed_openings(n: int) -> tuple[Opening, ...]:
    """One opening per symmetry class of the ordered two-move openings on an N×N board that X
    can't win on the next move, in ascending order.

    With only two marks on the board, X wins at once exactly when O is next to X and the cell
    beyond O, in the direction from X to O, is on the board. Each class is represented by its
    smallest member.
    """
    # TODO: rebuilt on every call (~20k openings × 8 images on 12×12); cache it if it shows.
    cells = range(n * n)
    return tuple(
        sorted(
            {
                _canonical((x, o), n)
                for x in cells
                for o in cells
                if x != o and not _x_wins_at_once(x, o, n)
            }
        )
    )


def draw_openings(n: int, count: int, seed: int) -> tuple[Opening, ...]:
    """`count` openings from distinct classes, drawn by the seed, each turned by a random
    symmetry so that no orientation of the board is favoured. Raises ValueError if fewer than
    `count` classes exist."""
    allowed = allowed_openings(n)
    if count > len(allowed):
        raise ValueError(f"asked for {count} openings, but only {len(allowed)} exist")
    rng = random.Random(seed)
    return tuple(
        _image(opening, rng.choice(SYMMETRIES), n) for opening in rng.sample(allowed, count)
    )


def _image(opening: Opening, symmetry: Symmetry, n: int) -> Opening:
    """The opening with the symmetry applied to both of its moves."""
    x, o = (from_row_col(*symmetry(*to_row_col(move, n), n), n) for move in opening)
    return x, o


def _canonical(opening: Opening, n: int) -> Opening:
    """The smallest of the opening's images under the 8 symmetries."""
    return min(_image(opening, symmetry, n) for symmetry in SYMMETRIES)


def _x_wins_at_once(x: int, o: int, n: int) -> bool:
    """Whether X, with marks only at x and o, can complete X O X on the next move."""
    (x_row, x_col), (o_row, o_col) = to_row_col(x, n), to_row_col(o, n)
    d_row, d_col = o_row - x_row, o_col - x_col
    if max(abs(d_row), abs(d_col)) != 1:
        return False
    row, col = o_row + d_row, o_col + d_col
    return 0 <= row < n and 0 <= col < n
