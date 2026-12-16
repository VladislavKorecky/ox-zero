"""Openings: the first two moves of a game pair, X's then O's, as flat indices."""

import random

from ox_zero.game import to_row_col

Opening = tuple[int, int]


def allowed_openings(n: int) -> tuple[Opening, ...]:
    """Every ordered two-move opening on an N×N board that X can't win on the next move.

    With only two marks on the board, X wins at once exactly when O is next to X and the cell
    beyond O, in the direction from X to O, is on the board. Symmetric openings are kept as
    distinct ones, because an engine isn't guaranteed to treat them the same.
    """
    cells = range(n * n)
    return tuple((x, o) for x in cells for o in cells if x != o and not _x_wins_at_once(x, o, n))


def draw_openings(n: int, count: int, seed: int) -> tuple[Opening, ...]:
    """`count` distinct allowed openings, drawn by the seed. Raises ValueError if too few exist."""
    allowed = allowed_openings(n)
    if count > len(allowed):
        raise ValueError(f"asked for {count} openings, but only {len(allowed)} exist")
    return tuple(random.Random(seed).sample(allowed, count))


def _x_wins_at_once(x: int, o: int, n: int) -> bool:
    """Whether X, with marks only at x and o, can complete X O X on the next move."""
    (x_row, x_col), (o_row, o_col) = to_row_col(x, n), to_row_col(o, n)
    d_row, d_col = o_row - x_row, o_col - x_col
    if max(abs(d_row), abs(d_col)) != 1:
        return False
    row, col = o_row + d_row, o_col + d_col
    return 0 <= row < n and 0 <= col < n
