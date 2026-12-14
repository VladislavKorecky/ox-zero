"""Pattern detection: three cells in a line reading X O X or O X O."""

from ox_zero.game.coordinates import from_row_col, to_row_col
from ox_zero.game.marks import Mark

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def is_pattern(
    cells: tuple[Mark, ...], n: int, start: tuple[int, int], direction: tuple[int, int]
) -> bool:
    """Whether the triple from `start` along `direction` lies on the board and reads XOX or OXO."""
    (row, col), (dr, dc) = start, direction
    end_row, end_col = row + 2 * dr, col + 2 * dc
    if not (0 <= row < n and 0 <= col < n and 0 <= end_row < n and 0 <= end_col < n):
        return False
    first = cells[from_row_col(row, col, n)]
    middle = cells[from_row_col(row + dr, col + dc, n)]
    last = cells[from_row_col(end_row, end_col, n)]
    return first != Mark.EMPTY and first == last and middle == -first


def has_pattern_anywhere(cells: tuple[Mark, ...], n: int) -> bool:
    """Whether any candidate triple on the board is a pattern."""
    # TODO: scans every candidate triple (O(N²)); only positions loaded from a string need it,
    # so it stays simple until parsing shows up in a profile.
    return any(
        is_pattern(cells, n, (row, col), direction)
        for row in range(n)
        for col in range(n)
        for direction in DIRECTIONS
    )


def has_pattern_through(cells: tuple[Mark, ...], n: int, move: int) -> bool:
    """Whether any of the at most 12 candidate triples containing cell `move` is a pattern."""
    row, col = to_row_col(move, n)
    return any(
        is_pattern(cells, n, (row - k * dr, col - k * dc), (dr, dc))
        for dr, dc in DIRECTIONS
        for k in range(3)
    )
