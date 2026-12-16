"""Cell coordinates: (row, col), flat indices, and moves written as `row,col` text."""

import re

from ox_zero.game.errors import IllegalMoveError

# A canonical integer: ASCII digits without leading zeros, optionally negative, but not -0.
_MOVE_PATTERN = re.compile(r"(0|-?[1-9][0-9]*),(0|-?[1-9][0-9]*)")


def from_row_col(row: int, col: int, n: int) -> int:
    """The flat index of an on-board cell."""
    return row * n + col


def to_row_col(move: int, n: int) -> tuple[int, int]:
    """The (row, col) of the cell at a flat index."""
    return divmod(move, n)


def format_move(move: int, n: int) -> str:
    """The flat index of an on-board cell, written as `row,col`."""
    row, col = to_row_col(move, n)
    return f"{row},{col}"


def parse_move(text: str, n: int) -> int:
    """Read a move written `row,col` (zero-indexed) on an N×N board as a flat index."""
    shown = text if len(text) <= 20 else text[:20] + "…"
    match = _MOVE_PATTERN.fullmatch(text)
    if match is None:
        raise IllegalMoveError(f"malformed move {shown!r}: expected row,col")
    row, col = (_parse_coordinate(number, n) for number in match.groups())
    if not (0 <= row < n and 0 <= col < n):
        raise IllegalMoveError(f"move {shown} is off the {n}×{n} board")
    return from_row_col(row, col, n)


def _parse_coordinate(number: str, n: int) -> int:
    """A canonical integer coordinate, or n if it has more digits than any on-board value.

    Checking the length first keeps int() within its 4300-digit limit.
    """
    if len(number.lstrip("-")) > len(str(n)):
        return n
    return int(number)
