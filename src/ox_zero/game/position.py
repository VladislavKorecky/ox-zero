"""Positions, moves, pattern detection and results, as described in docs/game-model.md."""

import math
import re
from dataclasses import dataclass
from enum import Enum, IntEnum


class Mark(IntEnum):
    """What a cell holds. X and O are opposite in sign, so negating flips the perspective."""

    EMPTY = 0
    X = 1
    O = -1  # noqa: E741


class Result(Enum):
    ONGOING = "ongoing"
    X_WINS = "x_wins"
    O_WINS = "o_wins"
    DRAW = "draw"


class InvalidPositionError(ValueError):
    """The board size or the mark counts don't describe a position anyone can move from."""


class IllegalMoveError(ValueError):
    """A move is malformed, off the board, on an occupied cell, or made after the game ended."""


@dataclass(frozen=True)
class Position:
    """An N×N board. Build it with empty_position, parse_position or play, which set the result.

    cells holds N² marks in flat-index order (row · N + col).
    """

    n: int
    cells: tuple[Mark, ...]
    result: Result


MIN_SIZE = 3
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
# A canonical integer: ASCII digits without leading zeros, optionally negative, but not -0.
_MOVE_PATTERN = re.compile(r"(0|-?[1-9][0-9]*),(0|-?[1-9][0-9]*)")
_POSITION_CHARS = {"X": Mark.X, "x": Mark.X, "O": Mark.O, "o": Mark.O, "_": Mark.EMPTY}


def from_row_col(row: int, col: int, n: int) -> int:
    """The flat index of an on-board cell."""
    return row * n + col


def to_row_col(move: int, n: int) -> tuple[int, int]:
    return divmod(move, n)


def empty_position(n: int) -> Position:
    if n < MIN_SIZE:
        raise InvalidPositionError(f"board size must be at least {MIN_SIZE}, got {n}")
    return Position(n, (Mark.EMPTY,) * (n * n), Result.ONGOING)


def parse_position(text: str) -> Position:
    """Read a board from its cells in flat-index order; characters other than X, O, _ are ignored.

    Accepts any board with a valid size and mark counts. A board with patterns is won by the
    player who moved last, and a full board without one is a draw.
    """
    cells = tuple(_POSITION_CHARS[char] for char in text if char in _POSITION_CHARS)
    n = math.isqrt(len(cells))
    if n * n != len(cells) or n < MIN_SIZE:
        raise InvalidPositionError(
            f"{len(cells)} cells is not a square board of at least {MIN_SIZE}×{MIN_SIZE}"
        )
    x_count, o_count = cells.count(Mark.X), cells.count(Mark.O)
    if x_count - o_count not in (0, 1):
        raise InvalidPositionError(
            f"{x_count} X and {o_count} O marks leave nobody to move: "
            "X must have as many marks as O or one more"
        )
    last_mover = Mark.X if x_count > o_count else Mark.O
    # TODO: scans every candidate triple (O(N²)); only positions loaded from a string need it,
    # so it stays simple until parsing shows up in a profile.
    has_pattern = any(
        _is_pattern(cells, n, (row, col), direction)
        for row in range(n)
        for col in range(n)
        for direction in DIRECTIONS
    )
    return Position(n, cells, _result(cells, last_mover, has_pattern))


def ply(position: Position) -> int:
    """The number of moves made so far."""
    # TODO: counts all N² cells on every call; store the ply in Position if this gets hot.
    return sum(cell != Mark.EMPTY for cell in position.cells)


def to_move(position: Position) -> Mark | None:
    """The side to move, or None once the game has ended."""
    if position.result is not Result.ONGOING:
        return None
    return Mark.X if ply(position) % 2 == 0 else Mark.O


def legal_moves(position: Position) -> tuple[int, ...]:
    """The empty cells' flat indices in ascending order; none once the game has ended."""
    if position.result is not Result.ONGOING:
        return ()
    return tuple(i for i, cell in enumerate(position.cells) if cell == Mark.EMPTY)


def play(position: Position, move: int) -> Position:
    """The position after the side to move fills the cell at flat index `move`."""
    mover = to_move(position)
    if mover is None:
        raise IllegalMoveError("the game has already ended")
    n = position.n
    if not 0 <= move < n * n:
        raise IllegalMoveError(f"move {move} is off the {n}×{n} board")
    if position.cells[move] != Mark.EMPTY:
        raise IllegalMoveError(f"cell {_format_move(move, n)} is occupied")
    # TODO: copies all N² cells per move; switch to bitboards if self-play needs the speed.
    cells = position.cells[:move] + (mover,) + position.cells[move + 1 :]
    # The game was still running, so any pattern now must contain the new mark.
    row, col = to_row_col(move, n)
    has_pattern = any(
        _is_pattern(cells, n, (row - k * dr, col - k * dc), (dr, dc))
        for dr, dc in DIRECTIONS
        for k in range(3)
    )
    return Position(n, cells, _result(cells, mover, has_pattern))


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


def _format_move(move: int, n: int) -> str:
    row, col = to_row_col(move, n)
    return f"{row},{col}"


def _is_pattern(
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


def _result(cells: tuple[Mark, ...], last_mover: Mark, has_pattern: bool) -> Result:
    if has_pattern:
        return Result.X_WINS if last_mover == Mark.X else Result.O_WINS
    if Mark.EMPTY not in cells:
        return Result.DRAW
    return Result.ONGOING
