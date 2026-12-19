"""Positions and the rules for moving between them, as oxox-lib's docs/game-model.md describes."""

import math
from dataclasses import dataclass

from ox_zero.game.coordinates import format_move
from ox_zero.game.errors import IllegalMoveError, InvalidPositionError
from ox_zero.game.marks import Mark, Result
from ox_zero.game.patterns import has_pattern_anywhere, has_pattern_through

MIN_SIZE = 3
_POSITION_CHARS = {"X": Mark.X, "x": Mark.X, "O": Mark.O, "o": Mark.O, "_": Mark.EMPTY}


@dataclass(frozen=True)
class Position:
    """An N×N board. Build it with empty_position, parse_position or play, which set the result.

    cells holds N² marks in flat-index order (row · N + col).
    """

    n: int
    cells: tuple[Mark, ...]
    result: Result


def empty_position(n: int) -> Position:
    """The empty N×N board, X to move."""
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
    return Position(n, cells, _result(cells, last_mover, has_pattern_anywhere(cells, n)))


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
    n = position.n
    if not 0 <= move < n * n:
        raise IllegalMoveError(f"move {move} is off the {n}×{n} board")
    if mover is None:
        raise IllegalMoveError(f"cannot play {format_move(move, n)}: the game has already ended")
    if position.cells[move] != Mark.EMPTY:
        raise IllegalMoveError(f"cell {format_move(move, n)} is occupied")
    # TODO: copies all N² cells per move; switch to bitboards if self-play needs the speed.
    cells = position.cells[:move] + (mover,) + position.cells[move + 1 :]
    # The game was still running, so any pattern now must contain the new mark.
    return Position(n, cells, _result(cells, mover, has_pattern_through(cells, n, move)))


def _result(cells: tuple[Mark, ...], last_mover: Mark, has_pattern: bool) -> Result:
    """How the board stands: won by the last mover if it has a pattern, else drawn when full."""
    if has_pattern:
        return Result.X_WINS if last_mover == Mark.X else Result.O_WINS
    if Mark.EMPTY not in cells:
        return Result.DRAW
    return Result.ONGOING
