"""Game layer: positions, moves, pattern detection and results.

The rules of OXOX, with no knowledge of any AI and no PyTorch.
"""

from ox_zero.game.coordinates import from_row_col, parse_move, to_row_col
from ox_zero.game.errors import IllegalMoveError, InvalidPositionError
from ox_zero.game.marks import SCORE_FOR_X, Mark, Result
from ox_zero.game.position import (
    Position,
    empty_position,
    legal_moves,
    parse_position,
    play,
    ply,
    to_move,
)

__all__ = [
    "SCORE_FOR_X",
    "IllegalMoveError",
    "InvalidPositionError",
    "Mark",
    "Position",
    "Result",
    "empty_position",
    "from_row_col",
    "legal_moves",
    "parse_move",
    "parse_position",
    "play",
    "ply",
    "to_move",
    "to_row_col",
]
