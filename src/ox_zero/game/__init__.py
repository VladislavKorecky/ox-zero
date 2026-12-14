"""Game layer: positions, moves, pattern detection and results.

The rules of OXOX, with no knowledge of any AI and no PyTorch.
"""

from ox_zero.game.position import (
    IllegalMoveError,
    InvalidPositionError,
    Mark,
    Position,
    Result,
    empty_position,
    from_row_col,
    legal_moves,
    parse_move,
    parse_position,
    play,
    ply,
    to_move,
    to_row_col,
)

__all__ = [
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
