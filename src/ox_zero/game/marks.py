"""What a cell holds and how a game ends."""

from enum import Enum, IntEnum


class Mark(IntEnum):
    """What a cell holds. X and O are opposite in sign, so negating flips the perspective."""

    EMPTY = 0
    X = 1
    O = -1  # noqa: E741


class Result(Enum):
    """Whether the game is still running, and if not, how it ended."""

    ONGOING = "ongoing"
    X_WINS = "x_wins"
    O_WINS = "o_wins"
    DRAW = "draw"
