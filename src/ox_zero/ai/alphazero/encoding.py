"""Turning positions into network input, from the perspective of the side to move.

OXOX's pattern rule treats X and O alike (docs/game-model.md in oxox-lib, mark symmetry), so the
network sees "my marks" and "opponent's marks" rather than X and O, and one network serves both
sides. Marks never move, so the board alone is the whole state: no history planes.
"""

from collections.abc import Sequence

import torch
from oxox import Position, to_move

# Planes per position: the mover's marks, the opponent's marks, and ones on every cell.
PLANES = 3


def relative_board(position: Position) -> tuple[int, ...]:
    """The board in flat-index order: +1 for the mover's marks, −1 for the opponent's, 0 empty.

    The position must be ongoing, so that someone is to move.
    """
    mover = int(to_move(position))
    return tuple(int(mark) * mover for mark in position.cells)


def encode(boards: Sequence[Sequence[int]], n: int) -> torch.Tensor:
    """Stack relative boards into network input of shape (boards, PLANES, n, n), as float32.

    The plane of ones lets the convolutions, which pad the board with zeros, tell an empty cell
    from the edge.
    """
    cells = torch.tensor(boards, dtype=torch.int8).reshape(len(boards), n, n)
    return torch.stack(
        [cells == 1, cells == -1, torch.ones_like(cells, dtype=torch.bool)], dim=1
    ).float()
