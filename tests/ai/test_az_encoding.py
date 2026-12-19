"""AlphaZero position encoding tests. Expected behaviour comes from #14: a position becomes three
N×N planes, the mover's marks, the opponent's marks and a plane of ones, from the perspective of
the side to move (docs/game-model.md in oxox-lib, mark symmetry)."""

import torch
from oxox import empty_position, parse_position

from ox_zero.ai.alphazero.encoding import encode, relative_board

# 3×3, X to move: X at 0 and 7, O at 4 and 5. No pattern anywhere.
X_TO_MOVE = parse_position("X__/_OO/_X_")
# 3×3, O to move: X at 0 and 7, O at 4.
O_TO_MOVE = parse_position("X__/_O_/_X_")


def test_relative_board_marks_the_movers_cells_plus_one() -> None:
    assert relative_board(X_TO_MOVE) == (1, 0, 0, 0, -1, -1, 0, 1, 0)
    assert relative_board(O_TO_MOVE) == (-1, 0, 0, 0, 1, 0, 0, -1, 0)


def test_relative_board_of_the_empty_board_is_all_zero() -> None:
    assert relative_board(empty_position(4)) == (0,) * 16


def test_encode_gives_mover_opponent_and_ones_planes() -> None:
    planes = encode([relative_board(X_TO_MOVE)], 3)
    assert planes.shape == (1, 3, 3, 3)
    assert planes.dtype == torch.float32
    mine = [[1, 0, 0], [0, 0, 0], [0, 1, 0]]
    theirs = [[0, 0, 0], [0, 1, 1], [0, 0, 0]]
    assert planes[0, 0].tolist() == mine
    assert planes[0, 1].tolist() == theirs
    assert planes[0, 2].tolist() == [[1, 1, 1]] * 3


def test_encode_stacks_several_boards() -> None:
    planes = encode([relative_board(X_TO_MOVE), relative_board(O_TO_MOVE)], 3)
    assert planes.shape == (2, 3, 3, 3)
    assert planes[1, 0, 1, 1] == 1  # O's own mark at 4, seen from O's side
