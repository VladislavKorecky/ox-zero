"""Board symmetry tests. Expected behaviour comes from #16 and the game model's board symmetry
(oxox-lib docs/game-model.md): the 8 symmetries of the square, applied to a board and its policy
together, so each move's share stays with its cell."""

import numpy as np
from oxox import Result, parse_position

from ox_zero_train.symmetry import SYMMETRIES, transform

N = 3
# An asymmetric 3×3 board: every symmetry gives a different image.
BOARD = np.array([[1, 1, 0, 0, -1, 0, 0, 0, 0]], dtype=np.int8)


def test_there_are_eight_distinct_images() -> None:
    assert SYMMETRIES == 8
    images = {transform(BOARD, k, N).tobytes() for k in range(8)}
    assert len(images) == 8


def test_symmetry_zero_is_the_identity() -> None:
    assert (transform(BOARD, 0, N) == BOARD).all()


def test_policy_shares_follow_their_cells() -> None:
    # Mark each cell with its own number: the image tells where every cell went, and a policy
    # one-hot on a cell must land where that cell's number lands.
    cells = np.arange(N * N, dtype=np.float32)[None, :]
    for k in range(8):
        moved = transform(cells, k, N)[0]
        for cell in range(N * N):
            policy = np.zeros((1, N * N), dtype=np.float32)
            policy[0, cell] = 1
            assert transform(policy, k, N)[0].argmax() == list(moved).index(cell)


def test_images_keep_patterns() -> None:
    marks = {1: "X", -1: "O", 0: "_"}
    board = np.array([[1, -1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.int8)  # X O X along row 0
    for k in range(8):
        image = transform(board, k, N)[0].reshape(N, N)
        text = "/".join("".join(marks[int(v)] for v in row) for row in image)
        assert parse_position(text).result is not Result.ONGOING


def test_transforms_each_row_of_a_batch() -> None:
    batch = np.stack([BOARD[0], -BOARD[0]])
    for k in range(8):
        out = transform(batch, k, N)
        assert (out[0] == transform(BOARD, k, N)[0]).all()
        assert (out[1] == -transform(BOARD, k, N)[0]).all()
