"""The 8 symmetries of the square board: 4 rotations, each with or without a reflection.

The rules don't change under them (board symmetry in oxox-lib's docs/game-model.md), so a
position and its images have the same value, and each move's share of the policy moves with its
cell. Training shows the network every datapoint in a random symmetry.
"""

import numpy as np

SYMMETRIES = 8


def transform(rows: np.ndarray, symmetry: int, n: int) -> np.ndarray:
    """Each row of (k, n²) values in flat-index order, moved by one symmetry, 0 … 7.

    Symmetry s rotates by s mod 4 quarter turns, then reflects left to right if s ≥ 4.
    Symmetry 0 is the identity. Boards and policies are transformed alike.
    """
    squares = np.rot90(rows.reshape(-1, n, n), k=symmetry % 4, axes=(1, 2))
    if symmetry >= 4:
        squares = squares[:, :, ::-1]
    return np.ascontiguousarray(squares).reshape(-1, n * n)
