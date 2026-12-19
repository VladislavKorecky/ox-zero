"""Training examples and their files.

An example is one searched position: its mover-relative board, the search's visit distribution
over all cells, and the game's result from that mover's perspective. Boards are stored raw and
encoded into network input only when training reads them, so stored data outlives encoding
changes.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Examples:
    """A batch of examples as parallel arrays: boards (k, n²) int8 with +1 for the mover's marks
    and −1 for the opponent's, policies (k, n²) float32 summing to 1 per row, and values (k,)
    int8 in {−1, 0, +1}."""

    boards: np.ndarray
    policies: np.ndarray
    values: np.ndarray


def save_examples(examples: Examples, path: Path) -> None:
    """Write examples to a compressed numpy file (.npz format), under exactly the given name."""
    with open(path, "wb") as file:  # a path would get ".npz" appended if it lacked it
        np.savez_compressed(
            file, boards=examples.boards, policies=examples.policies, values=examples.values
        )


def load_examples(path: Path) -> Examples:
    """Read examples written by save_examples."""
    with np.load(path) as data:
        return Examples(data["boards"], data["policies"], data["values"])
