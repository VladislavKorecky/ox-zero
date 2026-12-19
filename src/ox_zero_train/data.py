"""Training datapoints and their files.

A datapoint is one searched position: its mover-relative board, the search's visit distribution
over all cells, and the game's result from that mover's perspective. Boards are stored raw and
encoded into network input only when training reads them, so stored data outlives encoding
changes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Datapoints:
    """A batch of datapoints as parallel arrays: boards (k, n²) int8 with +1 for the mover's marks
    and −1 for the opponent's, policies (k, n²) float32 summing to 1 per row, and values (k,)
    int8 in {−1, 0, +1}."""

    boards: np.ndarray
    policies: np.ndarray
    values: np.ndarray


def save_datapoints(datapoints: Datapoints, path: Path) -> None:
    """Write datapoints to a compressed numpy file (.npz format), under exactly the given name."""
    with open(path, "wb") as file:  # a path would get ".npz" appended if it lacked it
        np.savez_compressed(
            file, boards=datapoints.boards, policies=datapoints.policies, values=datapoints.values
        )


def load_datapoints(path: Path) -> Datapoints:
    """Read datapoints written by save_datapoints."""
    with np.load(path) as data:
        return Datapoints(data["boards"], data["policies"], data["values"])


def concatenate(parts: Sequence[Datapoints]) -> Datapoints:
    """All datapoints of several batches, in order."""
    return Datapoints(
        boards=np.concatenate([p.boards for p in parts]),
        policies=np.concatenate([p.policies for p in parts]),
        values=np.concatenate([p.values for p in parts]),
    )
