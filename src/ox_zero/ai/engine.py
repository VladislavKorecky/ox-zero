"""The interface every engine implements, as described in docs/design/architecture.md#ai-interface.

The caller drives the search: it starts it, steps it one simulation at a time and reads a
snapshot whenever it needs an answer. Limits, clocks and stopping stay with the caller.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from ox_zero.game import Position


@dataclass(frozen=True)
class Snapshot:
    """A search's current answer. Moves are flat indices.

    value is the expected score in −1 … +1 from the perspective of the side to move.
    """

    best: int
    value: float
    probabilities: Mapping[int, float]
    visits: Mapping[int, int]
    line: tuple[int, ...]
    simulations: int


class Search(Protocol):
    def step(self) -> None:
        """Run one more simulation."""
        ...

    def snapshot(self) -> Snapshot: ...


class Engine(Protocol):
    def start(self, position: Position, seed: int) -> Search:
        """Begin searching a position whose game is still ongoing.

        A finished game has nothing to search: the caller answers it without an engine, and
        start raises ValueError if given one.
        """
        ...
