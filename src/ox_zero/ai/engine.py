"""The interface every engine implements, as described in docs/architecture.md#ai-interface.

The caller drives the search: it starts it, steps it one simulation at a time and reads a
snapshot whenever it needs an answer. Limits, clocks and stopping stay with the caller.

Engines subclass these protocols, so one that leaves out a method can't be constructed. Test
doubles may still match them structurally, without subclassing.
"""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from oxox import Position


class UnsupportedBoardError(Exception):
    """An engine asked to search a board size it can't play, such as a network trained for
    another size."""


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
    """One search in progress, driven by the caller one simulation at a time."""

    @abstractmethod
    def step(self) -> None:
        """Run one more simulation."""
        ...

    @abstractmethod
    def snapshot(self) -> Snapshot:
        """The search's current answer."""
        ...


class Engine(Protocol):
    """A way of choosing moves: starts searches on positions."""

    @abstractmethod
    def start(self, position: Position, seed: int) -> Search:
        """Begin searching a position whose game is still ongoing.

        A finished game has nothing to search: the caller answers it without an engine, and
        start raises ValueError if given one. An engine that can't play the board's size
        raises UnsupportedBoardError.
        """
        ...
