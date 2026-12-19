"""Network engines: AlphaZero's search over weights named by their hash (docs/engines/).

An engine is fixed by its network's shape and its weights' SHA-256 hash, so its registry entry
pins how it plays. Importing this module doesn't import PyTorch: the network is loaded when the
engine first starts a search, so commands that search nothing stay fast.
"""

from collections.abc import Callable
from pathlib import Path

from oxox import Position

from ox_zero.ai.engine import Engine, Search, UnsupportedBoardError
from ox_zero.ai.weights import fetch as fetch_weights


class NetworkEngine(Engine):
    """An Engine that searches with AlphaZero, guided by one network of a fixed shape.

    shape is a NetworkShape. fetch turns the weights' hash into a local file; tests replace it.
    """

    def __init__(self, shape, weights: str, fetch: Callable[[str], Path] = fetch_weights) -> None:
        self.shape = shape
        self.weights = weights
        self._fetch = fetch
        self._evaluate = None

    def start(self, position: Position, seed: int) -> Search:
        """Begin a search, loading the network first if this process hasn't yet. Raises
        UnsupportedBoardError for a board of another size, before fetching anything."""
        n = self.shape.n
        if position.n != n:
            raise UnsupportedBoardError(
                f"this engine plays only {n}×{n} boards, not {position.n}×{position.n}"
            )
        from ox_zero.ai.alphazero.search import AlphaZeroEngine

        return AlphaZeroEngine(self._evaluator()).start(position, seed)

    def _evaluator(self):
        """The network as an evaluator, loaded on first use.

        TODO: a stop signal waits for the weights' download to finish, which takes moments for
        today's small networks; download in chunks and check for a stop request if weights grow
        large.
        """
        if self._evaluate is None:
            from ox_zero.ai.alphazero.network import evaluator, load_weights

            self._evaluate = evaluator(load_weights(self._fetch(self.weights), self.shape))
        return self._evaluate
