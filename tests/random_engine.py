"""A test double that plays a uniformly random legal move, chosen by the seed.

CLI tests use it in place of the shipped engine: it is fast and its answers are predictable."""

import random

from ox_zero.ai import Engine, Search, Snapshot
from ox_zero.game import Position, legal_moves


class RandomEngine(Engine):
    def start(self, position: Position, seed: int) -> RandomSearch:
        return RandomSearch(position, seed)


class RandomSearch(Search):
    """Chooses its move up front, so steps only count simulations and stopping changes nothing.

    The statistics it can't measure are placeholders: an even evaluation, all visits on the
    chosen move and a line of play that ends there. Its probabilities are its true policy.
    """

    def __init__(self, position: Position, seed: int) -> None:
        self._moves = legal_moves(position)
        if not self._moves:
            raise ValueError("cannot search a finished game")
        self._best = random.Random(seed).choice(self._moves)
        self._simulations = 0

    def step(self) -> None:
        self._simulations += 1

    def snapshot(self) -> Snapshot:
        return Snapshot(
            best=self._best,
            value=0.0,
            probabilities={move: 1 / len(self._moves) for move in self._moves},
            visits={move: 0 for move in self._moves} | {self._best: self._simulations},
            line=(self._best,),
            simulations=self._simulations,
        )
