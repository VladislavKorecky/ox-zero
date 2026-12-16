"""Playing games between two engines, refereed by the game layer."""

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from ox_zero.game import IllegalMoveError, Result, empty_position, play
from ox_zero_match.engines import EngineError
from ox_zero_match.openings import Opening

BOARD_SIZE = 12


class Player(Protocol):
    """A contestant: a name for reports, and a move for any position reached by `moves`."""

    name: str

    def move(self, moves: Sequence[int], seed: int) -> int:
        """The move to play after `moves` from the empty board, as a flat index."""
        ...


@dataclass(frozen=True)
class Game:
    """A finished game. moves holds every move including the opening, as flat indices, and
    seeds the seed of each engine move after the opening, drawn from the game's seed."""

    x: str
    o: str
    opening: Opening
    seed: int
    moves: tuple[int, ...]
    seeds: tuple[int, ...]
    result: Result


def play_game(x: Player, o: Player, opening: Opening, seed: int) -> Game:
    """Play a game from the opening until it ends.

    Raises EngineError if a player fails to answer or answers an illegal move.
    """
    position = empty_position(BOARD_SIZE)
    for move in opening:
        position = play(position, move)
    moves, seeds = list(opening), []
    rng = random.Random(seed)
    while position.result is Result.ONGOING:
        player = x if len(moves) % 2 == 0 else o
        seeds.append(rng.getrandbits(63))
        move = player.move(tuple(moves), seeds[-1])
        try:
            position = play(position, move)
        except IllegalMoveError as error:
            raise EngineError(f"engine {player.name} played an illegal move: {error}") from error
        moves.append(move)
    return Game(x.name, o.name, opening, seed, tuple(moves), tuple(seeds), position.result)


def play_match(
    a: Player, b: Player, openings: Sequence[Opening], seeds: Sequence[int]
) -> Iterator[Game]:
    """Play each opening twice, A as X first, then B as X; game i gets seeds[i]."""
    for pair, opening in enumerate(openings):
        yield play_game(a, b, opening, seeds[2 * pair])
        yield play_game(b, a, opening, seeds[2 * pair + 1])
