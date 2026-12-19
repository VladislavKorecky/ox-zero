"""Playing games between two engines, refereed by the rules from oxox-lib."""

import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from oxox import IllegalMoveError, Position, Result, empty_position, play

from ox_zero_match.engines import Engine, ask_move, engine_error
from ox_zero_match.openings import Opening

BOARD_SIZE = 12

# How a game asks an engine for its move; tests replace the real command with a fake.
Ask = Callable[[Engine, Position, int], int]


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


def play_game(x: Engine, o: Engine, opening: Opening, seed: int, ask: Ask = ask_move) -> Game:
    """Play a game from the opening until it ends.

    Raises EngineError if an engine fails to answer or answers an illegal move.
    """
    position = empty_position(BOARD_SIZE)
    for move in opening:
        position = play(position, move)
    moves, seeds = list(opening), []
    rng = random.Random(seed)
    while position.result is Result.ONGOING:
        engine = x if len(moves) % 2 == 0 else o
        seeds.append(rng.getrandbits(63))
        move = ask(engine, position, seeds[-1])
        try:
            position = play(position, move)
        except IllegalMoveError as error:
            raise engine_error(engine, f"played an illegal move: {error}") from error
        moves.append(move)
    return Game(x.name, o.name, opening, seed, tuple(moves), tuple(seeds), position.result)


def play_match(
    a: Engine, b: Engine, openings: Sequence[Opening], seeds: Sequence[int], ask: Ask = ask_move
) -> Iterator[Game]:
    """Play each opening twice, A as X first, then B as X; game i gets seeds[i]."""
    for pair, opening in enumerate(openings):
        yield play_game(a, b, opening, seeds[2 * pair], ask)
        yield play_game(b, a, opening, seeds[2 * pair + 1], ask)
