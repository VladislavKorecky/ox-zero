"""Playing games and matches between players."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from ox_zero.game import Result
from ox_zero_match.engines import EngineError
from ox_zero_match.games import play_game, play_match


@dataclass
class Scripted:
    """Plays its moves in order, whatever the position; records the seeds it was given."""

    name: str
    script: list[int]
    seeds: list[int] = field(default_factory=list)

    def move(self, moves: Sequence[int], seed: int) -> int:
        self.seeds.append(seed)
        return self.script.pop(0)


def test_plays_from_the_opening_until_a_pattern() -> None:
    # X 0,0 and O 2,0 open; X 1,0, O 8,4, X 3,0 makes X O X down column 0.
    x, o = Scripted("A", [12, 36]), Scripted("B", [100])
    game = play_game(x, o, opening=(0, 24), seed=5)
    assert game.moves == (0, 24, 12, 100, 36)
    assert game.result is Result.X_WINS
    assert (game.x, game.o) == ("A", "B")
    assert len(game.seeds) == 3
    assert x.seeds == [game.seeds[0], game.seeds[2]] and o.seeds == [game.seeds[1]]
    assert play_game(Scripted("A", [12, 36]), Scripted("B", [100]), (0, 24), 5) == game


def test_an_occupied_cell_fails_the_engine_that_played_it() -> None:
    with pytest.raises(EngineError, match="engine B .*occupied"):
        play_game(Scripted("A", [12]), Scripted("B", [12]), opening=(0, 24), seed=0)


@dataclass
class FirstLegal:
    name: str

    def move(self, moves: Sequence[int], seed: int) -> int:
        return next(cell for cell in range(144) if cell not in moves)


def test_a_match_plays_each_opening_twice_with_colours_swapped() -> None:
    games = list(play_match(FirstLegal("A"), FirstLegal("B"), [(0, 24), (50, 70)], [1, 2, 3, 4]))
    assert [(g.x, g.o) for g in games] == [("A", "B"), ("B", "A")] * 2
    assert [g.moves[:2] for g in games] == [(0, 24), (0, 24), (50, 70), (50, 70)]
    assert [g.seed for g in games] == [1, 2, 3, 4]
