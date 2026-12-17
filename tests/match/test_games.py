"""Playing games and matches, with a fake in place of the engines' commands."""

from collections.abc import Callable

from ox_zero.game import Position, Result, legal_moves
from ox_zero_match.engines import Budget, Engine
from ox_zero_match.games import play_game, play_match

A = Engine("A", ("engine-a",), Budget("--sims", 1))
B = Engine("B", ("engine-b",), Budget("--sims", 1))


def scripted(scripts: dict[str, list[int]], seeds: dict[str, list[int]]) -> Callable:
    """An ask that plays each engine's scripted moves in order and records its seeds."""

    def ask(engine: Engine, position: Position, seed: int) -> int:
        seeds.setdefault(engine.name, []).append(seed)
        return scripts[engine.name].pop(0)

    return ask


def first_legal(engine: Engine, position: Position, seed: int) -> int:
    return legal_moves(position)[0]


def test_plays_from_the_opening_until_a_pattern() -> None:
    # X 0,0 and O 2,0 open; X 1,0, O 8,4, X 3,0 makes X O X down column 0.
    seeds: dict[str, list[int]] = {}
    ask = scripted({"A": [12, 36], "B": [100]}, seeds)
    game = play_game(A, B, opening=(0, 24), seed=5, ask=ask)
    assert game.moves == (0, 24, 12, 100, 36)
    assert game.result is Result.X_WINS
    assert (game.x, game.o) == ("A", "B")
    assert len(game.seeds) == 3
    assert seeds == {"A": [game.seeds[0], game.seeds[2]], "B": [game.seeds[1]]}
    again = play_game(A, B, (0, 24), 5, ask=scripted({"A": [12, 36], "B": [100]}, {}))
    assert again == game


def test_an_occupied_cell_fails_the_engine_that_played_it() -> None:
    ask = scripted({"A": [12], "B": [12]}, {})
    try:
        play_game(A, B, opening=(0, 24), seed=0, ask=ask)
    except Exception as error:
        assert "engine B (engine-b)" in str(error) and "occupied" in str(error)
    else:
        raise AssertionError("expected an EngineError")


def test_a_match_plays_each_opening_twice_with_colours_swapped() -> None:
    games = list(play_match(A, B, [(0, 24), (50, 70)], [1, 2, 3, 4], ask=first_legal))
    assert [(g.x, g.o) for g in games] == [("A", "B"), ("B", "A")] * 2
    assert [g.moves[:2] for g in games] == [(0, 24), (0, 24), (50, 70), (50, 70)]
    assert [g.seed for g in games] == [1, 2, 3, 4]
