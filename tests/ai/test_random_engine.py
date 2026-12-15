"""Random engine tests. Expected behaviour comes from docs/design/architecture.md#ai-interface
and the random engine's definition: a uniformly random legal move, chosen by the seed."""

import pytest
from random_engine import RandomEngine

from ox_zero.game import empty_position, legal_moves, parse_position, play

# A 3×3 board with no pattern and two empty cells, 7 and 8. O is to move.
TWO_LEFT = parse_position("XXX/XOO/O__")


def run(position, seed: int, steps: int):
    search = RandomEngine().start(position, seed)
    for _ in range(steps):
        search.step()
    return search.snapshot()


def test_best_move_is_legal() -> None:
    position = play(empty_position(12), 0)
    for seed in range(20):
        assert run(position, seed, 1).best in legal_moves(position)


def test_same_seed_gives_same_answer() -> None:
    position = empty_position(12)
    assert run(position, 7, 5) == run(position, 7, 5)


def test_stopping_early_keeps_the_answer() -> None:
    search = RandomEngine().start(empty_position(12), 3)
    search.step()
    first = search.snapshot().best
    for _ in range(10):
        search.step()
    assert search.snapshot().best == first


def test_every_legal_move_can_be_chosen() -> None:
    chosen = {run(TWO_LEFT, seed, 1).best for seed in range(100)}
    assert chosen == {7, 8}


def test_counts_simulations() -> None:
    assert run(empty_position(12), 0, 4).simulations == 4


def test_uniform_probabilities_over_legal_moves() -> None:
    snapshot = run(TWO_LEFT, 0, 1)
    assert snapshot.probabilities == {7: 0.5, 8: 0.5}


def test_placeholder_statistics() -> None:
    snapshot = run(TWO_LEFT, 0, 3)
    assert snapshot.value == 0.0
    assert snapshot.visits == {7: 0, 8: 0, snapshot.best: 3}
    assert snapshot.line == (snapshot.best,)


def test_refuses_a_finished_game() -> None:
    won = parse_position("XOX/O__/___")
    with pytest.raises(ValueError):
        RandomEngine().start(won, 0)
