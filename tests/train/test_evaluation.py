"""Evaluation tests. Expected behaviour comes from #16: generation k plays k−1, k−2, k−4 and
k−8 (those that exist), with the opening pairs split evenly among them, each pair once with
each colour, searched without noise."""

import pytest
from oxox import Result, empty_position, legal_moves, play

from ox_zero_train.evaluation import opponents, play_pair, split_pairs


@pytest.mark.parametrize(
    ("k", "expected"),
    [(1, [0]), (2, [1, 0]), (3, [2, 1]), (4, [3, 2, 0]), (5, [4, 3, 1]), (9, [8, 7, 5, 1])],
)
def test_opponents_are_k_minus_1_2_4_8(k: int, expected: list[int]) -> None:
    assert opponents(k) == expected


@pytest.mark.parametrize(
    ("pairs", "count", "expected"),
    [(50, 4, [13, 13, 12, 12]), (50, 1, [50]), (50, 3, [17, 17, 16]), (3, 4, [1, 1, 1, 0])],
)
def test_pairs_split_evenly_earlier_opponents_first(pairs, count, expected) -> None:
    assert split_pairs(pairs, count) == expected


def uniform(position):
    moves = legal_moves(position)
    return {move: 1 / len(moves) for move in moves}, 0.0


def favour_lowest(position):
    moves = legal_moves(position)
    return {move: 0.9 if move == min(moves) else 0.1 / (len(moves) - 1) for move in moves}, 0.0


def test_a_pair_plays_the_opening_once_with_each_colour() -> None:
    first, second = play_pair(uniform, favour_lowest, (5, 6), n=4, simulations=8)
    for game in (first, second):
        assert game.moves[:2] == (5, 6)
        position = empty_position(4)
        for move in game.moves:
            position = play(position, move)
        assert position.result is game.result is not Result.ONGOING
    # In the first game the new network plays X; in the second, O.
    assert first.new_is_x and not second.new_is_x


def test_scores_are_from_the_new_networks_side() -> None:
    first, second = play_pair(uniform, favour_lowest, (5, 6), n=4, simulations=8)
    for game in (first, second):
        x_won = game.result is Result.X_WINS
        if game.result is Result.DRAW:
            assert game.score == 0.5
        else:
            assert game.score == (1.0 if x_won == game.new_is_x else 0.0)


def test_pairs_are_deterministic() -> None:
    assert play_pair(uniform, favour_lowest, (5, 6), 4, 8) == play_pair(
        uniform, favour_lowest, (5, 6), 4, 8
    )
