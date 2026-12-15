"""Pure MCTS engine tests. Expected behaviour comes from docs/design/architecture.md (AI interface,
reproducibility, the MCTS engine) and from the rules: a search that sees a win takes it, and one
that sees an immediate loss blocks it."""

import pytest

from ox_zero.ai import MctsEngine
from ox_zero.game import empty_position, legal_moves, parse_position

# 4×4, X to move. X wins at once by playing 2 (X O X); O has no win anywhere.
X_WINS_AT_2 = parse_position("XO__/____/____/____")
# 4×4, O to move. X threatens to win at 2 (X O X), and only filling 2 stops it.
# O has no win of its own: neither X has an O neighbour, and no two X marks surround an empty cell.
O_MUST_BLOCK_2 = parse_position("XO__/____/____/___X")


def run(position, seed: int, steps: int):
    search = MctsEngine().start(position, seed)
    for _ in range(steps):
        search.step()
    return search.snapshot()


def test_best_move_is_legal() -> None:
    position = empty_position(5)
    for seed in range(5):
        assert run(position, seed, 30).best in legal_moves(position)


def test_same_seed_gives_same_answer() -> None:
    assert run(empty_position(5), 7, 200) == run(empty_position(5), 7, 200)


def test_stopping_early_gives_the_answer_of_a_shorter_search() -> None:
    search = MctsEngine().start(empty_position(5), 3)
    for _ in range(50):
        search.step()
    assert search.snapshot() == run(empty_position(5), 3, 50)


def test_counts_simulations_and_visits() -> None:
    snapshot = run(empty_position(4), 0, 40)
    assert snapshot.simulations == 40
    assert sum(snapshot.visits.values()) == 40
    assert set(snapshot.visits) == set(legal_moves(empty_position(4)))


def test_probabilities_are_visit_shares() -> None:
    snapshot = run(empty_position(4), 0, 40)
    assert snapshot.probabilities == {m: v / 40 for m, v in snapshot.visits.items()}


def test_best_move_is_the_most_visited() -> None:
    snapshot = run(empty_position(4), 1, 100)
    assert snapshot.visits[snapshot.best] == max(snapshot.visits.values())


def test_line_starts_with_the_best_move() -> None:
    snapshot = run(empty_position(4), 2, 300)
    assert snapshot.line[0] == snapshot.best
    assert len(snapshot.line) > 1


def test_takes_an_immediate_win() -> None:
    snapshot = run(X_WINS_AT_2, 0, 300)
    assert snapshot.best == 2
    # Every visit to 2 ends the game in a win for the mover.
    assert snapshot.value == 1.0


def test_blocks_an_immediate_loss() -> None:
    snapshot = run(O_MUST_BLOCK_2, 0, 3000)
    assert snapshot.best == 2


def test_evaluation_is_from_the_movers_perspective() -> None:
    # O to move wins at once by playing 2 (O X O), its only win, so the evaluation is +1 for O.
    snapshot = run(parse_position("OX__/____/____/___X"), 0, 300)
    assert snapshot.best == 2
    assert snapshot.value == 1.0


def test_refuses_a_finished_game() -> None:
    with pytest.raises(ValueError):
        MctsEngine().start(parse_position("XOX/O__/___"), 0)
