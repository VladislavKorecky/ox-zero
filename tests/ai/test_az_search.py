"""AlphaZero search tests, with stub evaluators in place of a network. Expected behaviour comes
from #14 and docs/architecture.md (AI interface, reproducibility): PUCT selection
Q + c·P·√N_parent / (1 + N_child) with c = 1.25 and Q = 0 for unvisited moves, exact values for
finished games, Dirichlet root noise only when asked for, and a snapshot read from the root as
docs/engines/alphazero.md describes."""

import pytest
from oxox import empty_position, legal_moves, parse_position

from ox_zero.ai.alphazero.search import AlphaZeroEngine, RootNoise

# 4×4, X to move. X wins at once by playing 2 (X O X); O has no win anywhere.
X_WINS_AT_2 = parse_position("XO__/____/____/____")
# 4×4, O to move. X threatens to win at 2 (X O X), and only filling 2 stops it.
O_MUST_BLOCK_2 = parse_position("XO__/____/____/___X")


def uniform(value: float = 0.0):
    """An evaluator with equal priors on every legal move and a fixed value."""

    def evaluate(position):
        moves = legal_moves(position)
        return {move: 1 / len(moves) for move in moves}, value

    return evaluate


def favouring(favourite: int, share: float):
    """An evaluator that puts `share` of the prior on one move wherever it is legal."""

    def evaluate(position):
        moves = legal_moves(position)
        if favourite not in moves:
            return uniform()(position)
        rest = (1 - share) / (len(moves) - 1)
        return {move: share if move == favourite else rest for move in moves}, 0.0

    return evaluate


def run(position, steps: int, evaluate=None, seed: int = 0, noise=None):
    search = AlphaZeroEngine(evaluate or uniform(), noise=noise).start(position, seed)
    for _ in range(steps):
        search.step()
    return search.snapshot()


def test_refuses_a_finished_game() -> None:
    with pytest.raises(ValueError):
        AlphaZeroEngine(uniform()).start(parse_position("XOX/O__/___"), 0)


def test_first_step_expands_the_root_with_the_priors() -> None:
    snapshot = run(empty_position(5), 1, favouring(12, 0.5))
    assert snapshot.simulations == 1
    assert set(snapshot.visits) == set(range(25))
    assert all(count == 0 for count in snapshot.visits.values())
    assert snapshot.probabilities[12] == pytest.approx(0.5)
    assert snapshot.probabilities[0] == pytest.approx(0.5 / 24)


def test_unvisited_root_answers_with_the_highest_prior() -> None:
    assert run(empty_position(5), 1, favouring(7, 0.5)).best == 7


def test_puct_follows_a_strong_prior() -> None:
    # With every Q = 0, the favourite's score c·0.9·√k / k stays far above the others'
    # c·(0.1/24)·√k for k ≤ 9, so all 9 simulations after the root's expansion go to it.
    snapshot = run(empty_position(5), 10, favouring(12, 0.9))
    assert snapshot.visits[12] == 9
    assert snapshot.best == 12
    assert snapshot.line[0] == 12
    assert snapshot.probabilities[12] == 1


def test_value_is_seen_from_the_side_to_move() -> None:
    # Every position looks +0.5 to the side to move there, so the root's mover, looking at a
    # child position where the opponent is to move, sees −0.5.
    assert run(empty_position(5), 2, uniform(0.5)).value == pytest.approx(-0.5)


def test_takes_an_immediate_win_valued_exactly() -> None:
    snapshot = run(X_WINS_AT_2, 100)
    assert snapshot.best == 2
    assert snapshot.value == 1


def test_blocks_an_immediate_loss() -> None:
    assert run(O_MUST_BLOCK_2, 400).best == 2


def test_probabilities_are_the_roots_visit_shares() -> None:
    snapshot = run(empty_position(4), 50)
    total = sum(snapshot.visits.values())
    assert total == 49  # one simulation expanded the root itself
    for move, count in snapshot.visits.items():
        assert snapshot.probabilities[move] == pytest.approx(count / total)


def test_same_seed_gives_same_answer_with_noise() -> None:
    noise = RootNoise(alpha=0.3, epsilon=0.25)
    assert run(empty_position(5), 60, seed=4, noise=noise) == run(
        empty_position(5), 60, seed=4, noise=noise
    )


def test_stopping_early_gives_the_answer_of_a_shorter_search() -> None:
    search = AlphaZeroEngine(uniform()).start(empty_position(5), 3)
    for _ in range(30):
        search.step()
    assert search.snapshot() == run(empty_position(5), 30, seed=3)


def test_no_noise_by_default() -> None:
    first = run(empty_position(5), 1, seed=1)
    assert all(p == pytest.approx(1 / 25) for p in first.probabilities.values())


def test_noise_mixes_into_the_root_priors() -> None:
    noise = RootNoise(alpha=0.3, epsilon=0.25)
    snapshots = [run(empty_position(5), 1, seed=seed, noise=noise) for seed in range(3)]
    for snapshot in snapshots:
        assert sum(snapshot.probabilities.values()) == pytest.approx(1)
        # P' = 0.75·P + 0.25·η with η ≥ 0, so no prior drops below 0.75 of its own value.
        assert all(p >= 0.75 / 25 - 1e-12 for p in snapshot.probabilities.values())
    assert snapshots[0].probabilities != snapshots[1].probabilities


def test_a_move_left_out_by_the_evaluator_gets_prior_zero() -> None:
    def sparse(position):
        return {min(legal_moves(position)): 1.0}, 0.0

    snapshot = run(empty_position(4), 20, sparse)
    assert set(snapshot.visits) == set(range(16))
    assert snapshot.best in legal_moves(empty_position(4))


@pytest.mark.parametrize(("alpha", "epsilon"), [(0, 0.25), (-1, 0.25), (0.3, -0.1), (0.3, 1.1)])
def test_root_noise_refuses_values_out_of_range(alpha: float, epsilon: float) -> None:
    with pytest.raises(ValueError):
        RootNoise(alpha=alpha, epsilon=epsilon)


def test_noise_that_draws_all_zeros_leaves_the_priors(monkeypatch) -> None:
    monkeypatch.setattr("random.Random.gammavariate", lambda self, alpha, beta: 0.0)
    snapshot = run(empty_position(4), 1, noise=RootNoise(alpha=0.03, epsilon=0.25))
    assert all(p == pytest.approx(1 / 16) for p in snapshot.probabilities.values())


def test_a_child_position_is_built_only_when_first_visited(monkeypatch) -> None:
    # Expanding a node must not play out all its legal moves: on 12×12 that is ~140 positions per
    # network call, which dominated self-play time.
    import ox_zero.ai.alphazero.search as search_module

    calls = []
    real_play = search_module.play
    monkeypatch.setattr(search_module, "play", lambda p, m: calls.append(m) or real_play(p, m))
    search = AlphaZeroEngine(uniform()).start(empty_position(5), 0)
    search.step()  # expands the root
    assert calls == []
    for _ in range(5):
        search.step()
    assert len(calls) == 5  # one new child per simulation
