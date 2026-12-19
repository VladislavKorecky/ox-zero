"""Self-play tests. Expected behaviour comes from #15: games searched with root noise
(α = 10 / legal moves, ε = 0.25), the first plies drawn in proportion to the root's visits and
the rest the most visited move; one datapoint per searched position, holding the mover-relative
board, the visit distribution and the game's result from that mover's perspective."""

import pytest
import torch
from oxox import (
    SCORE_FOR_X,
    Mark,
    Result,
    empty_position,
    legal_moves,
    parse_position,
    play,
    to_move,
)

from ox_zero.ai.alphazero.encoding import relative_board
from ox_zero.ai.alphazero.network import NetworkShape, PolicyValueNet, save_weights
from ox_zero_train.data import concatenate, load_datapoints
from ox_zero_train.selfplay import (
    Game,
    SelfPlaySettings,
    SelfPlayStats,
    play_game,
    self_play,
    self_play_stats,
    to_datapoints,
)

FAST = SelfPlaySettings(simulations=16, sampled_plies=4)
SHAPE = NetworkShape(n=4, blocks=1, channels=4, value_hidden=4)


def uniform(position):
    moves = legal_moves(position)
    return {move: 1 / len(moves) for move in moves}, 0.0


def replay(n: int, moves) -> list:
    """Every position of a game, from the empty board to the final one."""
    positions = [empty_position(n)]
    for move in moves:
        positions.append(play(positions[-1], move))
    return positions


def test_plays_a_legal_game_to_the_end() -> None:
    game = play_game(empty_position(4), uniform, FAST, seed=1)
    final = replay(4, game.moves)[-1]
    assert final.result is game.result is not Result.ONGOING
    assert len(game.policies) == len(game.moves)


def test_same_seed_gives_the_same_game() -> None:
    assert play_game(empty_position(4), uniform, FAST, seed=5) == play_game(
        empty_position(4), uniform, FAST, seed=5
    )


def test_sampled_openings_vary_with_the_seed() -> None:
    openings = {play_game(empty_position(5), uniform, FAST, seed=s).moves[:4] for s in range(6)}
    assert len(openings) > 1


def test_without_sampling_or_noise_the_seed_changes_nothing() -> None:
    settings = SelfPlaySettings(simulations=16, sampled_plies=0, noise_epsilon=0)
    games = {play_game(empty_position(4), uniform, settings, seed=s) for s in range(4)}
    assert len(games) == 1


def test_after_the_sampled_plies_the_most_visited_move_is_played() -> None:
    # With no noise, a search from each later position is reproducible, so the played move must
    # be the search's best move there.
    from ox_zero.ai.alphazero.search import AlphaZeroEngine

    settings = SelfPlaySettings(simulations=16, sampled_plies=2, noise_epsilon=0)
    game = play_game(empty_position(4), uniform, settings, seed=3)
    positions = replay(4, game.moves)
    for i in range(2, len(game.moves)):
        search = AlphaZeroEngine(uniform).start(positions[i], 0)
        for _ in range(16):
            search.step()
        assert game.moves[i] == search.snapshot().best


def test_policies_are_the_roots_visit_shares_over_all_cells() -> None:
    game = play_game(empty_position(4), uniform, FAST, seed=2)
    for position, policy in zip(replay(4, game.moves), game.policies, strict=False):
        assert len(policy) == 16
        assert sum(policy) == pytest.approx(1)
        legal = set(legal_moves(position))
        assert all(p == 0 for cell, p in enumerate(policy) if cell not in legal)
        # 16 simulations, one of which expands the root: shares are multiples of 1/15.
        assert all(p * 15 == pytest.approx(round(p * 15)) for p in policy)


def test_starts_from_a_given_position() -> None:
    start = parse_position("XO__/____/____/____")  # X to move, wins at 2
    settings = SelfPlaySettings(simulations=64, sampled_plies=0)
    game = play_game(start, uniform, settings, seed=0)
    assert game.moves[0] == 2
    assert game.result is Result.X_WINS


def test_datapoints_hold_each_position_from_its_movers_side() -> None:
    game = play_game(empty_position(4), uniform, FAST, seed=4)
    datapoints = to_datapoints(empty_position(4), game)
    positions = replay(4, game.moves)[:-1]
    assert datapoints.boards.shape == (len(positions), 16)
    assert datapoints.policies.shape == (len(positions), 16)
    assert datapoints.values.shape == (len(positions),)
    for i, position in enumerate(positions):
        assert tuple(datapoints.boards[i].tolist()) == relative_board(position)
        assert datapoints.policies[i].tolist() == pytest.approx(game.policies[i])
        mover = to_move(position)
        assert datapoints.values[i] == SCORE_FOR_X[game.result] * (1 if mover is Mark.X else -1)


def test_a_drawn_game_has_value_zero_everywhere() -> None:
    moves = (0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)  # rows 0–1 X, rows 2–3 O
    final = replay(4, moves)[-1]
    assert final.result is Result.DRAW
    game = Game(moves=moves, policies=tuple((1 / 16,) * 16 for _ in moves), result=Result.DRAW)
    assert to_datapoints(empty_position(4), game).values.tolist() == [0] * 16


def test_self_play_writes_datapoints_reproducibly_whatever_the_workers(tmp_path) -> None:
    torch.manual_seed(0)
    weights = tmp_path / "w.safetensors"
    save_weights(PolicyValueNet(SHAPE).eval(), weights)
    one = tmp_path / "one.npz"
    two = tmp_path / "two.npz"
    self_play(weights, SHAPE, games=3, seed=9, out=one, settings=FAST, workers=1)
    self_play(weights, SHAPE, games=3, seed=9, out=two, settings=FAST, workers=2)
    a, b = load_datapoints(one), load_datapoints(two)
    assert len(a.values) >= 3 * 3  # a 4×4 game lasts at least 3 plies
    assert (a.boards == b.boards).all()
    assert (a.policies == b.policies).all()
    assert (a.values == b.values).all()


def test_self_play_refuses_unreadable_weights_without_hanging(tmp_path) -> None:
    from ox_zero.ai.alphazero.network import WeightsError

    with pytest.raises(WeightsError):
        self_play(tmp_path / "missing.safetensors", SHAPE, 1, 0, tmp_path / "x.npz", FAST, 1)


@pytest.mark.parametrize("games", [0, -1])
def test_self_play_refuses_no_games(tmp_path, games: int) -> None:
    with pytest.raises(ValueError):
        self_play(tmp_path / "w.safetensors", SHAPE, games, 0, tmp_path / "x.npz", FAST, 1)


@pytest.mark.parametrize(
    "fields",
    [{"simulations": 1}, {"simulations": 0}, {"sampled_plies": -1}, {"noise_total": 0}],
)
def test_settings_refuse_values_out_of_range(fields) -> None:
    with pytest.raises(ValueError):
        SelfPlaySettings(**fields)


def test_play_game_refuses_a_finished_position() -> None:
    with pytest.raises(ValueError):
        play_game(parse_position("XOX/___/___"), uniform, FAST, 0)


def test_datapoints_keep_the_exact_file_name(tmp_path) -> None:
    from ox_zero_train.data import save_datapoints

    game = play_game(empty_position(4), uniform, FAST, seed=1)
    path = tmp_path / "datapoints"
    save_datapoints(to_datapoints(empty_position(4), game), path)
    assert path.exists()
    assert len(load_datapoints(path).values) == len(game.moves)


def test_settings_defaults() -> None:
    settings = SelfPlaySettings()
    assert (settings.simulations, settings.sampled_plies) == (200, 4)
    assert (settings.noise_total, settings.noise_epsilon) == (10.0, 0.25)


def test_self_play_stats_count_results_and_plies() -> None:
    start = empty_position(4)
    # X wins in 3 plies (X O X in row 0), and O wins in 4 (O X O in row 1).
    x_win = Game((0, 1, 2), ((0.0,) * 16,) * 3, Result.X_WINS)
    o_win = Game((5, 4, 15, 6), ((0.0,) * 16,) * 4, Result.O_WINS)
    data = concatenate([to_datapoints(start, x_win), to_datapoints(start, o_win)])
    stats = self_play_stats(data)
    assert stats == SelfPlayStats(x_wins=1, o_wins=1, draws=0, mean_plies=3.5)
