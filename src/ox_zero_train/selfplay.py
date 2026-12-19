"""Self-play: the network plays itself, and every searched position becomes a datapoint (#15).

Each move is searched with Dirichlet noise at the root, so the search also tries moves the
network dismisses. The first plies are drawn in proportion to the root's visits, so games open
differently; after them the most visited move is played, so the result is an honest label for
the positions before it.
"""

import multiprocessing
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from oxox import (
    SCORE_FOR_X,
    Mark,
    Position,
    Result,
    empty_position,
    legal_moves,
    play,
    ply,
    to_move,
)

from ox_zero.ai.alphazero.encoding import relative_board
from ox_zero.ai.alphazero.network import NetworkShape, evaluator, load_weights
from ox_zero.ai.alphazero.search import AlphaZeroEngine, Evaluator, RootNoise
from ox_zero_train.data import Datapoints, concatenate, save_datapoints


@dataclass(frozen=True)
class SelfPlaySettings:
    """How self-play games are played.

    simulations: search budget per move. sampled_plies: plies (counted from the empty board)
    whose move is drawn in proportion to the root's visits. noise_total: the Dirichlet α is
    noise_total divided by the number of legal moves. noise_epsilon: the noise's share of the
    root's priors.
    """

    simulations: int = 200
    sampled_plies: int = 4
    noise_total: float = 10.0
    noise_epsilon: float = 0.25

    def __post_init__(self) -> None:
        # One simulation only expands the root, which leaves no visits to sample or learn from.
        if self.simulations < 2:
            raise ValueError(f"self-play needs at least 2 simulations, not {self.simulations}")
        if self.sampled_plies < 0:
            raise ValueError(f"sampled_plies can't be negative: {self.sampled_plies}")
        if not self.noise_total > 0:
            raise ValueError(f"noise_total must be positive, not {self.noise_total}")
        if not 0 <= self.noise_epsilon <= 1:
            raise ValueError(f"noise_epsilon must be in 0 … 1, not {self.noise_epsilon}")


@dataclass(frozen=True)
class Game:
    """A finished self-play game: its moves, the visit distribution over all cells searched
    before each move, and the result."""

    moves: tuple[int, ...]
    policies: tuple[tuple[float, ...], ...]
    result: Result


def play_game(start: Position, evaluate: Evaluator, settings: SelfPlaySettings, seed: int) -> Game:
    """Play one game from an ongoing position to its end. The seed decides every random
    choice: the search seeds, and so the noise, and the sampled moves. Raises ValueError for
    a finished position."""
    if start.result is not Result.ONGOING:
        raise ValueError("cannot play from a finished game")
    rng = random.Random(seed)
    cells = start.n * start.n
    position = start
    moves: list[int] = []
    policies: list[tuple[float, ...]] = []
    while position.result is Result.ONGOING:
        noise = None
        if settings.noise_epsilon > 0:
            alpha = settings.noise_total / len(legal_moves(position))
            noise = RootNoise(alpha=alpha, epsilon=settings.noise_epsilon)
        search = AlphaZeroEngine(evaluate, noise=noise).start(position, rng.getrandbits(64))
        for _ in range(settings.simulations):
            search.step()
        snapshot = search.snapshot()
        if ply(position) < settings.sampled_plies:
            candidates = sorted(snapshot.visits)
            weights = [snapshot.visits[move] for move in candidates]
            move = rng.choices(candidates, weights=weights)[0]
        else:
            move = snapshot.best
        policy = [0.0] * cells
        for cell, share in snapshot.probabilities.items():
            policy[cell] = share
        moves.append(move)
        policies.append(tuple(policy))
        position = play(position, move)
    return Game(tuple(moves), tuple(policies), position.result)


def to_datapoints(start: Position, game: Game) -> Datapoints:
    """One datapoint per position the game searched, in the order they were played."""
    boards, values = [], []
    position = start
    for move in game.moves:
        boards.append(relative_board(position))
        sign = 1 if to_move(position) is Mark.X else -1
        values.append(SCORE_FOR_X[game.result] * sign)
        position = play(position, move)
    cells = start.n * start.n
    return Datapoints(
        boards=np.array(boards, dtype=np.int8).reshape(len(boards), cells),
        policies=np.array(game.policies, dtype=np.float32).reshape(len(boards), cells),
        values=np.array(values, dtype=np.int8),
    )


@dataclass(frozen=True)
class SelfPlayStats:
    """How a batch of self-play games from the empty board ended, and their mean length."""

    x_wins: int
    o_wins: int
    draws: int
    mean_plies: float


def self_play_stats(datapoints: Datapoints) -> SelfPlayStats:
    """Summarise games played from the empty board, read from their datapoints: each game
    starts at an empty board, where X is to move, so that row's value is the result for X."""
    starts = np.flatnonzero(~datapoints.boards.any(axis=1))
    for_x = datapoints.values[starts]
    return SelfPlayStats(
        x_wins=int((for_x == 1).sum()),
        o_wins=int((for_x == -1).sum()),
        draws=int((for_x == 0).sum()),
        mean_plies=len(datapoints.values) / len(starts),
    )


def self_play(
    weights: Path,
    shape: NetworkShape,
    games: int,
    seed: int,
    out: Path,
    settings: SelfPlaySettings = SelfPlaySettings(),
    workers: int = 4,
) -> None:
    """Play games from the empty board with the network in `weights` and write their datapoints
    to `out`, in game order.

    Game i's seed is drawn from `seed` alone, so the datapoints don't depend on the number of
    worker processes. Each worker runs the network on one CPU thread. Raises ValueError for
    fewer than one game or worker, and WeightsError for weights that can't be loaded.
    """
    if games < 1 or workers < 1:
        raise ValueError(f"self-play needs a game and a worker, not {games} and {workers}")
    # A worker whose setup fails is replaced by the pool forever, so load once here first.
    load_weights(weights, shape)
    rng = random.Random(seed)
    seeds = [rng.getrandbits(64) for _ in range(games)]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, _start_worker, (weights, shape, settings)) as pool:
        played = pool.map(_play_one, seeds)
    start = empty_position(shape.n)
    save_datapoints(concatenate([to_datapoints(start, game) for game in played]), out)


# Each worker process's network evaluator and settings, set once by _start_worker.
_worker: tuple[Evaluator, SelfPlaySettings, int] | None = None


def _start_worker(weights: Path, shape: NetworkShape, settings: SelfPlaySettings) -> None:
    """Load the network once per worker process, limited to one CPU thread."""
    global _worker
    torch.set_num_threads(1)
    _worker = (evaluator(load_weights(weights, shape)), settings, shape.n)


def _play_one(seed: int) -> Game:
    """Play one game from the empty board in a worker process."""
    evaluate, settings, n = _worker
    return play_game(empty_position(n), evaluate, settings, seed)
