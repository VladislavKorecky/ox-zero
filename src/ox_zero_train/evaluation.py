"""Evaluating a new generation against its predecessors (docs/training.md#evaluation).

Generation k plays k−1, k−2, k−4 and k−8, those that exist, so its rating rests on several
earlier generations rather than on its parent alone, whose particular habits it may have learnt
to exploit. Each opening is played twice, once with each colour, so an opening's bias towards X
cancels out. Searches use no noise, so a game is decided by its opening and the two networks.
"""

import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import torch
from oxox import Result, empty_position, play

from ox_zero.ai.alphazero.network import NetworkShape, evaluator, load_weights
from ox_zero.ai.alphazero.search import AlphaZeroEngine, Evaluator
from ox_zero_match.openings import Opening, draw_openings

# How far back the opponents of a new generation are.
OFFSETS = (1, 2, 4, 8)


@dataclass(frozen=True)
class EvaluationGame:
    """A finished evaluation game: its moves (the opening first), result, whether the new
    network played X, and its score (1 win, 0.5 draw, 0 loss)."""

    moves: tuple[int, ...]
    result: Result
    new_is_x: bool

    @property
    def score(self) -> float:
        """The new network's score."""
        if self.result is Result.DRAW:
            return 0.5
        return 1.0 if (self.result is Result.X_WINS) == self.new_is_x else 0.0


def opponents(k: int) -> list[int]:
    """The generations that generation k plays, nearest first."""
    return [k - offset for offset in OFFSETS if k - offset >= 0]


def split_pairs(pairs: int, count: int) -> list[int]:
    """`pairs` opening pairs split as evenly as possible among `count` opponents, the nearer
    ones taking the remainder."""
    return [pairs // count + (1 if i < pairs % count else 0) for i in range(count)]


def play_pair(
    new: Evaluator, old: Evaluator, opening: Opening, n: int, simulations: int
) -> tuple[EvaluationGame, EvaluationGame]:
    """Play the opening twice: first with the new network as X, then as O."""
    return (
        _play(new, old, opening, n, simulations, new_is_x=True),
        _play(old, new, opening, n, simulations, new_is_x=False),
    )


def evaluate(
    new: Path,
    previous: dict[int, Path],
    shape: NetworkShape,
    pairs: int,
    simulations: int,
    seed: int,
    workers: int,
) -> dict[int, list[EvaluationGame]]:
    """Play the new network's weights against each earlier generation's, with `pairs` opening
    pairs split among them, and return each opponent's games in order. The seed draws the
    openings; nothing else is random."""
    tasks = []
    shares = split_pairs(pairs, len(previous))
    openings = iter(draw_openings(shape.n, sum(shares), seed))
    for (generation, path), share in zip(previous.items(), shares, strict=True):
        tasks += [(generation, new, path, next(openings)) for _ in range(share)]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, _start_worker, (shape, simulations)) as pool:
        played = pool.map(_play_task, tasks)
    games: dict[int, list[EvaluationGame]] = {generation: [] for generation in previous}
    for (generation, *_), pair in zip(tasks, played, strict=True):
        games[generation] += pair
    return games


def _play(
    x: Evaluator, o: Evaluator, opening: Opening, n: int, simulations: int, new_is_x: bool
) -> EvaluationGame:
    """One game from the opening, each side playing its search's best move."""
    engines = {True: AlphaZeroEngine(x), False: AlphaZeroEngine(o)}
    position = empty_position(n)
    moves = list(opening)
    for move in opening:
        position = play(position, move)
    while position.result is Result.ONGOING:
        x_to_move = len(moves) % 2 == 0
        search = engines[x_to_move].start(position, 0)  # without noise the seed is unused
        for _ in range(simulations):
            search.step()
        move = search.snapshot().best
        moves.append(move)
        position = play(position, move)
    return EvaluationGame(tuple(moves), position.result, new_is_x)


# Each worker process's network shape, simulation count and loaded evaluators by weights path.
_worker: tuple[NetworkShape, int, dict[Path, Evaluator]] | None = None


def _start_worker(shape: NetworkShape, simulations: int) -> None:
    """Prepare a worker process: one CPU thread, no networks loaded yet."""
    global _worker
    torch.set_num_threads(1)
    _worker = (shape, simulations, {})


def _play_task(task: tuple[int, Path, Path, Opening]) -> tuple[EvaluationGame, EvaluationGame]:
    """Play one opening pair in a worker, loading each network the first time it's needed."""
    shape, simulations, loaded = _worker
    _, new, old, opening = task
    for path in (new, old):
        if path not in loaded:
            loaded[path] = evaluator(load_weights(path, shape))
    return play_pair(loaded[new], loaded[old], opening, shape.n, simulations)
