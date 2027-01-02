"""Recompute two observations of the origin run from its data.

Usage, from the repository's root, with the run's raw data unpacked in RUN:
    uv run python research/runs/origin/observations.py RUN

1. Split pairs: how often the same colour won both games of an evaluation pair, by how many
   generations apart the two networks are.
2. Missed wins: positions in the last generation's self-play where the side to move had a forced
   win made of immediate threats alone, and how often that side still lost the game.
"""

import json
import multiprocessing
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "experiments" / "0001-ring-1"))

from search import Search  # noqa: E402 (0001's folder has to be on the path first)

OPPONENT, MOVER = 1, 2
MAX_MOVES = 12  # the longest forced win looked for, in moves of the side to move
SAMPLED_PLIES = 4  # the first moves of a self-play game are drawn at random


def split_pairs(run: Path, first: int, last: int) -> dict[int, tuple[int, int]]:
    """For each distance between the networks: the split pairs and all pairs."""
    counts = defaultdict(lambda: [0, 0])
    for generation in range(first, last + 1):
        text = (run / "generations" / f"{generation:04d}" / "evaluation.jsonl").read_text()
        games = [json.loads(line) for line in text.splitlines()]
        for one, two in zip(games[::2], games[1::2], strict=True):
            pair = counts[generation - one["opponent"]]
            pair[0] += one["result"] == two["result"]
            pair[1] += 1
    return {distance: tuple(pair) for distance, pair in sorted(counts.items())}


def has_forced_win(board: np.ndarray) -> bool:
    """Whether the side to move (+1 on the board) wins by threatening to win on every move."""
    search = Search(12, range(144), 0)
    search.board = [MOVER if mark == 1 else OPPONENT if mark == -1 else 0 for mark in board]
    against, mine = set(), set()
    for cell, mark in enumerate(search.board):
        if mark:
            theirs, ours = search.new_wins(cell)
            against.update(theirs)
            mine.update(ours)
    return _wins(search, MAX_MOVES, against, mine)


def _wins(search: Search, moves: int, against: set[int], mine: set[int]) -> bool:
    """The same, given the cells where the opponent and the side to move could win at once."""
    if mine:
        return True
    if moves == 1 or len(against) > 1:
        return False
    board = search.board
    for cell in against or [c for c in range(144) if not board[c]]:
        board[cell] = MOVER
        theirs, ours = search.new_wins(cell)
        won = False
        if not theirs and ours:
            won = len(set(ours)) > 1
            if not won:
                board[ours[0]] = OPPONENT  # the only defence
                after = search.new_wins(ours[0])
                won = _wins(search, moves - 1, set(after[0]), set(after[1]))
                board[ours[0]] = 0
        board[cell] = 0
        if won:
            return True
    return False


def main(run: Path) -> None:
    """Print both observations."""
    for first, last in ((20, 49), (50, 79), (80, 110)):
        shares = split_pairs(run, first, last)
        print(
            f"split pairs, generations {first}-{last}:",
            ", ".join(f"{d} back {100 * s / n:.0f}% of {n}" for d, (s, n) in shares.items()),
        )
    data = np.load(run / "generations" / "0110" / "datapoints.npz")
    boards, values = data["boards"], data["values"]
    with multiprocessing.Pool() as pool:
        winning = np.array(pool.map(has_forced_win, boards, chunksize=200))
    late = winning & ((boards != 0).sum(axis=1) >= SAMPLED_PLIES)
    print(f"forced wins: {winning.sum()} of {len(boards)} positions")
    print(f"after ply {SAMPLED_PLIES}: {late.sum()}, and lost: {(values[late] == -1).sum()}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
