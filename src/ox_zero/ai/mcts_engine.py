"""Pure Monte Carlo tree search: UCT selection, one expansion and a uniformly random rollout per
simulation, as described in docs/design/architecture.md#mcts-engine."""

import math
import random
from dataclasses import dataclass, field

from ox_zero.ai.engine import Snapshot
from ox_zero.game import SCORE_FOR_X, Mark, Position, Result, legal_moves, play, to_move

# TODO: the textbook UCB1 constant, untuned; tune it with the match runner.
EXPLORATION = math.sqrt(2)


class MctsEngine:
    def start(self, position: Position, seed: int) -> MctsSearch:
        return MctsSearch(position, seed)


@dataclass
class _Node:
    """A position in the tree. total sums simulation values from the perspective of `mover`,
    the player whose move led here, so a parent picks among children by their own totals.

    TODO: every node keeps its full position and untried list, so a long analysis fills memory
    fast; store only the move and replay positions down the path if memory becomes the limit.
    """

    position: Position
    mover: Mark
    untried: list[int]
    children: dict[int, _Node] = field(default_factory=dict)
    visits: int = 0
    total: float = 0.0


class MctsSearch:
    def __init__(self, position: Position, seed: int) -> None:
        if position.result is not Result.ONGOING:
            raise ValueError("cannot search a finished game")
        self._rng = random.Random(seed)
        self._root = self._node(position, Mark(-to_move(position)))

    def step(self) -> None:
        node = self._root
        path = [node]
        while not node.untried and node.children:
            parent = node
            node = max(parent.children.values(), key=lambda child: _uct(child, parent.visits))
            path.append(node)
        if node.untried:
            move = node.untried.pop()
            child = self._node(play(node.position, move), to_move(node.position))
            node.children[move] = child
            node = child
            path.append(node)
        value = self._rollout(node.position) * node.mover
        for visited in reversed(path):
            visited.visits += 1
            visited.total += value
            value = -value

    def snapshot(self) -> Snapshot:
        root = self._root
        moves = legal_moves(root.position)
        visits = {move: _visits(root, move) for move in moves}
        best = _most_visited(root)
        line = []
        node = root
        while node.children:
            move = _most_visited(node)
            line.append(move)
            node = node.children[move]
        simulations = root.visits
        return Snapshot(
            best=best,
            value=_mean(root.children[best]) if best in root.children else 0.0,
            probabilities={
                move: count / simulations if simulations else 1 / len(moves)
                for move, count in visits.items()
            },
            visits=visits,
            line=tuple(line) or (best,),
            simulations=simulations,
        )

    def _node(self, position: Position, mover: Mark) -> _Node:
        untried = list(legal_moves(position))
        self._rng.shuffle(untried)  # expand children in a seeded random order
        return _Node(position, mover, untried)

    def _rollout(self, position: Position) -> float:
        """Play uniformly random moves to the end; the result's value for X."""
        # TODO: legal_moves and play each copy or scan all N² cells per ply; keep a mutable
        # board for the rollout if profiling shows it matters.
        while position.result is Result.ONGOING:
            position = play(position, self._rng.choice(legal_moves(position)))
        return SCORE_FOR_X[position.result]


def _uct(child: _Node, parent_visits: int) -> float:
    return _mean(child) + EXPLORATION * math.sqrt(math.log(parent_visits) / child.visits)


def _mean(node: _Node) -> float:
    return node.total / node.visits


def _visits(node: _Node, move: int) -> int:
    child = node.children.get(move)
    return child.visits if child else 0


def _most_visited(node: _Node) -> int:
    """The most visited legal move, ties in flat-index order."""
    return min(legal_moves(node.position), key=lambda move: (-_visits(node, move), move))
