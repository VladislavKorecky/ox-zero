"""Pure Monte Carlo tree search (MCTS), as described in docs/design/architecture.md#mcts-engine.

Each simulation walks down the tree choosing moves by UCT, adds one new position to the tree,
plays random moves from it to the end of the game and credits the result to every position on
the way. Over many simulations, the most promising moves collect the most visits."""

import math
import random
from dataclasses import dataclass, field

from ox_zero.ai.engine import Engine, Search, Snapshot
from ox_zero.game import SCORE_FOR_X, Mark, Position, Result, legal_moves, play, to_move

# How strongly UCT favours rarely tried moves over ones that have scored well so far.
# TODO: the textbook UCB1 constant, untuned; tune it with the match runner.
EXPLORATION = math.sqrt(2)


class MctsEngine(Engine):
    """The Engine that answers with pure MCTS."""

    def start(self, position: Position, seed: int) -> MctsSearch:
        """Begin a search on an ongoing position; the seed decides every random choice."""
        return MctsSearch(position, seed)


@dataclass
class _Node:
    """A position in the search tree and the statistics gathered for it.

    untried holds the legal moves not yet added as children, in the order they will be. total
    sums the results of the simulations through this node from the perspective of `mover`, the
    player whose move led here, so a parent compares its children from its own mover's side.

    TODO: every node keeps its full position and untried list, so a long analysis fills memory
    fast; store only the move and replay positions down the path if memory becomes the limit.
    """

    position: Position
    mover: Mark
    untried: list[int]
    children: dict[int, _Node] = field(default_factory=dict)
    visits: int = 0
    total: float = 0.0


class MctsSearch(Search):
    """One search in progress: a tree rooted at the position, grown by one node per step."""

    def __init__(self, position: Position, seed: int) -> None:
        if position.result is not Result.ONGOING:
            raise ValueError("cannot search a finished game")
        self._rng = random.Random(seed)
        self._root = self._node(position, Mark(-to_move(position)))

    def step(self) -> None:
        """Run one simulation: select, expand, roll out and back the result up."""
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
        """The current answer, read from the visit counts and values at the root."""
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
        """A new, unvisited node whose untried moves are shuffled by the search's seed."""
        untried = list(legal_moves(position))
        self._rng.shuffle(untried)  # expand children in a seeded random order
        return _Node(position, mover, untried)

    def _rollout(self, position: Position) -> float:
        """Play uniformly random moves to the end of the game; the result's value for X."""
        # TODO: legal_moves and play each copy or scan all N² cells per ply; keep a mutable
        # board for the rollout if profiling shows it matters.
        while position.result is Result.ONGOING:
            position = play(position, self._rng.choice(legal_moves(position)))
        return SCORE_FOR_X[position.result]


def _uct(child: _Node, parent_visits: int) -> float:
    """The child's Upper Confidence bound applied to Trees (UCT) score: its mean value plus an
    exploration bonus that grows the less often it was tried. Picking the highest score balances
    exploiting moves that look good with exploring ones whose value is still uncertain."""
    return _mean(child) + EXPLORATION * math.sqrt(math.log(parent_visits) / child.visits)


def _mean(node: _Node) -> float:
    """The node's average simulation result, from its mover's perspective."""
    return node.total / node.visits


def _visits(node: _Node, move: int) -> int:
    """How many simulations played `move` from this node; 0 if it has no child for it yet."""
    child = node.children.get(move)
    return child.visits if child else 0


def _most_visited(node: _Node) -> int:
    """The most visited legal move, ties in flat-index order."""
    return min(legal_moves(node.position), key=lambda move: (-_visits(node, move), move))
