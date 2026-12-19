"""AlphaZero's tree search, guided by an evaluator such as a policy-value network (#14).

Each simulation walks down the tree choosing moves by PUCT, evaluates the position it reaches,
expands it with the evaluator's priors and credits the value to every position on the way.
Unlike pure MCTS there are no random rollouts: the evaluator's value stands in for the rest of
the game, and a finished game takes its exact value from the rules.
"""

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from oxox import Mark, Position, Result, legal_moves, play, to_move

from ox_zero.ai.engine import Engine, Search, Snapshot

# An evaluator returns, for an ongoing position, priors over its legal moves summing to 1 and
# the position's value in −1 … +1 for the side to move.
Evaluator = Callable[[Position], tuple[Mapping[int, float], float]]

# How strongly PUCT favours moves with high priors and few visits over ones that scored well.
# TODO: AlphaZero's base constant, untuned; tune it with the match runner.
EXPLORATION = 1.25


@dataclass(frozen=True)
class RootNoise:
    """Dirichlet noise mixed into the root's priors, P' = (1 − epsilon)·P + epsilon·η with
    η ~ Dirichlet(alpha), so self-play tries moves the evaluator dismisses."""

    alpha: float
    epsilon: float

    def __post_init__(self) -> None:
        if not self.alpha > 0:
            raise ValueError(f"Dirichlet alpha must be positive, not {self.alpha}")
        if not 0 <= self.epsilon <= 1:
            raise ValueError(f"noise epsilon must be in 0 … 1, not {self.epsilon}")


class AlphaZeroEngine(Engine):
    """The Engine that answers with AlphaZero's search over an evaluator."""

    def __init__(
        self, evaluate: Evaluator, exploration: float = EXPLORATION, noise: RootNoise | None = None
    ) -> None:
        self._evaluate = evaluate
        self._exploration = exploration
        self._noise = noise

    def start(self, position: Position, seed: int) -> AlphaZeroSearch:
        """Begin a search on an ongoing position; the seed draws the root noise, if any."""
        return AlphaZeroSearch(position, seed, self._evaluate, self._exploration, self._noise)


@dataclass
class _Node:
    """A position in the search tree and the statistics gathered for it.

    prior is the evaluator's probability for the move that led here. total sums the values
    backed up through this node from the perspective of `mover`, the player whose move led here,
    so a parent compares its children from its own mover's side. children is filled with every
    legal move when the node is first evaluated, but a child's position is only built, from its
    parent's position and its move, when a simulation first reaches it: most children are never
    visited.

    TODO: every visited node keeps its full position, so a long analysis fills memory fast (#37);
    store only the move and replay positions down the path if memory becomes the limit.
    """

    position: Position | None
    mover: Mark
    prior: float
    move: int = -1  # the move that led here; -1 for the root
    children: dict[int, _Node] = field(default_factory=dict)
    visits: int = 0
    total: float = 0.0
    value: float = 0.0  # the evaluator's value for the side to move here, once expanded


class AlphaZeroSearch(Search):
    """One search in progress: a tree rooted at the position, grown by one node per step."""

    def __init__(
        self,
        position: Position,
        seed: int,
        evaluate: Evaluator,
        exploration: float,
        noise: RootNoise | None,
    ) -> None:
        if position.result is not Result.ONGOING:
            raise ValueError("cannot search a finished game")
        self._rng = random.Random(seed)
        self._evaluate = evaluate
        self._exploration = exploration
        self._noise = noise
        self._root = _Node(position, Mark(-to_move(position)), prior=1.0)

    def step(self) -> None:
        """Run one simulation: select by PUCT, evaluate and expand a leaf, back the value up."""
        node = self._root
        path = [node]
        while node.children:
            parent = node
            node = max(parent.children.values(), key=lambda child: self._puct(child, parent.visits))
            if node.position is None:
                node.position = play(parent.position, node.move)
            path.append(node)
        if node.position.result is Result.ONGOING:
            value = -self._expand(node)  # the leaf's value for the player who moved into it
        else:
            value = 0.0 if node.position.result is Result.DRAW else 1.0  # the last mover won
        for visited in reversed(path):
            visited.visits += 1
            visited.total += value
            value = -value

    def snapshot(self) -> Snapshot:
        """The current answer, read from the visit counts and values at the root."""
        root = self._root
        moves = legal_moves(root.position)
        visits = {move: _visits(root, move) for move in moves}
        searched = sum(visits.values())
        if searched:
            probabilities = {move: count / searched for move, count in visits.items()}
        elif root.children:  # only the root was evaluated: its priors are the best answer yet
            probabilities = {move: root.children[move].prior for move in moves}
        else:
            probabilities = {move: 1 / len(moves) for move in moves}
        best = _best(root)
        line = []
        node = root
        while node.children and any(child.visits for child in node.children.values()):
            move = _best(node)
            line.append(move)
            node = node.children[move]
        chosen = root.children.get(best)
        # Until a simulation goes below the root, the evaluator's view of the root is the answer.
        value = _mean(chosen) if chosen is not None and chosen.visits else root.value
        return Snapshot(
            best=best,
            value=value,
            probabilities=probabilities,
            visits=visits,
            line=tuple(line) or (best,),
            simulations=root.visits,
        )

    def _expand(self, node: _Node) -> float:
        """Evaluate an ongoing leaf, add a child for every legal move and return its value for
        the side to move. The root's priors get the noise, if the search has any."""
        priors, value = self._evaluate(node.position)
        if node is self._root and self._noise is not None:
            priors = self._noisy(priors)
        mover = to_move(node.position)
        for move in legal_moves(node.position):  # a move the evaluator left out gets prior 0
            node.children[move] = _Node(None, mover, priors.get(move, 0.0), move)
        node.value = value
        return value

    def _noisy(self, priors: Mapping[int, float]) -> dict[int, float]:
        """The priors mixed with Dirichlet noise drawn from the search's seed."""
        moves = legal_moves(self._root.position)
        gammas = [self._rng.gammavariate(self._noise.alpha, 1.0) for _ in moves]
        total = sum(gammas)
        if total == 0:  # every draw underflowed, which tiny alphas rarely allow: no noise
            return dict(priors)
        eps = self._noise.epsilon
        return {
            move: (1 - eps) * priors.get(move, 0.0) + eps * gamma / total
            for move, gamma in zip(moves, gammas, strict=True)
        }

    def _puct(self, child: _Node, parent_visits: int) -> float:
        """The child's PUCT score, Q + c·P·√N_parent / (1 + N_child): its mean value (0 while
        unvisited) plus a bonus that is large for moves the evaluator likes and that few
        simulations have tried. Picking the highest score balances the two."""
        q = _mean(child) if child.visits else 0.0
        return q + self._exploration * child.prior * math.sqrt(parent_visits) / (1 + child.visits)


def _mean(node: _Node) -> float:
    """The node's average backed-up value, from its mover's perspective."""
    return node.total / node.visits


def _visits(node: _Node, move: int) -> int:
    """How many simulations played `move` from this node; 0 if it isn't expanded yet."""
    child = node.children.get(move)
    return child.visits if child else 0


def _best(node: _Node) -> int:
    """The most visited legal move, ties broken by the higher prior, then flat-index order."""
    moves = legal_moves(node.position)
    if not node.children:
        return moves[0]
    return min(
        moves, key=lambda move: (-node.children[move].visits, -node.children[move].prior, move)
    )
