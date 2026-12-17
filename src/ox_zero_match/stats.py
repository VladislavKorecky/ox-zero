"""Match statistics from engine A's point of view (1 win, ½ draw, 0 loss), counting each
colour-swapped pair of games as one sample (the pentanomial model), as described in
docs/design/match-runner.md#statistics.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

# Two-sided 95% quantile of the standard normal distribution.
Z_95 = 1.959964


@dataclass(frozen=True)
class Summary:
    """How engine A did against engine B.

    pentanomial counts the pairs in which A scored 0, ½, 1, 1½ and 2 points. score is A's mean
    score per game, elo the rating difference it implies (A minus B, infinite after a clean
    sweep) and elo_interval its 95% confidence interval. They are None when there are too few
    pairs: score and elo need one, the interval two.
    """

    wins: int
    draws: int
    losses: int
    pentanomial: tuple[int, int, int, int, int]
    score: float | None
    elo: float | None
    elo_interval: tuple[float, float] | None


def summarise(games: Sequence[float]) -> Summary:
    """The statistics of a match from A's score in each finished game, in the order played.

    Games 2k and 2k + 1 share an opening and form pair k. A last game whose partner never
    finished counts in the wins, draws and losses but not in the pair statistics.
    """
    pairs = list(zip(games[0::2], games[1::2], strict=False))
    points = [sum(pair) for pair in pairs]
    pentanomial = tuple(points.count(total / 2) for total in range(5))
    score = elo = interval = None
    if pairs:
        pair_scores = [total / 2 for total in points]
        score = statistics.fmean(pair_scores)
        elo = elo_difference(score)
    if len(pairs) >= 2:
        margin = Z_95 * statistics.stdev(pair_scores) / math.sqrt(len(pairs))
        interval = (elo_difference(score - margin), elo_difference(score + margin))
    return Summary(
        wins=games.count(1),
        draws=games.count(0.5),
        losses=games.count(0),
        pentanomial=pentanomial,
        score=score,
        elo=elo,
        elo_interval=interval,
    )


def elo_difference(score: float) -> float:
    """The rating difference at which the stronger side expects this score per game.

    Scores at or beyond 0 and 1 map to minus and plus infinity.
    """
    if score <= 0:
        return -math.inf
    if score >= 1:
        return math.inf
    return -400 * math.log10(1 / score - 1)
