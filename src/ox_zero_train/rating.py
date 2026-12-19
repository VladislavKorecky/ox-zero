"""Elo ratings of a run's generations from all their evaluation games (docs/training.md).

A Bradley–Terry model: generation i beats generation j with probability
1 / (1 + 10^((R_j − R_i) / 400)), a draw counting as half a win each way. All ratings are fitted
together by maximum likelihood, with generation 0 fixed at 0. Each pairing also gets one
virtual draw, a weak prior that keeps a sweep finite: without it, a side that won every game
would be rated infinitely far ahead.
"""

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

# Two-sided 95% quantile of the standard normal distribution.
Z_95 = 1.959964
# Natural-log strength units to Elo points.
ELO_PER_UNIT = 400 / math.log(10)


@dataclass(frozen=True)
class Outcome:
    """One game: `player`'s score against `opponent` (1 win, 0.5 draw, 0 loss)."""

    player: int
    opponent: int
    score: float


@dataclass(frozen=True)
class Rating:
    """A generation's Elo, relative to generation 0, with its 95% interval."""

    elo: float
    low: float
    high: float


def fit(outcomes: Iterable[Outcome], iterations: int = 100) -> dict[int, Rating]:
    """The rating of every generation that played, by Newton's method on the likelihood.

    Generation 0 must have played: it anchors the scale. Intervals come from the curvature of
    the likelihood at its maximum (the inverse Fisher information).
    """
    points: dict[tuple[int, int], float] = defaultdict(float)  # (i, j), i < j: i's points
    games: dict[tuple[int, int], float] = defaultdict(float)
    for outcome in outcomes:
        i, j, score = outcome.player, outcome.opponent, outcome.score
        if i > j:
            i, j, score = j, i, 1 - score
        points[i, j] += score
        games[i, j] += 1
    for pair in games:  # the prior: one virtual draw per pairing
        points[pair] += 0.5
        games[pair] += 1
    players = sorted({p for pair in games for p in pair})
    if not players or players[0] != 0:
        raise ValueError("generation 0 must have played: it anchors the ratings")
    free = players[1:]  # generation 0 is fixed at 0
    index = {player: k for k, player in enumerate(free)}
    strength = np.zeros(len(free))

    def theta(player: int) -> float:
        """A player's strength in natural-log units; generation 0's is 0."""
        return strength[index[player]] if player in index else 0.0

    information = np.zeros((len(free), len(free)))
    for _ in range(iterations):
        gradient = np.zeros(len(free))
        information = np.zeros((len(free), len(free)))
        for (i, j), n in games.items():
            p = 1 / (1 + math.exp(theta(j) - theta(i)))  # i's expected score per game
            g = points[i, j] - n * p
            w = n * p * (1 - p)
            for a, sign in ((i, 1), (j, -1)):
                if a in index:
                    gradient[index[a]] += sign * g
                    information[index[a], index[a]] += w
            if i in index and j in index:
                information[index[i], index[j]] -= w
                information[index[j], index[i]] -= w
        step = np.linalg.solve(information, gradient)
        strength += step
        if np.max(np.abs(step)) < 1e-10:
            break
    covariance = np.linalg.inv(information)
    ratings = {0: Rating(0.0, 0.0, 0.0)}
    for player, k in index.items():
        elo = strength[k] * ELO_PER_UNIT
        margin = Z_95 * math.sqrt(covariance[k, k]) * ELO_PER_UNIT
        ratings[player] = Rating(elo, elo - margin, elo + margin)
    return ratings
