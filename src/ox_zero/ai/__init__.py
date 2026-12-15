"""AI layer: chooses moves.

One interface with interchangeable implementations behind it. Uses only the game layer.
"""

from ox_zero.ai.engine import Engine, Search, Snapshot
from ox_zero.ai.random_engine import RandomEngine

__all__ = ["Engine", "RandomEngine", "Search", "Snapshot"]
