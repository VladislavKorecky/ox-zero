"""AI layer: chooses moves.

One interface with interchangeable implementations behind it, and the registry of named
engines this build ships. Uses only the rules, from oxox-lib.
"""

from ox_zero.ai.engine import Engine, Search, Snapshot
from ox_zero.ai.mcts_engine import MctsEngine
from ox_zero.ai.registry import ENGINES

__all__ = ["ENGINES", "Engine", "MctsEngine", "Search", "Snapshot"]
