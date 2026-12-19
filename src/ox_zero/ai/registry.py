"""The named engines this build ships (docs/design/engines.md).

A name pins how its engine plays: the same position, seed and simulation count always give
the same answer, which the fingerprint tests check. A change to an engine's play is a new
name, never a change to an existing entry.
"""

from collections.abc import Mapping
from types import MappingProxyType

from ox_zero.ai.engine import Engine
from ox_zero.ai.mcts_engine import MctsEngine

ENGINES: Mapping[str, Engine] = MappingProxyType(
    {
        "mcts-1": MctsEngine(),
    }
)
