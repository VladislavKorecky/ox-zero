"""The named engines this build ships (docs/engines/README.md).

A name pins how its engine plays: the same position, seed and simulation count always give
the same answer, which the fingerprint tests check. A change to an engine's play is a new
name, never a change to an existing entry.
"""

from collections.abc import Mapping
from types import MappingProxyType

from ox_zero.ai.alphazero.shape import NetworkShape
from ox_zero.ai.engine import Engine
from ox_zero.ai.mcts_engine import MctsEngine
from ox_zero.ai.network_engine import NetworkEngine

ENGINES: Mapping[str, Engine] = MappingProxyType(
    {
        "mcts-1": MctsEngine(),
        # The first network engine: generation 110 of the training run origin.
        "origin": NetworkEngine(
            NetworkShape(n=12, blocks=4, channels=32, value_hidden=64),
            "86b48f7c3b9ac226c91b463bb4b5f4e3f93425ba8c0cef3d76b0a584c20d7a06",
        ),
    }
)
