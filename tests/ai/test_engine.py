"""Engine interface tests. Expected behaviour comes from docs/design/architecture.md#ai-interface:
engines implement the interface explicitly, and one that leaves out a method is refused."""

import pytest
from random_engine import RandomEngine, RandomSearch

from ox_zero.ai import Engine, MctsEngine, Search
from ox_zero.ai.mcts_engine import MctsSearch


@pytest.mark.parametrize(
    ("implementation", "interface"),
    [(MctsEngine, Engine), (MctsSearch, Search), (RandomEngine, Engine), (RandomSearch, Search)],
)
def test_engines_implement_the_interface_explicitly(implementation, interface) -> None:
    assert interface in implementation.__mro__


def test_a_search_without_a_snapshot_is_refused() -> None:
    class Incomplete(Search):
        def step(self) -> None:
            pass

    with pytest.raises(TypeError):
        Incomplete()


def test_an_engine_without_start_is_refused() -> None:
    class Incomplete(Engine):
        pass

    with pytest.raises(TypeError):
        Incomplete()
