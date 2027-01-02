"""Fingerprint tests: every named engine still plays exactly as when it was named.

These are regression tests by design (docs/engines/README.md#fingerprints): the expected
answers are the engine's own, recorded by tests/fingerprints/write.py when it was named. A
failure means a change altered an engine's play: a bug, or a new engine that needs a new name.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from ox_zero.ai import ENGINES
from ox_zero.ai.engine import Engine, UnsupportedBoardError

FINGERPRINTS = Path(__file__).parents[1] / "fingerprints"


def _writer():
    """The fingerprint script, loaded as a module, for its way of answering a case."""
    spec = importlib.util.spec_from_file_location("write", FINGERPRINTS / "write.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_engine_has_a_fingerprint_and_every_fingerprint_an_engine() -> None:
    files = {path.stem for path in FINGERPRINTS.glob("*.json")}
    assert files == set(ENGINES)


def _same_play(answer: dict, recorded: dict) -> bool:
    """Whether an answer matches the recorded one: exactly, except for the evaluation."""
    if ("value" in answer) != ("value" in recorded):
        return False
    close = abs(answer.get("value", 0) - recorded.get("value", 0)) <= 1e-6
    return close and answer | {"value": None} == recorded | {"value": None}


def test_only_the_evaluation_may_differ_and_only_by_rounding() -> None:
    # docs/engines/README.md#fingerprints: processors round a network's arithmetic differently.
    case = {"best": "5,5", "value": 0.5, "line": ["5,5"], "visits": {"5,5": 9}}
    assert _same_play(case, case)
    assert _same_play(case | {"value": 0.5 + 1e-8}, case)
    assert not _same_play(case | {"value": 0.5 + 1e-5}, case)
    assert not _same_play(case | {"best": "5,6"}, case)
    assert not _same_play(case | {"visits": {"5,5": 8}}, case)
    refusal = {"sims": 1, "error": "unsupported_board"}
    assert _same_play(refusal, refusal)
    assert not _same_play(case, refusal)
    assert not _same_play(refusal, case)


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_the_engine_answers_as_its_fingerprint(name: str) -> None:
    recorded = json.loads((FINGERPRINTS / f"{name}.json").read_text())
    assert recorded["engine"] == name
    answer = _writer().answer
    for case in recorded["cases"]:
        inputs = (case["position"], case["moves"], case["seed"], case["sims"])
        now = answer(ENGINES[name], *inputs)
        assert _same_play(now, case), f"{name} changed its answer to {inputs}: {now}"


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_engine_names_are_lowercase_letters_digits_and_hyphens(name: str) -> None:
    # The match runner splits REF:ENGINE at the last colon, so a name must have none.
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)


class _TwelveOnly(Engine):
    """An engine that, like a network engine, plays only 12×12 boards."""

    def start(self, position, seed):
        if position.n != 12:
            raise UnsupportedBoardError("12×12 only")
        return ENGINES["mcts-1"].start(position, seed)


def test_a_board_the_engine_refuses_is_recorded_as_its_refusal() -> None:
    # docs/engines/README.md#fingerprints: a case on a board the engine doesn't play records
    # the refusal in place of an answer, so the fingerprint also pins which boards it refuses.
    answer = _writer().answer
    assert answer(_TwelveOnly(), "XO_/___/___", [], 3, 300) == {
        "position": "XO_/___/___",
        "moves": [],
        "seed": 3,
        "sims": 300,
        "error": "unsupported_board",
    }
    assert "error" not in answer(_TwelveOnly(), None, ["5,5", "5,6"], 1, 10)
