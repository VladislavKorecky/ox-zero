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


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_the_engine_answers_as_its_fingerprint(name: str) -> None:
    recorded = json.loads((FINGERPRINTS / f"{name}.json").read_text())
    assert recorded["engine"] == name
    answer = _writer().answer
    for case in recorded["cases"]:
        inputs = (case["position"], case["moves"], case["seed"], case["sims"])
        assert answer(ENGINES[name], *inputs) == case, f"{name} changed its answer to {inputs}"


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_engine_names_are_lowercase_letters_digits_and_hyphens(name: str) -> None:
    # The match runner splits REF:ENGINE at the last colon, so a name must have none.
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
