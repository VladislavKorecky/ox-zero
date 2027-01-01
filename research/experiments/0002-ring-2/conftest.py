"""Let the tests import this experiment's runner, which isn't an installed package."""

import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture
def runner():
    """This experiment's run.py, under a name of its own because 0001 has a run.py too."""
    path = Path(__file__).parent / "run.py"
    spec = importlib.util.spec_from_file_location("run_ring_2", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_ring_2"] = module
    spec.loader.exec_module(module)
    return module
