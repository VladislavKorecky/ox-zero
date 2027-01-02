"""Let the tests import this experiment's scripts, which aren't an installed package."""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def runner():
    """This experiment's run.py, under a name of its own because other experiments have one too."""
    path = Path(__file__).parent / "run.py"
    spec = importlib.util.spec_from_file_location("run_building_block", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_building_block"] = module
    spec.loader.exec_module(module)
    return module
