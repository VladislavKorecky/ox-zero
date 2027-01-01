"""Let the tests import the experiment's scripts, which aren't an installed package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
