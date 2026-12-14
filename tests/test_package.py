import importlib

import pytest


@pytest.mark.parametrize("layer", ["game", "ai", "cli"])
def test_layer_is_importable(layer: str) -> None:
    importlib.import_module(f"ox_zero.{layer}")
