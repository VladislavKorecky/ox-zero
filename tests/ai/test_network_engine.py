"""Network engine tests. Expected behaviour comes from #16 and docs/cli.md: a network engine
searches with AlphaZero over weights named by hash, fetched when it first starts, and refuses a
board of another size before fetching anything."""

import hashlib
import subprocess
import sys

import pytest
import torch
from oxox import empty_position, legal_moves

from ox_zero.ai.alphazero.network import NetworkShape, PolicyValueNet, save_weights
from ox_zero.ai.engine import UnsupportedBoardError
from ox_zero.ai.network_engine import NetworkEngine

SHAPE = NetworkShape(n=5, blocks=1, channels=4, value_hidden=4)


@pytest.fixture
def weights(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "w.safetensors"
    save_weights(PolicyValueNet(SHAPE).eval(), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path


def test_searches_with_the_fetched_weights(weights) -> None:
    digest, path = weights
    fetched = []

    def fetch(d):
        fetched.append(d)
        return path

    engine = NetworkEngine(SHAPE, digest, fetch=fetch)
    search = engine.start(empty_position(5), 0)
    for _ in range(10):
        search.step()
    assert search.snapshot().best in legal_moves(empty_position(5))
    engine.start(empty_position(5), 1)
    assert fetched == [digest]  # loaded once per process


def test_same_seed_same_answer(weights) -> None:
    digest, path = weights
    answers = []
    for _ in range(2):
        search = NetworkEngine(SHAPE, digest, fetch=lambda d: path).start(empty_position(5), 3)
        for _ in range(20):
            search.step()
        answers.append(search.snapshot())
    assert answers[0] == answers[1]


def test_refuses_another_board_size_before_fetching(weights) -> None:
    digest, _ = weights

    def fetch(d):
        raise AssertionError("fetched for a board it can't play")

    with pytest.raises(UnsupportedBoardError, match="5×5"):
        NetworkEngine(SHAPE, digest, fetch=fetch).start(empty_position(6), 0)


def test_importing_it_does_not_import_torch() -> None:
    code = "import sys, ox_zero.ai.network_engine; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
