"""Training step tests. Expected behaviour comes from #16: loss = policy cross-entropy against
the visit distribution + value mean squared error against the result, minimised with AdamW over
batches drawn from the window, each datapoint in a random symmetry."""

import math

import numpy as np
import pytest
import torch

from ox_zero.ai.alphazero.network import NetworkShape, PolicyValueNet
from ox_zero_train.data import Datapoints
from ox_zero_train.train import losses, steps_for, train

SHAPE = NetworkShape(n=3, blocks=1, channels=4, value_hidden=4)


def test_losses_follow_their_formulas() -> None:
    logits = torch.tensor([[0.0, math.log(3.0)], [math.log(2.0), 0.0]])
    targets = torch.tensor([[0.25, 0.75], [1.0, 0.0]])
    values = torch.tensor([0.5, -1.0])
    results = torch.tensor([1.0, -1.0])
    policy, value = losses(logits, values, targets, results)
    # Softmax of row 0 is (1/4, 3/4); of row 1, (2/3, 1/3).
    expected_policy = (-(0.25 * math.log(0.25) + 0.75 * math.log(0.75)) - math.log(2 / 3)) / 2
    assert policy.item() == pytest.approx(expected_policy)
    assert value.item() == pytest.approx(((0.5 - 1) ** 2 + 0) / 2)


@pytest.mark.parametrize(
    ("new", "reuse", "batch", "steps"), [(1000, 4, 256, 16), (256, 4, 256, 4), (1, 4, 256, 1)]
)
def test_steps_draw_each_new_datapoint_reuse_times_on_average(new, reuse, batch, steps) -> None:
    assert steps_for(new, reuse, batch) == steps  # ceil(new · reuse / batch)


def test_training_fits_a_fixed_target() -> None:
    torch.manual_seed(0)
    network = PolicyValueNet(SHAPE)
    board = np.array([[1, -1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int8)
    policy = np.zeros((1, 9), dtype=np.float32)
    policy[0, 4] = 1  # the centre is the same cell in every symmetry
    data = Datapoints(board, policy, np.array([1], dtype=np.int8))
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-2)
    first = train(network, optimizer, data, steps=1, batch=8, seed=0, device="cpu")
    last = train(network, optimizer, data, steps=200, batch=8, seed=1, device="cpu")
    assert last.policy < first.policy / 4
    assert last.value < first.value / 4


def test_training_is_reproducible_from_its_seed() -> None:
    data = Datapoints(
        np.array([[1, -1, 0, 0, 1, 0, 0, -1, 0]] * 4, dtype=np.int8),
        np.full((4, 9), 1 / 9, dtype=np.float32),
        np.array([1, -1, 0, 1], dtype=np.int8),
    )
    results = []
    for _ in range(2):
        torch.manual_seed(0)
        network = PolicyValueNet(SHAPE)
        optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)
        train(network, optimizer, data, steps=5, batch=4, seed=3, device="cpu")
        results.append([t.clone() for t in network.state_dict().values()])
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))
