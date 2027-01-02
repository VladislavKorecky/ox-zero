"""Tests of the experiment's measurements and decision rules, with values from its README."""

import copy

import numpy as np
import pytest
import torch

from ox_zero.ai.alphazero.network import PolicyValueNet
from ox_zero.ai.alphazero.shape import NetworkShape
from ox_zero_train.data import Datapoints
from ox_zero_train.train import train


def test_speed_counts_only_chunks_inside_the_window(runner):
    # Chunks are (seconds at the end, steps): 10 steps/s for 2 s, then 5 steps/s for 2 s.
    chunks = [(1.0, 10), (2.0, 10), (3.0, 5), (4.0, 5)]
    assert runner.speed(chunks) == pytest.approx(7.5)
    assert runner.speed(chunks, start=2.0) == pytest.approx(5)
    assert runner.speed(chunks, end=2.0) == pytest.approx(10)


def test_speed_leaves_out_a_chunk_that_crosses_the_start(runner):
    assert runner.speed([(2.0, 20), (3.0, 5)], start=1.0) == pytest.approx(5)


def test_long_runs_take_the_best_of_each_kind_and_those_within_30_percent(runner):
    speeds = {("cpu", 1): 10.0, ("mps", 1): 20.0, ("cpu", 4): 40.0, ("mps", 4): 28.0}
    assert runner.long_setups(speeds) == [("mps", 1), ("cpu", 4), ("mps", 4)]


@pytest.mark.parametrize(
    ("gpu", "expected"),
    [
        ([1.01, 1.01, 1.01], "equal"),  # higher at every seed, but by less than 2%
        ([1.03, 1.03, 1.03], "worse"),  # higher at every seed and by more than 2%
        ([1.10, 1.03, 0.99], "unclear"),  # more than 2% on average, but not at every seed
        ([0.90, 0.90, 0.90], "equal"),  # a lower loss is not a failure
    ],
)
def test_learning_verdict_with_three_seeds(runner, gpu, expected):
    assert runner.verdict([1.0, 1.0, 1.0], gpu) == expected


def test_learning_verdict_with_six_seeds_goes_by_the_average(runner):
    assert runner.verdict([1.0] * 6, [1.10, 1.10, 1.10, 1.0, 0.99, 1.0]) == "worse"
    assert runner.verdict([1.0] * 6, [1.05, 1.05, 0.99, 0.99, 1.0, 1.0]) == "equal"


def test_network_only_step_does_what_the_trainer_does(runner):
    # An empty board with a uniform policy looks the same in every symmetry, so whatever the
    # trainer draws, its batch is the prepared one.
    n = 12
    data = Datapoints(
        np.zeros((1, n * n), np.int8),
        np.full((1, n * n), 1 / (n * n), np.float32),
        np.ones(1, np.int8),
    )
    torch.manual_seed(0)
    ours = PolicyValueNet(NetworkShape(n=n, blocks=1, channels=4, value_hidden=8)).train()
    theirs = copy.deepcopy(ours)
    batch = runner.prepared_batch(data, n)
    runner.network_steps(ours, runner.optimizer_for(ours), batch, 2, "cpu")
    train(theirs, runner.optimizer_for(theirs), data, 2, runner.BATCH, 0, "cpu")
    for a, b in zip(ours.state_dict().values(), theirs.state_dict().values(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_a_missing_temperature_is_logged_as_missing(runner):
    reading = {"temp": {"cpu_temp_avg": 80.04, "gpu_temp_avg": None}}
    assert runner.temperature(reading, "cpu_temp_avg") == 80.0
    assert runner.temperature(reading, "gpu_temp_avg") is None
