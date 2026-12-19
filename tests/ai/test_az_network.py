"""AlphaZero network tests. Expected behaviour comes from #14: a ResNet with a policy head of N²
logits and a tanh value head, its architecture given by a NetworkShape, and safetensors weights
that refuse to load into a different architecture."""

import pytest
import torch
from oxox import empty_position, legal_moves, parse_position, play

from ox_zero.ai.alphazero.encoding import encode, relative_board
from ox_zero.ai.alphazero.network import (
    NetworkShape,
    PolicyValueNet,
    WeightsError,
    evaluator,
    load_weights,
    save_weights,
)

SHAPE = NetworkShape(n=5, blocks=2, channels=8, value_hidden=16)


def net(shape: NetworkShape = SHAPE, seed: int = 0) -> PolicyValueNet:
    torch.manual_seed(seed)
    return PolicyValueNet(shape).eval()


def test_outputs_one_logit_per_cell_and_a_value_in_range() -> None:
    planes = encode([relative_board(empty_position(5))] * 3, 5)
    with torch.no_grad():
        logits, value = net()(planes)
    assert logits.shape == (3, 25)
    assert value.shape == (3,)
    assert torch.all(value.abs() < 1)


@pytest.mark.parametrize("n", [3, 4, 12])
def test_works_for_any_board_size(n: int) -> None:
    shape = NetworkShape(n=n, blocks=1, channels=4, value_hidden=4)
    with torch.no_grad():
        logits, _ = net(shape)(encode([relative_board(empty_position(n))], n))
    assert logits.shape == (1, n * n)


def test_weights_round_trip(tmp_path) -> None:
    original = net(seed=1)
    path = tmp_path / "w.safetensors"
    save_weights(original, path)
    loaded = load_weights(path, SHAPE)
    planes = encode([relative_board(empty_position(5))], 5)
    with torch.no_grad():
        assert torch.equal(original(planes)[0], loaded(planes)[0])
        assert torch.equal(original(planes)[1], loaded(planes)[1])


@pytest.mark.parametrize(
    "other",
    [
        NetworkShape(n=6, blocks=2, channels=8, value_hidden=16),
        NetworkShape(n=5, blocks=3, channels=8, value_hidden=16),
        NetworkShape(n=5, blocks=2, channels=16, value_hidden=16),
        NetworkShape(n=5, blocks=2, channels=8, value_hidden=8),
    ],
)
def test_weights_refuse_another_shape(tmp_path, other: NetworkShape) -> None:
    path = tmp_path / "w.safetensors"
    save_weights(net(), path)
    with pytest.raises(WeightsError):
        load_weights(path, other)


def test_weights_refuse_a_file_that_is_not_safetensors(tmp_path) -> None:
    path = tmp_path / "w.safetensors"
    path.write_bytes(b"not weights")
    with pytest.raises(WeightsError):
        load_weights(path, SHAPE)


def test_weights_refuse_a_missing_file(tmp_path) -> None:
    with pytest.raises(WeightsError):
        load_weights(tmp_path / "missing.safetensors", SHAPE)


def test_evaluator_gives_a_distribution_over_legal_moves() -> None:
    position = play(play(empty_position(5), 0), 1)
    priors, value = evaluator(net())(position)
    assert set(priors) == set(legal_moves(position))
    assert sum(priors.values()) == pytest.approx(1)
    assert all(p > 0 for p in priors.values())
    assert -1 < value < 1


def test_evaluator_matches_the_network_on_the_movers_view() -> None:
    position = parse_position("X____/O____/_____/_____/_____")  # X to move
    network = net(seed=2)
    priors, value = evaluator(network)(position)
    with torch.no_grad():
        logits, expected_value = network(encode([relative_board(position)], 5))
    legal = legal_moves(position)
    expected = torch.softmax(logits[0, list(legal)], dim=0)
    assert [priors[m] for m in legal] == pytest.approx(expected.tolist())
    assert value == pytest.approx(expected_value.item())


def test_evaluator_refuses_a_network_in_training_mode() -> None:
    network = PolicyValueNet(SHAPE).train()
    before = {name: t.clone() for name, t in network.state_dict().items()}
    with pytest.raises(ValueError):
        evaluator(network)(empty_position(5))
    assert network.training
    after = network.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)


def test_evaluator_refuses_a_position_of_another_size() -> None:
    with pytest.raises(ValueError):
        evaluator(net())(empty_position(4))
