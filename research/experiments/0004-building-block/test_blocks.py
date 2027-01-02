"""Tests of the network variants against origin's network and the plan's definitions."""

import itertools

import pytest
import torch
from blocks import ACTIVATIONS, ORIGIN, Block, VariantNet
from torch.nn import functional

from ox_zero.ai.alphazero.network import PolicyValueNet
from ox_zero.ai.alphazero.shape import NetworkShape

SHAPE = NetworkShape(n=12, blocks=4, channels=8, value_hidden=16)


def test_origins_block_is_the_engines_network():
    torch.manual_seed(0)
    ours = VariantNet(SHAPE, ORIGIN)
    torch.manual_seed(0)
    theirs = PolicyValueNet(SHAPE)
    planes = torch.randn(5, 3, 12, 12)
    for a, b in zip(ours(planes), theirs(planes), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "block",
    [Block(*parts) for parts in itertools.product(ACTIVATIONS, (False, True), (False, True))],
)
def test_every_variant_trains_all_its_weights(block):
    network = VariantNet(SHAPE, block)
    logits, values = network(torch.randn(5, 3, 12, 12))
    assert logits.shape == (5, 144) and values.shape == (5,)
    (logits.square().sum() + values.sum()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in network.parameters())


def test_the_activation_is_used_in_the_whole_network():
    for name, kind in ACTIVATIONS.items():
        modules = list(VariantNet(SHAPE, Block(name, False, False)).modules())
        used = {type(m) for m in modules if type(m) in ACTIVATIONS.values()}
        assert used == {kind}


def test_order_after_follows_the_plan():
    residual = VariantNet(SHAPE, Block("swish", False, False)).eval().tower[0]
    x = torch.randn(2, 8, 12, 12)
    y = functional.silu(residual.norm1(residual.conv1(x)))
    expected = functional.silu(x + residual.norm2(residual.conv2(y)))
    assert torch.allclose(residual(x), expected)


def test_order_before_follows_the_plan():
    network = VariantNet(SHAPE, Block("relu", True, False)).eval()
    residual = network.tower[0]
    x = torch.randn(2, 8, 12, 12)
    y = residual.conv1(torch.relu(residual.norm1(x)))
    expected = x + residual.conv2(torch.relu(residual.norm2(y)))
    assert torch.allclose(residual(x), expected)
    # The first convolution has no norm or activation, and the last block is followed by both.
    assert [type(m).__name__ for m in network.stem] == ["Conv2d"]
    assert [type(m).__name__ for m in network.after] == ["BatchNorm2d", "ReLU"]


@pytest.mark.parametrize("before", [False, True])
def test_pooling_adds_to_the_first_convolutions_output_in_every_second_block(before):
    network = VariantNet(SHAPE, Block("relu", before, True)).eval()
    assert [b.pool is not None for b in network.tower] == [False, True, False, True]
    residual = network.tower[1]
    x = torch.randn(2, 8, 12, 12)
    first = residual.conv1(torch.relu(residual.norm1(x)) if before else x)
    pooled = torch.cat([first.mean(dim=(2, 3)), first.amax(dim=(2, 3))], dim=1)
    first = first + residual.pool.linear(pooled)[:, :, None, None]
    if before:
        expected = x + residual.conv2(torch.relu(residual.norm2(first)))
    else:
        y = residual.norm2(residual.conv2(torch.relu(residual.norm1(first))))
        expected = torch.relu(x + y)
    assert torch.allclose(residual(x), expected)
