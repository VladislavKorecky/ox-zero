"""Training steps: fitting the network to self-play datapoints (docs/training.md#training).

Each step draws a batch from the datapoints at random, shows each in a random symmetry and
minimises policy cross-entropy against the visit distribution plus value mean squared error
against the result. Weight decay in AdamW regularises.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from ox_zero.ai.alphazero.encoding import encode
from ox_zero.ai.alphazero.network import PolicyValueNet
from ox_zero_train.data import Datapoints
from ox_zero_train.symmetry import SYMMETRIES, transform


@dataclass(frozen=True)
class Losses:
    """Mean losses over the steps of one training call."""

    policy: float
    value: float


def losses(
    logits: torch.Tensor, values: torch.Tensor, targets: torch.Tensor, results: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The batch's mean policy loss (cross-entropy of the logits' softmax against the target
    distributions) and mean value loss (squared error against the results)."""
    policy = -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
    value = ((values - results) ** 2).mean()
    return policy, value


def steps_for(new: int, reuse: float, batch: int) -> int:
    """Training steps that draw each of `new` datapoints `reuse` times on average."""
    return max(1, math.ceil(new * reuse / batch))


def train(
    network: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    data: Datapoints,
    steps: int,
    batch: int,
    seed: int,
    device: str,
) -> Losses:
    """Run training steps on batches drawn uniformly from `data`, with replacement. The seed
    decides the draws and the symmetries. The network trains on `device` and is left in
    training mode."""
    rng = np.random.default_rng(seed)
    n = network.shape.n
    network.to(device).train()
    total_policy = total_value = 0.0
    for _ in range(steps):
        rows = rng.integers(len(data.values), size=batch)
        symmetries = rng.integers(SYMMETRIES, size=batch)
        boards = np.empty((batch, n * n), dtype=np.int8)
        targets = np.empty((batch, n * n), dtype=np.float32)
        for i, (row, symmetry) in enumerate(zip(rows, symmetries, strict=True)):
            # TODO: transforms one datapoint at a time; group the batch by symmetry if this
            # shows up in profiles.
            boards[i] = transform(data.boards[row : row + 1], int(symmetry), n)[0]
            targets[i] = transform(data.policies[row : row + 1], int(symmetry), n)[0]
        planes = encode(boards, n).to(device)
        logits, values = network(planes)
        policy, value = losses(
            logits,
            values,
            torch.from_numpy(targets).to(device),
            torch.from_numpy(data.values[rows].astype(np.float32)).to(device),
        )
        optimizer.zero_grad()
        (policy + value).backward()
        optimizer.step()
        total_policy += policy.item()
        total_value += value.item()
    return Losses(total_policy / steps, total_value / steps)
