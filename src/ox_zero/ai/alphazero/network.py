"""The policy-value network: AlphaZero's residual tower with a policy head and a value head.

Its architecture is a NetworkShape, which belongs to an engine's registry entry. A weights file
holds only the tensors, in safetensors format, and loads only into the shape it was saved from.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from oxox import Position, legal_moves
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from torch import nn

from ox_zero.ai.alphazero.encoding import PLANES, encode, relative_board


class WeightsError(Exception):
    """A weights file that can't be read or doesn't fit the network's shape."""


@dataclass(frozen=True)
class NetworkShape:
    """The architecture of a network: board size n, residual blocks, channels per convolution,
    and the width of the value head's hidden layer."""

    n: int
    blocks: int
    channels: int
    value_hidden: int


class _ResidualBlock(nn.Module):
    """Two 3×3 convolutions with batch norm, added back onto the block's input."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The block's output: its input plus what the two convolutions add to it."""
        y = torch.relu(self.norm1(self.conv1(x)))
        return torch.relu(x + self.norm2(self.conv2(y)))


class PolicyValueNet(nn.Module):
    """AlphaZero's network for one board size.

    Input: encoded positions, shape (batch, PLANES, n, n). Output: move logits over all n² cells,
    shape (batch, n²), and values in −1 … +1 for the side to move, shape (batch,).
    """

    def __init__(self, shape: NetworkShape) -> None:
        super().__init__()
        self.shape = shape
        n, c = shape.n, shape.channels
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()
        )
        self.tower = nn.Sequential(*(_ResidualBlock(c) for _ in range(shape.blocks)))
        self.policy = nn.Sequential(
            nn.Conv2d(c, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * n * n, n * n),
        )
        self.value = nn.Sequential(
            nn.Conv2d(c, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(n * n, shape.value_hidden),
            nn.ReLU(),
            nn.Linear(shape.value_hidden, 1),
            nn.Tanh(),
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Move logits and values for a batch of encoded positions."""
        x = self.tower(self.stem(planes))
        return self.policy(x), self.value(x).squeeze(1)


def save_weights(network: PolicyValueNet, path: Path) -> None:
    """Write the network's tensors to a safetensors file."""
    save_file({name: t.contiguous() for name, t in network.state_dict().items()}, str(path))


def load_weights(path: Path, shape: NetworkShape) -> PolicyValueNet:
    """A network of the given shape with the file's weights, in evaluation mode.

    Raises WeightsError if the file can't be read or its tensors don't fit the shape.
    """
    try:
        tensors = load_file(str(path))
    except (OSError, SafetensorError) as error:
        raise WeightsError(f"cannot read weights from {path}: {error}") from error
    network = PolicyValueNet(shape)
    try:
        network.load_state_dict(tensors)
    except RuntimeError as error:  # missing, unexpected or mis-sized tensors
        raise WeightsError(f"weights in {path} don't fit {shape}: {error}") from error
    return network.eval()


def evaluator(
    network: PolicyValueNet,
) -> Callable[[Position], tuple[Mapping[int, float], float]]:
    """The network as the search's evaluator: for an ongoing position, priors over its legal
    moves (a softmax over their logits) and its value for the side to move.

    The network must be in evaluation mode, so batch norm uses its running statistics rather
    than those of a one-position batch, and leaves them unchanged. The evaluator raises
    ValueError for a network in training mode and for a position whose board size isn't the
    network's.
    """
    n = network.shape.n

    def evaluate(position: Position) -> tuple[Mapping[int, float], float]:
        """Priors over the legal moves and the value for the side to move."""
        if network.training:
            raise ValueError("the network must be in evaluation mode: call network.eval()")
        if position.n != n:
            raise ValueError(f"a {n}×{n} network can't evaluate a {position.n}×{position.n} board")
        moves = legal_moves(position)
        with torch.inference_mode():
            logits, value = network(encode([relative_board(position)], n))
        priors = torch.softmax(logits[0, list(moves)], dim=0).tolist()
        return dict(zip(moves, priors, strict=True)), value.item()

    return evaluate
