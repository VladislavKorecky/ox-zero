"""The network with a choice of building block: its activation, its order and global pooling.

With origin's block it is the engine's own PolicyValueNet, weight for weight.
"""

from dataclasses import dataclass

import torch
from torch import nn

from ox_zero.ai.alphazero.encoding import PLANES
from ox_zero.ai.alphazero.shape import NetworkShape

ACTIVATIONS = {"relu": nn.ReLU, "leaky": nn.LeakyReLU, "swish": nn.SiLU, "mish": nn.Mish}


@dataclass(frozen=True)
class Block:
    """A building block: the network's activation, whether batch norm and activation come before
    each convolution, and whether every second block has global pooling."""

    activation: str
    before: bool
    pooling: bool

    @property
    def name(self) -> str:
        """A short name, such as mish+before+pooling."""
        return self.activation + "+before" * self.before + "+pooling" * self.pooling

    @property
    def changes(self) -> int:
        """In how many parts the block differs from origin's."""
        return (self.activation != "relu") + self.before + self.pooling


ORIGIN = Block("relu", before=False, pooling=False)


class _GlobalPooling(nn.Module):
    """Adds to every channel a number computed from all channels' means and maxima."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.linear = nn.Linear(2 * channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return x + self.linear(pooled)[:, :, None, None]


class _Residual(nn.Module):
    """Two 3×3 convolutions with batch norm, added back onto the block's input."""

    def __init__(self, channels: int, block: Block, pooling: bool) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        self.activation = ACTIVATIONS[block.activation]()
        self.pool = _GlobalPooling(channels) if pooling else None
        self.before = block.before

    def _first(self, x: torch.Tensor) -> torch.Tensor:
        """The first convolution, with global pooling if the block has it."""
        y = self.conv1(x)
        return y if self.pool is None else self.pool(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.before:
            y = self._first(self.activation(self.norm1(x)))
            return x + self.conv2(self.activation(self.norm2(y)))
        y = self.activation(self.norm1(self._first(x)))
        return self.activation(x + self.norm2(self.conv2(y)))


class VariantNet(nn.Module):
    """PolicyValueNet with the given building block."""

    def __init__(self, shape: NetworkShape, block: Block) -> None:
        super().__init__()
        self.shape = shape
        n, c = shape.n, shape.channels
        activation = ACTIVATIONS[block.activation]
        first = nn.Conv2d(PLANES, c, 3, padding=1, bias=False)
        norm = [nn.BatchNorm2d(c), activation()]
        self.stem = nn.Sequential(first) if block.before else nn.Sequential(first, *norm)
        self.tower = nn.Sequential(
            *(_Residual(c, block, block.pooling and i % 2 == 1) for i in range(shape.blocks))
        )
        self.after = nn.Sequential(*norm) if block.before else nn.Sequential()
        self.policy = nn.Sequential(
            nn.Conv2d(c, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            activation(),
            nn.Flatten(),
            nn.Linear(2 * n * n, n * n),
        )
        self.value = nn.Sequential(
            nn.Conv2d(c, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            activation(),
            nn.Flatten(),
            nn.Linear(n * n, shape.value_hidden),
            activation(),
            nn.Linear(shape.value_hidden, 1),
            nn.Tanh(),
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Move logits and values for a batch of encoded positions."""
        x = self.after(self.tower(self.stem(planes)))
        return self.policy(x), self.value(x).squeeze(1)
