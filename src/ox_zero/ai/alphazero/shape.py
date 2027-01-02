"""A network's architecture, apart from the network itself, so that naming a network engine's
shape in the registry doesn't import PyTorch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkShape:
    """The architecture of a network: board size n, residual blocks, channels per convolution,
    and the width of the value head's hidden layer."""

    n: int
    blocks: int
    channels: int
    value_hidden: int
