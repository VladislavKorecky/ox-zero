"""A training run's settings, written once to its config.toml (docs/training.md#runs).

Every setting has a default. A run starts from the defaults and an optional TOML file that
overrides any subset of them. The full configuration is written to the run directory when the
run starts and never changed afterwards, so the run can be resumed and reproduced.
"""

import dataclasses
import json
import math
import tomllib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from ox_zero.ai.alphazero.network import NetworkShape
from ox_zero_match.openings import allowed_openings
from ox_zero_train.selfplay import SelfPlaySettings

DEVICES = ("cpu", "mps")


class ConfigError(Exception):
    """A configuration file or value that a run can't use."""


@dataclass(frozen=True)
class RunConfig:
    """Every setting of a training run.

    seed: decides every random choice of the run. n, blocks, channels, value_hidden: the
    network's shape. simulations, sampled_plies, noise_total, noise_epsilon: self-play, as in
    SelfPlaySettings. games: self-play games per generation. window: how many recent
    generations' datapoints training draws from. batch, learning_rate, weight_decay: AdamW
    training. learning_rate_drops: generations from which the learning rate is divided by 10,
    each drop compounding. reuse: how often each new datapoint is drawn on average. workers:
    self-play processes. device: where the network trains. eval_pairs, eval_simulations: the opening
    pairs each new generation plays against earlier ones, and the search budget per move there.
    """

    seed: int
    n: int = 12
    blocks: int = 4
    channels: int = 32
    value_hidden: int = 64
    simulations: int = 200
    sampled_plies: int = 4
    noise_total: float = 10.0
    noise_epsilon: float = 0.25
    games: int = 500
    window: int = 10
    batch: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    learning_rate_drops: tuple[int, ...] = ()
    reuse: float = 16.0
    workers: int = 4
    device: str = "cpu"
    eval_pairs: int = 50
    eval_simulations: int = 100

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.type is float and not math.isfinite(value):
                raise ConfigError(f"{field.name} must be a finite number, not {value}")
        for name, minimum in (("n", 3), ("blocks", 0)):
            if getattr(self, name) < minimum:
                raise ConfigError(f"{name} must be at least {minimum}, not {getattr(self, name)}")
        for name in (
            "channels",
            "value_hidden",
            "games",
            "window",
            "batch",
            "workers",
            "eval_pairs",
            "eval_simulations",
        ):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1, not {getattr(self, name)}")
        for name in ("learning_rate", "reuse"):
            if not getattr(self, name) > 0:
                raise ConfigError(f"{name} must be positive, not {getattr(self, name)}")
        drops = self.learning_rate_drops
        if any(drop < 1 for drop in drops) or any(a >= b for a, b in pairwise(drops)):
            raise ConfigError(
                f"learning_rate_drops must be increasing generations from 1, not {list(drops)}"
            )
        if self.weight_decay < 0:
            raise ConfigError(f"weight_decay can't be negative: {self.weight_decay}")
        if self.device not in DEVICES:
            raise ConfigError(f"device must be one of {', '.join(DEVICES)}, not {self.device!r}")
        available = len(allowed_openings(self.n))
        if self.eval_pairs > available:
            raise ConfigError(
                f"eval_pairs is {self.eval_pairs}, but a {self.n}×{self.n} board has only "
                f"{available} distinct openings"
            )
        try:
            _ = self.self_play  # SelfPlaySettings checks its own fields
        except ValueError as error:
            raise ConfigError(str(error)) from error

    def learning_rate_at(self, generation: int) -> float:
        """The learning rate generation `generation` trains with: divided by 10 for every drop
        at or before it."""
        drops = sum(1 for drop in self.learning_rate_drops if drop <= generation)
        return self.learning_rate / 10**drops

    @property
    def shape(self) -> NetworkShape:
        """The network's architecture."""
        return NetworkShape(self.n, self.blocks, self.channels, self.value_hidden)

    @property
    def self_play(self) -> SelfPlaySettings:
        """How self-play games are played."""
        return SelfPlaySettings(
            self.simulations, self.sampled_plies, self.noise_total, self.noise_epsilon
        )


_TYPES = {field.name: field.type for field in dataclasses.fields(RunConfig)}


def read_overrides(path: Path) -> dict[str, Any]:
    """The settings a TOML file gives, checked against RunConfig's names and types.

    Raises ConfigError for an unreadable file, an unknown setting or a value of the wrong type.
    """
    try:
        with open(path, "rb") as file:
            values = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"cannot read {path}: {error}") from error
    for name, value in values.items():
        expected = _TYPES.get(name)
        if expected is None:
            raise ConfigError(f"{path}: unknown setting {name!r}")
        if expected == tuple[int, ...]:
            if not isinstance(value, list) or not all(_is_int(item) for item in value):
                raise ConfigError(f"{path}: {name} must be a list of integers, not {value!r}")
            values[name] = tuple(value)
            continue
        # TOML integers may stand for floats.
        ok = _is_int(value) if expected is int else isinstance(value, expected)
        if expected is float:
            ok = ok or _is_int(value)
        if not ok:
            raise ConfigError(f"{path}: {name} must be {expected.__name__}, not {value!r}")
        if expected is float:
            values[name] = float(value)
    return values


def _is_int(value: Any) -> bool:
    """Whether a TOML value is an integer; bool is a subclass of int but isn't one."""
    return isinstance(value, int) and not isinstance(value, bool)


def write_config(config: RunConfig, path: Path) -> None:
    """Write every setting to a TOML file, one per line in field order."""
    lines = [f"{name} = {json.dumps(value)}" for name, value in dataclasses.asdict(config).items()]
    path.write_text("\n".join(lines) + "\n")


def load_config(path: Path) -> RunConfig:
    """Read a run's full configuration, as write_config wrote it."""
    values = read_overrides(path)
    try:
        return RunConfig(**values)
    except TypeError as error:  # a setting is missing
        raise ConfigError(f"{path}: {error}") from error
