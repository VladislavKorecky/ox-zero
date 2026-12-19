"""Run configuration tests. Expected behaviour comes from #16: every setting has the default
decided there, a TOML file may override any subset, and the full configuration is written to the
run directory and read back unchanged."""

import pytest

from ox_zero_train.config import ConfigError, RunConfig, load_config, read_overrides, write_config


def test_defaults_are_the_decided_ones() -> None:
    config = RunConfig(seed=1)
    assert (config.n, config.blocks, config.channels) == (12, 4, 32)
    assert (config.simulations, config.sampled_plies) == (200, 4)
    assert (config.noise_total, config.noise_epsilon) == (10.0, 0.25)
    assert (config.games, config.window, config.batch) == (500, 10, 256)
    assert (config.learning_rate, config.weight_decay, config.reuse) == (1e-3, 1e-4, 16.0)
    assert (config.workers, config.device) == (4, "cpu")


def test_round_trip(tmp_path) -> None:
    config = RunConfig(seed=7, n=6, games=20, learning_rate=3e-4, device="mps")
    path = tmp_path / "config.toml"
    write_config(config, path)
    assert load_config(path) == config


def test_overrides_take_a_subset(tmp_path) -> None:
    path = tmp_path / "my.toml"
    path.write_text('games = 100\nwindow = 5\ndevice = "mps"\n')
    assert read_overrides(path) == {"games": 100, "window": 5, "device": "mps"}
    config = RunConfig(seed=3, **read_overrides(path))
    assert (config.games, config.window, config.batch) == (100, 5, 256)


@pytest.mark.parametrize(
    "text",
    [
        "gmaes = 100\n",  # unknown setting
        'games = "many"\n',  # wrong type
        "games = 1.5\n",  # a float for an integer
        "learning_rate = true\n",  # a boolean for a number
        "[section]\ngames = 1\n",  # tables aren't settings
        "games = \n",  # not TOML
    ],
)
def test_overrides_refuse_bad_files(tmp_path, text: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        read_overrides(path)


def test_an_integer_may_stand_for_a_float(tmp_path) -> None:
    path = tmp_path / "my.toml"
    path.write_text("reuse = 2\n")
    assert RunConfig(seed=1, **read_overrides(path)).reuse == 2.0


@pytest.mark.parametrize(
    "fields",
    [
        {"n": 2},
        {"games": 0},
        {"window": 0},
        {"batch": 0},
        {"workers": 0},
        {"reuse": 0},
        {"learning_rate": 0},
        {"weight_decay": -1},
        {"blocks": -1},
        {"channels": 0},
        {"value_hidden": 0},
        {"device": "tpu"},
        {"simulations": 1},
        {"reuse": float("inf")},
        {"learning_rate": float("inf")},
        {"noise_total": float("inf")},
        {"weight_decay": float("nan")},
        {"noise_epsilon": float("nan")},
    ],
)
def test_refuses_values_out_of_range(fields) -> None:
    with pytest.raises(ConfigError):
        RunConfig(seed=1, **fields)


def test_evaluation_defaults() -> None:
    assert (RunConfig(seed=1).eval_pairs, RunConfig(seed=1).eval_simulations) == (50, 100)


@pytest.mark.parametrize("fields", [{"eval_pairs": 0}, {"eval_simulations": 0}])
def test_refuses_evaluation_values_out_of_range(fields) -> None:
    with pytest.raises(ConfigError):
        RunConfig(seed=1, **fields)


def test_refuses_more_pairs_than_the_board_has_openings() -> None:
    RunConfig(seed=1, n=3, eval_pairs=9)  # a 3×3 board has 9 distinct openings
    with pytest.raises(ConfigError):
        RunConfig(seed=1, n=3, eval_pairs=10)
