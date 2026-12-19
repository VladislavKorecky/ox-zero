"""Training command tests. Expected behaviour comes from #16: `start DIR [--config FILE]
[--generations N]` and `resume DIR [--generations N]`; usage errors exit with 2, a run that
can't start or resume with 1, and an interruption with 130."""

import pytest

from ox_zero_train.cli import main
from ox_zero_train.config import load_config

TINY = """n = 4
blocks = 1
channels = 4
value_hidden = 4
simulations = 4
sampled_plies = 2
games = 2
window = 2
batch = 8
workers = 1
eval_pairs = 3
eval_simulations = 4
"""


def test_start_then_resume(tmp_path) -> None:
    settings = tmp_path / "tiny.toml"
    settings.write_text(TINY + "seed = 11\n")
    run = tmp_path / "run"
    assert main(["start", str(run), "--config", str(settings), "--generations", "1"]) == 0
    assert load_config(run / "config.toml").seed == 11
    assert main(["resume", str(run), "--generations", "2"]) == 0
    assert (run / "generations" / "0002").is_dir()


def test_start_draws_a_seed_when_the_config_has_none(tmp_path) -> None:
    settings = tmp_path / "tiny.toml"
    settings.write_text(TINY)
    runs = [tmp_path / "a", tmp_path / "b"]
    for run in runs:
        assert main(["start", str(run), "--config", str(settings), "--generations", "0"]) == 0
    assert load_config(runs[0] / "config.toml").seed != load_config(runs[1] / "config.toml").seed


def test_a_bad_config_is_an_error(tmp_path, capsys) -> None:
    settings = tmp_path / "bad.toml"
    settings.write_text("gmaes = 3\n")
    assert main(["start", str(tmp_path / "run"), "--config", str(settings)]) == 1
    assert "gmaes" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_resuming_something_that_is_not_a_run_is_an_error(tmp_path, capsys) -> None:
    assert main(["resume", str(tmp_path)]) == 1
    assert "not a training run" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [[], ["start"], ["resume", "x", "--config", "y"], ["start", "x", "--generations", "-1"]],
)
def test_usage_errors_exit_with_2(argv) -> None:
    with pytest.raises(SystemExit) as exit:
        main(argv)
    assert exit.value.code == 2


def test_an_interruption_exits_with_130(tmp_path, monkeypatch, capsys) -> None:
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("ox_zero_train.cli.start", interrupted)
    assert main(["start", str(tmp_path / "run")]) == 130
    assert "resume" in capsys.readouterr().err
