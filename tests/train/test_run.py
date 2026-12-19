"""Training run tests. Expected behaviour comes from #16: a run directory holds its config.toml,
a log and one directory per generation. Generation 0 is the untrained network; each later one
plays its games with the previous network and trains on the last `window` generations. Runs
stop at --generations or on an interruption, and resuming continues exactly as if the run had
never stopped."""

import json
import math

import pytest
import torch

from ox_zero_train.config import RunConfig, load_config
from ox_zero_train.data import load_datapoints
from ox_zero_train.run import RunError, resume, start

TINY = {
    "n": 4,
    "blocks": 1,
    "channels": 4,
    "value_hidden": 4,
    "simulations": 4,
    "sampled_plies": 2,
    "games": 2,
    "window": 2,
    "batch": 8,
    "workers": 1,
    "eval_pairs": 3,
    "eval_simulations": 4,
}


def log(run) -> list[dict]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def generation(run, k: int):
    return run / "generations" / f"{k:04d}"


def test_start_writes_the_config_and_plays_generations(tmp_path) -> None:
    run = tmp_path / "run"
    start(run, RunConfig(seed=5, **TINY), generations=2)
    assert load_config(run / "config.toml") == RunConfig(seed=5, **TINY)
    assert (generation(run, 0) / "network.safetensors").exists()
    assert not (generation(run, 0) / "datapoints.npz").exists()
    for k in (1, 2):
        for name in ("datapoints.npz", "network.safetensors", "optimizer.pt"):
            assert (generation(run, k) / name).exists()
    assert not generation(run, 3).exists()
    assert [entry["generation"] for entry in log(run)] == [1, 2]


def test_start_refuses_an_existing_directory(tmp_path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(RunError):
        start(run, RunConfig(seed=1, **TINY), generations=1)


def test_log_counts_datapoints_window_and_steps(tmp_path) -> None:
    run = tmp_path / "run"
    config = RunConfig(seed=2, **TINY)
    start(run, config, generations=3)
    sizes = {
        k: len(load_datapoints(generation(run, k) / "datapoints.npz").values) for k in (1, 2, 3)
    }
    for entry in log(run):
        k = entry["generation"]
        assert entry["datapoints"] == sizes[k]
        assert entry["window"] == sum(sizes[j] for j in range(max(1, k - 1), k + 1))
        assert entry["steps"] == math.ceil(sizes[k] * config.reuse / config.batch)
        assert entry["policy_loss"] > 0
        assert entry["value_loss"] >= 0


def test_resume_matches_an_uninterrupted_run(tmp_path) -> None:
    whole, split = tmp_path / "whole", tmp_path / "split"
    start(whole, RunConfig(seed=9, **TINY), generations=3)
    start(split, RunConfig(seed=9, **TINY), generations=1)
    resume(split, generations=3)
    for k in range(4):
        for name in ("network.safetensors", "datapoints.npz"):
            if (generation(whole, k) / name).exists():
                a = (generation(whole, k) / name).read_bytes()
                assert a == (generation(split, k) / name).read_bytes(), (k, name)
    assert (whole / "ratings.json").read_text() == (split / "ratings.json").read_text()
    strip = [{key: v for key, v in e.items() if not key.endswith("seconds")} for e in log(whole)]
    assert strip == [
        {key: v for key, v in e.items() if not key.endswith("seconds")} for e in log(split)
    ]


def test_resume_discards_an_unfinished_generation(tmp_path) -> None:
    run = tmp_path / "run"
    start(run, RunConfig(seed=4, **TINY), generations=1)
    partial = run / "generations" / "0002.partial"
    partial.mkdir()
    (partial / "datapoints.npz").write_bytes(b"half written")
    resume(run, generations=2)
    assert not partial.exists()
    assert (generation(run, 2) / "network.safetensors").exists()


def test_resume_at_the_target_does_nothing(tmp_path) -> None:
    run = tmp_path / "run"
    start(run, RunConfig(seed=4, **TINY), generations=2)
    before = (run / "log.jsonl").read_text()
    resume(run, generations=2)
    resume(run, generations=1)
    assert (run / "log.jsonl").read_text() == before


def test_resume_refuses_a_directory_that_is_not_a_run(tmp_path) -> None:
    with pytest.raises(RunError):
        resume(tmp_path, generations=1)


def test_the_log_is_rebuilt_from_the_generations(tmp_path) -> None:
    run = tmp_path / "run"
    start(run, RunConfig(seed=4, **TINY), generations=2)
    # As if interrupted after generation 2 was in place but before its log line was written.
    lines = (run / "log.jsonl").read_text().splitlines()
    (run / "log.jsonl").write_text(lines[0] + "\n" + lines[1][:5])
    resume(run, generations=3)
    assert [entry["generation"] for entry in log(run)] == [1, 2, 3]


def test_an_interrupted_start_leaves_no_run_directory(tmp_path, monkeypatch) -> None:
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("ox_zero_train.run.save_weights", interrupted)
    run = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        start(run, RunConfig(seed=4, **TINY), generations=0)
    assert not run.exists()
    monkeypatch.undo()
    start(run, RunConfig(seed=4, **TINY), generations=0)  # starting again works
    assert (generation(run, 0) / "network.safetensors").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["run"]


def test_each_generation_is_evaluated_against_its_predecessors(tmp_path) -> None:
    from ox_zero_train.evaluation import opponents, split_pairs

    run = tmp_path / "run"
    start(run, RunConfig(seed=6, **TINY), generations=3)
    for entry in log(run):
        k = entry["generation"]
        expected = opponents(k)
        shares = split_pairs(3, len(expected))
        results = entry["evaluation"]["opponents"]
        assert [int(j) for j in results] == expected
        for j, share in zip(expected, shares, strict=True):
            r = results[str(j)]
            assert r["wins"] + r["draws"] + r["losses"] == 2 * share
        low, high = entry["evaluation"]["elo_interval"]
        assert low <= entry["evaluation"]["elo"] <= high
        lines = (generation(run, k) / "evaluation.jsonl").read_text().splitlines()
        assert len(lines) == 2 * 3


def test_ratings_cover_every_generation_with_zero_at_generation_zero(tmp_path) -> None:
    run = tmp_path / "run"
    start(run, RunConfig(seed=6, **TINY), generations=2)
    ratings = json.loads((run / "ratings.json").read_text())
    assert list(ratings) == ["0", "1", "2"]
    assert ratings["0"] == {"elo": 0.0, "low": 0.0, "high": 0.0}
    # The latest generation's rating is the one its own log entry recorded.
    assert ratings["2"]["elo"] == pytest.approx(log(run)[-1]["evaluation"]["elo"])


def test_resume_refuses_a_run_without_evaluation_games(tmp_path) -> None:
    run = tmp_path / "run"
    start(run, RunConfig(seed=4, **TINY), generations=1)
    (generation(run, 1) / "evaluation.jsonl").unlink()  # as a run made before evaluation
    with pytest.raises(RunError, match="evaluation"):
        resume(run, generations=2)


def test_training_follows_the_learning_rate_schedule(tmp_path) -> None:
    run = tmp_path / "run"
    config = RunConfig(seed=4, learning_rate=1e-3, learning_rate_drops=(2, 3), **TINY)
    start(run, config, generations=3)
    expected = {1: 1e-3, 2: 1e-4, 3: 1e-5}
    for entry in log(run):
        assert entry["learning_rate"] == pytest.approx(expected[entry["generation"]])
    for k, rate in expected.items():
        # The saved optimiser state carries the rate it trained with, not the one it loaded.
        state = torch.load(generation(run, k) / "optimizer.pt", weights_only=True)
        assert state["param_groups"][0]["lr"] == pytest.approx(rate)


def test_the_log_summarises_each_generations_self_play(tmp_path) -> None:
    run = tmp_path / "run"
    config = RunConfig(seed=6, **TINY)
    start(run, config, generations=2)
    for entry in log(run):
        stats = entry["self_play"]
        assert stats["x_wins"] + stats["o_wins"] + stats["draws"] == config.games
        assert stats["mean_plies"] == pytest.approx(entry["datapoints"] / config.games)
