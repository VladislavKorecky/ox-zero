"""Training run tests. Expected behaviour comes from #16: a run directory holds its config.toml,
a log and one directory per generation. Generation 0 is the untrained network; each later one
plays its games with the previous network and trains on the last `window` generations. Runs
stop at --generations or on an interruption, and resuming continues exactly as if the run had
never stopped."""

import json

import pytest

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
    start(run, RunConfig(seed=2, **TINY), generations=3)
    sizes = {
        k: len(load_datapoints(generation(run, k) / "datapoints.npz").values) for k in (1, 2, 3)
    }
    for entry in log(run):
        k = entry["generation"]
        assert entry["datapoints"] == sizes[k]
        assert entry["window"] == sum(sizes[j] for j in range(max(1, k - 1), k + 1))
        assert entry["steps"] == -(-sizes[k] * 4 // 8)  # ceil(new · reuse / batch)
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
