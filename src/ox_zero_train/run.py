"""Training runs: generations of self-play and training in a run directory (#16).

A run directory holds:

- config.toml: every setting, written when the run starts and never changed.
- log.jsonl: one line per finished generation, with its losses, sizes and evaluation, gathered
  from the generations' own entries (generations/k/log.json) after each generation.
- ratings.json: the latest Elo of every generation, fitted from all evaluation games.
- generations/0000/: the untrained network the run starts from.
- generations/k/ for k ≥ 1: the games network k−1 played (datapoints.npz), and network k
  (network.safetensors), trained on the datapoints of the last `window` generations, with
  AdamW's state after training (optimizer.pt), so a resumed run continues exactly, network k's
  evaluation games against earlier generations (evaluation.jsonl), and the generation's log
  entry (log.json).

A generation is built in generations/k.partial and renamed when complete, so an interrupted
run loses only the generation it was building. A run directory itself is built as NAME.starting
with its config and generation 0, and renamed when complete, so an interrupted start leaves no
run behind.
"""

import json
import random
import shutil
import time
from pathlib import Path

import torch
from oxox import Result

from ox_zero.ai.alphazero.network import PolicyValueNet, load_weights, save_weights
from ox_zero_train.config import RunConfig, load_config, write_config
from ox_zero_train.data import concatenate, load_datapoints
from ox_zero_train.evaluation import EvaluationGame, evaluate, opponents
from ox_zero_train.rating import Outcome, Rating, fit
from ox_zero_train.selfplay import self_play, self_play_stats
from ox_zero_train.train import steps_for, train


class RunError(Exception):
    """A run directory that can't be started or resumed."""


def start(directory: Path, config: RunConfig, generations: int | None = None) -> None:
    """Create a run directory with its config and untrained network, then train until
    `generations` generations exist (or forever if None). Refuses an existing directory."""
    if directory.exists():
        raise RunError(f"{directory} already exists; resume it or choose another name")
    starting = directory.with_name(directory.name + ".starting")
    if starting.exists():  # left by an interrupted start
        shutil.rmtree(starting)
    (starting / "generations").mkdir(parents=True)
    write_config(config, starting / "config.toml")
    _write_generation_zero(starting, config)
    starting.rename(directory)
    _train_until(directory, config, generations)


def resume(directory: Path, generations: int | None = None) -> None:
    """Continue a run from its last finished generation until `generations` generations exist
    (or forever if None). An unfinished generation is discarded and built again."""
    if not (directory / "config.toml").is_file() or not _path(directory, 0).is_dir():
        raise RunError(f"{directory} is not a training run")
    for partial in (directory / "generations").glob("*.partial"):
        shutil.rmtree(partial)
    config = load_config(directory / "config.toml")
    for k in range(1, _last_generation(directory) + 1):
        if not (_path(directory, k) / "evaluation.jsonl").is_file():
            raise RunError(
                f"generation {k} of {directory} has no evaluation games: the run was made "
                "before evaluation existed and can't be resumed; start a new one"
            )
    _write_log(directory)
    _train_until(directory, config, generations)


def _train_until(directory: Path, config: RunConfig, generations: int | None) -> None:
    """Build generations after the last finished one until the target is reached."""
    k = _last_generation(directory) + 1
    while generations is None or k <= generations:
        _build_generation(directory, config, k)
        k += 1


def _write_generation_zero(directory: Path, config: RunConfig) -> None:
    """Write the run's untrained network, initialised from the run's seed."""
    partial = directory / "generations" / "0000.partial"
    partial.mkdir()
    torch.manual_seed(_seeds(config.seed, 0)[1])
    network = PolicyValueNet(config.shape)
    save_weights(network.eval(), partial / "network.safetensors")
    partial.rename(_path(directory, 0))


def _build_generation(directory: Path, config: RunConfig, k: int) -> None:
    """Play generation k's games with network k−1, train network k and write both."""
    play_seed, train_seed, evaluation_seed = _seeds(config.seed, k)
    previous = _path(directory, k - 1)
    partial = directory / "generations" / f"{k:04d}.partial"
    partial.mkdir()

    began = time.monotonic()
    self_play(
        previous / "network.safetensors",
        config.shape,
        config.games,
        play_seed,
        partial / "datapoints.npz",
        config.self_play,
        config.workers,
    )
    played = time.monotonic()

    new = load_datapoints(partial / "datapoints.npz")
    window = concatenate(
        [
            load_datapoints(_path(directory, j) / "datapoints.npz")
            for j in _window(k, config)
            if j < k
        ]
        + [new]
    )
    # On the training device before the optimiser state loads, so that state lands there too.
    network = load_weights(previous / "network.safetensors", config.shape).to(config.device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    if k > 1:
        state = torch.load(previous / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state)
    # After loading, which restores the rate the previous generation trained with.
    learning_rate = config.learning_rate_at(k)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    steps = steps_for(len(new.values), config.reuse, config.batch)
    result = train(network, optimizer, window, steps, config.batch, train_seed, config.device)
    network.to("cpu").eval()
    save_weights(network, partial / "network.safetensors")
    torch.save(_on_cpu(optimizer.state_dict()), partial / "optimizer.pt")
    trained = time.monotonic()

    games = evaluate(
        partial / "network.safetensors",
        {j: _path(directory, j) / "network.safetensors" for j in opponents(k)},
        config.shape,
        config.eval_pairs,
        config.eval_simulations,
        evaluation_seed,
        config.workers,
    )
    _write_games(games, partial / "evaluation.jsonl")
    rating = _fit(directory, k - 1, _outcomes(k, games))[k]
    evaluated = time.monotonic()

    entry = {
        "generation": k,
        "datapoints": len(new.values),
        "window": len(window.values),
        "steps": steps,
        "learning_rate": learning_rate,
        "self_play": vars(self_play_stats(new)),
        "policy_loss": result.policy,
        "value_loss": result.value,
        "evaluation": {
            "opponents": {str(j): _tally(played_games) for j, played_games in games.items()},
            "elo": rating.elo,
            "elo_interval": [rating.low, rating.high],
        },
        "self_play_seconds": round(played - began, 1),
        "train_seconds": round(trained - played, 1),
        "evaluate_seconds": round(evaluated - trained, 1),
    }
    (partial / "log.json").write_text(json.dumps(entry) + "\n")
    partial.rename(_path(directory, k))
    _write_log(directory)


def _write_log(directory: Path) -> None:
    """Gather every finished generation's log entry into log.jsonl and refit ratings.json from
    all their evaluation games, replacing both whole."""
    last = _last_generation(directory)
    entries = [(_path(directory, k) / "log.json").read_text() for k in range(1, last + 1)]
    _replace(directory / "log.jsonl", "".join(entries))
    if last >= 1:
        ratings = _fit(directory, last, [])
        text = {str(k): vars(ratings[k]) for k in sorted(ratings)}
        _replace(directory / "ratings.json", json.dumps(text, indent=2) + "\n")


def _replace(path: Path, text: str) -> None:
    """Write a file through a temporary one, so a reader never sees half of it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _write_games(games: dict[int, list[EvaluationGame]], path: Path) -> None:
    """Write evaluation games, one JSON line each, opponent by opponent."""
    lines = [
        json.dumps(
            {
                "opponent": j,
                "new_is_x": game.new_is_x,
                "moves": list(game.moves),
                "result": game.result.value,
            }
        )
        for j, played in games.items()
        for game in played
    ]
    path.write_text("".join(line + "\n" for line in lines))


def _outcomes(k: int, games: dict[int, list[EvaluationGame]]) -> list[Outcome]:
    """Generation k's evaluation games as rating outcomes."""
    return [Outcome(k, j, game.score) for j, played in games.items() for game in played]


def _fit(directory: Path, last: int, extra: list[Outcome]) -> dict[int, Rating]:
    """Ratings from the evaluation games of finished generations 1 … last, plus `extra`."""
    outcomes = list(extra)
    for k in range(1, last + 1):
        for line in (_path(directory, k) / "evaluation.jsonl").read_text().splitlines():
            game = json.loads(line)
            result = Result(game["result"])
            score = EvaluationGame((), result, game["new_is_x"]).score
            outcomes.append(Outcome(k, game["opponent"], score))
    return fit(outcomes)


def _tally(games: list[EvaluationGame]) -> dict[str, int]:
    """The new network's wins, draws and losses."""
    scores = [game.score for game in games]
    return {"wins": scores.count(1.0), "draws": scores.count(0.5), "losses": scores.count(0.0)}


def _seeds(seed: int, k: int) -> tuple[int, int, int]:
    """Generation k's self-play, training and evaluation seeds, drawn from the run's seed
    alone."""
    rng = random.Random(f"{seed}:{k}")
    return rng.getrandbits(63), rng.getrandbits(63), rng.getrandbits(63)


def _window(k: int, config: RunConfig) -> range:
    """The generations whose datapoints generation k trains on: the last `window`, from 1."""
    return range(max(1, k - config.window + 1), k + 1)


def _path(directory: Path, k: int) -> Path:
    """Generation k's finished directory."""
    return directory / "generations" / f"{k:04d}"


def _last_generation(directory: Path) -> int:
    """The highest finished generation."""
    return max(int(p.name) for p in (directory / "generations").iterdir() if p.name.isdigit())


def _on_cpu(state):
    """An optimiser state with every tensor moved to the CPU, so it saves device-free."""
    if isinstance(state, torch.Tensor):
        return state.cpu()
    if isinstance(state, dict):
        return {key: _on_cpu(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_on_cpu(value) for value in state]
    return state
