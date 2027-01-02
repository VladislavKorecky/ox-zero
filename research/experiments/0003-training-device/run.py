"""Time training on the CPU and on the Apple GPU, and check that networks learn equally on both.

Usage, from the repository's root, with origin's raw data in RUN and macmon installed:
    uv run python research/experiments/0003-training-device/run.py RUN OUT [--smoke]

OUT gets one JSON line per measurement in log.jsonl, and the computer's temperature and swapped
memory every five seconds in thermal.jsonl.
--smoke runs every part for a moment, to see that it works.
"""

import argparse
import json
import multiprocessing
import statistics
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ox_zero.ai.alphazero.encoding import encode
from ox_zero.ai.alphazero.network import PolicyValueNet
from ox_zero.ai.alphazero.shape import NetworkShape
from ox_zero_train.data import Datapoints, concatenate, load_datapoints
from ox_zero_train.train import losses, train

N = 12
BATCH = 256
DEVICES = ("cpu", "mps")
SMALL = ((4, 16), (4, 32))
LARGE = ((6, 64), (10, 128))
WINDOW = range(91, 101)
UNSEEN = 101


@dataclass(frozen=True)
class Durations:
    """How long each part runs."""

    seconds: float = 10
    min_steps: int = 20
    repeats: int = 3
    long_seconds: float = 600
    final_seconds: float = 120
    learning_steps: int = 1500


SMOKE = Durations(1, 1, 1, 12, 5, 5)


# Decision rules


def speed(chunks: list, start: float = 0.0, end: float = float("inf")) -> float:
    """Steps per second over the chunks that lie wholly between start and end. A chunk is the
    time it ended, in seconds since the clock started, and its number of steps."""
    begins = [0.0, *(ended for ended, _ in chunks)]
    inside = [
        (ended - begun, steps)
        for begun, (ended, steps) in zip(begins, chunks, strict=False)
        if begun >= start and ended <= end
    ]
    return sum(steps for _, steps in inside) / sum(seconds for seconds, _ in inside)


def long_setups(speeds: dict) -> list:
    """The (device, processes) setups that get a long run: for one training and for four side by
    side, the faster device, and the other one if it is within 30% of it."""
    chosen = []
    for processes in (1, 4):
        best = max(speeds[device, processes] for device in DEVICES)
        chosen += [(d, processes) for d in DEVICES if speeds[d, processes] >= 0.7 * best]
    return chosen


def verdict(cpu: list, gpu: list) -> str:
    """Whether a loss on the GPU is "equal" to the CPU's, "worse", or "unclear", which asks for
    three more seeds. With six seeds the average alone decides."""
    if statistics.mean(gpu) <= 1.02 * statistics.mean(cpu):
        return "equal"
    if len(cpu) > 3 or all(g > c for c, g in zip(cpu, gpu, strict=True)):
        return "worse"
    return "unclear"


# Training


def optimizer_for(network: PolicyValueNet) -> torch.optim.Optimizer:
    """AdamW with origin's settings."""
    return torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.0001)


def prepared_batch(data: Datapoints, n: int) -> tuple[torch.Tensor, ...]:
    """One batch in the CPU's memory: planes, target policies and results."""
    rows = np.random.default_rng(0).integers(len(data.values), size=BATCH)
    return (
        encode(data.boards[rows], n),
        torch.from_numpy(data.policies[rows]),
        torch.from_numpy(data.values[rows].astype(np.float32)),
    )


def network_steps(network, optimizer, batch: tuple, steps: int, device: str) -> None:
    """`train` without preparing batches: every step copies the same batch to the device."""
    for _ in range(steps):
        planes, targets, results = (tensor.to(device) for tensor in batch)
        logits, values = network(planes)
        policy, value = losses(logits, values, targets, results)
        optimizer.zero_grad()
        (policy + value).backward()
        optimizer.step()
        policy.item()
        value.item()


# Worker processes: every measurement gets fresh ones, which load the data themselves.

_barrier = None
_data: Datapoints


def start_worker(run: Path, barrier, threads: int | None) -> None:
    """Load the training data and limit the CPU threads, if a limit is given."""
    global _barrier, _data
    _barrier = barrier
    _data = window(run)
    if threads:
        torch.set_num_threads(threads)


def window(run: Path) -> Datapoints:
    """The saved games the networks train on."""
    return concatenate([load_datapoints(datapoints_path(run, k)) for k in WINDOW])


def datapoints_path(run: Path, generation: int) -> Path:
    """A generation's self-play positions."""
    return run / "generations" / f"{generation:04d}" / "datapoints.npz"


def new_network(size: tuple[int, int], seed: int) -> PolicyValueNet:
    """An untrained network on the CPU. The seed fixes its weights."""
    torch.manual_seed(seed)
    blocks, channels = size
    return PolicyValueNet(NetworkShape(n=N, blocks=blocks, channels=channels, value_hidden=64))


def time_training(job: tuple) -> dict:
    """Train for a while and say when each chunk of steps ended."""
    size, device, whole, seed, seconds, min_steps = job
    network = new_network(size, seed).to(device).train()
    optimizer = optimizer_for(network)
    batch = prepared_batch(_data, N)

    def steps(count: int, draw: int) -> None:
        if whole:
            train(network, optimizer, _data, count, BATCH, draw, device)
        else:
            network_steps(network, optimizer, batch, count, device)

    # Warm-up: the first steps set things up, and the rest say how many steps fill a second.
    steps(2, 0)
    warm, began = 0, time.perf_counter()
    while warm < 2 or time.perf_counter() - began < 2:
        steps(1, warm)
        warm += 1
    size_of_chunk = max(1, round(warm / (time.perf_counter() - began)))

    _barrier.wait(timeout=300)
    chunks, done = [], 0
    started, clock = time.time(), time.perf_counter()
    while not chunks or chunks[-1][0] < seconds or done < min_steps:
        steps(size_of_chunk, 1000 + len(chunks))
        done += size_of_chunk
        chunks.append((round(time.perf_counter() - clock, 4), size_of_chunk))
    return {"started": started, "threads": torch.get_num_threads(), "chunks": chunks}


def learn(job: tuple) -> dict:
    """Train one network from a seed, and score it on unseen games. Scoring is always on the CPU,
    so that only the training differs."""
    device, seed, steps, unseen_path = job
    network = new_network((4, 16), seed).to(device)
    train(network, optimizer_for(network), _data, steps, BATCH, seed, device)
    network.to("cpu").eval()
    unseen = load_datapoints(unseen_path)
    with torch.inference_mode():
        logits, values = network(encode(unseen.boards, N))
        policy, value = losses(
            logits,
            values,
            torch.from_numpy(unseen.policies),
            torch.from_numpy(unseen.values.astype(np.float32)),
        )
    return {"device": device, "seed": seed, "policy": policy.item(), "value": value.item()}


class Experiment:
    """The order of the measurements, and their log."""

    def __init__(self, run: Path, out: Path, durations: Durations) -> None:
        self.run, self.out, self.durations = run, out, durations

    def log(self, entry: dict) -> None:
        """Add a line to the log, and show it without its chunks."""
        with (self.out / "log.jsonl").open("a") as file:
            file.write(json.dumps(entry) + "\n")
        print({k: v for k, v in entry.items() if k != "workers"}, flush=True)

    def workers(self, processes: int, function, jobs: list, threads: int | None) -> list:
        """Run one job in each of several fresh processes at once."""
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(processes)
        with ProcessPoolExecutor(
            processes, context, start_worker, (self.run, barrier, threads)
        ) as pool:
            return list(pool.map(function, jobs))

    def measure(self, part: str, size, device, processes=1, whole=True, seconds=None) -> float:
        """Time one setup and return its steps per second, all processes together."""
        d = self.durations
        job = (size, device, whole)
        jobs = [(*job, seed, seconds or d.seconds, d.min_steps) for seed in range(processes)]
        workers = self.workers(processes, time_training, jobs, 1 if processes > 1 else None)
        total = sum(speed(w["chunks"]) for w in workers)
        entry = {"part": part, "size": size, "device": device, "processes": processes}
        entry |= {"whole": whole, "steps_per_second": round(total, 3)}
        if part == "long":
            last, final = min(w["chunks"][-1][0] for w in workers), d.final_seconds
            for name, back in (("final", 1), ("before_final", 2)):
                start, end = last - back * final, last - (back - 1) * final
                entry[name] = round(sum(speed(w["chunks"], start, end) for w in workers), 3)
        self.log(entry | {"workers": workers})
        return total

    def short(self, size: tuple[int, int], side_by_side: bool) -> dict:
        """The short measurements of one size, the devices taking turns. Returns the median
        speed of a whole step for each (device, processes)."""
        speeds: dict = {}
        for repeat in range(self.durations.repeats):
            for device in DEVICES if repeat % 2 == 0 else reversed(DEVICES):
                speeds.setdefault((device, 1), []).append(self.measure("short", size, device))
                self.measure("short", size, device, whole=False)
                if side_by_side:
                    total = self.measure("short", size, device, processes=4)
                    speeds.setdefault((device, 4), []).append(total)
        return {setup: statistics.median(values) for setup, values in speeds.items()}

    def learning(self) -> None:
        """Train the seeds on both devices, three at a time, and compare the losses."""
        scores: dict = {device: [] for device in DEVICES}
        for seeds in (range(3), range(3, 6)):
            for device in DEVICES:
                unseen = datapoints_path(self.run, UNSEEN)
                jobs = [(device, s, self.durations.learning_steps, unseen) for s in seeds]
                for score in self.workers(3, learn, jobs, 1):
                    scores[device].append(score)
                    self.log({"part": "learning", **score})
            verdicts = {
                loss: verdict(*([s[loss] for s in scores[device]] for device in DEVICES))
                for loss in ("policy", "value")
            }
            self.log({"part": "verdict", "seeds": len(scores["cpu"]), **verdicts})
            if "unclear" not in verdicts.values():
                return

    def everything(self) -> None:
        """All parts, in the order that leaves the computer hot for the larger networks."""
        speeds = self.short((4, 16), side_by_side=True)
        for device, processes in long_setups(speeds):
            seconds = self.durations.long_seconds
            self.measure("long", (4, 16), device, processes, seconds=seconds)
        self.short((4, 32), side_by_side=True)
        for size in LARGE:
            self.short(size, side_by_side=False)
        self.learning()


def temperature(reading: dict, sensor: str) -> float | None:
    """One of macmon's temperatures, or None when it has no reading, which happens now and then."""
    value = reading["temp"][sensor]
    return None if value is None else round(value, 1)


def log_heat(out: Path, macmon: subprocess.Popen) -> None:
    """Copy macmon's temperatures, clock speeds and swapped memory, with macOS's thermal pressure
    level."""
    with (out / "thermal.jsonl").open("a", buffering=1) as file:
        for line in macmon.stdout:
            reading = json.loads(line)
            command = ["notifyutil", "-g", "com.apple.system.thermalpressurelevel"]
            pressure = subprocess.run(command, capture_output=True, text=True).stdout.split()
            entry = {
                "time": round(time.time(), 1),
                "cpu_temp": temperature(reading, "cpu_temp_avg"),
                "gpu_temp": temperature(reading, "gpu_temp_avg"),
                "cpu_mhz": reading["pcpu_freq_mhz"],
                "gpu_mhz": reading["gpu_freq_mhz"],
                "pressure": int(pressure[-1]) if pressure else None,
                "swap_mb": round(reading["memory"]["swap_usage"] / 2**20),
            }
            file.write(json.dumps(entry) + "\n")


def main() -> None:
    """Read the arguments and run the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)  # never mixes two runs
    command = ["macmon", "pipe", "-i", "1000" if args.smoke else "5000"]
    macmon = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    threading.Thread(target=log_heat, args=(args.out, macmon), daemon=True).start()
    try:
        Experiment(args.run, args.out, SMOKE if args.smoke else Durations()).everything()
    finally:
        macmon.terminate()


if __name__ == "__main__":
    main()
