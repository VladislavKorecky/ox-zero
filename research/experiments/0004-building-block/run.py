"""Compare building blocks for the network, in the three parts of the plan.

Usage, from the repository's root, with origin's raw data in RUN:
    uv run python research/experiments/0004-building-block/run.py RUN OUT PART [--smoke]
        [--accept-changes]

PART is 1, 2 or 3. All parts share OUT: each needs the one before, and writes its trainings and
decisions to OUT/log.jsonl. A part that was interrupted continues when it is started again, without
repeating finished trainings. Ctrl-C stops it at once. If the code or PyTorch has changed since OUT
was started, its trainings may not be comparable, so the script refuses to go on without
--accept-changes. --smoke trains for a moment, to see that everything works.
"""

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing
import signal
import statistics
import subprocess
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from blocks import ORIGIN, Block, VariantNet
from oxox import Mark, Position, Result

from ox_zero.ai.alphazero.encoding import encode
from ox_zero.ai.alphazero.network import evaluator
from ox_zero.ai.alphazero.shape import NetworkShape
from ox_zero_train.data import Datapoints, concatenate, load_datapoints
from ox_zero_train.train import losses, train

N = 12
BATCH = 256
WEIGHT_DECAY = 0.0001
SMALL, DEEP = (4, 16), (8, 16)
TRAINED_ON = range(96, 101)
SCORED_ON = {"compare": range(101, 106), "tune": range(106, 107), "check": range(106, 107)}
RATES = (0.0001, 0.0003, 0.001, 0.003, 0.01)  # the first and last only if their neighbour is best
RATE_SEEDS, COMPARE_SEEDS, CONFIRM_SEEDS = range(2), range(10, 14), range(20, 24)
NEW_ACTIVATIONS = ("leaky", "swish", "mish")
ALONE = [Block(a, False, False) for a in NEW_ACTIVATIONS]
ORDER, POOLING = Block("relu", True, False), Block("relu", False, True)
Scores = dict[Block, list[float]]


def _experiment_3():
    """Experiment 0003's script, for its rule on whether networks learn equally well."""
    path = Path(__file__).parents[1] / "0003-training-device" / "run.py"
    spec = importlib.util.spec_from_file_location("run_training_device", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Durations:
    """How long trainings and timings take."""

    steps: int = 6000
    final_steps: int = 1500  # at a tenth of the learning rate
    check_steps: int = 1500
    timing_seconds: float = 3
    timing_repeats: int = 3


SMOKE = Durations(8, 2, 5, 0.3, 1)


@dataclass(frozen=True)
class Training:
    """One training, and the generations it is scored on."""

    block: Block
    size: tuple[int, int]
    rate: float
    seed: int
    steps: int
    final_steps: int
    scored_on: str
    device: str = "mps"

    @property
    def key(self) -> str:
        """What identifies the training in the log."""
        return json.dumps(asdict(self) | {"block": self.block.name}, sort_keys=True)


# Decision rules


def better(a: list[float], b: list[float]) -> bool:
    """Whether scores `a` are lower than `b`, seed by seed, by more than 3.2 standard errors."""
    if not all(map(math.isfinite, a)):
        return False
    if not all(map(math.isfinite, b)):
        return True
    gains = [y - x for x, y in zip(a, b, strict=True)]
    return statistics.mean(gains) > 3.2 * statistics.stdev(gains) / math.sqrt(len(gains))


def sign_of(growth: list[float]) -> str:
    """Hypothesis 3's answer, from how much larger the order's gain is in the deeper network, seed
    by seed. A training that diverged leaves it undecided."""
    zeros = [0.0] * len(growth)
    if not all(map(math.isfinite, growth)):
        return "undecided"
    return (
        "confirmed" if better(zeros, growth) else "wrong" if better(growth, zeros) else "undecided"
    )


def lowest(scores: Scores) -> Block:
    """The block with the lowest mean score."""
    return min(scores, key=lambda block: statistics.mean(scores[block]))


def pick(scores: Scores, cpu_speed: dict[Block, float]) -> Block:
    """The simplest block that the lowest one isn't better than, and among equals the fastest."""
    best = scores[lowest(scores)]
    equals = [block for block in scores if not better(best, scores[block])]
    return min(equals, key=lambda block: (block.changes, -cpu_speed[block]))


# Worker processes, which keep the training data loaded

_data: Datapoints
_generations: Path


def start_worker(run: Path, threads: int) -> None:
    """Load the training data and limit the CPU threads."""
    global _data, _generations
    _generations = run / "generations"
    _data = concatenate([load(k) for k in TRAINED_ON])
    torch.set_num_threads(threads)


def load(generation: int) -> Datapoints:
    """A generation's self-play positions."""
    return load_datapoints(_generations / f"{generation:04d}" / "datapoints.npz")


def new_network(block: Block, size: tuple[int, int], seed: int) -> VariantNet:
    """An untrained network on the CPU. The seed fixes its weights."""
    torch.manual_seed(seed)
    blocks, channels = size
    return VariantNet(NetworkShape(n=N, blocks=blocks, channels=channels, value_hidden=64), block)


def optimizer_for(network: VariantNet, rate: float) -> torch.optim.Optimizer:
    """AdamW with origin's weight decay. The network has to be on its device already."""
    return torch.optim.AdamW(network.parameters(), lr=rate, weight_decay=WEIGHT_DECAY)


def run_training(t: Training) -> dict:
    """Train one network, and give its losses on the generations it is scored on. The learning
    check scores on the CPU, so that only the training differs between devices."""
    network = new_network(t.block, t.size, t.seed).to(t.device)
    optimizer = optimizer_for(network, t.rate)
    train(network, optimizer, _data, t.steps, BATCH, t.seed, t.device)
    if t.final_steps:
        for group in optimizer.param_groups:
            group["lr"] = t.rate / 10
        train(network, optimizer, _data, t.final_steps, BATCH, t.seed + 1000, t.device)
    scoring_device = "cpu" if t.scored_on == "check" else t.device
    return score(network.to(scoring_device), SCORED_ON[t.scored_on], scoring_device)


def score(network: VariantNet, generations: Iterable[int], device: str) -> dict:
    """The network's mean policy and value loss over all positions of the generations. A loss that
    isn't a number counts as infinite."""
    network.eval()
    total = np.zeros(2)
    count = 0
    with torch.inference_mode():
        for generation in generations:
            data = load(generation)
            for start in range(0, len(data.values), 1024):
                rows = slice(start, start + 1024)
                logits, values = network(encode(data.boards[rows], N).to(device))
                size = len(values)
                policy, value = losses(
                    logits,
                    values,
                    torch.from_numpy(data.policies[rows]).to(device),
                    torch.from_numpy(data.values[rows].astype(np.float32)).to(device),
                )
                total += np.array([policy.item(), value.item()]) * size
                count += size
    policy, value = (x if math.isfinite(x) else math.inf for x in (total / count).tolist())
    return {"policy": policy, "value": value}


def time_worker(blocks: list[Block], size: tuple[int, int], seconds: float, repeats: int) -> dict:
    """Each block's median speed: training steps per second on the GPU, and positions per second
    on one CPU thread, evaluated one at a time as in self-play. The blocks take turns, and every
    repeat starts with another one, so that heat doesn't favour any."""
    rows = np.random.default_rng(0).choice(len(_data.values), 200, replace=False)
    positions = [position(board) for board in _data.boards[rows]]
    speeds: dict = {block: {"train": [], "cpu": []} for block in blocks}
    for repeat in range(repeats):
        shift = repeat * len(blocks) // repeats
        for block in blocks[shift:] + blocks[:shift]:
            network = new_network(block, size, 0).to("mps")
            optimizer = optimizer_for(network, 0.001)

            def steps(_, network=network, optimizer=optimizer) -> None:
                train(network, optimizer, _data, 5, BATCH, 0, "mps")

            evaluate = evaluator(new_network(block, size, 0).eval())
            speeds[block]["train"].append(5 * rate_of(steps, itertools.repeat(0), seconds))
            cycle = itertools.cycle(positions)
            speeds[block]["cpu"].append(rate_of(evaluate, cycle, seconds))
    return {b: {k: statistics.median(v) for k, v in s.items()} for b, s in speeds.items()}


def rate_of(function, arguments: Iterator, seconds: float) -> float:
    """Calls per second, after a warm-up of a fifth of the time."""
    for duration in (seconds / 5, seconds):
        calls, began = 0, time.perf_counter()
        while (elapsed := time.perf_counter() - began) < duration or not calls:
            function(next(arguments))
            calls += 1
    return calls / elapsed


def position(board: np.ndarray) -> Position:
    """The ongoing position of a stored board, which is seen from the side to move. X moves first,
    so X is to move when both sides have equally many marks."""
    mover = Mark.X if board.sum() == 0 else Mark.O
    cells = tuple(Mark(int(mark) * int(mover)) for mark in board)
    return Position(N, cells, Result.ONGOING)


# The experiment


class Experiment:
    """The three parts, their log and what it already holds."""

    def __init__(self, run: Path, out: Path, durations: Durations) -> None:
        self.run, self.durations = run, durations
        self.path = out / "log.jsonl"
        self.finished: dict[str, dict] = {}
        self.decided: dict = {}
        out.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                entry = json.loads(line)
                self.decided |= entry.get("decision", {})
                if "training" in entry:
                    key = json.dumps(entry["training"], sort_keys=True)
                    self.finished[key] = entry["losses"]

    # Log

    def log(self, **entry) -> None:
        """Add a line to the log and show it."""
        line = json.dumps(entry)
        with self.path.open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)

    def decide(self, **decision) -> None:
        """Log decisions, whose names may have underscores for spaces."""
        decision = {name.replace("_", " "): value for name, value in decision.items()}
        self.decided |= decision
        self.log(decision=decision)

    def need(self, part: int) -> None:
        """Stop unless a part is finished."""
        if not self.decided.get(f"part {part} finished"):
            raise SystemExit(f"part {part} has to finish first")

    # Measurements

    def run_trainings(self, trainings: list[Training]) -> Iterator[tuple[Training, dict]]:
        """Run trainings, four side by side at 4×16 and one at a time otherwise."""
        processes = 4 if all(t.size == SMALL for t in trainings) else 1
        context = multiprocessing.get_context("spawn")
        threads = 1 if processes > 1 else 4
        with ProcessPoolExecutor(processes, context, start_worker, (self.run, threads)) as pool:
            jobs = {pool.submit(run_training, t): t for t in trainings}
            try:
                for job in as_completed(jobs):
                    yield jobs[job], job.result()
            except BaseException:  # Ctrl-C too: otherwise the workers would finish the queue
                pool.terminate_workers()
                raise

    def results(self, trainings: list[Training]) -> list[dict]:
        """The losses of trainings, running only those that the log doesn't have yet."""
        missing = [t for t in trainings if t.key not in self.finished]
        if missing:
            for training, found in self.run_trainings(missing):
                self.finished[training.key] = found
                self.log(training=json.loads(training.key), losses=found)
        return [self.finished[t.key] for t in trainings]

    def totals(self, blocks: list[Block], size, rates: dict, seeds, scored_on: str) -> Scores:
        """Each block's policy loss plus value loss, seed by seed."""
        steps = self.durations.steps, self.durations.final_steps
        trainings = [
            Training(b, size, rates[b], s, *steps, scored_on) for b in blocks for s in seeds
        ]
        sums = [found["policy"] + found["value"] for found in self.results(trainings)]
        k = len(seeds)
        return {block: sums[i * k : (i + 1) * k] for i, block in enumerate(blocks)}

    def rates(self, blocks: list[Block]) -> dict[Block, float]:
        """Each block's best learning rate at 4×16, with one more tried beyond an edge."""
        found: dict = {block: {} for block in blocks}

        def best(block: Block) -> float:
            return min(found[block], key=found[block].get)

        def measure(rate_by_block: dict) -> None:
            chosen = list(rate_by_block)
            scores = self.totals(chosen, SMALL, rate_by_block, RATE_SEEDS, "tune")
            for block, values in scores.items():
                found[block][rate_by_block[block]] = statistics.mean(values)

        for rate in RATES[1:-1]:
            measure({block: rate for block in blocks})
        beyond = {RATES[1]: RATES[0], RATES[-2]: RATES[-1]}
        edges = {block: beyond[best(block)] for block in blocks if best(block) in beyond}
        if edges:
            measure(edges)
        rates = {block: best(block) for block in blocks}
        self.log(rates={block.name: rate for block, rate in rates.items()})
        return rates

    def compared(self, blocks: list[Block]) -> Scores:
        """The scores of blocks at 4×16, each at its best learning rate."""
        return self.totals(blocks, SMALL, self.rates(blocks), COMPARE_SEEDS, "compare")

    def time_blocks(self, blocks: list[Block], size: tuple[int, int]) -> dict:
        """The speeds of blocks, measured together in one process of its own."""
        d = self.durations
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(1, context, start_worker, (self.run, 1)) as pool:
            arguments = (blocks, size, d.timing_seconds, d.timing_repeats)
            return pool.submit(time_worker, *arguments).result()

    def cpu_speeds(self, blocks: list[Block], size: tuple[int, int]) -> dict[Block, float]:
        """Log the blocks' speeds, and give the one on the CPU."""
        speeds = self.time_blocks(blocks, size)
        self.log(speeds={b.name: s for b, s in speeds.items()}, size=size)
        return {block: s["cpu"] for block, s in speeds.items()}

    def summarise(self, scores: Scores, size: tuple[int, int]) -> None:
        """Log every block's mean score and its gain over origin's block, and whether that gain is
        smaller than the largest gap between the devices in the learning check."""
        gap = self.decided.get("device gap", 0)
        for block, values in scores.items():
            gains = [o - v for o, v in zip(scores[ORIGIN], values, strict=True)]
            gain = statistics.mean(gains)
            self.log(
                summary=block.name,
                size=size,
                score=statistics.mean(values),
                gain=gain,
                standard_error=statistics.stdev(gains) / 2 if math.isfinite(gain) else None,
                better=better(values, scores[ORIGIN]),
                within_device_gap=abs(gain) < gap,
            )

    # Parts

    def learning_check(self) -> None:
        """Train three networks that cover every new piece on both devices, and stop if the GPU's
        learn worse by 0003's rule."""
        verdict = _experiment_3().verdict
        gaps, failed = [], False
        for activation in NEW_ACTIVATIONS:
            block = Block(activation, before=True, pooling=True)
            for seeds in (range(3), range(6)):
                trainings = [
                    Training(block, SMALL, 0.001, s, self.durations.check_steps, 0, "check", device)
                    for device in ("cpu", "mps")
                    for s in seeds
                ]
                found = self.results(trainings)
                if not all(math.isfinite(loss) for x in found for loss in x.values()):
                    raise SystemExit(f"a learning check of {block.name} diverged: find the cause")
                cpu, gpu = found[: len(seeds)], found[len(seeds) :]
                verdicts = {
                    loss: verdict([x[loss] for x in cpu], [x[loss] for x in gpu])
                    for loss in ("policy", "value")
                }
                if "unclear" not in verdicts.values():
                    break
            means = [statistics.mean(x["policy"] + x["value"] for x in side) for side in (cpu, gpu)]
            gaps.append(abs(means[1] - means[0]))
            failed |= "worse" in verdicts.values()
            self.log(learning_check=block.name, verdicts=verdicts, cpu=means[0], gpu=means[1])
        if failed:
            raise SystemExit("networks learn worse on the GPU: find the cause before going on")
        self.decide(device_gap=max(gaps))

    def part_1(self) -> None:
        """One change at a time."""
        self.learning_check()
        blocks = [ORIGIN, *ALONE, ORDER, POOLING]
        self.cpu_speeds(blocks, SMALL)
        scores = self.compared(blocks)
        self.summarise(scores, SMALL)
        helped = {block: better(scores[block], scores[ORIGIN]) for block in blocks}
        self.decide(
            hypothesis_1="confirmed" if any(helped[block] for block in ALONE) else "wrong",
            hypothesis_2="confirmed" if helped[POOLING] else "wrong",
            part_1_finished=True,
        )

    def part_2(self) -> None:
        """Every combination of the best new activation, the order and global pooling."""
        self.need(1)
        alone = self.compared([ORIGIN, *ALONE, ORDER, POOLING])
        new = lowest({block: alone[block] for block in ALONE})
        blocks = [
            Block(*parts)
            for parts in itertools.product(("relu", new.activation), (False, True), (False, True))
        ]
        scores = self.compared(blocks)

        helps = {block: better(alone[block], alone[ORIGIN]) for block in (new, ORDER, POOLING)}
        expected = Block(new.activation if helps[new] else "relu", helps[ORDER], helps[POOLING])
        rivals = [block for block in blocks if better(scores[block], scores[expected])]
        if rivals:
            again = [expected, *rivals]
            fresh = self.totals(again, SMALL, self.rates(again), CONFIRM_SEEDS, "compare")
            rivals = [block for block in rivals if better(fresh[block], fresh[expected])]
        self.decide(
            expected_best=expected.name,
            better_than_expected=[block.name for block in rivals],
            hypothesis_4="wrong" if rivals else "confirmed",
        )

        winner = pick(scores, self.cpu_speeds(blocks, SMALL))
        if rivals:
            others = [
                Block(a, winner.before, winner.pooling)
                for a in NEW_ACTIVATIONS
                if a != new.activation
            ]
            scores |= self.compared(others)
            winner = pick(scores, self.cpu_speeds(list(scores), SMALL))
        self.summarise(scores, SMALL)
        self.decide(winner_at_4x16=winner.name, winner=asdict(winner), part_2_finished=True)

    def part_3(self) -> None:
        """The winner and the order in a deeper network."""
        self.need(2)
        winner = Block(**self.decided["winner"])
        blocks = list(dict.fromkeys([ORIGIN, ORDER, winner]))

        def deep(chosen: list[Block]) -> Scores:
            return self.totals(chosen, DEEP, self.rates(chosen), COMPARE_SEEDS, "compare")

        scores, small = deep(blocks), self.compared([ORIGIN, ORDER])
        growth = [
            (deep_origin - deep_order) - (small_origin - small_order)
            for deep_origin, deep_order, small_origin, small_order in zip(
                scores[ORIGIN], scores[ORDER], small[ORIGIN], small[ORDER], strict=True
            )
        ]
        answer = sign_of(growth)
        self.decide(hypothesis_3=answer)
        swapped = Block(winner.activation, True, winner.pooling)
        if answer == "confirmed" and swapped not in scores:
            scores |= deep([swapped])

        speeds = self.cpu_speeds(list(scores), DEEP)
        self.summarise(scores, DEEP)
        ahead = {b: values for b, values in scores.items() if better(values, scores[ORIGIN])}
        chosen = ORIGIN
        if ahead:
            best = ahead[lowest(ahead)]
            chosen = max((b for b in ahead if not better(best, ahead[b])), key=speeds.get)
        self.decide(
            chosen_block=chosen.name,
            waits_for_matches=speeds[chosen] < 0.8 * speeds[ORIGIN],
            part_3_finished=True,
        )


def current_setup(smoke: bool) -> dict:
    """What has to stay the same for trainings to be comparable: the mode, the code that trains
    and PyTorch."""
    root = Path(__file__).parents[3]
    files = [Path(__file__), Path(__file__).with_name("blocks.py")]
    for folder in ("src/ox_zero/ai/alphazero", "src/ox_zero_train"):
        files += sorted((root / folder).glob("*.py"))
    code = hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest()
    return {"smoke": smoke, "code": code, "torch": torch.__version__}


def check_setup(path: Path, setup: dict, accept_changes: bool) -> None:
    """Stop if a log was last continued with another setup. Changed code or another PyTorch can be
    accepted, but a smoke run never mixes with a real one."""
    if not path.exists():
        return
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    last = [entry["setup"] for entry in entries if "setup" in entry][-1]
    if last["smoke"] != setup["smoke"]:
        raise SystemExit(f"{path} mixes a smoke run with a real one: use another folder")
    changed = [name for name in setup if setup[name] != last[name]]
    if changed and not accept_changes:
        raise SystemExit(f"{' and '.join(changed)} changed since {path} was last continued")


def main() -> None:
    """Read the arguments and run one part."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("part", type=int, choices=(1, 2, 3))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--accept-changes", action="store_true")
    args = parser.parse_args()
    setup = current_setup(args.smoke)
    check_setup(args.out / "log.jsonl", setup, args.accept_changes)
    experiment = Experiment(args.run, args.out, SMOKE if args.smoke else Durations())
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
    ).stdout.strip()
    experiment.log(part=args.part, commit=commit, setup=setup, time=time.time())
    for name in (signal.SIGTERM, signal.SIGHUP):  # being killed also has to stop the workers
        if signal.getsignal(name) is not signal.SIG_IGN:  # nohup ignores SIGHUP on purpose
            signal.signal(name, signal.default_int_handler)
    try:
        [experiment.part_1, experiment.part_2, experiment.part_3][args.part - 1]()
    except KeyboardInterrupt:
        raise SystemExit("stopped: start the same part again to continue") from None
    experiment.log(part=args.part, ended=time.time())


if __name__ == "__main__":
    main()
