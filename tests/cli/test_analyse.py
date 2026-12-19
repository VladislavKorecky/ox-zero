"""CLI tests for `analyse` and for stopping searches. Expected values come from
docs/design/cli.md (#analyse, #progress-reports and #stopping).

In-process tests stop a search with a test engine that sends a stop signal to its own process
after a set number of simulations. Subprocess tests send real signals from outside.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from cli_requests import with_engine
from random_engine import RandomEngine

from ox_zero.cli import main

WON_BY_O = "XOX/O__/___"  # O moved last and the board has a pattern.


class SelfStoppingEngine:
    """Random answers, but each simulation takes `delay` seconds and the `stop_after`-th
    sends `signum` to this process, as Ctrl-C or SIGTERM from outside would."""

    def __init__(self, stop_after: int, delay: float = 0.0, signum=signal.SIGINT) -> None:
        self.stop_after = stop_after
        self.delay = delay
        self.signum = signum

    def start(self, position, seed):
        engine = self
        search = RandomEngine().start(position, seed)

        class Search:
            steps = 0

            def step(self) -> None:
                search.step()
                time.sleep(engine.delay)
                self.steps += 1
                if self.steps == engine.stop_after:
                    os.kill(os.getpid(), engine.signum)

            def snapshot(self):
                return search.snapshot()

        return Search()


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    """A stopped search leaves the default handlers behind; give pytest its own back."""
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def run(capsys, *argv: str, engine) -> tuple[int, str]:
    """Answer the request with `engine` registered as `test`."""
    code = main(with_engine(argv), engines={"test": engine})
    return code, capsys.readouterr().out


def run_json(capsys, *argv: str, engine) -> tuple[int, list[dict]]:
    code, out = run(capsys, *argv, "--format", "json", engine=engine)
    return code, [json.loads(line) for line in out.splitlines()]


def blocks(out: str) -> list[str]:
    """The text blocks of an output, each without its closing blank line."""
    assert out.endswith("\n\n")
    return out[:-2].split("\n\n")


# --- analyse, stopped from inside ------------------------------------------------------------


def test_stop_signal_ends_analyse_with_the_final_answer(capsys) -> None:
    code, lines = run_json(capsys, "analyse", "--verbosity", "2", engine=SelfStoppingEngine(5))
    assert code == 0
    final = lines[-1]
    assert final["final"] is True
    # The engine finishes the simulation it is in, then answers.
    assert final["sims"] == 5
    assert all(line["final"] is False for line in lines[:-1])


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_stop_signal_ends_move_with_the_best_move_so_far(capsys, signum) -> None:
    engine = SelfStoppingEngine(3, signum=signum)
    code, lines = run_json(capsys, "move", "--verbosity", "2", "--sims", "1000", engine=engine)
    assert code == 0
    assert len(lines) == 1  # move prints no progress reports
    assert lines[0]["final"] is True
    assert lines[0]["sims"] == 3


def test_progress_reports_carry_the_full_answer(capsys) -> None:
    engine = SelfStoppingEngine(40, delay=0.002)
    _, lines = run_json(capsys, "analyse", "--interval", "10", "--verbosity", "2", engine=engine)
    reports = lines[:-1]
    assert len(reports) >= 2
    keys = ["final", "best", "eval", "status", "line", "sims", "time", "moves"]
    for line in lines:
        assert list(line) == keys
    # Each report is a fresh snapshot of the growing search, never more than the final one.
    sims = [line["sims"] for line in lines]
    assert sims == sorted(sims)
    assert sims[0] >= 1


def test_progress_reports_in_text(capsys) -> None:
    engine = SelfStoppingEngine(40, delay=0.002)
    code, out = run(capsys, "analyse", "--interval", "10", "--seed", "3", engine=engine)
    assert code == 0
    *reports, final = blocks(out)
    assert len(reports) >= 2
    assert final.startswith("= ")
    best = final.split("\n")[0][2:]
    for report in reports:
        # The random engine picks its move up front, so every report agrees with the answer.
        assert report == f"~ {best}\n  eval +0.00\n  status ongoing"


def test_analyse_verbosity_0(capsys) -> None:
    engine = SelfStoppingEngine(20, delay=0.002)
    code, out = run(capsys, "analyse", "--interval", "5", "--verbosity", "0", engine=engine)
    assert code == 0
    for block in blocks(out):
        assert "\n" not in block  # just the move


def test_reports_wait_for_the_interval(capsys) -> None:
    # 5 simulations of 2 ms each end long before the first report is due.
    engine = SelfStoppingEngine(5, delay=0.002)
    _, lines = run_json(capsys, "analyse", "--interval", "100000", engine=engine)
    assert len(lines) == 1


@pytest.mark.parametrize(
    ("verbosity", "expected"),
    [("0", "= o_wins\n\n"), ("1", "= o_wins\n  eval -1.00\n\n")],
)
def test_analyse_in_a_finished_game_answers_at_once(capsys, verbosity, expected) -> None:
    # An engine that would stop at once must never be started.
    engine = SelfStoppingEngine(1)
    code, out = run(
        capsys, "analyse", "--position", WON_BY_O, "--verbosity", verbosity, engine=engine
    )
    assert (code, out) == (0, expected)


@pytest.mark.parametrize(
    "argv",
    [
        ["analyse", "--sims", "5"],  # move's limits aren't analyse's flags
        ["analyse", "--time", "5"],
        ["analyse", "--interval", "0"],
        ["analyse", "--interval", "x"],
        ["analyse", "--interval", "5", "--interval", "6"],
        ["analyse", "--verbosity", "3"],
    ],
)
def test_analyse_usage_errors(capsys, argv) -> None:
    code, lines = run_json(capsys, *argv, engine=SelfStoppingEngine(1))
    assert code == 2
    assert lines == [lines[0]]
    assert lines[0]["error"]["code"] == "usage_error"


def test_analyse_checks_the_position(capsys) -> None:
    code, lines = run_json(capsys, "analyse", "--position", "X", engine=SelfStoppingEngine(1))
    assert code == 3
    assert lines[0]["error"]["code"] == "invalid_position"


def test_analyse_help(capsys) -> None:
    assert main(["analyse", "--help"]) == 0
    assert "--interval" in capsys.readouterr().out


def test_signal_handlers_are_restored_after_an_unstopped_search(capsys) -> None:
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    run(capsys, "move", "--sims", "1", engine=RandomEngine())
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before


# --- Real signals from outside ---------------------------------------------------------------

# Runs the CLI with an engine whose every simulation announces itself on stderr and then takes
# DELAY seconds, so a test knows the search is running and can signal it mid-simulation.
SCRIPT = """
import sys, time
sys.path.insert(0, TESTS_DIR)
from random_engine import RandomEngine
from ox_zero.cli import main

DELAY = float(sys.argv.pop(1))

class Search:
    def __init__(self, inner):
        self.inner = inner
    def step(self):
        self.inner.step()
        sys.stderr.write("step\\n")
        sys.stderr.flush()
        time.sleep(DELAY)
    def snapshot(self):
        return self.inner.snapshot()

class Engine:
    def start(self, position, seed):
        return Search(RandomEngine().start(position, seed))

sys.exit(main(engines={"test": Engine()}))
""".replace("TESTS_DIR", repr(str(Path(__file__).parents[1])))


def spawn(delay: float, *argv: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", SCRIPT, str(delay), *with_engine(argv)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_for_search(process: subprocess.Popen) -> None:
    assert process.stderr.readline() == "step\n"


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_first_signal_answers_and_exits_with_0(signum) -> None:
    process = spawn(0.01, "analyse", "--interval", "5")
    wait_for_search(process)
    process.send_signal(signum)
    out, _ = process.communicate(timeout=10)
    assert process.returncode == 0
    assert blocks(out)[-1].startswith("= ")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (signal.SIGINT, signal.SIGINT),
        (signal.SIGTERM, signal.SIGTERM),
        (signal.SIGINT, signal.SIGTERM),
    ],
)
def test_second_signal_kills_without_an_answer(first, second) -> None:
    # Each simulation takes a minute, so the first signal can't end the search in time.
    process = spawn(60, "move", "--format", "json")
    wait_for_search(process)
    process.send_signal(first)
    # Two pending signals of one kind merge into one, so keep sending until the second lands.
    deadline = time.monotonic() + 10
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
        process.send_signal(second)
    out, _ = process.communicate(timeout=10)
    assert process.returncode == -second  # killed by the signal itself
    assert out == ""


def test_closed_stdout_ends_analyse_quietly() -> None:
    process = spawn(0.001, "analyse", "--interval", "1")
    wait_for_search(process)
    process.stdout.readline()
    process.stdout.close()  # the reader leaves
    _, err = process.communicate(timeout=10)
    assert process.returncode == 0
    assert "Traceback" not in err


# --- Review regressions --------------------------------------------------------------------


def test_signal_during_a_report_starts_no_further_simulation(capsys) -> None:
    class StopWhileReporting:
        """Each simulation takes 2 ms; the first snapshot, taken for a report, signals."""

        def start(self, position, seed):
            search = RandomEngine().start(position, seed)

            class Search:
                signalled = False

                def step(self) -> None:
                    search.step()
                    time.sleep(0.002)

                def snapshot(self):
                    if not self.signalled:
                        self.signalled = True
                        os.kill(os.getpid(), signal.SIGINT)
                    return search.snapshot()

            return Search()

    argv = ("analyse", "--interval", "1", "--verbosity", "2")
    code, lines = run_json(capsys, *argv, engine=StopWhileReporting())
    assert code == 0
    report, final = lines
    assert final["sims"] == report["sims"]


def test_stopped_search_leaves_the_default_handlers(capsys) -> None:
    # The process is about to exit; a second signal must still kill it, not raise in Python.
    run(capsys, "move", "--sims", "100", engine=SelfStoppingEngine(1))
    assert signal.getsignal(signal.SIGINT) is signal.SIG_DFL
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_clocks_start_after_the_engine_starts(capsys) -> None:
    class SlowStart:
        def start(self, position, seed):
            time.sleep(0.3)
            return RandomEngine().start(position, seed)

    argv = ("move", "--time", "50", "--verbosity", "2")
    _, lines = run_json(capsys, *argv, engine=SlowStart())
    assert 50 <= lines[0]["time"] < 300


def test_inherited_ignore_is_respected() -> None:
    # Shells start background jobs with SIGINT ignored, so a Ctrl-C meant for the foreground
    # job reaches them harmlessly; the search must keep ignoring it.
    process = subprocess.Popen(
        [sys.executable, "-c", SCRIPT, "0.01", *with_engine(["analyse", "--interval", "5"])],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
    )
    wait_for_search(process)
    process.send_signal(signal.SIGINT)
    time.sleep(0.3)
    assert process.poll() is None  # still searching
    process.send_signal(signal.SIGTERM)  # the other stop signal still works
    out, _ = process.communicate(timeout=10)
    assert process.returncode == 0
    assert blocks(out)[-1].startswith("= ")
