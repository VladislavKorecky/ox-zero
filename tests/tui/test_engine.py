"""Engine client tests, run against the real `ox-zero` command.

Expected values come from docs/design/cli.md#status and #errors.
"""

import asyncio
import contextlib
import os
import time
from importlib import metadata

import pytest

from ox_zero_tui.engine import EngineClient, EngineError, Report, Status

ENGINE = EngineClient(["ox-zero"])


def test_status_of_the_empty_board() -> None:
    status = asyncio.run(ENGINE.status(()))
    assert status.result == "ongoing"
    assert status.to_move == "x"
    assert len(status.legal) == 144
    assert (0, 0) in status.legal and (11, 11) in status.legal


def test_status_after_moves() -> None:
    status = asyncio.run(ENGINE.status(((5, 5), (5, 6))))
    assert status.to_move == "x"
    assert (5, 5) not in status.legal
    assert len(status.legal) == 142


def test_status_of_a_won_game() -> None:
    # X, O beside it, X beyond the O: `X O X` in row 5.
    status = asyncio.run(ENGINE.status(((5, 5), (5, 6), (5, 7))))
    assert status == Status(result="x_wins", to_move=None, legal=frozenset())


def test_engine_errors_carry_their_code() -> None:
    with pytest.raises(EngineError) as error:
        asyncio.run(ENGINE.status(((5, 5), (5, 5))))
    assert error.value.code == "illegal_move"


def test_a_missing_engine_command_is_an_engine_error() -> None:
    with pytest.raises(EngineError):
        asyncio.run(EngineClient(["ox-zero-does-not-exist"]).status(()))


def test_output_that_is_not_an_answer_is_an_engine_error() -> None:
    with pytest.raises(EngineError):
        asyncio.run(EngineClient(["echo", "hello"]).status(()))


def answering(line: str) -> EngineClient:
    """A fake engine that prints `line` whatever it is asked."""
    return EngineClient(["sh", "-c", f"printf '%s\\n' '{line}'", "fake-engine"])


@pytest.mark.parametrize(
    "line",
    [
        '{"final": true, "status": "ongoing"}',  # fields missing
        '{"final": true, "status": "ongoing", "to_move": "x", "legal": 5}',  # wrong type
        '{"final": true, "error": "oops"}',  # error that isn't an object
        '{"final": true, "error": {}}',  # error without code and message
        '{"final": true, "status": "ongoing", "to_move": 1, "legal": []}',
        '{"final": true, "status": "ongoing", "legal": []}',  # to_move missing
        '{"final": true, "status": "ongoing", "to_move": "x", "legal": [[5.9, 5]]}',
        '{"final": true, "status": "ongoing", "to_move": "x", "legal": [[5, 5, 5]]}',
        '{"final": true, "status": "ongoing", "to_move": "x", "legal": {"12": 1}}',
    ],
)
def test_an_answer_of_the_wrong_shape_is_an_engine_error(line: str) -> None:
    with pytest.raises(EngineError):
        asyncio.run(answering(line).status(()))


def test_no_answer_reports_the_exit_code() -> None:
    engine = EngineClient(["sh", "-c", "echo crashed; echo ' ' >&2; exit 7", "fake-engine"])
    with pytest.raises(EngineError) as error:
        asyncio.run(engine.status(()))
    assert "crashed" in error.value.message
    assert "7" in error.value.message


# --- analyse -------------------------------------------------------------------------------


async def collect(engine: EngineClient, moves, count: int) -> list[Report]:
    """Run an analysis until it has sent `count` reports or ended, then cancel it."""
    reports: list[Report] = []
    done = asyncio.Event()

    def on_report(report: Report) -> None:
        reports.append(report)
        if len(reports) >= count:
            done.set()

    task = asyncio.create_task(engine.analyse(moves, on_report))
    waiter = asyncio.create_task(done.wait())
    await asyncio.wait([task, waiter], timeout=10, return_when=asyncio.FIRST_COMPLETED)
    task.cancel()
    waiter.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    return reports


def test_analyse_streams_progress_reports() -> None:
    reports = asyncio.run(collect(ENGINE, ((5, 5),), 2))
    assert len(reports) == 2
    report = reports[-1]
    assert report.final is False
    assert report.status == "ongoing"
    assert -1 <= report.eval <= 1
    assert report.best == report.line[0] == report.moves[0].move
    assert report.sims >= 1
    assert len(report.moves) == 143
    visits = [stat.visits for stat in report.moves]
    assert visits == sorted(visits, reverse=True)
    assert sum(stat.prob for stat in report.moves) == pytest.approx(1)


def test_analyse_of_a_finished_game_is_one_final_answer() -> None:
    reports = asyncio.run(collect(ENGINE, ((5, 5), (5, 6), (5, 7)), 2))
    assert reports == [
        Report(
            final=True,
            status="x_wins",
            eval=1.0,
            best=None,
            line=(),
            sims=None,
            time=None,
            moves=(),
        )
    ]


def test_analyse_errors_are_raised() -> None:
    with pytest.raises(EngineError) as error:
        asyncio.run(collect(ENGINE, ((5, 5), (5, 5)), 1))
    assert error.value.code == "illegal_move"


@pytest.mark.parametrize(
    "line",
    [
        '{"final": false, "status": "ongoing", "eval": "high"}',
        '{"final": false, "status": "ongoing", "eval": NaN}',
        '{"final": false, "status": "ongoing", "eval": Infinity}',
        '{"final": false, "status": "ongoing", "eval": 1' + "0" * 400 + "}",
        '{"final": false, "status": "ongoing", "eval": 1' + "0" * 5000 + "}",
    ],
)
def test_analyse_rejects_reports_of_the_wrong_shape(line: str) -> None:
    with pytest.raises(EngineError):
        asyncio.run(collect(answering(line), (), 1))


def test_cancelling_an_analysis_ends_the_whole_engine_process_group(tmp_path) -> None:
    # A wrapper that keeps running while the real engine is its child, as `uvx` does.
    pid_file = tmp_path / "pid"
    wrapper = ["sh", "-c", f'ox-zero "$@" & echo $! > {pid_file}; wait', "wrapper"]
    asyncio.run(collect(EngineClient(wrapper), (), 1))
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(pid)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_an_output_line_over_the_limit_is_an_engine_error() -> None:
    engine = EngineClient(["sh", "-c", "head -c 2000000 /dev/zero | tr '\\0' x; echo", "huge"])
    with pytest.raises(EngineError):
        asyncio.run(collect(engine, (), 1))


# --- version -------------------------------------------------------------------------------


def test_version_is_what_the_engine_prints() -> None:
    assert asyncio.run(ENGINE.version()) == f"ox-zero {metadata.version('ox-zero')}"


def test_only_the_last_line_is_the_version() -> None:
    engine = EngineClient(["sh", "-c", "echo building...; echo; echo 'ox-zero 9.9.9'", "noisy"])
    assert asyncio.run(engine.version()) == "ox-zero 9.9.9"


@pytest.mark.parametrize(
    "command",
    [
        ["sh", "-c", "echo 'usage: ox-zero' >&2; exit 2", "old-build"],  # no --version yet
        ["sh", "-c", "exit 0", "silent-build"],
        ["ox-zero-does-not-exist"],
    ],
)
def test_a_build_without_a_version_has_none(command: list[str]) -> None:
    assert asyncio.run(EngineClient(command).version()) is None
