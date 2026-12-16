"""Engine client tests, run against the real `ox-zero` command.

Expected values come from docs/design/cli.md#status and #errors.
"""

import asyncio

import pytest

from ox_zero_tui.engine import EngineClient, EngineError, Status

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
