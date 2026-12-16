"""App tests driven through Textual's Pilot against the real `ox-zero` command.

Expected behaviour comes from docs/design/tui.md.
"""

import asyncio

from ox_zero_tui.app import OxZeroApp
from ox_zero_tui.board import Board
from ox_zero_tui.move_list import MoveList


def run(test, engine: list[str] | None = None) -> None:
    """Run an async test body against a fresh app."""

    async def body() -> None:
        app = OxZeroApp(engine or ["ox-zero"])
        async with app.run_test(size=(100, 30)) as pilot:
            await settle(app, pilot)
            await test(app, pilot)

    asyncio.run(body())


async def settle(app, pilot) -> None:
    """Wait until the engine has answered and the screen has redrawn."""
    await app.workers.wait_for_complete()
    await pilot.pause()


async def click(app, pilot, cell: tuple[int, int]) -> None:
    await pilot.click(Board, offset=app.query_one(Board).offset_of(cell))
    await settle(app, pilot)


async def press(app, pilot, *keys: str) -> None:
    await pilot.press(*keys)
    await settle(app, pilot)


def status_text(app) -> str:
    return str(app.query_one("#status").content)


def test_starts_on_the_empty_board_with_x_to_move() -> None:
    async def test(app, pilot) -> None:
        assert app.query_one(Board).board_size == 12
        assert app.query_one(Board).marks == {}
        assert status_text(app) == "X to move"

    run(test)


def test_clicking_an_empty_cell_plays_there() -> None:
    async def test(app, pilot) -> None:
        await click(app, pilot, (5, 5))
        await click(app, pilot, (5, 6))
        assert app.query_one(Board).marks == {(5, 5): "x", (5, 6): "o"}
        assert app.query_one(Board).last_move == (5, 6)
        assert status_text(app) == "X to move"

    run(test)


def test_clicking_an_occupied_cell_does_nothing() -> None:
    async def test(app, pilot) -> None:
        await click(app, pilot, (5, 5))
        await click(app, pilot, (5, 5))
        assert app.history.moves == ((5, 5),)
        assert status_text(app) == "O to move"

    run(test)


def test_a_pattern_ends_the_game() -> None:
    async def test(app, pilot) -> None:
        for cell in [(5, 5), (5, 6), (5, 7)]:
            await click(app, pilot, cell)
        assert status_text(app) == "X wins"
        await click(app, pilot, (0, 0))
        assert app.history.moves == ((5, 5), (5, 6), (5, 7))

    run(test)


def test_keys_step_through_the_history() -> None:
    async def test(app, pilot) -> None:
        for cell in [(5, 5), (5, 6), (6, 6)]:
            await click(app, pilot, cell)
        await press(app, pilot, "left")
        assert app.query_one(Board).marks == {(5, 5): "x", (5, 6): "o"}
        assert status_text(app) == "X to move"
        await press(app, pilot, "home")
        assert app.query_one(Board).marks == {}
        await press(app, pilot, "right")
        assert app.history.cursor == 1
        await press(app, pilot, "end")
        assert app.history.cursor == 3

    run(test)


def test_playing_from_an_earlier_position_truncates_the_history() -> None:
    async def test(app, pilot) -> None:
        for cell in [(5, 5), (5, 6), (6, 6)]:
            await click(app, pilot, cell)
        await press(app, pilot, "left", "left")
        await click(app, pilot, (0, 0))
        assert app.history.moves == ((5, 5), (0, 0))

    run(test)


def test_new_game_clears_the_board() -> None:
    async def test(app, pilot) -> None:
        await click(app, pilot, (5, 5))
        await press(app, pilot, "n")
        assert app.history.moves == ()
        assert status_text(app) == "X to move"

    run(test)


def test_an_engine_failure_is_shown_and_blocks_moves() -> None:
    async def test(app, pilot) -> None:
        assert status_text(app).startswith("Engine error")
        await click(app, pilot, (5, 5))
        assert app.history.moves == ()

    run(test, engine=["ox-zero-does-not-exist"])


def test_clicking_a_move_in_the_list_jumps_there() -> None:
    async def test(app, pilot) -> None:
        for cell in [(5, 5), (5, 6), (6, 6)]:
            await click(app, pilot, cell)
        moves = app.query_one(MoveList)
        await pilot.click(MoveList, offset=moves.offset_of(2))
        await settle(app, pilot)
        assert app.history.cursor == 2
        assert app.history.moves == ((5, 5), (5, 6), (6, 6))

    run(test)


def test_stepping_past_either_end_asks_the_engine_nothing(tmp_path) -> None:
    log = tmp_path / "requests"
    engine = ["sh", "-c", f'echo request >> {log}; exec ox-zero "$@"', "counting-engine"]

    async def test(app, pilot) -> None:
        await press(app, pilot, "left")
        assert log.read_text().count("request") == 1
        await click(app, pilot, (5, 5))
        await press(app, pilot, "right")
        assert log.read_text().count("request") == 2
        assert status_text(app) == "O to move"

    run(test, engine=engine)


UNKNOWN_RESULT = '{"final": true, "status": "resigned", "to_move": null, "legal": []}'


def test_an_unknown_result_is_shown_as_the_engine_wrote_it() -> None:
    async def test(app, pilot) -> None:
        assert status_text(app) == "Result: resigned"

    run(test, engine=["sh", "-c", f"printf '%s\\n' '{UNKNOWN_RESULT}'", "fake-engine"])


def test_engine_output_is_shown_as_plain_text() -> None:
    async def test(app, pilot) -> None:
        assert "[/bold]" in status_text(app)

    run(test, engine=["sh", "-c", "echo 'boom [/bold]' >&2; exit 1", "fake-engine"])


async def hover(app, pilot, cell: tuple[int, int]) -> None:
    await pilot.hover(Board, offset=app.query_one(Board).offset_of(cell))
    await pilot.pause()


def test_hovering_a_legal_cell_previews_the_movers_mark() -> None:
    async def test(app, pilot) -> None:
        await hover(app, pilot, (3, 3))
        assert app.query_one(Board).preview == ((3, 3), "x")
        await click(app, pilot, (3, 3))
        await hover(app, pilot, (3, 4))
        assert app.query_one(Board).preview == ((3, 4), "o")

    run(test)


def test_hovering_an_occupied_cell_previews_nothing() -> None:
    async def test(app, pilot) -> None:
        await click(app, pilot, (3, 3))
        await hover(app, pilot, (3, 3))
        assert app.query_one(Board).preview is None

    run(test)


def test_a_finished_game_previews_nothing() -> None:
    async def test(app, pilot) -> None:
        for cell in [(5, 5), (5, 6), (5, 7)]:
            await click(app, pilot, cell)
        await hover(app, pilot, (0, 0))
        assert app.query_one(Board).preview is None

    run(test)


def test_leaving_the_board_ends_the_preview() -> None:
    async def test(app, pilot) -> None:
        await hover(app, pilot, (3, 3))
        await pilot.hover(MoveList)
        await pilot.pause()
        assert app.query_one(Board).preview is None

    run(test)


def test_the_preview_is_drawn_and_follows_the_shown_position() -> None:
    async def test(app, pilot) -> None:
        board = app.query_one(Board)
        await click(app, pilot, (3, 3))
        await hover(app, pilot, (4, 4))
        assert board.render_cell((4, 4), board.preview) == (" O ", "dim on #3a3f4b")
        assert board.render_cell((4, 5), board.preview) == (" · ", "dim")
        await press(app, pilot, "left")
        assert board.render_cell((4, 4), board.preview) == (" X ", "dim on #3a3f4b")

    run(test)
