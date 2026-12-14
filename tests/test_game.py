"""Game layer tests. Expected values come from docs/game-rules.md and docs/game-model.md."""

import dataclasses

import pytest

from ox_zero.game import (
    IllegalMoveError,
    InvalidPositionError,
    Mark,
    Result,
    empty_position,
    from_row_col,
    legal_moves,
    parse_move,
    parse_position,
    play,
    ply,
    to_move,
    to_row_col,
)

X, O, E = Mark.X, Mark.O, Mark.EMPTY  # noqa: E741


def play_all(n: int, moves: list[tuple[int, int]]):
    position = empty_position(n)
    for row, col in moves:
        position = play(position, from_row_col(row, col, n))
    return position


# --- Coordinates ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "col", "n", "index"),
    [
        (0, 0, 12, 0),
        (0, 11, 12, 11),
        (1, 0, 12, 12),
        (5, 6, 12, 66),
        (11, 11, 12, 143),
        (2, 1, 3, 7),
    ],
)
def test_flat_index_is_row_times_n_plus_col(row: int, col: int, n: int, index: int) -> None:
    assert from_row_col(row, col, n) == index
    assert to_row_col(index, n) == (row, col)


# --- Empty position ------------------------------------------------------------------------


def test_empty_position() -> None:
    position = empty_position(12)
    assert position.n == 12
    assert position.cells == (E,) * 144
    assert position.result is Result.ONGOING
    assert ply(position) == 0
    assert to_move(position) is X
    assert legal_moves(position) == tuple(range(144))


@pytest.mark.parametrize("n", [-1, 0, 1, 2])
def test_empty_position_rejects_boards_smaller_than_3(n: int) -> None:
    with pytest.raises(InvalidPositionError):
        empty_position(n)


# --- Parsing positions ---------------------------------------------------------------------


def test_parse_reads_cells_in_flat_index_order() -> None:
    position = parse_position("X_O/___/___")
    assert position.n == 3
    assert position.cells == (X, E, O, E, E, E, E, E, E)


def test_parse_accepts_lowercase_and_ignores_other_characters() -> None:
    assert parse_position("x _ o\n1-2-3 _ _ _\n___ ...").cells == parse_position("X_O______").cells


def test_parse_reads_board_size_from_cell_count() -> None:
    assert parse_position("_" * 16).n == 4
    assert parse_position("_" * 144).n == 12


@pytest.mark.parametrize("text", ["", "____", "_" * 8, "_" * 10, "_" * 15, "XO"])
def test_parse_rejects_cell_counts_that_are_not_a_square_of_at_least_9(text: str) -> None:
    with pytest.raises(InvalidPositionError):
        parse_position(text)


@pytest.mark.parametrize("text", ["XX_/___/___", "O__/___/___", "XO_/O__/___"])
def test_parse_rejects_mark_counts_that_leave_nobody_to_move(text: str) -> None:
    with pytest.raises(InvalidPositionError):
        parse_position(text)


# --- Side to move and ply ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_ply", "expected_mover"),
    [
        ("___/___/___", 0, X),
        ("X__/___/___", 1, O),
        ("XO_/___/___", 2, X),
        ("XO_/X__/___", 3, O),
    ],
)
def test_side_to_move_follows_from_mark_counts(
    text: str, expected_ply: int, expected_mover: Mark
) -> None:
    position = parse_position(text)
    assert ply(position) == expected_ply
    assert to_move(position) is expected_mover


def test_legal_moves_are_the_empty_cells_in_ascending_order() -> None:
    assert legal_moves(parse_position("X_O/_X_/__O")) == (1, 3, 5, 6, 7)


# --- Results of parsed positions -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Equal counts: O moved last, so O wins even though the pattern reads X O X.
        pytest.param("XOX/O__/___", Result.O_WINS, id="horizontal-O-moved-last"),
        pytest.param("OXO/X__/X__", Result.X_WINS, id="horizontal-X-moved-last"),
        pytest.param("XO_/O__/X__", Result.O_WINS, id="vertical"),
        pytest.param("XO_/_O_/__X", Result.O_WINS, id="diagonal"),
        pytest.param("O_X/_O_/X__", Result.O_WINS, id="anti-diagonal"),
        pytest.param("XOX/OXO/___", Result.O_WINS, id="several-patterns"),
        pytest.param("XOX/XXO/OOX", Result.X_WINS, id="full-board-with-pattern"),
        pytest.param("XXX/XXO/OOO", Result.DRAW, id="full-board-without-pattern"),
        pytest.param("XO_/___/___", Result.ONGOING, id="ongoing"),
    ],
)
def test_parsed_result(text: str, expected: Result) -> None:
    assert parse_position(text).result is expected


@pytest.mark.parametrize(
    "text",
    [
        # Flat indices 2, 3, 4 read X O X, but (0,2), (0,3), (1,0) are not a line.
        pytest.param("__XO/X___/____/____", id="horizontal-wrap"),
        # Flat step N+1 from (0,3) wraps to (2,0) and (3,1).
        pytest.param("___X/____/O___/_X__", id="diagonal-wrap"),
        # Flat step N-1 from (0,0) wraps to (0,3) and (1,2).
        pytest.param("X__O/__X_/____/____", id="anti-diagonal-wrap"),
    ],
)
def test_lines_do_not_wrap_around_edges(text: str) -> None:
    assert parse_position(text).result is Result.ONGOING


def test_finished_position_has_nobody_to_move_and_no_legal_moves() -> None:
    for text in ["XOX/O__/___", "XXX/XXO/OOO"]:
        position = parse_position(text)
        assert to_move(position) is None
        assert legal_moves(position) == ()


# --- Playing moves -------------------------------------------------------------------------


def test_play_returns_a_new_position_and_leaves_the_old_one_unchanged() -> None:
    before = empty_position(3)
    after = play(before, 4)
    assert before.cells == (E,) * 9
    assert after.cells == (E, E, E, E, X, E, E, E, E)
    assert ply(after) == 1
    assert to_move(after) is O
    assert after.result is Result.ONGOING


def test_positions_are_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        empty_position(3).n = 4  # type: ignore[misc]


def test_marks_alternate() -> None:
    position = play_all(3, [(0, 0), (2, 2), (1, 1)])
    assert position.cells == (X, E, E, E, X, E, E, E, O)


def test_play_rejects_an_occupied_cell() -> None:
    with pytest.raises(IllegalMoveError):
        play(play(empty_position(3), 4), 4)


@pytest.mark.parametrize("move", [-1, 9, 100])
def test_play_rejects_an_off_board_index(move: int) -> None:
    with pytest.raises(IllegalMoveError):
        play(empty_position(3), move)


def test_play_rejects_a_move_after_the_game_has_ended() -> None:
    finished = play_all(12, [(5, 5), (5, 6), (5, 7)])
    with pytest.raises(IllegalMoveError):
        play(finished, from_row_col(0, 0, 12))


def test_earliest_win_is_the_third_move() -> None:
    assert play_all(12, [(5, 5), (5, 6)]).result is Result.ONGOING
    assert play_all(12, [(5, 5), (5, 6), (5, 7)]).result is Result.X_WINS


DIRECTIONS = {"horizontal": (0, 1), "vertical": (1, 0), "diagonal": (1, 1), "anti": (1, -1)}


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("k", [0, 1, 2], ids=["first", "middle", "last"])
def test_winning_move_in_every_direction_and_place_in_the_triple(direction: str, k: int) -> None:
    dr, dc = DIRECTIONS[direction]
    triple = [(5 + i * dr, 5 + i * dc) for i in range(3)]
    if k == 1:
        # X holds the outer cells, then O fills the middle, making X O X: a win for O.
        moves = [triple[0], (0, 0), triple[2], triple[1]]
        expected = Result.O_WINS
    else:
        other = triple[2 - k]
        moves = [other, triple[1], triple[k]]
        expected = Result.X_WINS
    assert play_all(12, moves[:-1]).result is Result.ONGOING
    assert play_all(12, moves).result is expected


def test_win_at_the_board_edge() -> None:
    assert play_all(12, [(0, 9), (0, 10), (0, 11)]).result is Result.X_WINS
    assert play_all(12, [(9, 0), (10, 1), (11, 2)]).result is Result.X_WINS


def test_play_does_not_detect_patterns_across_the_edge() -> None:
    # Flat indices 2, 3, 4 read X O X, but (0,2), (0,3), (1,0) are not a line.
    assert play_all(4, [(0, 2), (0, 3), (1, 0)]).result is Result.ONGOING


def test_move_creating_several_patterns_is_one_win() -> None:
    # X at (5,5) completes X O X both along row 5 and along column 5.
    position = play_all(12, [(5, 7), (5, 6), (7, 5), (6, 5), (5, 5)])
    assert position.result is Result.X_WINS


def test_winning_last_move_on_a_full_board_is_a_win_not_a_draw() -> None:
    before = parse_position("XXX/_OX/OOO")
    assert before.result is Result.ONGOING
    after = play(before, from_row_col(1, 0, 3))
    assert after.result is Result.X_WINS


def test_filling_the_board_without_a_pattern_is_a_draw() -> None:
    before = parse_position("XXX/X_O/OOO")
    assert before.result is Result.ONGOING
    assert play(before, from_row_col(1, 1, 3)).result is Result.DRAW


# --- Parsing moves -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "n", "expected"),
    [
        ("0,0", 12, 0),
        ("5,6", 12, 66),
        ("11,11", 12, 143),
        ("2,1", 3, 7),
        ("10,0", 12, 120),
    ],
)
def test_parse_move(text: str, n: int, expected: int) -> None:
    assert parse_move(text, n) == expected


@pytest.mark.parametrize(
    "text", ["12,0", "0,12", "-1,3", "3,-1", "99,99", "1" * 5000 + ",0", "0,-" + "1" * 5000]
)
def test_parse_move_rejects_off_board_cells(text: str) -> None:
    with pytest.raises(IllegalMoveError):
        parse_move(text, 12)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "5",
        "5,",
        ",5",
        "5,6,7",
        "a,b",
        " 5,6",
        "5,6 ",
        "5, 6",
        "+1,2",
        "5;6",
        "1.0,2",
        "05,06",
        "00,1",
        "1,00",
        "-0,3",
        "3,-0",
        "-01,3",
        "0" * 5000 + "5,6",
        "５,６",
        "٥,٦",
    ],
)
def test_parse_move_rejects_malformed_text(text: str) -> None:
    with pytest.raises(IllegalMoveError):
        parse_move(text, 12)


def test_parse_move_error_does_not_repeat_huge_input() -> None:
    with pytest.raises(IllegalMoveError) as error:
        parse_move("1" * 5000 + ",0", 12)
    assert len(str(error.value)) < 100
