"""Coordinate and move-parsing tests. Expected values come from docs/cli.md and from
oxox-lib's docs/game-model.md."""

import pytest

from ox_zero.game import IllegalMoveError, from_row_col, parse_move, to_row_col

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
