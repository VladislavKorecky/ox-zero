"""The clickable board."""

from dataclasses import dataclass

from rich.text import Text
from textual.events import Click
from textual.message import Message
from textual.widget import Widget

from ox_zero_tui.history import Move

LABEL_WIDTH = 3
"""Columns taken by the row labels on the left."""
CELL_WIDTH = 3
"""Columns per cell, so the board looks roughly square in a terminal."""
MARK_STYLES = {"x": "bold #e06c75", "o": "bold #61afef"}


class Board(Widget):
    """An N×N board with row and column labels. Clicking a cell posts `Board.Clicked`.

    The board only draws what it is given; whether a click is a legal move is up to the app.
    """

    DEFAULT_CSS = """
    Board {
        width: auto;
        height: auto;
    }
    """

    @dataclass
    class Clicked(Message):
        """A cell of the board was clicked."""

        cell: Move

    def __init__(self, board_size: int, **kwargs) -> None:
        """Create an empty board of `board_size`×`board_size` cells."""
        super().__init__(**kwargs)
        self.board_size = board_size
        self.marks: dict[Move, str] = {}
        self.last_move: Move | None = None

    def show(self, moves: tuple[Move, ...]) -> None:
        """Draw the position reached by `moves`: X plays the even plies, O the odd ones."""
        self.marks = {move: "xo"[ply % 2] for ply, move in enumerate(moves)}
        self.last_move = moves[-1] if moves else None
        self.refresh()

    def offset_of(self, cell: Move) -> tuple[int, int]:
        """The `(x, y)` offset within the widget of a cell's centre."""
        row, col = cell
        return LABEL_WIDTH + col * CELL_WIDTH + CELL_WIDTH // 2, 1 + row

    def cell_at(self, x: int, y: int) -> Move | None:
        """The cell at offset `(x, y)` within the widget, or None outside the cells."""
        row, col = y - 1, (x - LABEL_WIDTH) // CELL_WIDTH
        if x < LABEL_WIDTH or not (0 <= row < self.board_size and 0 <= col < self.board_size):
            return None
        return row, col

    def get_content_width(self, container, viewport) -> int:
        """The board's width in columns: labels plus cells."""
        return LABEL_WIDTH + self.board_size * CELL_WIDTH

    def get_content_height(self, container, viewport, width: int) -> int:
        """The board's height in lines: a header plus one line per row."""
        return 1 + self.board_size

    def render(self) -> Text:
        """Draw the column labels, then each row with its label."""
        text = Text(" " * LABEL_WIDTH, style="dim")
        for col in range(self.board_size):
            text.append(f"{col:^{CELL_WIDTH}}", style="dim")
        for row in range(self.board_size):
            text.append(f"\n{row:>{LABEL_WIDTH - 1}} ", style="dim")
            for col in range(self.board_size):
                text.append(*self._cell((row, col)))
        return text

    def _cell(self, cell: Move) -> tuple[str, str]:
        """One cell's text and style, with the last move highlighted."""
        mark = self.marks.get(cell)
        if mark is None:
            return f"{'·':^{CELL_WIDTH}}", "dim"
        style = MARK_STYLES[mark] + (" reverse" if cell == self.last_move else "")
        return f"{mark.upper():^{CELL_WIDTH}}", style

    def on_click(self, event: Click) -> None:
        """Post `Clicked` for a click on a cell, and ignore clicks on the labels."""
        cell = self.cell_at(event.x, event.y)
        if cell is not None:
            self.post_message(self.Clicked(cell))
