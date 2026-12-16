"""The clickable board."""

from dataclasses import dataclass

from rich.text import Text
from textual.events import Click, Leave, MouseMove
from textual.message import Message
from textual.widget import Widget

from ox_zero_tui.history import Move

LABEL_WIDTH = 3
"""Columns taken by the row labels on the left."""
CELL_WIDTH = 3
"""Columns per cell, so the board looks roughly square in a terminal."""
MARK_STYLES = {"x": "bold #e06c75", "o": "bold #61afef"}
PREVIEW_STYLE = "dim on #3a3f4b"


class Board(Widget):
    """An N×N board with row and column labels. Clicking a cell posts `Board.Clicked`.

    The board only draws what it is given; whether a click is a legal move is up to the app.
    Hovering over a cell the app marked as playable previews the mark of the side to move.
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
        self.playable: frozenset[Move] = frozenset()
        self.to_move: str | None = None
        self.hovered: Move | None = None

    def show(self, moves: tuple[Move, ...]) -> None:
        """Draw the position reached by `moves`: X plays the even plies, O the odd ones.

        No cell is playable until `set_playable` says so for this position.
        """
        self.marks = {move: "xo"[ply % 2] for ply, move in enumerate(moves)}
        self.last_move = moves[-1] if moves else None
        self.set_playable(frozenset(), None)

    def set_playable(self, cells: frozenset[Move], to_move: str | None) -> None:
        """Mark `cells` as playable by `to_move`, so hovering over them previews its mark."""
        self.playable = cells
        self.to_move = to_move
        self.refresh()

    @property
    def preview(self) -> tuple[Move, str] | None:
        """The hovered cell and the mark previewed on it, or None if nothing is previewed."""
        cell = self.hovered
        if cell in self.playable and cell not in self.marks and self.to_move is not None:
            return cell, self.to_move
        return None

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
        preview = self.preview
        text = Text(" " * LABEL_WIDTH, style="dim")
        for col in range(self.board_size):
            text.append(f"{col:^{CELL_WIDTH}}", style="dim")
        for row in range(self.board_size):
            text.append(f"\n{row:>{LABEL_WIDTH - 1}} ", style="dim")
            for col in range(self.board_size):
                text.append(*self.render_cell((row, col), preview))
        return text

    def render_cell(self, cell: Move, preview: tuple[Move, str] | None) -> tuple[str, str]:
        """One cell's text and style, with the last move highlighted and `preview` drawn."""
        if preview is not None and preview[0] == cell:
            return f"{preview[1].upper():^{CELL_WIDTH}}", PREVIEW_STYLE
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

    def on_mouse_move(self, event: MouseMove) -> None:
        """Track the hovered cell, redrawing when it changes."""
        cell = self.cell_at(event.x, event.y)
        if cell != self.hovered:
            self.hovered = cell
            self.refresh()

    def on_leave(self, event: Leave) -> None:
        """Forget the hovered cell when the mouse leaves the board."""
        self.hovered = None
        self.refresh()
