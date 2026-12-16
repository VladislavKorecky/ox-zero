"""The list of moves played, one line per move pair."""

from dataclasses import dataclass

from rich.text import Text
from textual.events import Click
from textual.geometry import Region
from textual.message import Message
from textual.widget import Widget

from ox_zero_tui.history import History, Move

NUMBER_WIDTH = 5
"""Columns taken by the move number, such as ` 12. `."""
MOVE_WIDTH = 7
"""Columns per move, enough for `11,11` and a gap."""


class MoveList(Widget):
    """The moves as numbered pairs, X's move then O's, under a `start` line.

    The shown position is highlighted. Clicking a move, or `start`, posts `MoveList.Clicked`
    with the ply to show.
    """

    DEFAULT_CSS = """
    MoveList {
        width: auto;
        height: auto;
    }
    """

    @dataclass
    class Clicked(Message):
        """A move in the list was clicked: show the position after `ply` moves."""

        ply: int

    def __init__(self, **kwargs) -> None:
        """Create an empty move list."""
        super().__init__(**kwargs)
        self.history = History()

    def show(self, history: History) -> None:
        """Draw `history`, highlighting its cursor, and scroll the cursor into view."""
        self.history = history
        self.refresh(layout=True)
        _, line = self.offset_of(history.cursor)
        self.call_after_refresh(self.scroll_visible_line, line)

    def scroll_visible_line(self, line: int) -> None:
        """Scroll the parent container, which holds only this list, so `line` is visible."""
        if isinstance(self.parent, Widget):
            self.parent.scroll_to_region(Region(0, line, self.size.width, 1), animate=False)

    def offset_of(self, ply: int) -> tuple[int, int]:
        """The `(x, y)` offset within the widget of the entry for `ply`."""
        if ply == 0:
            return 0, 0
        column = NUMBER_WIDTH if ply % 2 else NUMBER_WIDTH + MOVE_WIDTH
        return column, (ply + 1) // 2

    def ply_at(self, x: int, y: int) -> int | None:
        """The ply of the entry at offset `(x, y)`, or None if no entry is there."""
        if y == 0:
            return 0
        if x < NUMBER_WIDTH:
            return None
        ply = 2 * y - 1 if x < NUMBER_WIDTH + MOVE_WIDTH else 2 * y
        return ply if ply <= len(self.history.moves) else None

    def get_content_width(self, container, viewport) -> int:
        """The list's width: a move number and two moves."""
        return NUMBER_WIDTH + 2 * MOVE_WIDTH

    def get_content_height(self, container, viewport, width: int) -> int:
        """The list's height: the `start` line plus one line per move pair."""
        return 1 + (len(self.history.moves) + 1) // 2

    def render(self) -> Text:
        """Draw `start`, then the numbered move pairs, highlighting the shown position."""
        text = Text("start", style=self._style(0))
        for ply, move in enumerate(self.history.moves, start=1):
            if ply % 2:
                text.append(f"\n{(ply + 1) // 2:>{NUMBER_WIDTH - 2}}. ", style="dim")
            text.append(_format(move), style=self._style(ply))
            text.append(" " * (MOVE_WIDTH - len(_format(move))))
        return text

    def _style(self, ply: int) -> str:
        """The style of the entry for `ply`: reversed if it is the shown position."""
        return "reverse" if ply == self.history.cursor else ""

    def on_click(self, event: Click) -> None:
        """Post `Clicked` for a click on an entry."""
        ply = self.ply_at(event.x, event.y)
        if ply is not None:
            self.post_message(self.Clicked(ply))


def _format(move: Move) -> str:
    """A move as `row,col`, as the CLI writes it."""
    return f"{move[0]},{move[1]}"
