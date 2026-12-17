"""The vertical evaluation bar beside the board."""

from rich.text import Text
from textual.widget import Widget

from ox_zero_tui.board import MARK_STYLES

WIDTH = 2


def x_rows(value: float | None, height: int) -> int:
    """How many rows of a bar `height` rows tall X fills: its share `(eval + 1) / 2`.

    No evaluation yet fills half, as does an even position.
    """
    clamped = max(-1.0, min(1.0, 0.0 if value is None else value))
    return round((clamped + 1) / 2 * height)


class EvalBar(Widget):
    """X's share of the evaluation as a bar filled from the bottom, O's from the top."""

    DEFAULT_CSS = f"""
    EvalBar {{
        width: {WIDTH};
        height: auto;
        /* Level with the board's rows, below its column labels. */
        margin-top: 1;
        margin-right: 2;
    }}
    """

    def __init__(self, bar_height: int, **kwargs) -> None:
        """Create a bar `bar_height` rows tall, showing an even position."""
        super().__init__(**kwargs)
        self.bar_height = bar_height
        self.eval: float | None = None

    def show(self, value: float | None) -> None:
        """Show the evaluation `value` from X's perspective, or None for none yet."""
        self.eval = value
        self.refresh()

    def get_content_height(self, container, viewport, width: int) -> int:
        """The bar's height in rows."""
        return self.bar_height

    def render(self) -> Text:
        """Draw O's share in O's colour above X's share in X's colour, dimmed while there is
        no evaluation, so waiting doesn't look like an even position."""
        height = self.bar_height
        x = x_rows(self.eval, height)
        text = Text()
        for row in range(height):
            mark = "x" if row >= height - x else "o"
            style = MARK_STYLES[mark] + (" dim" if self.eval is None else "")
            text.append("█" * WIDTH + ("\n" if row < height - 1 else ""), style)
        return text
