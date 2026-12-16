"""The TUI application: the board, the move list and the keys that drive them."""

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Static

from ox_zero_tui.board import Board
from ox_zero_tui.engine import EngineClient, EngineError, Status
from ox_zero_tui.history import History
from ox_zero_tui.move_list import MoveList

BOARD_SIZE = 12
"""The size of the CLI's default starting position, the empty board every game starts from."""
RESULTS = {"x_wins": "X wins", "o_wins": "O wins", "draw": "Draw"}


class OxZeroApp(App):
    """A board to play OXOX on, with the engine deciding legality and results.

    The app holds the game (its history and the shown position) and asks the engine for the
    status of every position it shows. Until the answer arrives, clicks on the board are
    ignored.
    """

    TITLE = "ox-zero"
    CSS = """
    #main {
        height: 1fr;
        padding: 1 2;
    }
    #side {
        width: auto;
        margin-left: 4;
    }
    #status {
        width: 24;
        margin-bottom: 1;
        text-style: bold;
    }
    #moves {
        width: auto;
        height: 1fr;
    }
    """
    BINDINGS = [
        Binding("left", "back", "Back", priority=True),
        Binding("right", "forward", "Forward", priority=True),
        Binding("home", "start", "Start", priority=True),
        Binding("end", "end", "End", priority=True),
        Binding("n", "new_game", "New game"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, engine_command: list[str]) -> None:
        """Create the app, talking to the engine through `engine_command`."""
        super().__init__()
        self.engine = EngineClient(engine_command)
        self.history = History()
        self.status: Status | None = None

    def compose(self) -> ComposeResult:
        """The board on the left, the status and move list on the right, keys below."""
        with Horizontal(id="main"):
            yield Board(BOARD_SIZE)
            with Vertical(id="side"):
                # Plain text: the status can carry engine output, which isn't markup.
                yield Static(id="status", markup=False)
                with VerticalScroll(id="moves", can_focus=False):
                    yield MoveList()
        yield Footer()

    def on_mount(self) -> None:
        """Show the starting position."""
        self.show(self.history)

    def show(self, history: History) -> None:
        """Make `history` current, redraw it and ask the engine for the shown position.

        An unchanged history with a known status, such as stepping back from the start, is
        left alone.
        """
        if history == self.history and self.status is not None:
            return
        self.history = history
        self.status = None
        self.query_one(Board).show(history.shown)
        self.query_one(MoveList).show(history)
        self.query_one("#status", Static).update("…")
        self.fetch_status(history)

    @work(exclusive=True, group="status")
    async def fetch_status(self, history: History) -> None:
        """Ask the engine for the status of the shown position and display it."""
        try:
            status = await self.engine.status(history.shown)
        except EngineError as error:
            if history is self.history:
                self.query_one("#status", Static).update(f"Engine error\n{error}")
            return
        if history is self.history:
            self.status = status
            self.query_one("#status", Static).update(_describe(status))
            self.query_one(Board).set_playable(status.legal, status.to_move)

    def on_board_clicked(self, event: Board.Clicked) -> None:
        """Play the clicked cell if it is a legal move in the shown position."""
        if self.status is not None and event.cell in self.status.legal:
            self.show(self.history.play(event.cell))

    def on_move_list_clicked(self, event: MoveList.Clicked) -> None:
        """Show the position after the clicked move."""
        self.show(self.history.go(event.ply))

    def action_back(self) -> None:
        """Show the position one move earlier."""
        self.show(self.history.back())

    def action_forward(self) -> None:
        """Show the position one move later."""
        self.show(self.history.forward())

    def action_start(self) -> None:
        """Show the starting position."""
        self.show(self.history.start())

    def action_end(self) -> None:
        """Show the position after the last move."""
        self.show(self.history.end())

    def action_new_game(self) -> None:
        """Start over from the empty board."""
        self.show(History())


def _describe(status: Status) -> str:
    """The status line for a position: whose turn it is, or the result."""
    if status.to_move is not None:
        return f"{status.to_move.upper()} to move"
    return RESULTS.get(status.result, f"Result: {status.result}")
