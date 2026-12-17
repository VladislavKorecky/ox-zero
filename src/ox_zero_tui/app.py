"""The TUI application: the board, the live analysis, the move list and the keys."""

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Static

from ox_zero_tui import analysis
from ox_zero_tui.board import Board
from ox_zero_tui.engine import EngineClient, EngineError, Report, Status
from ox_zero_tui.eval_bar import EvalBar
from ox_zero_tui.history import History
from ox_zero_tui.move_list import MoveList

BOARD_SIZE = 12
"""The size of the CLI's default starting position, the empty board every game starts from."""
RESULTS = {"x_wins": "X wins", "o_wins": "O wins", "draw": "Draw"}


class OxZeroApp(App):
    """An open analysis board for OXOX: the engine analyses whatever position is shown.

    The app holds the game (its history and the shown position). For every position it
    shows, it asks the engine for the status, which decides legality and results, and runs
    `analyse` until the position changes. Until the status arrives, clicks on the board are
    ignored. Hiding the analysis only hides it; the engine keeps searching.
    """

    TITLE = "ox-zero-tui"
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
    #analysis {
        width: 24;
        /* Fixed, so the move list below doesn't jump as reports change length. */
        height: 12;
        margin-bottom: 1;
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
        Binding("space", "play_best", "Best move"),
        Binding("h", "toggle_analysis", "Hide/show analysis"),
        Binding("n", "new_game", "New game"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, engine_command: list[str]) -> None:
        """Create the app, talking to the engine through `engine_command`."""
        super().__init__()
        self.engine = EngineClient(engine_command)
        self.history = History()
        self.status: Status | None = None
        self.report: Report | None = None
        """The latest analysis report on the shown position."""
        self.status_failed = False
        self.analysis_failed = False
        """Whether the shown position's requests failed, so showing it again retries them."""

    def compose(self) -> ComposeResult:
        """The engine build above, the board on the left, the status, analysis and move
        list on the right, keys below."""
        yield Header()
        with Horizontal(id="main"):
            yield EvalBar(BOARD_SIZE)
            yield Board(BOARD_SIZE)
            with Vertical(id="side"):
                # Plain text: these can carry engine output, which isn't markup.
                yield Static(id="status", markup=False)
                yield Static(id="analysis", markup=False)
                with VerticalScroll(id="moves", can_focus=False):
                    yield MoveList()
        yield Footer()

    def on_mount(self) -> None:
        """Show the starting position and name the engine build in the header."""
        self.load(self.history)
        self.sub_title = "…"
        self.show_version()

    @work(group="version")
    async def show_version(self) -> None:
        """Show the engine's version as the header's subtitle."""
        try:
            version = await self.engine.version()
        except Exception:  # the version is only a label, so its failure mustn't end the app
            version = None
        self.sub_title = version or "version unknown"

    def show(self, history: History) -> None:
        """Make `history` current, unless it is unchanged, as when stepping back from the
        start: then the running requests carry on, and only failed ones are retried.

        Retries use the current history object, as workers check identity for staleness."""
        if history != self.history:
            self.load(history)
            return
        if self.status_failed:
            self.status_failed = False
            self.query_one("#status", Static).update("…")
            self.fetch_status(self.history)
        if self.analysis_failed:
            self.analysis_failed = False
            self.query_one("#analysis", Static).update("…")
            self.run_analysis(self.history)

    def load(self, history: History) -> None:
        """Make `history` current, redraw it, and ask for the shown position's status and
        analysis, which replaces any analysis still running."""
        self.history = history
        self.status_failed = False
        self.analysis_failed = False
        self.status = None
        self.report = None
        self.query_one(EvalBar).show(None)
        self.query_one("#analysis", Static).update("…")
        self.query_one(Board).show(history.shown)
        self.query_one(MoveList).show(history)
        self.query_one("#status", Static).update("…")
        self.fetch_status(history)
        self.run_analysis(history)

    @work(exclusive=True, group="status")
    async def fetch_status(self, history: History) -> None:
        """Ask the engine for the status of the shown position and display it."""
        try:
            status = await self.engine.status(history.shown)
        except EngineError as error:
            if history is self.history:
                self.status_failed = True
                self.query_one("#status", Static).update(f"Engine error\n{error}")
            return
        if history is self.history:
            self.status = status
            self.query_one("#status", Static).update(_describe(status))
            self.query_one(Board).set_playable(status.legal, status.to_move)

    # TODO: the search runs as long as the position is shown, and its tree grows by about
    # 7.5 MB a second, so a TUI left open on one position runs out of memory. A simulation
    # cap here, or a bounded tree in the engine, would fix it (#37).
    @work(exclusive=True, group="analysis")
    async def run_analysis(self, history: History) -> None:
        """Analyse the shown position until it changes, displaying every report."""

        def on_report(report: Report) -> None:
            """Display a report, unless the position has changed since."""
            if history is self.history:
                self.report = report
                self.query_one(EvalBar).show(report.eval)
                self.query_one("#analysis", Static).update(analysis.describe(report))

        try:
            await self.engine.analyse(history.shown, on_report)
        except EngineError as error:
            if history is self.history:
                self.analysis_failed = True
                # The failed search's last report no longer stands.
                self.report = None
                self.query_one(EvalBar).show(None)
                self.query_one("#analysis", Static).update(f"Engine error\n{error}")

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

    def action_play_best(self) -> None:
        """Play the engine's current best move in the shown position."""
        best = None if self.report is None else self.report.best
        if self.status is not None and best in self.status.legal:
            self.show(self.history.play(best))

    def action_toggle_analysis(self) -> None:
        """Hide the engine's thoughts, or show them again. The analysis keeps running.

        Hidden widgets keep their space, so the board and move list don't move.
        """
        for widget in (self.query_one(EvalBar), self.query_one("#analysis")):
            widget.visible = not widget.visible

    def action_new_game(self) -> None:
        """Start over from the empty board."""
        self.show(History())


def _describe(status: Status) -> str:
    """The status line for a position: whose turn it is, or the result."""
    if status.to_move is not None:
        return f"{status.to_move.upper()} to move"
    return RESULTS.get(status.result, f"Result: {status.result}")
