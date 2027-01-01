"""Search for a plan with which O wins after an opening by X.

O plays only inside a region and must win within k of its own moves. X plays any empty cell in the
region or next to it, or passes; the pass stands for every other cell (see README.md for why).

A plan is a tree of dictionaries, one for each move of O:

    {"o": cell}                                       O wins at once with this move.
    {"o": cell, "answers": {x: plan}, "other": plan}  O goes on with answers[x] after X plays x,
                                                      and with "other" after any other move.
"""

from collections.abc import Callable, Iterable

X, O = 1, 2  # noqa: E741 (the players' names)


class OutOfTime(Exception):
    """The search was told to stop before it had an answer."""


class Search:
    """The position after X's opening, and the search on it. Cells are flat indices."""

    def __init__(
        self, n: int, region: Iterable[int], opening: int, stop: Callable[[], bool] | None = None
    ):
        """`stop` is asked now and then; once it returns True, the search raises OutOfTime."""
        self.board = [0] * (n * n)
        self.board[opening] = X
        self.opening = opening
        self.region = frozenset(region)
        self.nodes = 0
        self.stop = stop
        near = {
            (r + dr) * n + c + dc
            for r, c in (divmod(cell, n) for cell in self.region)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if 0 <= r + dr < n and 0 <= c + dc < n
        }
        # Cells near the opening first: a heuristic order, which doesn't change any answer.
        row, col = divmod(opening, n)

        def distance(cell: int) -> tuple[int, int]:
            return max(abs(cell // n - row), abs(cell % n - col)), cell

        self.o_cells = sorted(self.region, key=distance)
        self.x_cells = sorted(near, key=distance)
        self.triples = _triples(n)

    def solve(self, k: int) -> dict | None:
        """O's plan to win within k moves of its own, or None if there is none in the region."""
        return self._o_to_move(k, self.opening)

    def new_wins(self, cell: int) -> tuple[list[int], list[int]]:
        """The empty cells where X, and where O, would complete a pattern that uses `cell`."""
        board = self.board
        x_wins: list[int] = []
        o_wins: list[int] = []
        for a, b, c in self.triples[cell]:  # b is the middle cell
            first, middle, last = board[a], board[b], board[c]
            if not middle:
                if first and first == last:  # the middle takes the other mark
                    (x_wins if first == O else o_wins).append(b)
            elif first:
                if not last and first != middle:  # the empty end repeats the other end
                    (x_wins if first == X else o_wins).append(c)
            elif last and last != middle:
                (x_wins if last == X else o_wins).append(a)
        return x_wins, o_wins

    def _o_to_move(self, k: int, last: int) -> dict | None:
        """O's plan from here, where X has just played `last` (or passed: -1).

        Neither side could win before `last`, so only patterns through it need checking."""
        self.nodes += 1
        if self.stop and self.nodes % 4096 == 0 and self.stop():
            raise OutOfTime
        x_wins, o_wins = self.new_wins(last) if last >= 0 else ([], [])
        for cell in o_wins:
            if cell in self.region:
                return {"o": cell}
        if k < 2:
            return None
        board = self.board
        # X threatens to win: O must take that cell, and can't take two.
        must = set(x_wins)
        if len(must) > 1:
            return None
        candidates = must & self.region if must else self.o_cells

        forcing, quiet = [], []
        for cell in candidates:
            if board[cell]:
                continue
            board[cell] = O
            x_wins, o_wins = self.new_wins(cell)
            board[cell] = 0
            if x_wins:  # X wins on its next move
                continue
            threats = sorted(set(o_wins) & self.region)
            if len(threats) > 1:  # X can't take both
                return {
                    "o": cell,
                    "answers": {threats[0]: {"o": threats[1]}},
                    "other": {"o": threats[0]},
                }
            if threats:
                forcing.append((cell, threats[0]))
            else:
                quiet.append(cell)
        if k < 3:  # one threat gets blocked, and then O has a single move left
            return self._last_threats(forcing)

        for cell, threat in forcing:
            board[cell], board[threat] = O, X
            plan = self._o_to_move(k - 1, threat)
            board[cell] = board[threat] = 0
            if plan:
                return {"o": cell, "answers": {threat: plan}, "other": {"o": threat}}
        for cell in quiet:
            board[cell] = O
            plan = self._after_quiet(k - 1, cell)
            board[cell] = 0
            if plan:
                return plan
        return None

    def _last_threats(self, forcing: list[tuple[int, int]]) -> dict | None:
        """O has two moves left: a threat wins only if X's block itself lets O win."""
        board = self.board
        for cell, threat in forcing:
            board[cell], board[threat] = O, X
            plan = self._o_to_move(1, threat)
            board[cell] = board[threat] = 0
            if plan:
                return {"o": cell, "answers": {threat: plan}, "other": {"o": threat}}
        return None

    def _after_quiet(self, k: int, o_cell: int) -> dict | None:
        """O's plan after its quiet move `o_cell`, with k moves left: every X move must lose."""
        other = self._o_to_move(k, -1)  # the pass first, because it refutes most quiet moves
        if not other:
            return None
        board = self.board
        answers = {}
        for cell in self.x_cells:
            if board[cell]:
                continue
            board[cell] = X
            plan = self._o_to_move(k, cell)
            board[cell] = 0
            if not plan:
                return None
            answers[cell] = plan
        return {"o": o_cell, "answers": answers, "other": other}


def _triples(n: int) -> list[list[tuple[int, int, int]]]:
    """For every cell, the lines of three adjacent cells that contain it."""
    triples: list[list[tuple[int, int, int]]] = [[] for _ in range(n * n)]
    for row in range(n):
        for col in range(n):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if row + 2 * dr < n and 0 <= col + 2 * dc < n:
                    line = tuple((row + i * dr) * n + col + i * dc for i in range(3))
                    for cell in line:
                        triples[cell].append(line)
    return triples
