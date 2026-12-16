"""The game's move history and which position in it is shown."""

from dataclasses import dataclass

type Move = tuple[int, int]
"""A move as `(row, col)`, zero-indexed from the top left."""


@dataclass(frozen=True)
class History:
    """The moves played so far and a cursor: how many of them the shown position includes.

    Immutable: every change returns a new history. Playing a move from an earlier position
    discards the moves after it, so the history is always a single line.
    """

    moves: tuple[Move, ...] = ()
    cursor: int = 0

    @property
    def shown(self) -> tuple[Move, ...]:
        """The moves that lead to the shown position."""
        return self.moves[: self.cursor]

    @property
    def last_move(self) -> Move | None:
        """The move that led to the shown position, or None at the start."""
        return self.moves[self.cursor - 1] if self.cursor else None

    def play(self, move: Move) -> History:
        """Play a move on the shown position, dropping any moves that came after it."""
        return History(self.shown + (move,), self.cursor + 1)

    def go(self, ply: int) -> History:
        """Show the position after `ply` moves, clamped to the history."""
        return History(self.moves, max(0, min(ply, len(self.moves))))

    def back(self) -> History:
        """Show the position one move earlier."""
        return self.go(self.cursor - 1)

    def forward(self) -> History:
        """Show the position one move later."""
        return self.go(self.cursor + 1)

    def start(self) -> History:
        """Show the starting position."""
        return self.go(0)

    def end(self) -> History:
        """Show the position after the last move."""
        return self.go(len(self.moves))
