"""Check that a plan really wins for O, by oxox-lib's rules on the full board.

It shares no code with the search. A plan's format is described in search.py; its cells may be
numbers or, as in a JSON file, numbers written as text.
"""

from oxox import Position, Result, empty_position, legal_moves, play, to_row_col


class PlanError(Exception):
    """The plan doesn't win against some move of X."""


def check(n: int, opening: int, plan: dict, literal: bool) -> dict:
    """Replay the plan against X's moves and raise PlanError if one of them escapes.

    With `literal`, every legal move of X is played at every turn. Without it, moves that have no
    effect on the rest of the plan are played once, by one of them. Returns the most moves O needs
    and the number of positions checked."""
    counts = {"positions": 0}
    o_moves = _o_moves(play(empty_position(n), opening), plan, literal, counts)
    return {"o_moves": o_moves, "positions": counts["positions"]}


def _o_moves(position: Position, plan: dict, literal: bool, counts: dict) -> int:
    """Play O's move and check every reply. Returns the most moves O needs from here."""
    counts["positions"] += 1
    move = plan["o"]
    if position.cells[move]:
        raise PlanError(f"O can't play {move}: the cell is taken")
    position = play(position, move)
    if position.result is Result.O_WINS:
        return 1
    if position.result is not Result.ONGOING:
        raise PlanError(f"the game ends as {position.result.value} after O plays {move}")

    answers = {int(x): answer for x, answer in (plan.get("answers") or {}).items()}
    other = plan.get("other")
    matters = _cells_that_matter(position, other) if other else set()
    longest = 0
    played_for_the_rest = False
    for x in legal_moves(position):
        answer = answers.get(x, other)
        if answer is None:
            raise PlanError(f"no answer to X {x} after O {move}")
        if x not in answers and x not in matters and not literal:
            if played_for_the_rest:
                continue
            played_for_the_rest = True
        after = play(position, x)
        if after.result is not Result.ONGOING:
            raise PlanError(f"X ends the game with {x} after O {move}")
        longest = max(longest, _o_moves(after, answer, literal, counts))
    return 1 + longest


def _cells_that_matter(position: Position, plan: dict) -> set[int]:
    """Every cell that O holds or still plays in `plan`, the cells next to them, and every cell to
    which the plan has an answer of its own.

    An X anywhere else can't be part of a pattern, because every X in one is next to an O, and it
    doesn't take a cell that O needs. The cells with answers stay out of the group because the one
    move played for the group would take such a cell, and its answer would never be checked."""
    n = position.n
    o_cells = {cell for cell, mark in enumerate(position.cells) if mark == -1}
    answered: set[int] = set()
    todo = [plan]
    while todo:
        node = todo.pop()
        o_cells.add(node["o"])
        answers = node.get("answers") or {}
        answered |= {int(x) for x in answers}
        todo += answers.values()
        if node.get("other"):
            todo.append(node["other"])
    rows_cols = [to_row_col(cell, n) for cell in o_cells]
    return answered | {
        cell
        for cell in range(n * n)
        for row, col in [to_row_col(cell, n)]
        if any(abs(row - r) <= 1 and abs(col - c) <= 1 for r, c in rows_cols)
    }
