"""Tests of the search and the checker. Run: uv run pytest research/experiments/0001-ring-1"""

import copy
import random

import pytest
from check import PlanError, check
from oxox import Result, empty_position, legal_moves, play
from run import region
from search import OutOfTime, Search


def cell(row, col, n=12):
    return row * n + col


def brute_force(position, cells, k):
    """Whether O, to move, wins within k moves playing only in `cells`, by the library's rules.

    No shortcuts: every O move in the region, every legal X move on the board."""
    if k == 0:
        return False
    for o in cells:
        if position.cells[o]:
            continue
        after = play(position, o)
        if after.result is Result.O_WINS:
            return True
        if after.result is not Result.ONGOING:
            continue
        if all(
            (reply := play(after, x)).result is Result.ONGOING and brute_force(reply, cells, k - 1)
            for x in legal_moves(after)
        ):
            return True
    return False


def test_new_wins_match_the_library():
    rng = random.Random(1)
    for _ in range(300):
        position = empty_position(7)
        search = Search(7, range(49), 0)
        search.board[0] = 0
        before = {1: set(), 2: set()}
        while position.result is Result.ONGOING:
            move = rng.choice(legal_moves(position))
            mark = 1 if sum(map(abs, position.cells)) % 2 == 0 else 2
            position = play(position, move)
            if position.result is not Result.ONGOING:
                assert move in before[mark]
                break
            assert move not in before[mark]
            search.board[move] = mark
            wins = search.new_wins(move)
            for side in (1, 2):
                before[side] = (before[side] - {move}) | set(wins[side - 1])
            for e in legal_moves(position):  # the side to move, by the library
                won = play(position, e).result in (Result.X_WINS, Result.O_WINS)
                assert won == (e in before[3 - mark])


@pytest.mark.parametrize("n, k", [(4, 2), (5, 2), (4, 3), (5, 3)])
def test_a_win_on_the_whole_board_is_real(n, k):
    """The pass can only help X, so every win found is real."""
    for opening in range(n * n):
        if Search(n, range(n * n), opening).solve(k):
            assert brute_force(play(empty_position(n), opening), range(n * n), k)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_search_equals_brute_force_with_far_cells(k):
    """With cells left over outside the region, the pass is a real move and the two agree."""
    rng = random.Random(k)
    openings = [cell(1, 1, 6), cell(1, 2, 6), cell(2, 2, 6), cell(0, 1, 6), cell(0, 0, 6)]
    for opening in openings:
        regions = [[cell(r, c, 6) for r in range(3) for c in range(3)]]
        regions += [rng.sample(range(36), 8) for _ in range(3)]
        for cells in regions:
            found = Search(6, cells, opening).solve(k) is not None
            assert found == brute_force(play(empty_position(6), opening), cells, k)


def test_known_fork_after_1_1():
    """1,1 0,1 2,1 1,0 1,2 3,2 wins on O's third move; one O alone can't fork, so not in two."""
    cells = region("small", 1)
    assert Search(12, cells, cell(1, 1)).solve(2) is None
    plan = Search(12, cells, cell(1, 1)).solve(3)
    assert check(12, cell(1, 1), plan, literal=True)["o_moves"] == 3
    check(12, cell(1, 1), plan, literal=False)


def test_checker_rejects_broken_plans():
    plan = Search(12, region("small", 1), cell(1, 1)).solve(3)

    def broken(change):
        bad = copy.deepcopy(plan)
        change(bad)
        with pytest.raises(PlanError):
            check(12, cell(1, 1), bad, literal=False)

    broken(lambda p: p.pop("answers"))
    broken(lambda p: p["answers"].clear())
    broken(lambda p: p.update(other=None))
    broken(lambda p: p.update(o=cell(1, 1)))  # a taken cell
    broken(lambda p: p.update(o=cell(11, 11)))  # threatens nothing
    broken(lambda p: next(iter(p["answers"].values())).update(o=cell(5, 5)))


def test_checker_tries_moves_near_the_plan_one_by_one():
    """O wins if X plays far away, but X can answer next to it."""
    plan = {"o": cell(0, 1), "answers": {}, "other": {"o": cell(2, 1)}}
    with pytest.raises(PlanError):  # X simply blocks at 2,1
        check(12, cell(1, 1), plan, literal=False)


def test_grouped_check_sees_a_bad_answer_to_a_far_cell():
    """The one move played for the whole group must not hide an answer deeper in the plan."""
    plan = Search(12, region("medium", 3), cell(1, 3)).solve(4)
    after_far_reply = plan["answers"][cell(2, 4)]["other"]
    taken = {cell(1, 3), cell(0, 2), cell(2, 4), cell(3, 2), cell(0, 3)}  # X can't play these
    wins = {cell(0, 4)}  # O X O on 0,3 to 0,5: here the answer is a good one
    for far in range(144):
        if far not in after_far_reply["answers"] and far not in taken | wins:
            bad = copy.deepcopy(plan)
            node = bad["answers"][cell(2, 4)]["other"]
            # A bad answer. The cells around 0,5 have answers of their own one level up, so
            # nothing but this answer gives the mistake away.
            node["answers"][far] = {"o": cell(0, 5)}
            for literal in (True, False):
                with pytest.raises(PlanError):
                    check(12, cell(1, 3), bad, literal=literal)


def test_regions():
    assert set(region("small", 1)) == {cell(r, c) for r in range(4) for c in range(4)}
    assert set(region("medium", 5)) == {cell(r, c) for r in range(6) for c in range(2, 9)}
    assert set(region("whole", 3)) == set(range(144))


def test_search_stops_at_its_deadline():
    with pytest.raises(OutOfTime):
        Search(12, region("whole", 5), cell(1, 5), stop=lambda: True).solve(9)
