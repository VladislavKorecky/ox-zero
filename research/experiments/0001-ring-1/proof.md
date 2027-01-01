# Formal proof: far moves can be replaced by a pass

This proves the shortcut that the [search of experiment 0001](README.md#the-search) uses for X's moves.

**Definitions.** Two different cells are *adjacent* if their rows and their columns each differ by at most 1. X's opening is on the cell `x₀`, and O is to move. `R` is the region, a set of cells fixed in advance. `Z` is `R` together with every cell of the board adjacent to a cell of `R`; every region used here has `x₀` in `Z`. The cells outside `Z` are *far*.

- The **real game** follows the rules of OXOX on the full board.
- The **reduced game** is played on `Z` only. O plays an empty cell of `R`. X plays an empty cell of `Z` or passes, as often as it likes. A move that completes a pattern wins for the side that made it. If O hasn't won with its first `k` moves, or has no move, O has failed.

**Lemma.** If every O on the board is in `R`, then every pattern on the board lies entirely in `Z`.

*Proof.* Take a pattern on the cells `a, b, c`, in this order along the line, so `a` is adjacent to `b` and `b` to `c`. The marks on `a` and `b` differ, and so do those on `b` and `c`. So each X of the pattern is adjacent to an O of the pattern. Each O is in `R`, which is part of `Z`. Each X is adjacent to a cell of `R`, so it is in `Z` as well. ∎

**Theorem.** If O has a winning strategy in the reduced game, then O can force a win in the real game within `k` of its own moves, against every defence.

*Proof.* O plays the real game and keeps a reduced game beside it. It takes its moves from the winning strategy there and plays them in both. When X plays a cell of `Z`, O copies the move into the reduced game. When X plays a far cell, O enters a pass.

As long as neither game has ended, before every move:

1. the two boards hold the same marks on `Z`,
2. every O is in `R`,
3. the same side is to move in both games.

This holds at the start. Each move keeps it true, and has the same outcome in both games:

- **O's move.** The strategy names an empty cell of `R` in the reduced game. By (1) it is also empty on the real board, so the move is legal, and (1) to (3) still hold. By the lemma, any pattern on the real board lies in `Z`, where the boards are the same. So the move completes a pattern in the real game exactly when it does in the reduced one.
- **X plays a cell of `Z`.** The same argument applies: it completes a pattern in the real game exactly when it does in the reduced one. It can't, because then X would have won the reduced game against a winning strategy.
- **X plays a far cell.** Nothing changes on `Z`, so (1) to (3) still hold after the pass. The move completes no pattern, because that pattern would contain a far cell, against the lemma.

The real game can't end in a draw before O wins either. A full board would leave `R` without an empty cell. But the reduced game isn't won yet, so the strategy still has a move for O to make in `R`, at once or after a pass by X, and that cell is empty on both boards.

So X never wins, the game isn't drawn, and the strategy wins the reduced game within `k` moves of O. By the first case, the same move wins the real game. ∎

**What a failed search means.** The theorem doesn't work in reverse for the full game, since O might win by leaving `R`. It does for O's play inside `R`: *if there are at least `k − 1` far cells and O has no winning strategy in the reduced game, then O can't force a win in the real game within `k` moves while playing only in `R`.*

*Proof.* The reduced game is finite and has no chance or hidden information, so if O can't force a win within `k` moves, X has a strategy that prevents it. X follows it in the real game and plays any empty far cell whenever it says to pass. Between O's first and `k`-th move X moves `k − 1` times, so the far cells don't run out. By the same comparison as above, both games go the same way, so O doesn't win within `k` moves. ∎

On the whole board there are no far cells, so there a failed search says slightly less: X may have been saved by a pass it doesn't really have.

**Symmetry.** The rotations and reflections of the board map adjacent cells to adjacent cells and straight lines to straight lines, so they map patterns to patterns and winning strategies to winning strategies. A rotation brings any cell of ring 1 to row 1, at `1,c` with `c` from 1 to 10. The reflection that takes column `c` to `11 − c` brings `c` down to at most 5. So 1,1 to 1,5 stand for all 36 cells of ring 1.
