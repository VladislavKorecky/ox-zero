# Game model

This document describes OXOX as a formal model: what kind of game it is, how the engine represents it, and what follows from the rules. The rules themselves are in [game rules](game-rules.md). If the two documents ever disagree, the rules take precedence.

## Classification

- **Two-player and zero-sum:** one player's win is the other's loss, and a draw scores zero for both.
- **Sequential:** the players strictly alternate moves.
- **Perfect information:** both players see the whole board at all times.
- **Deterministic:** there is no chance; only the players' choices decide the game.
- **Finite:** every move fills a cell, so a game ends in at most `N²` moves. Positions can never repeat.
- **Ways a game ends:** a pattern, a full board, a resignation, or a player running out of time. There is no move limit, and no swap rule to make up for X moving first.
- **One win per move:** a move that creates several patterns at once still counts as a single win.

## Board size

The engine takes the board size as a parameter `N`, giving an `N × N` board. The default is `12`, and `N ≥ 3` is required. With a smaller board, no line of three cells fits, so every game would be a draw.

## Coordinates

- A cell is addressed as `(row, col)`, zero-indexed. `row` counts from 0 at the top and `col` from 0 at the left, so both lie in `0 … N−1`.
- A cell's **flat index** is `row · N + col`, in `0 … N²−1`. A move is identified by the flat index of the cell it fills: its **action index**.
- A position's **ply** is the number of moves made so far, so the empty starting board is ply 0. X moves from even plies and O from odd plies.

## Side to move

Because turns alternate strictly, the board alone tells you whose turn it is, as long as the game is still running. A board with a pattern, or a full board, has nobody to move. X is to move when X and O have equally many marks. O is to move when X has one more.

## Lines and pattern detection

A pattern lies along one of four directions, given as `(Δrow, Δcol)`:

| Direction | `(Δrow, Δcol)` |
|---|---|
| Horizontal | `(0, 1)` |
| Vertical | `(1, 0)` |
| Diagonal | `(1, 1)` |
| Anti-diagonal | `(1, −1)` |

Cells `c`, `c + d` and `c + 2d` form a **candidate triple**, given a starting cell `c` and a direction `d`, when all three cells lie on the board. `c` and `d` are `(row, col)` pairs added component-wise, and a cell lies on the board only if both of its components are in `0 … N−1`. Don't add offsets to flat indices. They wrap around the edges, which the rules forbid, and produce false wins.

A triple is a pattern when its outer cells hold the same mark and its middle cell holds the other mark.

**Checking only near the last move:** the game ends at the first pattern, so a position where the game is still running contains no pattern. A move changes only one cell, so any new pattern must include that cell. Checking for a win therefore needs only the candidate triples containing the last move. In each of the 4 directions, that cell can be the first, middle or last cell of a triple, so there are at most 12 triples to check.

## Scoring

| Result | Value for X | Value for O |
|---|---|---|
| X wins | +1 | −1 |
| O wins | −1 | +1 |
| Draw | 0 | 0 |

## Game properties

These facts follow from the rules. They are listed here so nobody has to re-derive them.

- **Game length.** Without resignation or timeout, a game lasts at least 3 moves and at most `N²`. The earliest possible win is the third move, played from ply 2: X plays, O plays next to it, then X plays on the far side of that O.
- **Who fills the last cell.** When `N²` is even (as with `N = 12`, 144 cells), O makes the last possible move. When it is odd, X does.
- **Draws are possible for every `N`.** A full board from legal play has ⌈N²/2⌉ X marks and ⌊N²/2⌋ O marks. Fill the first ⌈N²/2⌉ cells in flat-index order with X and the rest with O. Every direction steps to a higher flat index, so along any line the marks switch from X to O at most once, and no pattern can form. For `N = 12`, this gives rows 0–5 all X and rows 6–11 all O. Any full board with those counts and no pattern can be reached through legal play. Play its marks in any order that alternates X and O: every position along the way holds a subset of its marks, so none contains a pattern.
- **Board symmetry.** The rules are unchanged under the 8 symmetries of the square: 4 rotations, each with or without a reflection. A position and its image under any of these have the same game-theoretic value.
- **Mark symmetry.** The pattern rule treats X and O identically. The game's future therefore depends only on which marks belong to the player to move and which to the opponent, not on which of them is X. Positions can be represented from the mover's perspective ("my marks" and "opponent's marks") without losing information. This only works in that mover-relative representation. On an actual board, swapping X and O gives a legal position only when X is to move (equal counts). When O is to move, the swapped board has more O marks than X marks, which legal play never produces.
