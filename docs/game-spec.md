# OXOX game specification

This document defines the rules of OXOX completely. It is the single source of truth for the game engine and every tool built on it.

## Classification

OXOX is a two-player, zero-sum, turn-based game with perfect information and no chance. Players alternate placing marks, both players see the whole board at all times, and nothing is random. Every game ends after at most N² moves (see [Parameters](#parameters)), in a win for one player or a draw.

## Parameters

| Parameter | Meaning | Default | Constraint |
|---|---|---|---|
| `N` | Side length of the square board | `12` | `N ≥ 3` |

The default of 12 was picked through human play and preference, not analysis. It may change if it turns out to unbalance the game. Every rule below is written in terms of `N`.

With `N < 3`, no line of three cells fits on the board, so every game would be a draw. That is why the constraint is `N ≥ 3`.

## Board and coordinates

- The board is an `N × N` grid of cells. Each cell is empty, holds an `X`, or holds an `O`.
- A cell is addressed as `(row, col)`, zero-indexed: `row` counts from 0 at the top and `col` from 0 at the left, so both lie in `0 … N−1`.
- A cell also has a flat index `row · N + col`, in `0 … N²−1`. A move is identified by the flat index of the cell it fills (its *action index*). Turns are counted separately, in plies.
- The board's edges are hard edges: lines do not wrap around to the other side.

## Players

- There are two players, called **X** and **O** after the marks they place.
- **X moves first.** No swap rule or other first-move compensation exists.

## Initial state

The board starts empty, with X to move.

## Moves

- On their turn, a player must place one of their own marks on any empty cell. Gravity and adjacency requirements do not exist.
- The legal moves are exactly the empty cells. Passing is not allowed, and a player always has at least one legal move until the game ends.
- A placed mark is permanent: it is never moved, removed, or flipped.
- The players alternate turns strictly. X therefore moves on plies 1, 3, 5, … and O on plies 2, 4, 6, … (ply = move number, counting from 1).

Because turns alternate strictly, the side to move follows from the board alone. It is X's turn when the counts of X and O marks are equal, and O's turn when X has one more.

## Pattern

A **pattern** is three cells that are consecutive along one line, where:

- the two outer cells hold the same mark, and
- the middle cell holds the other mark.

In other words, the three cells read `X O X` or `O X O` in either direction. Neither pattern belongs to a particular player: the two are equivalent, and either one ends the game.

The **lines** are the four directions, given as `(Δrow, Δcol)`:

| Direction | `(Δrow, Δcol)` |
|---|---|
| Horizontal | `(0, 1)` |
| Vertical | `(1, 0)` |
| Diagonal | `(1, 1)` |
| Anti-diagonal | `(1, −1)` |

Cells `c`, `c + d`, `c + 2d` form a candidate triple for a starting cell `c` and a direction `d`, provided all three cells lie on the board. Here `c` and `d` are `(row, col)` pairs added component-wise, and a cell lies on the board only if both of its components are in `0 … N−1`. Adding offsets to flat indices would wrap around the edges, which the rules forbid. The cells must be adjacent: gaps are not allowed, and empty cells never form part of a pattern.

Runs longer than three (such as `X O X O`) are not a separate case. They contain a pattern, and the game ended when the first such pattern appeared.

## End of the game

The following checks run after every move, in this order:

1. **Win.** If the board now contains a pattern, the player who just moved wins. This holds whether the move placed an outer cell or the middle cell. For example, X placing an X between two Os, creating `O X O`, wins for X.
2. **Draw.** Otherwise, if the board is full (all `N²` cells occupied), the game is a draw.
3. **Continue.** Otherwise, the turn passes to the other player.

Consequences:

- A win takes priority over a draw. A pattern created by the move that fills the last cell is a win.
- The game ends as soon as the first pattern appears, so any position where the game is still running contains no pattern.
- A move changes only one cell, so a new pattern must include the cell just played. Checking for a win only needs the candidate triples that contain that cell: in each of the 4 directions it can be the first, middle, or last cell, which gives at most 12 triples.
- A move can create several patterns at once. That is still a single win for the mover.

## Outcomes and scoring

| Result | Score for X | Score for O |
|---|---|---|
| X wins | +1 | −1 |
| O wins | −1 | +1 |
| Draw | 0 | 0 |

The two players' scores always sum to zero. A game never ends any other way: the rules include no resignation, time control, move limit, or repetition rule. Repetition cannot happen anyway, because every move adds a mark.

## Derived facts

These facts follow from the rules above. They are listed so nobody has to re-derive them.

- **Game length.** A game lasts at least 3 plies and at most `N²` plies. The earliest possible win is X's second move, ply 3: X, then O next to it, then X on the far side of that O.
- **Who fills the last cell.** When `N²` is even (for example `N = 12`, 144 cells), O makes the last possible move. When it is odd, X does.
- **Draws are possible for every `N`.** A full board from legal play has ⌈N²/2⌉ X marks and ⌊N²/2⌋ O marks. Fill the first ⌈N²/2⌉ cells in flat-index order with X and the rest with O. Every direction steps to a higher flat index, so along any line the marks switch from X to O at most once, and no pattern can form. For `N = 12`, this gives rows 0–5 all X and rows 6–11 all O. Any full board with those counts and no pattern can be reached through legal play. Play its marks in any order that alternates X and O: every position along the way holds a subset of its marks, so none contains a pattern.
- **Board symmetry.** The rules are unchanged under the 8 symmetries of the square: 4 rotations, each with or without a reflection. A position and its image under any of these have the same game-theoretic value.
- **Mark symmetry.** The pattern rule treats X and O identically, so the game's future depends only on which marks belong to the player to move and which to the opponent, not on which of them is X. Positions can therefore be represented from the mover's perspective ("my marks" and "opponent's marks") without losing information. This holds only for that mover-relative representation. On an actual board, swapping X and O gives a legal position only when X is to move (equal counts). When O is to move, the swapped board has more O marks than X marks, which legal play never produces.
