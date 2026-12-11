# OXOX rules

These are the complete rules of OXOX. For how the engine represents the game, and for facts that follow from the rules, see [engine notes](engine-notes.md).

## The game in one paragraph

Two players, X and O, take turns placing their mark on an empty cell of a 12×12 board. X goes first. A player wins by completing three marks in a row that alternate, either **X O X** or **O X O**. If the board fills up without that happening, the game is a draw.

## What kind of game it is

- **Two players** compete against each other, and there are no teams.
- **Zero-sum:** one player's win is the other's loss, and a draw is neutral for both.
- **Turn-based:** players move one at a time, never at the same time.
- **Perfect information:** both players see the whole board at all times. Nothing is hidden.
- **No chance:** there are no dice, cards, or random events. Only the players' choices decide the game.

## Equipment

- A square board of **12×12** cells. The size is a setting of the game. 12 was chosen through human play and preference, and it may change if it turns out to unbalance the game. The rules work the same for any board of at least 3×3.
- Marks for each player: X for one, O for the other.

## Setup

The board starts empty. X moves first.

## Playing

- On your turn, you must place one of your own marks on **any empty cell**. Marks don't need to touch others or fall to the bottom of the board.
- You can't pass. As long as the game hasn't ended, there is always an empty cell to play.
- A placed mark is permanent: it is never moved, removed, or changed.
- Players strictly alternate: X, O, X, O, …

## The winning pattern

A **pattern** is three cells **next to each other in a straight line** (horizontal, vertical, or diagonal) where the outer two hold the same mark and the middle one holds the other mark:

- `X O X`, or
- `O X O`.

Details:

- The three cells must be directly adjacent, with no gaps, and none of them may be empty.
- Lines end at the edge of the board; they don't wrap around to the opposite side.
- Both patterns count for both players. A pattern doesn't belong to whoever owns the outer marks.

## Winning and drawing

After every move:

1. **Win:** if the move created a pattern, the player who made the move wins immediately. It doesn't matter which part of the pattern the new mark is. For example, if X places an X between two Os, the result is `O X O`, and X wins.
2. **Draw:** otherwise, if every cell is now filled, the game is a draw.
3. Otherwise, the other player moves.

So a pattern made with the very last empty cell is a win, not a draw. A single move that creates several patterns at once is still just one win.

## Not part of the rules

The rules include no resignation, time limits, move limits, or swap rule to make up for X moving first. A game ends only by a win or a full board.
