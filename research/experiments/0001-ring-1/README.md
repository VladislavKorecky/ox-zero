# 0001: Is every ring-1 opening lost for X?

## Question

If X opens on ring 1, one cell in from the edge, can O always force a win? The answer is a fact about OXOX in its own right, and it tells us which openings are too one-sided to compare engines with. Ticket: [#72](https://github.com/VladislavKorecky/ox-zero/issues/72).

## Hypotheses

**After any X opening on ring 1, O can force a win.** The board's symmetries leave five openings to settle: 1,1, 1,2, 1,3, 1,4 and 1,5.

Only a way for X to avoid losing against everything O can do would prove this wrong, and this method can't find one. So each opening ends as either **proven lost** or **unknown**.

## Method

A search looks for a plan with which O wins, and a separate checker confirms every plan it finds. Both are in Python.

### The search

The search tries every move of both sides, within two limits:

- **Depth:** O must win within `k` of its own moves.
- **Region:** O plays only inside a chosen set of cells, fixed before the search starts.

Both limits apply to O, the side that has to find a win. They can make the search miss a win, but never invent one.

X's moves are cut down too, but only by those that provably can't matter. X may play any empty cell in the region or next to it (diagonals included). All its other moves are left out, and a single **pass** stands for them, because an X on any of those cells has no effect:

1. The marks of a pattern alternate, so every X in a pattern is directly next to an O.
2. O only ever has marks inside the region. An X that is neither in the region nor next to it is therefore never part of a pattern, for either side.
3. It doesn't block O either, because O never plays on its cell.

The real board can run out of such cells while the search always allows a pass. That only helps X. The formal proof is in [proof.md](proof.md).

A position counts as "O wins" or "not found". The search stops looking at a position's other moves once one of them settles it, and it tries threats and blocks first. Neither changes the answer.

### Regions and time

For an opening at `1,c`, O gets these regions in turn, cut off at the edge of the board:

| Region | Rows | Columns |
|---|---|---|
| Small | 0–3 | `c−2` to `c+2` |
| Medium | 0–5 | `c−3` to `c+3` |
| Whole board | 0–11 | 0–11 |

In each region, `k` grows from 1 until a win is found or 4 minutes have passed. The first win settles the opening. The searches run on five cores, so they take at most a quarter of an hour.

### The checker

The checker shares no code with the search and takes the rules from oxox-lib. It replays O's plan on the full board. At each of X's turns, every legal move must either have an answer in the plan or be shown to have no effect: it is not next to any cell that O holds or still plays in that part of the plan, and it is not a cell O still plays. The checker then replays the plan a second time without that shortcut, playing every legal X move one by one.

An opening is proven lost only if the checker accepts its plan.

### Points to get right

- After a pass, counting marks no longer tells whose turn it is, so the search tracks the turn itself.
- Either side can win with either pattern, so both are checked after every move.
- A region never grows during a search. A larger one means a new search.
- The search remembers no positions between branches. It is slower, but it removes a common source of wrong results.

### What the method can't show

- "Unknown" doesn't mean that X is safe. It means that O has no win inside the regions and depths that were searched, which the results list for each opening.
- The proofs are about X's first move. A ring-1 mark later in the game loses the same way only if no other mark interferes with the plan.

## Results

Run at commit `920b6ca`:

```
uv run python research/experiments/0001-ring-1/run.py research/experiments/0001-ring-1/results
```

It finished in seconds. The checker accepted a plan for every opening, both with and without the shortcut for moves that have no effect. The last column counts the positions it went through without the shortcut, trying every legal X move.

| X opens | O starts with | O wins within | Region | Positions checked |
|---|---|---|---|---|
| 1,1 | 0,1 | 3 moves | Small | 283 |
| 1,2 | 0,3 | 3 moves | Small | 283 |
| 1,3 | 0,2 | 4 moves | Medium | 17,119 |
| 1,4 | 0,3 | 4 moves | Medium | 17,119 |
| 1,5 | 0,4 | 4 moves | Medium | 17,119 |

Against 1,1 and 1,2, O wins with threats alone. The other three need one quiet move, O's second. For example, after X 1,3:

1. O 0,2 threatens 2,4, so X blocks there.
2. O 3,2 threatens nothing yet, but every X reply loses.
3. If X plays far away, O 0,3 threatens 2,3. X has to block there, but its own mark then completes O's line: O wins at 1,4, with `O X O` on 3,2, 2,3 and 1,4.

[`results/`](results/) holds the log and the full plans, with O's answer to every X move. When two regions solve an opening at the same moment, both plans are kept, so a rerun can add or lose a second plan.

## Conclusion

**The hypothesis holds: every X opening on ring 1 is lost.** O wins within 3 moves against 1,1 and 1,2, and within 4 against 1,3, 1,4 and 1,5. The board's symmetries carry this over to all 36 cells of ring 1.

This is a proof, not a measurement. It rests on oxox-lib's rules and on the checker, which played every legal X move against every plan.

What follows:

- The result belongs in oxox-lib's game model: [oxox-lib#2](https://github.com/VladislavKorecky/oxox-lib/issues/2).
- Openings that start on ring 1 are decided before the engines play, unless O's fixed reply spoils the plan.

## Observations

- The search was far cheaper than planned for: seconds instead of minutes. It may be able to settle other openings too.
