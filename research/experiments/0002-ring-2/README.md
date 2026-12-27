# 0002: Is every ring-2 opening lost for X?

## Question

Every X opening on ring 1 is lost ([0001](../0001-ring-1/README.md)). Does the weakness go deeper: can O also force a win when X opens on ring 2, two cells in from the edge? Ticket: [#75](https://github.com/VladislavKorecky/ox-zero/issues/75).

## Hypotheses

**After any X opening on ring 2, O can force a win.** The board's symmetries leave four openings to settle: 2,2, 2,3, 2,4 and 2,5.

As in 0001, this method can't prove the hypothesis wrong. Each opening ends as either **proven lost** or **unknown**. Unknown is a real possibility here: on ring 1, X can't answer an O placed on its outer side, because the cell beyond is off the board. On ring 2 that cell exists, so the same O gives X a win.

## Method

The [search and the checker of 0001](../0001-ring-1/README.md#method), used unchanged: O is limited to a region and to `k` moves, and X to the moves that can have an effect, plus a pass for all the others.

For an opening at `2,c`, O gets these regions, cut off at the edge of the board:

| Region | Rows | Columns |
|---|---|---|
| Small | 0–4 | `c−2` to `c+2` |
| Medium | 0–6 | `c−3` to `c+3` |
| Whole board | 0–11 | 0–11 |

In each region, `k` grows from 1 until a win is found or 3.5 hours have passed. The twelve searches share eight cores, so the experiment takes at most about 7 hours. That is much longer than usual, but it runs overnight on an idle computer, and a longer search makes "unknown" say more. The first win settles its opening and stops the opening's other searches.

The checker replays every plan twice: once treating X moves that have no effect as a group, and once playing every legal X move one by one. The second replay grows very fast with the plan's length, so it stops after 10 minutes. If it doesn't finish, the proof rests on the first replay and on 0001's argument that far moves have no effect, and the results say so.

### What the method can't show

- "Unknown" doesn't mean that X is safe, only that O has no win inside the regions and depths that were searched.
- The proofs are about X's first move, with no other marks on the board.

## Results

Not run yet.

## Conclusion

Not run yet.

## Observations

None yet.
