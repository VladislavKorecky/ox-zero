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

Run overnight at commit `3edefd3`, on an Apple M3 with nothing else to do:

```
uv run python research/experiments/0002-ring-2/run.py research/experiments/0002-ring-2/results
```

It ran for its full 7 hours and **found no win for O**. The table shows how many O moves deep each search got:

| X opens | Small region | Medium region | Whole board |
|---|---|---|---|
| 2,2 | complete | 8 | 5 |
| 2,3 | complete | 7 | 5 |
| 2,4 | complete | 7 | 5 |
| 2,5 | complete | 7 | 5 |

**Complete** means that no depth is left to search. The small region has 25 cells and X's mark takes one, so O can't play more than 24 moves in it, and the search went past that.

In the medium region, each extra move took 17 to 33 times longer than the last: 7 moves took about half an hour, and 8 took two hours for 2,2.

No plan was found, so the checker had nothing to check. [`results/log.jsonl`](results/log.jsonl) lists every finished depth.

## Conclusion

**Unknown for all four openings.** The hypothesis is neither proven nor disproven, but ring 2 is clearly not weak in the way ring 1 is:

- Every ring-1 opening is lost within 4 moves of O, in the small or medium region. Against ring 2, no win turned up within 5 moves on the whole board, or within 7 in the medium region.
- O can't force a win with moves in the small region alone, however long it takes. This is exact: the pass always stands for a real move there, because X never runs out of far cells.
- If O can force a win, it needs cells outside the small region and more moves than were searched.

These are results of the search alone. The checker confirms wins, not their absence. What supports them is that the search agrees with a brute force on small boards ([0001's tests](../0001-ring-1/test_ring_1.py)).

What follows: ring-2 openings stay among the openings for matches, because none is proven lost.

## Observations

- On the whole board no cell is far, so the pass there is a move X doesn't really have. In principle that could hide a win for O. It can't invent one.
- The small-region searches kept repeating themselves after 24 moves, until their time ran out, and held four cores for hours. A search should stop once its depth exceeds the region's free cells.
- Going much deeper needs a better search, not more time. Remembering positions that were already searched is the obvious candidate.
