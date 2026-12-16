# Match runner

A tool that plays two engine builds against each other and measures which one is stronger.

## Boundary

The match runner is its own top-level package, `ox_zero_match`, started with `python -m ox_zero_match`. It is not part of the shipped distribution.

- **Contestants are commands.** Each engine is a command line, such as a local build or a tagged release run by uv, and the runner talks to it only through the [CLI](cli.md) protocol. That measures each build end to end, and any program that speaks the protocol can play.
- **The rules come from the game layer.** The runner imports `ox_zero.game` to check every move and decide when a game ends. Asking `ox-zero status` instead would trust a build of the program being tested.

## Usage

```
uv run python -m ox_zero_match \
  --engine-a "uvx --from git+https://github.com/VladislavKorecky/ox-zero@v0.2.0 ox-zero" \
  --engine-b "uvx --from git+https://github.com/VladislavKorecky/ox-zero@v0.1.0 ox-zero" \
  --pairs 100
```

| Flag | Meaning | Default |
|---|---|---|
| `--engine-a CMD`, `--engine-b CMD` | The engines' commands, split like a shell line. | required |
| `--pairs N` | Openings to play, each twice. | required |
| `--time MS` | Milliseconds per move. | 1000 |
| `--sims K` | Simulations per move, in place of `--time`. | none |
| `--seed INT` | Match seed, at least 0. | random |
| `--out PATH` | Record file. It must not exist yet, so no record is ever overwritten. | `matches/<UTC time>.jsonl` |

Results are reported from engine A's point of view. Progress goes to stderr, one line per finished game with an estimate of the time left, and the summary to stdout.

## Games

- **Budget.** Each move is one `ox-zero move` call with the same `--time` or `--sims` for both engines. The budget is per move: the engine knows no game clock. Equal time is the default comparison, so games run one at a time on an otherwise idle device. `--time` counts from the end of the engine's startup, so startup costs wall time, not thinking time.
- **Fair pairs.** Every opening is played twice, with A as X and then B as X.
- **Openings.** Every pair starts from two fixed moves, X's then O's, drawn from the match seed without repeats. Openings that X can win on the next move are excluded: with two marks on the board, that happens exactly when O is next to X and the cell beyond O is on the board. On 12×12 that leaves 19,712 of the 20,592 ordered two-move openings. Symmetric openings count as distinct, because a network isn't guaranteed to treat them the same.
- **Seeds.** The match seed draws the openings and a seed for every game, and each game's seed draws the `--seed` of each of its moves. With `--sims`, a game replays exactly from its seed. With `--time`, it doesn't, and the record's move list is what happened.
- **Failures.** If an engine can't be started, crashes, answers with an error or plays an illegal move, the match stops with exit code 1, naming the engine, and the summary that follows lists both engines' commands. A record that can't be written stops it the same way. Ctrl-C stops it too, with exit code 130. Either way, the games finished so far stay in the record and the summary. A game whose pair partner never finished counts in the wins, draws and losses but not in the pair statistics.

## Statistics

Each pair of games is one sample, because both games share an opening (the pentanomial model). In a pair, A scores 0, ½, 1, 1½ or 2 points, and the pair's score is half that.

- **Score:** the mean pair score, which equals A's mean score per game.
- **Elo difference:** `−400 · log10(1/score − 1)`, A minus B. A clean sweep gives ±∞.
- **95% interval:** `score ± 1.96 · s / √pairs`, where `s` is the sample standard deviation of the pair scores, with both ends mapped to Elo. Ends at or past a score of 0 or 1 are ±∞. It needs at least two pairs. When every pair has the same score, the interval has zero width: on those openings the engines played identically. With few pairs that says little, so read it together with the number of pairs.

Counting pairs rather than games keeps the opening's own bias out of the noise. When an opening favours X, both engines win it as X. Per game that looks like a win and a loss. Per pair, it is one even result.

The summary also lists W/D/L per game and the number of pairs at each point total.

## Records

A record file is JSON Lines, written as the match runs and flushed after every game. Moves are `[row, col]`.

The first line describes the match:

```
{"type": "match", "started": "2026-12-16T12:58:56+00:00",
 "engines": {"A": {"command": ["uvx", …], "version": "ox-zero 0.3.0"}, "B": {…}},
 "runner": {"commit": "18e2181…", "dirty": false},
 "budget": {"time": 1000}, "seed": 1, "pairs": 100}
```

- `version` is what the engine's `--version` prints, or `null` for builds without it (`v0.1.0` and `v0.2.0`).
- `runner` is the git commit of the runner's source and whether `src/`, which holds the runner and the game rules it uses, had uncommitted changes. Both are `null` outside a git checkout.

Every finished game adds a line:

```
{"type": "game", "pair": 0, "x": "A", "o": "B", "opening": [[9, 6], [8, 11]],
 "seed": 7399589116837456607, "moves": [[9, 6], [8, 11], [0, 0], …],
 "seeds": [512…, …], "result": "x_wins"}
```

`moves` holds the whole game, opening included. `seeds` holds one seed for each move after the opening.
