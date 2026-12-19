# Match runner

A tool that plays two engine builds against each other and measures which one is stronger.

It answers whether a change made the engine better: a new algorithm against the old one (MCTS against random), a training checkpoint against the previous one, or any change that might quietly make it weaker. Strength is measured by playing many games from varied openings and reporting, from engine A's point of view:

- **Elo difference with a 95% confidence interval:** the main answer. If the interval excludes 0, one engine is measurably stronger, and the sign says which. See [statistics](#statistics).
- **Wins, draws and losses** and the **score** (mean points per game: 1 for a win, ½ for a draw).
- **A record** of every game, enough to reproduce and inspect any result.

## Boundary

The match runner is its own top-level package, `ox_zero_match`, started with `python -m ox_zero_match`. It is not part of the shipped distribution.

- **Contestants are engines in commits.** Each contestant is one of the [engines](engines/README.md) of a commit of this repository, built as it was committed (see [building](#building)), and the runner talks to it only through the [CLI](cli.md) protocol. That measures each build end to end. The same engine in two commits, such as `main:mcts-1` against `HEAD:mcts-1`, tests whether a change altered its strength.
- **The rules come from oxox-lib.** The runner imports `oxox` from its own environment, not a contestant's build, to check every move and decide when a game ends, so no build referees its own games.

## Usage

```
uv run python -m ox_zero_match --engine-a HEAD:mcts-1 --engine-b v1.0.0:mcts-1 --pairs 100
```

| Flag | Meaning | Default |
|---|---|---|
| `--engine-a REF:ENGINE`, `--engine-b REF:ENGINE` | The contestants: a git ref (a tag, branch, commit hash or expression such as `HEAD~1`) and the name of an engine in its build. Engine names never contain a colon, so the last one separates the two, and a ref such as `main@{2026-12-01 10:00}` keeps its own. | required |
| `--pairs N` | Openings to play, each twice; at most 2,492. | required |
| `--time MS` | Milliseconds per move. | 1000 when no limit is given |
| `--sims K` | Simulations per move. With `--time` too, the engine stops at whichever it reaches first. | none |
| `--seed INT` | Match seed, at least 0. | random |
| `--out PATH` | Record file. It must not exist yet, so no record is ever overwritten. | `matches/<UTC time>.jsonl` |

## Building

The runner must be started from a git checkout of this repository, and it needs uv. Before the match starts, it prepares each contestant in four steps:

1. **Resolve.** git turns the ref into a full commit hash, once, so a branch that moves during the match doesn't change the engine. A ref that names no commit is a usage error, and so is an ambiguous one, such as a tag and a branch of the same name: git would pick one silently, so the runner asks for the full name instead, such as `refs/tags/v1.0.0`. Branches and tags are read from the local repository, which the runner doesn't fetch, so a local `main` can be behind `origin/main`.
2. **Install.** The commit's files are exported from git into `builds/<commit>/`, and `uv sync --locked --no-dev --no-editable` installs it there with the dependencies from its own lockfile. A build already there is reused. `builds/` is ignored by git and can be deleted at any time.
3. **Check.** The build's [`info`](cli.md#info) must list the contestant's engine; otherwise the runner stops and names the engines the build does ship. A build from before 1.0.0 has no `info` and can't play. A build of another major version than the runner's gets a warning but plays: retiring an engine is a major version, and old engines against new ones is what matches are for.
4. **Run.** Every move runs the build's `ox-zero` program directly, with no uv or network in between.

Only commits play. When an engine is the checked-out commit and the working tree has uncommitted changes, the runner warns that the changes don't play: commit them to test them.

## Output

Results are reported from engine A's point of view.

Before the match, stderr names each engine's ref and short commit, such as `engine A: HEAD at 5568d98`. While the match runs, a progress line on stderr is redrawn after every game. It shows a bar, the games played, A's wins–draws–losses, the Elo difference so far and an estimate of the time left, from the average game so far. It is drawn only when stderr is a terminal, so a log of the run stays clean.

```
[███████░░░░░░░░░░░░░]  74/200 games  A 41–5–28  Elo +62  ~18m left
```

At the end, including after an abort, a summary goes to stdout:

```
A        ox-zero 1.1.0  (HEAD:mcts-1 at 5568d98)
B        ox-zero 1.0.0  (v1.0.0:mcts-1 at 2dd0edc)

Games    200 (100 pairs), 1000 ms per move
A        118 wins, 9 draws, 73 losses  (score 0.613)
Elo      +79.8   95% interval +40.1 … +121.5
Verdict  A is stronger

Record   matches/20261217T143000Z.jsonl
```

- Each contestant is shown with its build's version, its ref, its engine and its short commit.
- An unfinished match shows `Games 37 of 200`.
- The **verdict** reads the 95% interval: `A is stronger` when it lies above 0, `B is stronger` when below, `no clear difference` when it contains 0, and `too few pairs to tell` before there is an interval.

## Games

- **Budget.** Each move is one `ox-zero move --engine NAME` call, given the current board with `--position`, with the same `--time` and `--sims` limits for both engines. The budget is per move: the engine knows no game clock. Equal time is the default comparison, so games run one at a time on an otherwise idle device. `--time` counts from the end of the engine's startup, so startup costs wall time, not thinking time.
- **Fair pairs.** Every opening is played twice, with A as X and then B as X.
- **Openings.** Every pair starts from two fixed moves, X's then O's.
  - Openings that X can win on the next move are excluded, because every engine finds that win and the games would say nothing. With two marks on the board, that happens exactly when O is next to X and the cell beyond O is on the board. On 12×12 that leaves 19,712 of the 20,592 ordered two-move openings.
  - Openings that are images of each other under the board's 8 symmetries (rotations and reflections) have the same value, so they count as one. That leaves 2,492 openings.
  - A match draws its openings from these 2,492 at random, each equally likely, without repeats, so even a few pairs spread across the whole board. Each drawn opening is played in one of its 8 orientations, chosen at random, so no orientation of the board is favoured.
  - Whether an engine evaluates symmetric positions alike is a separate question, outside the match runner.
- **Seeds.** The match seed draws the openings, their orientations and a seed for every game, and each game's seed draws the `--seed` of each of its moves. With `--sims`, a game replays exactly from its seed. With `--time`, it doesn't, and the record's move list is what happened.
- **Failures.** If an engine can't be built, or its build doesn't ship it, the runner stops before the record is created, with exit code 1. If an engine can't be started, crashes, answers with an error or plays an illegal move, the match stops with exit code 1 and the message names the engine, its ref and its commit. A record that can't be written stops it the same way. Ctrl-C stops it too, with exit code 130. Either way, the games finished so far stay in the record and the summary. A game whose pair partner never finished counts in the wins, draws and losses but not in the pair statistics.

## Statistics

Each pair of games is one sample, because both games share an opening (the pentanomial model). In a pair, A scores 0, ½, 1, 1½ or 2 points, and the pair's score is half that.

- **Score:** the mean pair score, which equals A's mean score per game.
- **Elo difference:** `−400 · log10(1/score − 1)`, A minus B. A clean sweep gives ±∞.
- **95% interval:** `score ± 1.96 · s / √pairs`, where `s` is the sample standard deviation of the pair scores, with both ends mapped to Elo. Ends at or past a score of 0 or 1 are ±∞. It needs at least two pairs. When every pair has the same score, the interval has zero width: on those openings the engines played identically. With few pairs that says little, so read it together with the number of pairs.

Counting pairs rather than games keeps the opening's own bias out of the noise. When an opening favours X, both engines win it as X. Per game that looks like a win and a loss. Per pair, it is one even result.

## Records

A record file is JSON Lines, written as the match runs and flushed after every game. Moves are `[row, col]`.

The first line describes the match:

```
{"type": "match", "started": "2026-12-16T12:58:56+00:00",
 "engines": {"A": {"ref": "HEAD", "commit": "5568d98…", "engine": "mcts-1", "version": "1.1.0"},
             "B": {…}},
 "runner": {"commit": "18e2181…", "dirty": false, "oxox_lib": "1.0.0"},
 "budget": {"time": 1000}, "seed": 1, "pairs": 100}
```

- `ref` is the engine's ref as given and `commit` the full hash it named when the match started.
- `engine` is the engine the contestant played and `version` the version its build's `info` answered.
- `runner` says what refereed: the git commit of the runner's source, whether `src/`, `pyproject.toml` or `uv.lock` had uncommitted changes (`null` for both outside a git checkout), and `oxox_lib`, the version of the rules it played by.

Every finished game adds a line:

```
{"type": "game", "pair": 0, "x": "A", "o": "B", "opening": [[9, 6], [8, 11]],
 "seed": 7399589116837456607, "moves": [[9, 6], [8, 11], [0, 0], …],
 "seeds": [512…, …], "result": "x_wins"}
```

`moves` holds the whole game, opening included. `seeds` holds one seed for each move after the opening.
