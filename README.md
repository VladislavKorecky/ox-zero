# ox-zero
An AlphaZero engine that learns to master OXOX through self-play.

## Goal
Help people learn and explore OXOX. Very little is known about the game yet, and just as engines have helped chess players understand theirs, a strong engine can show what a position is worth, which moves matter and where a game turns.

Nobody can teach it what we don't know ourselves, so it learns from nothing but the rules in [oxox-lib](https://github.com/VladislavKorecky/oxox-lib). As AlphaZero did for chess and Go, it plays itself, trains a neural network on those games and searches with it.

## What's here
- **The `ox-zero` program:** a stateless command-line engine. Every call is one question about a position (the best move, or a live analysis) and one answer, in text or JSON. Frontends build on it, such as the terminal analysis board [ox-zero-tui](https://github.com/VladislavKorecky/ox-zero-tui).
- **Named engines:** a build ships several engines, such as `mcts-1`. A name pins exactly how an engine plays and says nothing about strength, so a small engine for old hardware and a large one can both be in play. Today there are two: `mcts-1`, plain Monte Carlo tree search, the baseline; and `origin`, the first AlphaZero engine, trained by self-play.
- **The match runner:** plays two engines, from any two commits, against each other over many openings and reports the Elo difference.

## Quick start
You need [uv](https://docs.astral.sh/uv/).

```
uv tool install git+https://github.com/VladislavKorecky/ox-zero
ox-zero info                                       # the version and its engines
ox-zero move --engine mcts-1 --moves 5,6 5,7       # X at 5,6, O at 5,7: X to move
```

```
= 5,8
  eval +1.00
  status ongoing
```

X wins at once with 5,8, completing `X O X`. `--format json` gives the same answer for programs: `{"final": true, "best": [5, 8], "eval": 1.0, "status": "ongoing"}`.

## Docs
- [Architecture](docs/architecture.md): what the program is on the inside, its stateless contract, and how it is distributed.
- [Engines](docs/engines/README.md): named engines, what a name promises, fingerprints and retiring, and how each engine plays.
- [CLI](docs/cli.md): the `ox-zero` command: commands, flags, position and move formats, output and error codes.
- [Training](docs/training.md): how networks learn through self-play: the training data, the training steps, and starting and resuming runs.
- [Match runner](docs/match-runner.md): playing engines from two commits against each other: openings, statistics and match records.
- [Development](docs/development.md): setting up the repository, running tests and lint, CI and releases.
- [Research](research/README.md): experiments and training runs, what they found, and how they are recorded.

The [rules of OXOX](https://github.com/VladislavKorecky/oxox-lib/blob/main/docs/game-rules.md) and its [game model](https://github.com/VladislavKorecky/oxox-lib/blob/main/docs/game-model.md) (coordinates, win detection, scoring) are in oxox-lib.
