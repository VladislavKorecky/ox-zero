# ox-zero
An AlphaZero engine that learns to master OXOX through self-play.

OXOX is a two-player game on a 12×12 board where you win by completing `X O X` or `O X O` in a line, whichever marks it is made of. [oxox-lib](https://github.com/VladislavKorecky/oxox-lib) introduces it and holds its rules.

## Goal
Learn OXOX from nothing but its rules: no human games, no hand-written strategy. As AlphaZero did for chess and Go, the engine plays itself, trains a neural network on those games and searches with it.

The way there is measured, not guessed. Every engine is a named, reproducible player, and the match runner plays engines against each other to say, with confidence intervals, whether a change made one stronger.

## What's here
- **The `ox-zero` program:** a stateless command-line engine. Every call is one question about a position (the best move, or a live analysis) and one answer, in text or JSON. Frontends build on it, such as the terminal analysis board [ox-zero-tui](https://github.com/VladislavKorecky/ox-zero-tui).
- **Named engines:** a build ships several engines, such as `mcts-1`. A name pins exactly how an engine plays and says nothing about strength, so a small engine for old hardware and a large one can both be in play. Today's engine, `mcts-1`, is plain Monte Carlo tree search, the baseline the AlphaZero engines will be measured against.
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
- [Game rules](docs/game-rules.md): the rules of OXOX.
- [Game model](docs/game-model.md): what kind of game OXOX is, how the engine represents it (coordinates, win detection, scoring), and what follows from the rules.
- [Design](docs/design/README.md): the engine's architecture, its named engines, its CLI and the match runner.
- [Development](docs/development.md): setting up the repository, running tests and lint, CI and releases.
