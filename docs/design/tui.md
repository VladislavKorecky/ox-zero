# TUI

A terminal interface to the engine, built with [Textual](https://textual.textualize.io), for playing games with the mouse and stepping through them with the keyboard.

## Boundary

The TUI is its own top-level package, `ox_zero_tui`, shipped in the same distribution as the engine. It talks to the engine only by running `ox-zero` commands and reading their JSON answers (see [CLI](cli.md)), and never imports `ox_zero`. That keeps it movable to a repository of its own, and makes it the first real user of the CLI protocol: anything awkward it runs into is a protocol issue.

Textual is an optional dependency, behind the `tui` extra, so installing the engine alone doesn't pull it in. The TUI is started with `python -m ox_zero_tui` in an environment that has the extra, for example straight from a release wheel:

```
uv run --python 3.15 --no-project --with "ox-zero[tui] @ <wheel URL>" python -m ox_zero_tui
```

It runs the `ox-zero` command found on the `PATH`, which in that environment is the wheel's own.

## State

The TUI holds the game; the engine holds none of it.

- **History:** the moves played, as a single line, and a cursor marking the shown position. Playing a move from an earlier position discards the moves after it.
- **Status:** for every position it shows, the TUI asks `ox-zero status` for the result, the side to move and the legal moves. Until the answer arrives, clicks on the board are ignored, so every move the TUI plays is one the engine called legal. If the engine can't be run or answers with an error, the TUI shows the error in place of the status.

Every game starts from the CLI's default position, the empty 12×12 board.

## Layout

One screen:

- **Board** on the left, with row and column labels. X and O have their own colours, and the last move is highlighted. Hovering over a legal cell previews the mark of the side to move, so a cell without a preview is one a click won't play.
- **Side panel** on the right: the status line (`X to move`, `X wins`, `O wins`, `Draw`), then the move list as numbered pairs, X's move then O's, under a `start` line. The shown position is highlighted.
- **Footer** with the key bindings.

## Controls

| Input | Action |
|---|---|
| Click a cell | Play there, if it is a legal move in the shown position. |
| Click a move or `start` in the list | Show the position after that move. |
| `←` / `→` | Step one move back or forward. |
| `Home` / `End` | Show the start or the position after the last move. |
| `n` | New game. |
| `q` | Quit. |
