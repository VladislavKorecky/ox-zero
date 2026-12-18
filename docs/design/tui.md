# TUI

A terminal interface to the engine, built with [Textual](https://textual.textualize.io): an open analysis board, as in chess analysis software. The engine analyses whatever position is shown, all the time, and shows what it is thinking. Playing against it means hiding its thoughts and letting it pick its moves.

## Boundary

The TUI is its own top-level package, `ox_zero_tui`, shipped in the same distribution as the engine. It talks to the engine only by running `ox-zero` commands and reading their JSON answers (see [CLI](cli.md)), and never imports `ox_zero`. That keeps it movable to a repository of its own, and makes it the first real user of the CLI protocol: anything awkward it runs into is a protocol issue.

Textual is an optional dependency, behind the `tui` extra, so installing the engine alone doesn't pull it in. The engine installs an `ox-zero-tui` command, which starts the app if the extra is installed and otherwise says how to install it; `python -m ox_zero_tui` does the same.

```
uv tool install "ox-zero[tui] @ <wheel URL>"
ox-zero-tui
```

## Starting it

`--engine` picks the build the TUI runs as its engine. Its value is read in this order:

1. **A local build:** a path to an existing file runs that program. The path is taken as written, with no shell splitting, and a file that isn't executable is a usage error.
2. **A release:** otherwise a version such as `0.2.0` or `v0.2.0` runs that GitHub release. On first use, the TUI downloads the release's wheel and installs it with uv into `~/.cache/ox-zero/releases/<version>` (under `$XDG_CACHE_HOME` when that is set), saying so on stderr. Later runs reuse the install, with no network. An interrupted install is redone, and so is one whose Python has since been removed. Two TUIs starting the same release at once install it only once. uv is needed only for this. A release that can't be installed, such as a version with no release, exits with code 1.
3. **Anything else** is a usage error with exit code 2.

Without `--engine`, the TUI runs `ox-zero` from the `PATH`, which after the install above is the wheel's own.

```
ox-zero-tui --engine 0.2.0
ox-zero-tui --engine .venv/bin/ox-zero
```

An unknown flag is a usage error too. Flags must be spelled in full: an abbreviation such as `--eng` is an unknown flag. The engine is fixed for the session; comparing builds means running one TUI per build. Deleting the cache folder is safe: a release is downloaded again when it's next used.

## State

The TUI holds the game; the engine holds none of it.

- **History:** the moves played, as a single line, and a cursor marking the shown position. Playing a move from an earlier position discards the moves after it.
- **Status:** for every position it shows, the TUI asks `ox-zero status` for the result, the side to move and the legal moves. Until the answer arrives, clicks on the board are ignored, so every move the TUI plays is one the engine called legal. If the engine can't be run or answers with an error, the TUI shows the error in place of the status.
- **Analysis:** for every position it shows, the TUI also runs `ox-zero analyse --verbosity 2` and displays each progress report. The search runs until the shown position changes. Then the TUI kills the old search and starts a new one, so the analysis on screen always belongs to the shown position. A finished game gets its exact evaluation at once. Analysis errors appear in the analysis panel.
- **Retrying:** showing the same position again, such as `Home` at the start or clicking the current move, retries whichever of its requests failed and leaves the others running.

Every game starts from the CLI's default position, the empty 12×12 board.

## Engine processes

Every request is a fresh `ox-zero` process, as the [CLI](cli.md) prescribes. Each runs in a process group of its own, and a request that is no longer wanted, such as the analysis of a position that is no longer shown, is ended by killing the whole group with SIGKILL. The group catches the engine's children too, such as when a local build is a wrapper script. SIGKILL rather than the engine's graceful stop, because nobody reads the final answer of a replaced search.

## Layout

One screen:

- **Header** naming the engine build: the last line its `--version` prints, such as `ox-zero 0.3.0`, `…` until it answers, or `version unknown` for builds without the flag.
- **Eval bar** at the far left, level with the board's rows: X's share of the evaluation, `(eval + 1) / 2`, fills it from the bottom in X's colour, and O's share from the top in O's colour. While there is no evaluation, the bar is dimmed. The evaluation is from X's perspective, as the engine reports it.
- **Board** next to it, with row and column labels. X and O have their own colours, and the last move is highlighted. Hovering over a legal empty cell previews the mark of the side to move, in terminals that report mouse motion.
- **Side panel** on the right:
  - the status line (`X to move`, `X wins`, `O wins`, `Draw`);
  - the analysis: the evaluation, the simulations and seconds searched, the five most visited moves with their share of the visits, and the start of the expected line of play;
  - the move list as numbered pairs, X's move then O's, under a `start` line. The shown position is highlighted.
- **Footer** with the key bindings.

Hiding the analysis hides the eval bar and the analysis panel, but keeps their space, so nothing else moves. The search keeps running while they're hidden.

## Controls

| Input | Action |
|---|---|
| Click a cell | Play there, if it is a legal move in the shown position. |
| Click a move or `start` in the list | Show the position after that move. |
| `←` / `→` | Step one move back or forward. |
| `Home` / `End` | Show the start or the position after the last move. |
| `Space` | Play the engine's current best move. With the analysis hidden, this is how the engine plays its turns: the longer it is shown a position before `Space`, the longer it has searched. |
| `h` | Hide the analysis, or show it again. |
| `n` | New game. |
| `q` | Quit. |
