# CLI

How to talk to the engine. What it is on the inside is in [architecture](architecture.md).

## Overview

`ox-zero` answers questions about OXOX positions. Every call is one request and one answer: the engine reads its flags, prints the answer to stdout and exits, remembering nothing between calls.

```
$ ox-zero move --engine mcts-1 --moves 5,5 5,6
= 6,6
  eval +0.18
  status ongoing

```

## Commands

| Command | Purpose |
|---|---|
| `move` | Find a move to play: search within a limit, then answer. |
| `analyse` | Analyse a position: search until stopped, reporting progress. |
| `info` | This build's version and the engines it ships. |

Bare `ox-zero` prints help to stderr and exits with code 2. `--help` (or `-h`), alone or after a command, prints help to stdout and exits with code 0.

`ox-zero --version` prints the program's name and version, `ox-zero 1.0.0`, to stdout and exits with code 0. It is for people; programs ask [`info`](#info). It comes before any command; after one it is a `usage_error`.

The rules themselves, such as whose turn it is and which moves are legal, are not the engine's to answer: frontends take them from [oxox-lib](https://github.com/VladislavKorecky/oxox-lib), the library the engine uses too.

### Engines

A build ships several [engines](engines/README.md), each with a name such as `mcts-1`. `move` and `analyse` search with the one `--engine` names: the flag is required, so a request never depends on a default that a later release could change. A name the build doesn't ship is a `usage_error` that lists the names it does ship.

### `move`

Searches the position and answers with the best move, plus more at higher [verbosity](#move-and-analyse). The search stops at a limit:

- `--sims K` stops after `K` simulations, `K ≥ 1`.
- `--time MS` stops after `MS` milliseconds of searching, `MS ≥ 1`. The limit covers this one call only. The engine knows nothing about a game clock, so a frontend playing timed games decides how much time each move gets.
- With both, the search stops at whichever comes first. With no limit given, it runs 800 simulations, AlphaZero's per-move budget.

### `analyse`

Searches the position until it is stopped, printing a [progress report](#progress-reports) every `--interval` milliseconds (default 100). Stopping it with Ctrl-C or SIGTERM is the normal way to end it: the engine prints the final answer and exits with code 0 (see [stopping](#stopping)).

### `info`

Reports the build's version and the names of its engines, so a frontend can check what it is talking to before it asks for moves. It runs no search and answers in milliseconds.

## Inputs

### Positions

`--position` takes the board's cells in flat-index order: row 0 from left to right, then row 1, and so on (see [game model](https://github.com/VladislavKorecky/oxox-lib/blob/main/docs/game-model.md#coordinates)).

- `X` or `x` is an X mark, `O` or `o` an O mark, `_` an empty cell. Every other character is ignored, so `/`, spaces or newlines can make the string readable: `X_O_…/____…`.
- The board size `N` is read from the cell count, which must be a perfect square `N² ≥ 9`.
- Side to move, ply and result all follow from the board, so the string carries nothing else.
- Without `--position`, the start is the empty 12×12 board.

The engine checks only what it needs to work: the cell count, and that X has as many marks as O or exactly one more (otherwise nobody is to move). Positions that legal play can't produce but that do no harm, such as two patterns in opposite corners, which no single last move could have made, are accepted. A board with any pattern is won by the player who moved last (X if X has more marks, otherwise O). A full board without a pattern is a draw.

### Moves

A move is written `row,col`, zero-indexed from the top left. `--moves` takes any number of moves as separate arguments and plays them in order on top of the starting position:

```
ox-zero move --engine mcts-1 --position <start> --moves 5,5 5,6 6,6
```

`row` and `col` are canonical decimal integers: ASCII digits with no leading zeros (`0`, `5`, `11`), optionally preceded by `-`. Anything else is malformed, including `05`, `+1`, `-0`, spaces and non-ASCII digits. A negative coordinate is well-formed but off the board.

Moves are parsed strictly: a malformed move, an occupied or off-board cell, or a move after the game has ended is an `illegal_move` error naming the move. Skipping a bad move instead would shift whose turn it is for every later move. The list ends at the first token that starts with `-` but not with a digit or `.` after it, which is read as a flag: `-1,3` is an off-board move, while `-x` is a `usage_error`.

### Flags

| Flag | Meaning | Default | Commands |
|---|---|---|---|
| `--engine NAME` | The engine that searches. | required | `move`, `analyse` |
| `--position STR` | Starting position. | empty board | `move`, `analyse` |
| `--moves M…` | Moves played on top of it. | none | `move`, `analyse` |
| `--format text\|json` | Output format. | `text` | all |
| `--seed INT` | Seed for every random choice in the search. | random | `move`, `analyse` |
| `--verbosity 0\|1\|2` | How much to report. | `1` | `move`, `analyse` |
| `--sims K` | Simulation limit. | 800 simulations when no limit is given | `move` |
| `--time MS` | Time limit in milliseconds. | none | `move` |
| `--interval MS` | Milliseconds between progress reports, `MS ≥ 1`. | 100 | `analyse` |

**Every combination of a command's flags is valid.** Flags can be required or limited to a range, but no flag forbids or depends on another. Behaviour that would need that gets its own command instead. Values can still contradict each other, such as a move in `--moves` onto a cell that `--position` already fills, which is an error about the values. A flag given to a command that doesn't take it is a `usage_error`. Flags follow the command (`ox-zero move --sims 5`, not `ox-zero --sims 5 move`) and are spelled in full: `--mov` is not `--moves`. Each flag can be given once; a repeat is a `usage_error`, so `--moves 5,5 --moves 6,6` must be written `--moves 5,5 6,6`.

## Output

### Formats

**The format changes the messenger, never the message.** Text and JSON carry the same fields in the same order for every command and verbosity; only the notation differs. A text block's first line is the first field's value, and in JSON every field is a key. Three things fall outside the formats: help and the version, which describe the program rather than answer a request and are always text, and the error for an invalid `--format`, which has no format to use and comes as text.

**Text** is for people. An answer is a block that starts with `=` (success) or `?` (error) and ends with a blank line; `analyse` also prints [progress reports](#progress-reports) as blocks starting with `~`, and `move` prints none. Blocks never contain blank lines, so the blank line always marks the end. The first line holds the main answer and every further line is one field, indented by two spaces: its name, a space and its value.

**JSON** is for programs: one JSON object per line (JSON Lines), with `"final": true` on the answer.

| Value | Text | JSON |
|---|---|---|
| Move | `6,6` | `[6, 6]` |
| List of moves | `6,6 5,7`, or `none` if empty | `[[6, 6], [5, 7]]` |
| List of names | `large-2 mcts-1`, or `none` if empty | `["large-2", "mcts-1"]` |
| Evaluation | signed, two decimals: `+0.18`, `-1.00` | number: `0.18`, `-1.0` |
| Probability | three decimals: `0.412` | number |
| No value | `none` | `null` |
| Status | `ongoing`, `x_wins`, `o_wins` or `draw` | the same string |

Text rounds numbers for reading; JSON carries them unrounded.

### `move` and `analyse`

| Verbosity | Field | Text | JSON key |
|---|---|---|---|
| 0 | Best move | first line | `best` |
| 1 | Evaluation | `eval` | `eval` |
| 1 | Game status | `status` | `status` |
| 2 | Expected line of play | `line` | `line` |
| 2 | Simulations run | `sims` | `sims` |
| 2 | Milliseconds of searching | `time` | `time` |
| 2 | Every legal move with its probability and visit count, most visited first, ties in flat-index order | one `move` line each: `move 6,6 prob 0.412 visits 328` | `moves`: `[{"move": [6, 6], "prob": 0.412, "visits": 328}, …]` |

```
= 6,6
  eval +0.18
  status ongoing

```

```
{"final": true, "best": [6, 6], "eval": 0.18, "status": "ongoing"}
```

The **evaluation** is the expected score in `−1 … +1` from X's perspective, whoever is to move: positive is good for X, negative for O (see [scoring](https://github.com/VladislavKorecky/oxox-lib/blob/main/docs/game-model.md#scoring)). The engine evaluates from the mover's perspective internally and converts once, so frontends never flip signs.

For a **finished game**, `move` and `analyse` answer at once, without searching or progress reports. The result is the answer: there is no move, so the status comes first and is reported at every verbosity and, from verbosity 1, the evaluation is exact (`+1`, `−1` or `0`). Search fields are left out.

```
= x_wins
  eval +1.00

```

```
{"final": true, "status": "x_wins", "eval": 1.0}
```

### `info`

`info` takes no verbosity and always reports everything: the version on the first line, then `engines`, the names of the build's engines in alphabetical order.

```
= 1.1.0
  engines mcts-1 origin

```

```
{"final": true, "version": "1.1.0", "engines": ["mcts-1", "origin"]}
```

### Progress reports

`analyse` prints a progress report every `--interval` milliseconds before its final answer. Each report carries the full information for the chosen verbosity, not just what changed, so a frontend can redraw from any single report. In text, a report is a block starting with `~`:

```
~ 6,6
  eval +0.12

~ 5,7
  eval +0.15

= 5,7
  eval +0.18

```

In JSON, progress reports are objects with `"final": false`. An error during the search ends it, and the error is the final answer.

## Errors

On failure, the engine prints the error as its answer, on stdout like every answer, and exits with a non-zero code. In text it is a one-line `?` block, `? illegal_move: cell 5,5 is occupied`; in JSON, `{"final": true, "error": {"code": "illegal_move", "message": "cell 5,5 is occupied"}}`. The `code` string is stable, so frontends can react to it. The engine reads `--format` first, so even usage errors come in the chosen format; an invalid `--format` gets a text error.

| Exit code | `code` | Meaning |
|---|---|---|
| 0 | — | Success, including a finished game and a search stopped by a signal. |
| 1 | `internal_error` | A bug in the engine. |
| 2 | `usage_error` | Unknown command or bad flags. |
| 3 | `invalid_position` | The cell count isn't a valid board, or the mark counts leave nobody to move. |
| 4 | `illegal_move` | A move in `--moves` is malformed or illegal. |
| 5 | `weights_unavailable` | The engine's network weights can't be downloaded, or don't match their hash (see [engines](engines/README.md#weights)). |
| 6 | `unsupported_board` | The engine can't play a board of this size, such as a network trained for another one. |

A process killed by a second stop signal has no answer; shells report 130 or 143 (see [stopping](#stopping)).

When a request has several problems, the first failing check decides the error. Checks run in the order usage, position, moves, board size, weights. A finished game is answered without the engine, so it needs neither a supported board size nor weights.

## Process behaviour

The details below matter mainly for implementing the engine or writing a frontend.

- **Always a move.** In a game still in progress, `move` and `analyse` complete at least one simulation before answering, whatever the limits or however early they are stopped, and the first progress report of `analyse` waits for it.
- **Clocks.** `--time` and `--interval` count from the start of the search, after startup.
- **Memory.** The search tree of `analyse` has no size limit, so an analysis left running long enough runs out of memory.
- **Closed stdout.** If the reader has gone when the engine writes, for example because Ctrl-C also ended the program at the other end of a pipe, the engine exits quietly with the exit code the answer would have had.
- **Reproducibility** is described in [architecture](architecture.md#reproducibility).

### Stopping

`move` and `analyse` handle stop signals from the moment they start:

- The first SIGINT (Ctrl-C) or SIGTERM ends the search early. The engine finishes the current simulation, prints the final answer with the best move so far and exits with code 0.
- A second signal kills the process without an answer: the first one has handed both signals back to their default handlers, so the operating system ends the process at once and shells report exit code 130 (SIGINT) or 143 (SIGTERM). It is the way out of a slow startup or a stuck search.

A signal the engine was started with ignored, as shells start background jobs with SIGINT, stays ignored, so a Ctrl-C meant for the foreground job leaves a background search alone.

`info` answers in milliseconds and keeps the default signal behaviour.
