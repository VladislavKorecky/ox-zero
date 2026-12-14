# CLI

How to talk to the engine. What it is on the inside is in [architecture](architecture.md).

## Commands

| Command | Does | Needs a model |
|---|---|---|
| `ox-zero move` | Searches a position within a limit and reports the best move. For playing. | Yes |
| `ox-zero analyse` | Searches a position until stopped, streaming progress. For analysis. | Yes |
| `ox-zero status` | Reports whose turn it is, the result and the legal moves. Pure rules, no search. | No |
| `ox-zero` (bare) | Prints help to stderr and exits with code 2. | — |

Every invocation is single-shot: it reads its flags, answers, and exits. Inputs are set with flags only.

**Every combination of a command's flags is valid.** Flags may be required or limited to a range of values, but no flag forbids or depends on another one of the same command. Values can still contradict each other, such as a position whose board size doesn't match the model; that is an error about the values, not about which flags were combined. Behaviour that would need such a combination gets its own command instead.

## Positions

`--position` takes a string of the board's cells in flat-index order (row 0 left to right, then row 1, and so on; see [game model](../game-model.md#coordinates)):

- `X` or `x` is an X mark, `O` or `o` is an O mark, `_` is an empty cell.
- Every other character is ignored, so people can write `/`, spaces or newlines for readability: `X_O_…/____…`.
- The number of cells must be a perfect square `N² ≥ 9`. `N` is read from the string. `move` and `analyse` also require `N` to match the model's board size; a mismatch is a `model_error`.
- Side to move, ply and result all follow from the board, so the string carries nothing else.

Without `--position`, the start is the empty board: of the model's board size for `move` and `analyse`, 12×12 for `status`.

**Validity.** The engine checks only what it needs to work correctly:

- The cell count, as above.
- X has as many marks as O, or exactly one more. Otherwise there is no side to move.

Positions that legal play can't produce but that are harmless, such as a board with several patterns, are accepted without further checks. A board with any pattern is a finished game, won by the player who moved last (X if X has more marks, otherwise O). A full board without a pattern is a draw. Commands report a finished game's result instead of an error.

## Moves

A move is written `row,col`, zero-indexed from the top left, e.g. `5,7`. `--moves` takes any number of moves as separate arguments:

```
ox-zero move --position <start> --moves 5,5 5,6 6,6
```

The moves are played in order on top of `--position` (or the empty board), starting with whoever is to move there. The move list ends at the first token starting with `--`. Every token before it, including ones starting with a single `-`, is a move, so `-1,3` reaches move validation instead of being mistaken for a flag. Every move is checked: an occupied or off-board cell (including negative coordinates such as `-1,3`), or a move after the game has ended, is an `illegal_move` error that names the move. Unlike position strings, moves are parsed strictly. A malformed move is an error, not skipped, because a dropped move would change whose turn it is for every move after it.

## Searching

A search runs simulations one after another: each walks down the search tree, evaluates one new position with the network, and updates the tree. The two searching commands differ in when they stop.

### `move`: limited search

`move` stops at a limit and answers with the best move found:

- `--sims K`: stop after `K` simulations, `K ≥ 1`.
- `--time MS`: stop once `MS` milliseconds of searching have passed, `MS ≥ 1`. The clock starts when the search starts, after startup and model loading. The limit applies to this one call. The engine knows nothing about a game clock, so a frontend playing timed games decides how much time to give each move.
- Both given: stop at whichever comes first.
- Neither given: 800 simulations, AlphaZero's per-move budget.

`move` prints a single answer, with no progress reports. In a game still in progress, it completes at least one simulation whatever the limits, so it always has a move to report.

### `analyse`: endless search

`analyse` searches until it is stopped, printing a progress report every `--interval` milliseconds. The interval clock starts when the search starts, and the first report comes after the first simulation at the earliest, so every report has a move. A stop signal ends it, as described below; that is the normal way to end `analyse`, not an error. In a game still in progress, it completes at least one simulation before answering, so even an immediate stop gets a move.

The seed fixes the sequence of simulations, so two runs with the same seed give the same final answer whenever they are stopped after the same number of simulations (see [reproducibility](architecture.md#statelessness)).

The search tree grows with every simulation and has no size limit, so an analysis left running long enough eventually runs out of memory.

In text, a progress report is a block that starts with `~` and ends with a blank line; the final answer is the usual `=` or `?` block. In JSON, progress objects carry `"final": false`. Every report carries the full information for the chosen verbosity, not only what changed. An error during the search ends it: the error is the final answer.

### Stopping

Both searching commands handle stop signals the same way, from the moment they start:

- The first SIGINT (as with Ctrl-C) or SIGTERM stops the search early: the engine finishes the current simulation (completing the guaranteed first one if needed), prints the final answer with the best move so far and exits with code 0.
- A second signal ends the process at once, without an answer: the engine restores the default handler and re-raises the signal, so the parent sees it killed by that signal (shells report 130 for SIGINT, 143 for SIGTERM). It is the way out of a slow startup or a stuck search.

`status` answers in milliseconds and keeps the default signal behaviour.

## Other flags

| Flag | Meaning | Default | Commands |
|---|---|---|---|
| `--position STR` | Starting position (see above). | empty board | all |
| `--moves M…` | Moves played on top of it (see above). | none | all |
| `--format text\|json` | Output format. | `text` | all |
| `--model PATH` | Weights file. Required. | — | `move`, `analyse` |
| `--device auto\|cpu\|mps\|cuda` | Where the network runs. | `auto` | `move`, `analyse` |
| `--seed INT` | Seed for every random choice in the search. | random | `move`, `analyse` |
| `--verbosity 0\|1\|2` | How much to report (see below). | `1` | `move`, `analyse` |
| `--sims K`, `--time MS` | Search limits (see above). | 800 simulations, no time limit | `move` |
| `--interval MS` | Milliseconds between progress reports, `MS ≥ 1`. | 100 | `analyse` |

A flag given to a command it doesn't apply to is a `usage_error`.

## Output

Answers go to stdout, in the format chosen with `--format`. If stdout has been closed when the engine writes, for example because Ctrl-C also ended the program reading a pipe, the engine exits quietly with the exit code the answer would have had.

The two formats:

- **Text** is for people. An answer is a block that starts with `=` (success) or `?` (error), may span several lines, and ends with a blank line. Blank lines never appear inside a block, so the blank line always marks the end.
- **JSON** is for programs. Every report is one JSON object on its own line (JSON Lines), and the answer carries `"final": true`.

**Verbosity levels** for `move` and `analyse` (`analyse` applies them to every report):

| Level | Reports |
|---|---|
| 0 | The best move only. |
| 1 | Also the evaluation and the game status. |
| 2 | Also the move probabilities, visit counts, expected line of play, simulations run and time used. |

The evaluation is the expected score in `−1 … +1` from X's perspective, whoever is to move: the [scoring](../game-model.md#scoring) table's value for X. Positive is good for X, negative good for O. Inside, the engine evaluates from the mover's perspective; the CLI converts once, so frontends never flip signs.

For a finished game, both commands answer immediately, with no move, no search and no progress reports. The answer holds the result (X wins, O wins or draw) and, from verbosity 1, its exact evaluation (`+1`, `−1` or `0`).

## Errors

On failure, the engine exits with a non-zero code and describes the error in the chosen format: in JSON, `{"error": {"code": "...", "message": "..."}, "final": true}` on stdout; in text, a `?` block, also on stdout, like every answer, so a reader following the output always sees the final block. The `code` string is stable, so frontends can react to it. The engine reads `--format` before any other flag, so even usage errors come in the chosen format; if `--format` itself is missing a valid value, the error is a text `?` block, still on stdout.

When a request has several problems, the first check to fail decides the error. Checks run in this order: usage, model, device, position, moves (`status` skips model and device). The model comes first because `move` and `analyse` take the board size from it, so even a finished game needs a loadable model.

| Exit code | `code` | Meaning |
|---|---|---|
| 0 | — | Success, including reporting a finished game and a search ending after a stop signal. |
| 130, 143 | — | As reported by shells: killed by a second stop signal, without an answer (see [stopping](#stopping)). |
| 1 | `internal_error` | A bug in the engine. |
| 2 | `usage_error` | Unknown command or bad flags. |
| 3 | `invalid_position` | The cell count isn't a valid board, or the mark counts leave no side to move. |
| 4 | `illegal_move` | A move in `--moves` is malformed or illegal. |
| 5 | `model_error` | The weights can't be loaded or don't match the board size. |
| 6 | `device_unavailable` | The requested device isn't available. |
