# CLI

How to talk to the engine. What it is on the inside is in [architecture](architecture.md).

## Commands

| Command | Does | Needs a model |
|---|---|---|
| `ox-zero analyse` | Searches a position and reports the best move and its evaluation. | Yes |
| `ox-zero status` | Reports whose turn it is, the result and the legal moves. Pure rules, no search. | No |
| `ox-zero` (bare) | Reserved for [persistent mode](upgrades.md#persistent-mode). Until then it prints help and exits with code 2. | — |

Every invocation is single-shot: it reads its flags, answers, and exits. Inputs are set with flags only.

## Positions

`--position` takes a string of the board's cells in flat-index order (row 0 left to right, then row 1, and so on; see [game model](../game-model.md#coordinates)):

- `X` or `x` is an X mark, `O` or `o` is an O mark, `_` is an empty cell.
- Every other character is ignored, so people can write `/`, spaces or newlines for readability: `X_O_…/____…`.
- The number of cells must be a perfect square `N² ≥ 9`. `N` is read from the string. `analyse` also requires `N` to match the model's board size; a mismatch is a `model_error`.
- Side to move, ply and result all follow from the board, so the string carries nothing else.

Without `--position`, the start is the empty board: of the model's size for `analyse`, 12×12 for `status`.

**Validity.** A position is valid when it could arise from legal play:

- X has as many marks as O, or exactly one more.
- It contains no pattern, or every pattern passes through one common cell holding the mark of the player who moved last (X if X has more marks, otherwise O). That covers a single winning move that creates several patterns at once.

A finished game (a pattern or a full board) is valid. Commands report its result instead of an error.

## Moves

A move is written `row,col`, zero-indexed from the top left, e.g. `5,7`. `--moves` takes any number of moves as separate arguments:

```
ox-zero analyse --position <start> --moves 5,5 5,6 6,6
```

The moves are played in order on top of `--position` (or the empty board), starting with whoever is to move there. Every move is checked: an occupied or off-board cell (including negative coordinates such as `-1,3`), or a move after the game has ended, is an `illegal_move` error that names the move. Unlike position strings, moves are parsed strictly. A malformed move is an error, not skipped, because a dropped move would change whose turn it is for every move after it.

## Search limits

- `--sims K`: stop after `K` simulations.
- `--time S`: stop after `S` seconds (a flat time per move).
- Both given: stop at whichever comes first. Neither given: a default simulation budget.

## Other flags

| Flag | Meaning | Default |
|---|---|---|
| `--seed INT` | Seed for every random choice in the search. | random |
| `--model PATH` | Weights file. | default location |
| `--device auto\|cpu\|mps\|cuda` | Where the network runs. | `auto` |
| `--format text\|json` | Output format. | `text` |
| `--verbosity 0\|1\|2` | How much to report (see below). | `1` |
| `--stream` | Report progress during the search, not only at the end. | off |
| `--stream-interval S` | Seconds between progress reports. | sensible default |

## Output

Answers go to stdout, in the format chosen with `--format`.

**Verbosity levels** for `analyse`:

| Level | Reports |
|---|---|
| 0 | The best move only. |
| 1 | Also the evaluation and the game status. |
| 2 | Also the move probabilities, visit counts, expected line of play, simulations run and time used. |

The evaluation is the expected score in `−1 … +1` for the player to move: the [scoring](../game-model.md#scoring) table's value for that player's column.

A finished game has nobody to move, so at every verbosity level `analyse` reports only the result (X wins, O wins or draw), with no move and no evaluation.

**Streaming.** With `--stream`, the engine prints a progress report every `--stream-interval` and a final answer at the end. In JSON, every report is one JSON object on its own line (JSON Lines), and the final one is marked as final. Progress reports depend on timing, so only the final answer falls under the [reproducibility](architecture.md#statelessness) guarantee.

## Errors

On failure, the engine exits with a non-zero code and describes the error in the chosen format: in JSON, `{"error": {"code": "...", "message": "..."}}` on stdout; in text, a message on stderr. The `code` string is stable, so frontends can react to it. The engine reads `--format` before any other flag, so even usage errors come in the chosen format; if `--format` itself is missing a valid value, the error is text on stderr.

| Exit code | `code` | Meaning |
|---|---|---|
| 0 | — | Success, including reporting a finished game. |
| 1 | `internal_error` | A bug in the engine. |
| 2 | `usage_error` | Unknown command or bad flags. |
| 3 | `invalid_position` | The position string is malformed or can't arise from legal play. |
| 4 | `illegal_move` | A move in `--moves` is malformed or illegal. |
| 5 | `model_error` | The weights can't be loaded or don't match the board size. |
| 6 | `device_unavailable` | The requested device isn't available. |
