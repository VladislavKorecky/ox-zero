# Training

How networks learn OXOX: they play themselves, and every searched position becomes a training datapoint. Training lives in `src/ox_zero_train/`, a sibling of the engine that isn't shipped. It uses the rules and the [AlphaZero](engines/alphazero.md) internals directly, because the CLI doesn't expose them.

## Self-play

`self_play` plays games from the empty board with the network in a weights file and writes their datapoints to one file. Each move is searched with the AlphaZero search, with these settings (`SelfPlaySettings`):

| Setting | Default | What it does |
|---|---|---|
| `simulations` | 200 | Search budget per move. |
| `sampled_plies` | 8 | For the first plies of a game, counted from the empty board, the move is drawn in proportion to the root's visits, so games open differently. Later moves are the most visited one, so the result is an honest label for the positions before it. |
| `noise_total` | 10 | Root noise's Dirichlet `α` is this divided by the number of legal moves (≈0.07 on the empty 12×12 board), as AlphaZero scales it. |
| `noise_epsilon` | 0.25 | Root noise's share of the priors, on every move, so the search also tries moves the network dismisses. |

Games run in worker processes (4 by default), each with the network on one CPU thread. Every random choice comes from the seed: it draws one seed per game, and each game's seed draws its search seeds and sampled moves. So the datapoints are the same whatever the number of workers.

## Datapoints

A datapoint is one searched position:

- **Board:** the position from the mover's side, `N²` values in flat-index order: +1 for the mover's marks, −1 for the opponent's, 0 for empty cells.
- **Policy:** the search's visit distribution over all `N²` cells, the share of the visits below the root that each move got. It is 0 on taken cells.
- **Value:** the game's result from that mover's perspective: +1, −1 or 0.

A file is compressed numpy (`.npz`) with three arrays: `boards` (int8), `policies` (float32) and `values` (int8), one row per datapoint, games in order. Boards are stored raw and encoded into network input only when training reads them, so the data outlives encoding changes. The board's 8 symmetries aren't stored: training applies one at random to each datapoint it draws.
