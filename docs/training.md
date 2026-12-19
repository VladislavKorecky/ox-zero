# Training

How networks learn OXOX: they play themselves, every searched position becomes a training datapoint, and the network trains on the latest datapoints, generation after generation. Training lives in `src/ox_zero_train/`, a sibling of the engine that isn't shipped. It uses the rules and the [AlphaZero](engines/alphazero.md) internals directly, because the CLI doesn't expose them.

## Self-play

`self_play` plays games from the empty board with the network in a weights file and writes their datapoints to one file. Each move is searched with the AlphaZero search, with these settings (`SelfPlaySettings`):

| Setting | Default | What it does |
|---|---|---|
| `simulations` | 200 | Search budget per move. |
| `sampled_plies` | 4 | For the first plies of a game, counted from the empty board, the move is drawn in proportion to the root's visits, so games open differently. Later moves are the most visited one, so the result is an honest label for the positions before it. With ~140 legal moves per ply, 4 sampled plies already give hundreds of millions of openings, while more would add random moves where early games are already tactical. |
| `noise_total` | 10 | Root noise's Dirichlet `α` is this divided by the number of legal moves (≈0.07 on the empty 12×12 board), as AlphaZero scales it. |
| `noise_epsilon` | 0.25 | Root noise's share of the priors, on every move, so the search also tries moves the network dismisses. |

Games run in worker processes (4 by default), each with the network on one CPU thread. Every random choice comes from the seed: it draws one seed per game, and each game's seed draws its search seeds and sampled moves. So the datapoints are the same whatever the number of workers.

## Datapoints

A datapoint is one searched position:

- **Board:** the position from the mover's side, `N²` values in flat-index order: +1 for the mover's marks, −1 for the opponent's, 0 for empty cells.
- **Policy:** the search's visit distribution over all `N²` cells, the share of the visits below the root that each move got. It is 0 on taken cells.
- **Value:** the game's result from that mover's perspective: +1, −1 or 0.

A file is compressed numpy (`.npz`) with three arrays: `boards` (int8), `policies` (float32) and `values` (int8), one row per datapoint, games in order. Boards are stored raw and encoded into network input only when training reads them, so the data outlives encoding changes. The board's 8 symmetries aren't stored: training applies one at random to each datapoint it draws.

## Training

Each generation's training draws batches from the datapoints of the last `window` generations, uniformly and with replacement, and shows each datapoint in one of the 8 board symmetries at random, applied to its board and its policy together. The loss is policy cross-entropy against the visit distribution plus value mean squared error against the result, minimised with AdamW, whose weight decay regularises. The learning rate follows the run's schedule: it is set for each generation after AdamW's saved state is loaded, since that state carries the rate the previous generation used. It takes enough steps for each new datapoint to be drawn `reuse` times on average: `⌈new datapoints · reuse / batch⌉`.

## Evaluation

After training, each new generation `k` plays earlier generations of its run: `k−1`, `k−2`, `k−4` and `k−8`, those that exist. `eval_pairs` opening pairs (50 by default) are split evenly among them, with the nearer ones taking any remainder, and each pair plays one opening twice, once with each colour, so an opening's bias towards X cancels out. Openings come from the [match runner](match-runner.md#games)'s set. Both sides search `eval_simulations` per move (100 by default) without noise and play their best move, so a game is decided by its opening and the two networks.

Playing several ancestors rather than only the parent keeps the ratings honest: a network can learn its parent's habits and beat it by more than it would beat anyone else.

**Ratings.** One Bradley–Terry fit over every evaluation game of the run rates all generations on the Elo scale, where `i` beats `j` with probability `1 / (1 + 10^((R_j − R_i) / 400))` and a draw counts half. Generation 0 is fixed at 0. Each pairing also gets one virtual draw, a weak prior that keeps a sweep finite: 50 pairs all won rate about +800, a large but finite gap. The fit runs again after every generation, so earlier ratings sharpen as games accumulate, and each rating comes with a 95% interval from the curvature of the likelihood.

Elo only shows a run's progress at a glance. Which of two networks is stronger is decided by their wins, draws and losses.

## Runs

A run is a loop of generations. Generation 0 is the untrained network. Each later generation `k` plays `games` self-play games with network `k−1`, then trains a copy of it into network `k`, which always replaces it: no match decides.

```
uv run python -m ox_zero_train start runs/NAME [--config FILE] [--generations N]
uv run python -m ox_zero_train resume runs/NAME [--generations N]
```

- **`start`** creates the run directory, which must not exist yet. It builds the directory's settings and generation 0 as `NAME.starting` and renames it when complete, so an interrupted start leaves no half-made run. Its settings are the defaults below, overridden by any subset that `--config` gives in a TOML file. The full settings are written to the run's `config.toml` and never change, so a run can be reproduced from it. Without a `seed`, `start` draws one.
- **`resume`** continues from the last finished generation, with the run's own settings.
- **Stopping:** both run until `N` generations are trained, or until interrupted (Ctrl-C, exit code 130). A generation is built in `generations/k.partial` and renamed when complete, so an interruption loses only the unfinished one, and `resume` builds it again.
- **Resuming is exact:** each generation also saves AdamW's state, and every seed is drawn from the run's seed and the generation number, so a resumed run writes the same networks and datapoints as one that never stopped.
- Exit codes: 0 when done, 1 for settings or a directory that can't be used, 2 for a usage error, 130 when interrupted.

| Setting | Default | What it sets |
|---|---|---|
| `seed` | drawn | Every random choice of the run. |
| `n`, `blocks`, `channels`, `value_hidden` | 12, 4, 32, 64 | The network's shape (see [AlphaZero](engines/alphazero.md#network)). |
| `simulations`, `sampled_plies`, `noise_total`, `noise_epsilon` | 200, 4, 10, 0.25 | [Self-play](#self-play). |
| `games` | 500 | Self-play games per generation. |
| `window` | 10 | Generations whose datapoints training draws from. |
| `batch`, `learning_rate`, `weight_decay` | 256, 0.001, 0.0001 | AdamW training. |
| `learning_rate_drops` | `[]` | Generations from which the learning rate is divided by 10, each drop compounding: `[70, 90]` trains generations 1–69 at `learning_rate`, 70–89 at a tenth of it and 90 on at a hundredth. Without drops the rate is constant. A late drop lets the network settle once the run has levelled off. AdamW scales both its gradient step and its weight decay (`learning_rate × weight_decay` per step) by the rate, so a drop slows both alike and leaves their balance as it was. |
| `reuse` | 16 | How often each new datapoint is drawn on average over its life in the window, whatever the window's size: steps per generation × batch ÷ new datapoints. Training stays a small share of a generation's time (under a tenth for a 4×32 network). |
| `workers` | 4 | Self-play processes. |
| `device` | `cpu` | Where the network trains: `cpu`, or `mps` for the Apple GPU. Self-play always runs on the CPU. |
| `eval_pairs`, `eval_simulations` | 50, 100 | [Evaluation](#evaluation): opening pairs per generation, and simulations per move. The board must have at least `eval_pairs` distinct openings. |

A run directory (`runs/` is ignored by git):

- `config.toml`: every setting.
- `log.jsonl`: one line per generation, gathered from the generations' own `log.json` after each one, so it never misses a generation: its number, new datapoints, datapoints in the window, training steps, the learning rate, how its self-play games ended (X's wins, O's wins, draws and the mean plies per game), mean policy and value losses, its evaluation (wins, draws and losses against each opponent, and its rating with its interval at that point), and the seconds self-play, training and evaluation took.
- `ratings.json`: every generation's latest rating, refitted after each generation.
- `generations/0000/network.safetensors`: the untrained network.
- `generations/k/`: `datapoints.npz` (the games network `k−1` played), `network.safetensors` (network `k`), `optimizer.pt` (AdamW's state after training), `evaluation.jsonl` (network `k`'s evaluation games: opponent, colour, moves and result, one per line) and `log.json` (the generation's log line).
