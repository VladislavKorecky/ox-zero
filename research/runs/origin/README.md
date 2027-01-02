# origin

The first full training run, 19 to 21 December 2026. Its last network is the engine `origin`.

## Purpose

To find out whether self-play from nothing but the rules produces a strong OXOX engine, and to have a first network engine to measure later ones against.

## Setup

Started at commit `08d3091` on an Apple M3 with 8 cores. `origin.toml` held two settings, and the rest were the defaults of that commit:

```
workers = 8
learning_rate_drops = [80]
```

```
uv run python -m ox_zero_train start runs/origin --config runs/origin.toml
```

The run was paused and resumed several times, and stopped after generation 110. All settings, the seed included, are in [`config.toml`](config.toml).

## What happened

110 generations took 27.4 hours of computing: 20.6 for self-play, 4.7 for training and 2.1 for evaluation. They produced 55,000 games and 2.3 million positions.

![Elo, self-play balance and length, losses and time per generation](chart.png)

| Generations | Mean Elo | X's wins in self-play | Mean plies per game |
|---|---|---|---|
| 1–10 | 240 | 52% | 14.5 |
| 11–20 | 1056 | 80% | 25.2 |
| 21–30 | 1250 | 91% | 34.0 |
| 31–40 | 1407 | 78% | 49.5 |
| 41–50 | 1614 | 74% | 57.9 |
| 51–60 | 1701 | 81% | 51.2 |
| 61–70 | 1749 | 83% | 48.9 |
| 70–79 | 1752 | 84% | 47.2 |
| 80–89 | 1784 | 84% | 46.3 |
| 90–99 | 1802 | 84% | 47.0 |
| 100–110 | 1829 | 84% | 47.2 |

- **Progress flattened.** Elo is measured against the run's own earlier networks, with generation 0 at 0. From about generation 67, new networks scored about half against their ancestors.
- **No self-play game was drawn.**
- **Against `mcts-1`,** generation 110 won 199 of 200 games at 1000 ms per move: Elo +919.5, 95% interval +729 to +∞. The one loss was as X after X 9,1 / O 8,0. Every game is in [`match-vs-mcts-1.jsonl`](match-vs-mcts-1.jsonl).

### Use of the computer

Times per generation depend on what else the computer was doing, so compare them only across idle generations.

| Generations | Computer |
|---|---|
| 1–41 | idle |
| 42–43 | in use; the trainer ran at low priority, and generation 43 was built twice |
| 44–96 | idle, paused after 54 |
| 97–106 | in use |
| 107–110 | idle |

## Data

[Release `origin` of ox-zero-runs](https://github.com/VladislavKorecky/ox-zero-runs/releases/tag/origin), file `origin-run.tar.gz`, SHA-256:

```
041cb85387aa61826a9f5098d7b8a1ee2277318c87d57ef486e4b51f916a0091
```

It holds the run directory: every generation's network, self-play positions, evaluation games and log. Of the optimizer states it keeps only generation 110's, which is enough to resume the run.

Generation 110's network ships as the engine `origin`. Its SHA-256 is `86b48f7c3b9ac226c91b463bb4b5f4e3f93425ba8c0cef3d76b0a584c20d7a06`.

## Observations

None of these is confirmed by an experiment. The numbers of the first two come from [`observations.py`](observations.py).

- **Evaluation pairs tell less and less.** Each pair plays one opening twice, with the colours swapped. In generations 80–110, the same colour won both games in 80% of the pairs, so they say nothing about which network is stronger. Part of the flattening may therefore be in the measurement. The share is the same against networks 1 and 8 generations back. In generations 20–49 it fell from 69% to 51% with distance, which suggests that related networks share their habits.
- **Self-play misses forced wins.** In the last generation's games, the side to move had a win made only of immediate threats in 993 of 24,121 positions. Of the 942 after the random opening moves, it still lost 30. Self-play adds noise and searches only 200 simulations, so the engine itself may do better.
- **The value head does worse on unseen games.** It beats a baseline that doesn't see the board by 20 to 25% on its training data, but by about half as much on the next generation's games. That improved after the learning-rate drop ([#66](https://github.com/VladislavKorecky/ox-zero/issues/66)).
- **Two styles of game.** Against `mcts-1`, origin attacks until the defence fails, in 7.5 plies on average. Against itself, games are long and end when one side runs out of safe moves.
- **It doesn't hurry.** It plays on for several moves before finishing a won game ([#65](https://github.com/VladislavKorecky/ox-zero/issues/65)).

[`games/`](games/) has four example games, each with a note on what it shows.
