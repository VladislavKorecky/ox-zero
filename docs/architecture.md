# Engine architecture

What the engine is on the inside and how it is distributed. How to talk to it is in [CLI](cli.md).

## Role

The engine is a stateless backend. It answers questions about OXOX positions, and every call is a fresh process whose answer depends only on the request. Anything that needs memory, such as a game in progress, a clock or a move history, belongs to the frontend on top (a GUI, a script, a match runner). With `--seed`, answers are [reproducible](#reproducibility).

## Language and libraries

- **Python only.**
- **PyTorch** for the neural network.

## Programming style

- **Immutable data and pure functions by default.** Positions, snapshots and answers never change once built.
- **Mutable state where it is inherent or performance needs it**, such as a search tree that grows step by step. Keep it private to one object or function and never hand it out: callers only see immutable values.
- **Every function and class in `src/` has a docstring**, private helpers included: at least one line saying what it does, enough for a reader who doesn't know the algorithm. Abbreviations are spelled out once. Tests are exempt, because their names describe them.

## Layers

The engine has three layers, listed from the bottom up. Each uses only the layers before it in the list:

1. **Rules:** positions, moves, pattern detection, results, from [oxox-lib](https://github.com/VladislavKorecky/oxox-lib), the library every OXOX program shares. It knows nothing of any AI and needs no PyTorch.
2. **AI:** chooses moves. One interface, interchangeable implementations behind it (pure MCTS and AlphaZero's search), so the CLI doesn't depend on which one runs, and the registry of the [engines](engines.md) the build ships. An implementation's internals, such as AlphaZero's network and position encoding, are hidden from the CLI. See [AI interface](#ai-interface).
3. **CLI:** parses requests, calls the AI layer and the rules, formats the answers.

Commands that search nothing (such as `info`) must not import PyTorch, so they answer in milliseconds.

Tools around the engine are sibling modules in the same repository:

- The **match runner** builds each contestant from a commit and runs one of its engines only through its `ox-zero` command, so it measures the real builds, and takes the rules from oxox-lib in its own environment, so no build referees its own games.
- **Training** uses the rules and the AlphaZero implementation's internals (network, encoding, search statistics) directly, because self-play needs them and the CLI doesn't expose them.

Frontends live in repositories of their own and talk to the engine only through the `ox-zero` command, such as the terminal analysis board, [ox-zero-tui](https://github.com/VladislavKorecky/ox-zero-tui).

## AI interface

An engine searches step by step and leaves the loop to the caller:

- **Start** a search on a position with a seed.
- **Step:** run one more simulation.
- **Snapshot:** the search's current answer: the best move, the evaluation from the mover's perspective, move probabilities, visit counts, the expected line of play and the simulations run.

The CLI owns the loop: it stops at the `--sims` and `--time` limits or on a signal, prints progress reports every `--interval` and always runs at least one step. Each engine only implements the steps, so the rules for limits, clocks and stopping are written once, and stopping early can't change which simulations run.

**Named engines.** A build ships a registry of [engines](engines.md): an implementation with fixed settings under a name, such as `mcts-1`. Each request names its engine with `--engine`, and the CLI looks it up in the registry.

## MCTS engine

`mcts-1` is pure Monte Carlo tree search, with no neural network. It is a baseline, kept as simple as possible. Each simulation:

1. **Selects** a path from the root, at each node taking the child with the highest UCT score, `Q + c·√(ln N_parent / N_child)`. `Q` is the child's mean value in `−1 … +1` for the player who moved into it, and `c = √2`.
2. **Expands** one untried move of the node it reaches. Untried moves are tried in a random order drawn from the seed.
3. **Rolls out** from the new node with uniformly random moves until the game ends. A finished game needs no rollout, because its result is exact.
4. **Backs up** the result along the path, flipping its sign at each level.

The snapshot reads the root:

- **Best move:** the most visited move, ties in flat-index order.
- **Evaluation:** the best move's `Q`.
- **Probabilities:** each move's share of the root's visits.
- **Expected line of play:** the most visited move at each level, followed down the tree.

One seeded random generator makes every random choice, so a search is fully determined by its position, seed and number of simulations.

## AlphaZero search

`src/ox_zero/ai/alphazero/` holds AlphaZero's search and its policy-value network. No engine in the registry uses it yet: the first, `origin`, is the network training produces.

**Encoding.** The network sees a position from the side to move's perspective, which the game's [mark symmetry](https://github.com/VladislavKorecky/oxox-lib/blob/main/docs/game-model.md#game-properties) allows: three `N×N` planes, the mover's marks, the opponent's marks and a plane of ones. The convolutions pad the board with zeros, and the plane of ones lets them tell an empty cell from the edge. Marks never move, so no earlier positions are needed.

**Network.** A residual tower: a 3×3 convolution, then residual blocks of two 3×3 convolutions with batch norm. Two heads read it:

- **Policy:** a 1×1 convolution and a fully connected layer give a logit for each of the `N²` cells. The search turns the legal moves' logits into priors with a softmax.
- **Value:** a 1×1 convolution, a fully connected hidden layer and a tanh give the position's value in `−1 … +1` for the side to move.

Its shape (board size, blocks, channels, the value head's width) belongs to an engine's registry entry. A weights file holds only the tensors, in [safetensors](https://huggingface.co/docs/safetensors) format, so loading one runs no code, and it loads only into the shape it was saved from. Networks run on the CPU.

**Search.** Each simulation:

1. **Selects** a path from the root, at each node taking the child with the highest PUCT score, `Q + c·P·√N_parent / (1 + N_child)`. `Q` is the child's mean value for the player who moved into it, or 0 while unvisited, `P` its prior, and `c = 1.25`.
2. **Evaluates** the position it reaches. A finished game takes its exact value from the rules. An ongoing one is evaluated by the network, and a child is added for every legal move, with its prior.
3. **Backs up** the value along the path, flipping its sign at each level.

The first simulation evaluates the root itself. The snapshot reads the root as the MCTS engine's does, with two additions for a search that has gone no further than the root: the probabilities are the root's priors, and the evaluation is the network's value of the root. Ties for the best move go to the higher prior, then to flat-index order.

**Root noise.** For self-play, the search can mix Dirichlet noise into the root's priors, `P' = (1 − ε)·P + ε·η` with `η ~ Dir(α)`, drawn from the seed, so it also tries moves the network dismisses. Engines in the registry never use it, so without noise the seed changes nothing.

## Distribution

- **Package:** a Python package defined in `pyproject.toml` that exposes the `ox-zero` command. Development uses [uv](https://docs.astral.sh/uv/), whose lockfile (`uv.lock`) pins every dependency. Each [release](development.md#releases) attaches the built wheel and sdist, and users install the wheel with `uv tool install <wheel URL>`.
- **Platforms:** macOS 14 or later on Apple Silicon, and Linux. PyTorch publishes no wheels for Intel Macs or older macOS, so the engine doesn't install there. On Windows, the engine runs under WSL, because stopping a search relies on POSIX signals.

## Reproducibility

Every request carries everything the answer depends on: the position and moves, the search limits and the seed. Beyond the request, only the software versions matter.

- **With `--seed`**, the same request gives the same output on the same hardware and software versions. Without it, the seed is random, and the answer is one valid sample.
- **Time-based output is excluded:** a `--time` limit, the progress reports of `analyse` (each shows wherever the search happens to be at that moment), and fields such as time used.
- **Stopping early keeps it.** The search runs the same sequence of simulations either way, and stopping only picks the point at which to answer, so two runs stopped after the same number of simulations give the same answer.
