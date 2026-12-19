# Architecture

What the program is on the inside and how it is distributed. How each engine plays is in [engines](engines/README.md). How to talk to it is in [CLI](cli.md).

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
2. **AI:** chooses moves. One interface, interchangeable implementations behind it (pure MCTS and AlphaZero's search), so the CLI doesn't depend on which one runs, and the registry of the [engines](engines/README.md) the build ships. An implementation's internals, such as AlphaZero's network and position encoding, are hidden from the CLI, and each is described with the [engines](engines/README.md). See [AI interface](#ai-interface).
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

**Named engines.** A build ships a registry of [engines](engines/README.md): an implementation with fixed settings under a name, such as `mcts-1`. Each request names its engine with `--engine`, and the CLI looks it up in the registry.

## Distribution

- **Package:** a Python package defined in `pyproject.toml` that exposes the `ox-zero` command. Development uses [uv](https://docs.astral.sh/uv/), whose lockfile (`uv.lock`) pins every dependency. Each [release](development.md#releases) attaches the built wheel and sdist, and users install the wheel with `uv tool install <wheel URL>`.
- **Weights:** network engines' weights ship separately, as release assets of [ox-zero-weights](https://github.com/VladislavKorecky/ox-zero-weights), and are downloaded on first use (see [engines](engines/README.md#weights)).
- **Platforms:** macOS 14 or later on Apple Silicon, and Linux. PyTorch publishes no wheels for Intel Macs or older macOS, so the engine doesn't install there. On Windows, the engine runs under WSL, because stopping a search relies on POSIX signals.

## Reproducibility

Every request carries everything the answer depends on: the position and moves, the search limits and the seed. Beyond the request, only the software versions matter.

- **With `--seed`**, the same request gives the same output on the same hardware and software versions. Without it, the seed is random, and the answer is one valid sample.
- **Time-based output is excluded:** a `--time` limit, the progress reports of `analyse` (each shows wherever the search happens to be at that moment), and fields such as time used.
- **Stopping early keeps it.** The search runs the same sequence of simulations either way, and stopping only picks the point at which to answer, so two runs stopped after the same number of simulations give the same answer.
