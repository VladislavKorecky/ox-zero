# Engine architecture

What the engine is on the inside and how it is distributed. How to talk to it is in [CLI](cli.md).

## Role

The engine is a backend. It answers questions about OXOX positions and keeps no memory of earlier questions. Anything that needs memory, such as a game in progress, a clock or a move history, belongs to the frontend on top (a GUI, a script, a match runner).

## Statelessness

Every request carries everything the answer depends on: the position and moves, the search limits, the seed, the model and the device. Beyond the request, only the software versions matter. Nothing carries over between requests, because every call is a fresh process.

**Reproducibility.** With `--seed`, the same request gives the same output on the same device and software versions, as long as nothing time-based is involved: a `--time` limit, the progress reports of `analyse` (each shows wherever the search happens to be at that moment), and fields such as time used. Stopping a search early doesn't break this. The search runs the same sequence of simulations either way, and stopping only picks the point at which to answer, so two runs stopped after the same number of simulations give the same answer. To hold on GPUs, a seeded search switches PyTorch to deterministic algorithms in warn-only mode (and configures cuBLAS for it on CUDA); where an operation has no deterministic version, the guarantee doesn't hold.

Without `--seed`, the seed is random, and the answer is one valid sample.

## Language and libraries

- **Python only.**
- **PyTorch** for the neural network.
- **One model per board size.** A model is trained for one `N` and refuses positions of any other size.

## Programming style

The codebase leans functional, but that's a direction, not a dogma. Prefer pure functions and immutable data where they come without hurdles. Where performance needs mutation, such as updating visit counts during a tree search, keep it local inside a function that is pure from the outside. Other paradigms are fine where they fit better.

## Layers

The engine has three layers, listed from the bottom up. Each is a separate module and uses only the layers before it in the list:

1. **Game:** positions, moves, pattern detection, results. The rules, with no knowledge of any AI and no PyTorch.
2. **AI:** chooses moves. One interface, interchangeable implementations behind it (a random player, MCTS, AlphaZero), so the CLI doesn't depend on which one runs. An implementation's internals, such as AlphaZero's network and position encoding, are hidden from the CLI. How the CLI selects an implementation, and what `--model` means for one without a model, is still open.
3. **CLI:** parses requests, calls the AI and game layers, formats the answers.

Commands that need only the game layer (such as `status`) must not import PyTorch, so they answer in milliseconds.

Tools around the engine are sibling modules in the same repository:

- The **match runner** and the **TUI** talk to the engine only through the `ox-zero` command, so they exercise the real build.
- **Training** uses the game layer and the AlphaZero implementation's internals (network, encoding, search statistics) directly, because self-play needs them and the CLI doesn't expose them.

## Distribution

- **Package:** a Python package defined in `pyproject.toml` that exposes the `ox-zero` command. Development uses [uv](https://docs.astral.sh/uv/), whose lockfile (`uv.lock`) pins every dependency. Users install it with `uv tool install`.
- **Non-code content:** model weights and other data ship separately from the package, for example as release files, because they are large and change more often than the code. The engine reads weights only from `--model PATH`, so the model is always visible in the request.
- **Platforms:** macOS and Linux. On Windows, the engine runs under WSL, because stopping a search relies on POSIX signals.
- **Devices:** CPU, Apple GPU (MPS) and CUDA, chosen with `--device`, which auto-detects by default.
