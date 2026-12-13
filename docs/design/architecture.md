# Engine architecture

What the engine is on the inside and how it is distributed. How to talk to it is in [CLI](cli.md). Options deliberately left for later are in [upgrades](upgrades.md).

## Role

The engine is a backend. It answers questions about OXOX positions and keeps no memory of earlier questions. Anything that needs memory, such as a game in progress, a clock or a move history, belongs to the frontend that sits on top (a GUI, a script, a tournament runner).

Training is not part of the engine. Training and evaluation code imports the same library directly instead of going through the CLI, so the CLI's startup cost only affects interactive use.

## Statelessness

Every request carries everything the answer depends on: the position and moves, the search budget, the seed, the model and the device. Beyond the request, the answer depends only on the software versions. The answer is a function of that input alone. Defaults count as input: without `--seed`, the seed is random, so the answer is one valid sample; without `--model`, the answer depends on whatever weights sit at the default location.

- **Reproducibility.** With `--seed` and no time limit (`--time`), the same input gives the same output on the same device and software versions. To make this hold on GPUs, a seeded search switches PyTorch to deterministic algorithms in warn-only mode (and sets up cuBLAS for it on CUDA), so an operation without a deterministic version runs anyway instead of crashing; where that happens, the guarantee doesn't hold. A time limit makes the result depend on hardware speed, so time-limited searches are excluded.
- **No hidden caches that change answers.** The engine may hold things in memory that don't change what an answer is, such as loaded model weights. Anything that would change the answer, such as a search tree from an earlier request, is passed in explicitly (see [search-tree passing](upgrades.md#search-tree-passing)).

## Language and libraries

- **Python only.** Another language may come in later where it measurably improves performance.
- **PyTorch** for the neural network.
- **One model per board size.** A model is trained for one `N` and refuses positions of any other size.

## Programming style

The codebase leans functional, but that's a direction, not a dogma. Prefer pure functions and immutable data where they come without hurdles. Where performance needs mutation, such as updating visit counts during a tree search, keep it local inside a function that is pure from the outside. Other paradigms are fine where they fit better.

## Layers

Each layer depends only on the layers above it:

1. **Rules:** positions, legal moves, pattern detection, results. No PyTorch.
2. **Encoding:** turns a position into network input and network output into move probabilities.
3. **Network:** the PyTorch model and loading its weights.
4. **Search:** Monte Carlo tree search guided by the network.
5. **CLI:** parses requests, calls the layers above, formats the answers.

Commands that need only the rules (such as `status`) must not import PyTorch, so they answer in milliseconds.

## Distribution

- **Package:** a Python package defined in `pyproject.toml` that exposes the `ox-zero` command. Development uses [uv](https://docs.astral.sh/uv/), whose lockfile (`uv.lock`) pins every dependency. Users install it with `uv tool install`.
- **Non-code content:** model weights and other data ship separately from the package, for example as release files, because they are large and change more often than the code. The engine reads weights from `--model PATH`, with a default location as a convenience.
- **Devices:** CPU, Apple GPU (MPS) and CUDA, chosen with `--device`, which auto-detects by default.
