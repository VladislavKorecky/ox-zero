# ox-zero
An AlphaZero engine that learns to master OXOX through self-play.

## Docs
- [Game rules](docs/game-rules.md): the rules of OXOX.
- [Game model](docs/game-model.md): what kind of game OXOX is, how the engine represents it (coordinates, win detection, scoring), and what follows from the rules.
- [Engine architecture](docs/design/architecture.md): what the engine is on the inside, its stateless contract, and how it is distributed.
- [CLI](docs/design/cli.md): the `ox-zero` command: subcommands, flags, position and move formats, output and error codes.
- [Upgrades](docs/design/upgrades.md): designed but deferred options: search-tree passing, persistent mode, a faster inference runtime.
