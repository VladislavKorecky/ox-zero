# Design

What the engine is and why: the decisions that implementation follows.

- [Engine architecture](architecture.md): what the engine is on the inside, its stateless contract, and how it is distributed.
- [CLI](cli.md): the `ox-zero` command: subcommands, flags, position and move formats, output and error codes.
- [TUI](tui.md): the terminal analysis board: its boundary with the engine, how to start it, the state it holds, how it runs engine processes, its layout and controls.
- [Match runner](match-runner.md): playing two engine builds against each other: openings, statistics and match records.
