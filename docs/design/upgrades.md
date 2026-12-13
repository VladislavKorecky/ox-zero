# Upgrades

Options that are designed but deliberately not built yet. Each one waits for a measured or stated need.

## Search-tree passing

Reusing the search tree from the previous move makes the engine stronger for the same budget, but caching it inside the engine would make answers depend on earlier requests. Instead, the tree becomes part of the input and output:

- `--tree-out PATH` writes the search tree to a file after the search. `--tree-in PATH` reads one before it.
- The answer stays a pure function of position, moves, tree, budget, seed and model, so reproducibility survives tree reuse.
- A tree is usually written for an earlier position than the one asked about next (before the engine's move and the opponent's reply). The engine finds the requested position among the tree's descendants and continues from that subtree. If the position isn't in the tree, the tree is ignored and the search starts fresh.
- The engine treats an incoming tree as untrusted. It checks that the tree is well-formed and rejects it otherwise. A tampered tree may weaken the answer, never crash the engine.
- Before writing, the engine prunes the tree to the subtree under the move it reports, since that's the only part a game that follows its advice can reuse. Unpruned trees take roughly 1–2 KB per expanded node.

## Persistent mode

Each single-shot call pays for starting Python, importing PyTorch and loading the model, an estimated 1.5–3 s. Persistent mode removes that cost for frontends that ask many questions:

- Bare `ox-zero` starts it. The process loads once, then reads one request per line from stdin, in the same syntax as a single-shot call without the program name (`analyse --position … --sims 800`), and writes each answer to stdout. Lines are split into arguments with shell quoting rules, so a position containing spaces must be quoted, and a request must fit on one line.
- Errors are reported per request and don't end the process. End of input ends it.
- Exit codes and stderr can't tell requests apart, so in persistent mode every response, errors included, goes to stdout, and an error carries its `code` string in place of the exit code. Every response ends with a final marker (the final-marked object in JSON, a terminator line in text), so the frontend knows when to send the next request.
- When stdin is an interactive terminal, the engine prints a one-line greeting to stderr, so a bare `ox-zero` typed by accident doesn't look frozen.

There is no background daemon that single-shot commands connect to. It would need sockets, stale-state recovery and version checks, and it would only help people typing commands by hand, who barely notice the startup cost.

## Faster inference runtime

Importing PyTorch is the largest part of the startup cost. The deployed engine could run exported models on a lighter runtime such as ONNX Runtime, while training stays in PyTorch.
