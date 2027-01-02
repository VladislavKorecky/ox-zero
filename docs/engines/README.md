# Engines

What a named engine is, what its name promises, and how names come and go. How a request picks one is in [CLI](../cli.md#engines).

## Names

An engine is a player: an implementation with fixed settings, and once networks exist, fixed weights. It has a name and a generation, such as `mcts-1` or `large-2`, made of lowercase letters, digits and hyphens. The one exception is `origin`, the first network engine: its name is reserved for it alone, so a change to its play makes an engine with another name, never `origin-2`. The names are practical labels for telling engines apart at a glance, and they say nothing about strength: a small engine for older hardware can come after a large one, and both stay in play.

A build ships several engines, listed in its registry, `ENGINES` in `src/ox_zero/ai/registry.py`, and reported by [`info`](../cli.md#info).

| Engine | What it is |
|---|---|
| `mcts-1` | Pure Monte Carlo tree search with random rollouts and `c = √2` (see [pure MCTS](mcts.md)). |
| `origin` | The first network engine: [AlphaZero](alphazero.md)'s search with a 4-block, 32-channel network for 12×12 boards, generation 110 of the training run of the same name (see [training](../training.md)). |

## Weights

A network engine's registry entry holds its network's shape and the SHA-256 hash of its weights file, so the entry pins its play. The files are release assets of [ox-zero-weights](https://github.com/VladislavKorecky/ox-zero-weights): each file is named by its hash, `<hash>.safetensors`, in a release tagged `sha256-<hash>`. The tag carries the algorithm as a prefix because GitHub refuses a tag of 64 hex characters, which would look like a commit hash. The program downloads a file the first time an engine starts a search, checks its hash and keeps it in a cache shared by every build: `~/Library/Caches/ox-zero/weights` on macOS, `$XDG_CACHE_HOME/ox-zero/weights` or `~/.cache/ox-zero/weights` on Linux. The hash is the identity, so the hosting can move without changing any engine. A file that can't be downloaded, or doesn't match its hash, is a [`weights_unavailable`](../cli.md#errors) error.

A network engine plays only the board size its network was trained for. Any other size is an [`unsupported_board`](../cli.md#errors) error, raised before anything is downloaded.

## How engines play

- [AlphaZero](alphazero.md): the network engines' search, network and position encoding, which `origin` uses.
- [Pure MCTS](mcts.md): `mcts-1`, the baseline.

## A name pins play

**The same engine, position, seed and simulation count always give the same answer**, on the same hardware (see [reproducibility](../architecture.md#reproducibility)). So:

- A change that keeps every engine's play, such as a refactor, a CLI fix or a speedup that runs the same simulations faster, keeps every name.
- The rules come from oxox-lib, pinned to one exact version, because they are part of how every engine plays. Upgrading it is an ox-zero change like any other: if a fingerprint fails, the engines whose play changed get new names.
- A change that alters an engine's play makes a new engine with the next generation (`large-1` → `large-2`). The old one stays in the registry until it is retired, so the two can be played against each other.
- A search improvement that helps only some engines becomes a setting that only their entries turn on, so the others keep their play and their names.

## Fingerprints

Each engine has a fingerprint, `tests/fingerprints/<name>.json`: its answers to fixed positions, seeds and simulation counts, covering the opening, forced wins and small boards. A case on a board size the engine doesn't play, such as a small board for a network engine, records its `unsupported_board` refusal instead, so the fingerprint also pins which boards it refuses. A test replays every fingerprint and requires the same best move, line of play and visit counts, and an evaluation within 10⁻⁶, because processors round a network's arithmetic differently. So CI tells whether a change altered any engine's play.

A fingerprint is written once, when its engine is named:

```
uv run python tests/fingerprints/write.py large-2
```

The script refuses to overwrite one. **An existing fingerprint is never edited:** a failing fingerprint means a bug, or an engine whose play changed, which needs a new name. Every engine has a fingerprint and every fingerprint an engine; the test checks both.

## Retiring

Retiring an engine removes it from the registry, together with its fingerprint and any settings only it used. It stays playable from the last release that shipped it. A request that names it then fails, so retiring is a major version (see [releases](../development.md#releases)); retirements are batched into major releases to keep those rare.
