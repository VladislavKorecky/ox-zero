# AlphaZero

How the network engines play: AlphaZero's tree search guided by a policy-value network, in `src/ox_zero/ai/alphazero/`. No engine in the registry uses it yet.

## Encoding

The network sees a position from the side to move's perspective, which the game's [mark symmetry](https://github.com/VladislavKorecky/oxox-lib/blob/main/docs/game-model.md#game-properties) allows: three `N×N` planes, the mover's marks, the opponent's marks and a plane of ones. The convolutions pad the board with zeros, and the plane of ones lets them tell an empty cell from the edge. Marks never move, so no earlier positions are needed.

## Network

A residual tower: a 3×3 convolution, then residual blocks of two 3×3 convolutions with batch norm. Two heads read it:

- **Policy:** a 1×1 convolution and a fully connected layer give a logit for each of the `N²` cells. The search turns the legal moves' logits into priors with a softmax.
- **Value:** a 1×1 convolution, a fully connected hidden layer and a tanh give the position's value in `−1 … +1` for the side to move.

Its shape (board size, blocks, channels, the value head's width) belongs to an engine's registry entry. A weights file holds only the tensors, in [safetensors](https://huggingface.co/docs/safetensors) format, so loading one runs no code, and it loads only into the shape it was saved from. Networks run on the CPU.

## Search

Each simulation:

1. **Selects** a path from the root, at each node taking the child with the highest PUCT score, `Q + c·P·√N_parent / (1 + N_child)`. `Q` is the child's mean value for the player who moved into it, or 0 while unvisited, `P` its prior, and `c = 1.25`.
2. **Evaluates** the position it reaches. A finished game takes its exact value from the rules. An ongoing one is evaluated by the network, and a child is added for every legal move, with its prior. A child's position is only built when a simulation first reaches it, because most children are never visited.
3. **Backs up** the value along the path, flipping its sign at each level.

The first simulation evaluates the root itself. The snapshot reads the root:

- **Best move:** the most visited move, ties to the higher prior, then in flat-index order.
- **Evaluation:** the best move's `Q`, or the network's value of the root while no simulation has gone below it.
- **Probabilities:** each move's share of the visits below the root, or the root's priors while there are none.
- **Expected line of play:** the most visited move at each level, followed down the tree while its moves have visits.

## Root noise

For self-play, the search can mix Dirichlet noise into the root's priors, `P' = (1 − ε)·P + ε·η` with `η ~ Dir(α)`, drawn from the seed, so it also tries moves the network dismisses. Engines in the registry never use it, so without noise the seed changes nothing.
