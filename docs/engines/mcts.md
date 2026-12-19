# Pure MCTS

How `mcts-1` plays. It is the baseline the network engines are measured against, kept as simple as possible.

Pure Monte Carlo tree search, with no neural network. Each simulation:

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
