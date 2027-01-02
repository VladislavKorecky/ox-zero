# 0003: Is the CPU or the Apple GPU faster for training?

## Question

On which device does a network train faster, and does the answer change with the network's size? The next experiments train many networks on saved games, so the faster device decides how much they can test. Ticket: [#90](https://github.com/VladislavKorecky/ox-zero/issues/90).

## Hypotheses

1. **The GPU is at least twice as fast for large networks.** Wrong if its whole training step is less than twice as fast as the CPU's at 6×64 or at 10×128 (blocks × channels).
2. **Preparing batches holds the GPU back for small networks.** Wrong if preparation takes less than a quarter of the GPU's step at 4×16.
3. **Networks learn equally well on both.** Wrong if the losses on unseen games differ between the devices by more than they differ between seeds.

Which device wins at 4×16 and 4×32 is open.

## Method

Everything runs on an Apple M3 with 8 GB of memory and nothing else to do. The data is origin's saved games, and the training settings are origin's: batches of 256, a learning rate of 0.001 and a weight decay of 0.0001.

### Speed

| Network | Why |
|---|---|
| 4×16 | the size planned for small tests |
| 4×32 | origin |
| 6×64 | a medium step up |
| 10×128 | a large network |

Each network is timed on both devices in two ways:

- **Whole step:** the trainer's own `train` function, unchanged.
- **Network only:** the same calculation on one batch that is already prepared. The difference between the two is the cost of preparing batches.

The CPU uses PyTorch's default of 4 threads. Each measurement runs for about 10 seconds after a warm-up that isn't counted. It is repeated 3 times, with the devices taking turns so that a warming computer doesn't favour one. The results give the median and the range.

Small experiments can also train several networks at once. So 4×16 and 4×32 are timed once more as four trainings side by side, each on one CPU thread, counting the steps of all four together. Larger networks are left out because four of them may not fit in memory.

### Learning

A 4×16 network trains for 1,500 steps, about one generation of origin, on generations 91–100. It is then scored on generation 101, which it has not seen: policy loss and value loss, in evaluation mode. This is done with 3 seeds on each device. A seed fixes the starting weights and the batches, so both devices get the same ones.

### Runtime

About 45 minutes at most: half an hour for speed and a quarter for learning.

### How the result is used

Each later experiment trains on the device, or the four trainings side by side, that gives the most steps per second at its network size. If hypothesis 3 is wrong, training stays on the CPU until the difference is explained.

### What the method can't show

- The times hold for this computer and this version of PyTorch.
- Three seeds of a short training would show a broken calculation, but not a small difference that builds up over a long run.
- Nothing here measures self-play, which evaluates positions one at a time.
