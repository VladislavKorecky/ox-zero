# 0003: Is the CPU or the Apple GPU faster for training?

## Question

On which device does a network train faster, and does the answer change with the network's size? The next experiments train many networks on saved games, so the faster device decides how much they can test. Ticket: [#90](https://github.com/VladislavKorecky/ox-zero/issues/90).

## Hypotheses

1. **The GPU is at least twice as fast for large networks.** Wrong if its whole training step is less than twice as fast as the CPU's at 6×64 or at 10×128 (blocks × channels).
2. **Preparing batches holds the GPU back for small networks.** Wrong if preparation takes less than a quarter of the GPU's step at 4×16.
3. **Networks learn equally well on both.** Wrong if, for the policy loss or the value loss on unseen games, the mean difference between the devices at the same seed is larger than the range of the CPU's three seeds. Tested at 4×16 only.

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
- **Network only:** the same step on one batch that is already prepared in the CPU's memory. It still copies the batch to the device and reads both losses back, as `train` does, so the clock can't stop before the GPU has finished. The difference between the two is the cost of preparing batches, without the copying.

The CPU uses PyTorch's default of 4 threads. Each measurement runs for at least 10 seconds and at least 20 steps, after a warm-up that isn't counted. It is repeated 3 times, with the devices taking turns so that a warming computer doesn't favour one. The results give the median and the range.

Small experiments can also train several networks at once. So 4×16 and 4×32 are timed once more as four trainings side by side on each device, counting the steps of all four together. Each has one CPU thread, which on the GPU only prepares batches. Larger networks are left out because four of them may not fit in memory.

Short measurements don't show whether a device slows down once the computer is hot. So the fastest setup of each device at 4×16 also runs for 5 minutes, and its last minute is compared with its first.

### Learning

A 4×16 network trains for 1,500 steps, about one generation of origin, on generations 91–100. It is then scored on generation 101, which it has not seen: policy loss and value loss, in evaluation mode. This is done with 3 seeds on each device. A seed fixes the starting weights and the batches, so both devices get the same ones.

### Runtime

About 50 minutes: half an hour for speed, of which 10 minutes are the long runs, and up to 20 minutes for learning.

### How the result is used

Later experiments with origin's block and batches of 256 use the setup that gives the most steps per second at their network size, judged at 4×16 by the last minute of the long runs. A different block or batch size needs a short timing of its own first. Before a network larger than 4×32 trains on the GPU, the learning check is repeated at its size. If hypothesis 3 is wrong, training stays on the CPU until the difference is explained.

### What the method can't show

- The times hold for this computer and this version of PyTorch.
- Three seeds of a short training would show a broken calculation, but not a small difference that builds up over a long run.
- Other batch sizes and blocks may favour the other device.
- The effect of heat is measured only at 4×16.
- Nothing here measures self-play, which evaluates positions one at a time.
