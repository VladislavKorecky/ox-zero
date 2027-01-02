# 0003: Is the CPU or the Apple GPU faster for training?

## Question

On which device does a network train faster, and does the answer change with the network's size? The next experiments train many networks on saved games, so the faster device decides how much they can test. Ticket: [#90](https://github.com/VladislavKorecky/ox-zero/issues/90).

## Hypotheses

1. **The GPU is at least twice as fast for large networks.** Wrong if its whole training step is less than twice as fast as the CPU's at 6×64 or at 10×128 (blocks × channels).
2. **Preparing batches holds the GPU back for small networks.** Wrong if preparation takes less than a quarter of the GPU's step at 4×16.
3. **Networks learn equally well on both.** Wrong if the GPU's policy loss or value loss on unseen games is higher than the CPU's at every seed, and by more than 2% on average. Tested at 4×16 only.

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

Short measurements don't show whether a device slows down once the computer is hot. So at 4×16, one training and four side by side also run for 3 minutes on each device, and the last minute is compared with the first.

### Learning

A 4×16 network trains for 1,500 steps, about one generation of origin, on generations 91–100. It is then scored on generation 101, which it has not seen: policy loss and value loss, in evaluation mode. This is done with 3 seeds on each device. A seed fixes the starting weights and the batches, so both devices get the same ones. The results list every seed. If a loss is more than 2% higher on the GPU on average but not at every seed, three more seeds are trained on each device and the average of all six decides.

### Runtime

About 50 minutes: half an hour for speed, of which 12 minutes are the long runs, and up to 20 minutes for learning. Three more seeds would add up to 20 minutes.

### How the result is used

Later experiments with origin's block and batches of 256 use the fastest setup at their network size, judged at 4×16 by the last minute of the long runs. An experiment that trains one network uses the device that is faster for one training. An experiment that trains many uses whichever setup gives the most steps per second in total. A different block or batch size needs a short timing of its own first. The learning check is repeated before the GPU trains a network larger than 4×32 or one with a different block. If hypothesis 3 is wrong, training stays on the CPU until the difference is explained.

### What the method can't show

- The times hold for this computer and this version of PyTorch.
- Three seeds of a short training would show a broken calculation, but not a small difference that builds up over a long run.
- Other batch sizes and blocks may favour the other device.
- The effect of heat is measured only at 4×16.
- Nothing here measures self-play, which evaluates positions one at a time.
