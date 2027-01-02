# 0003: Is the CPU or the Apple GPU faster for training?

## Question

On which device does a network train faster, and does the answer change with the network's size? The next experiments train many networks on saved games, so the faster device decides how much they can test. Ticket: [#90](https://github.com/VladislavKorecky/ox-zero/issues/90).

## Hypotheses

1. **The GPU is at least twice as fast for large networks.** Wrong if its whole training step is less than twice as fast as the CPU's at 6×64 or at 10×128 (blocks × channels).
2. **Preparing batches holds the GPU back for small networks.** Wrong if preparation takes less than a quarter of the GPU's step at 4×16.
3. **Networks learn equally well on both.** Wrong if the GPU's policy loss or value loss on unseen games is higher than the CPU's at every seed, and by more than 2% on average. Tested at 4×16 only.

Which device wins at 4×16 and 4×32 is open.

## Method

Everything runs on a MacBook Air with an M3 (8 CPU cores, 8 GPU cores) and 8 GB of memory. It has no fan, so it slows itself down when it gets hot. It is plugged in, stays in one place, has Low Power Mode off and does nothing else. The data is origin's saved games, and the training settings are origin's: batches of 256, a learning rate of 0.001 and a weight decay of 0.0001.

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

The CPU uses PyTorch's default of 4 threads. Each measurement runs for at least 10 seconds and at least 20 steps, after a warm-up that isn't counted. It is repeated 3 times, with the devices taking turns so that heat doesn't favour one. The results give the median and the range.

Small experiments can also train several networks at once. So 4×16 and 4×32 are timed once more as four trainings side by side on each device, counting the steps of all four together. Each has one CPU thread, which on the GPU only prepares batches. Larger networks are left out because four of them may not fit in memory.

#### Heat

Later experiments train for hours, so the speed that counts is the one the computer keeps up when it is hot. Long runs at 4×16 measure it:

- **Which setups:** the faster device for one training, the faster device for four side by side, and any other of the four setups whose short measurement is within 30% of the best of its kind.
- **How long:** 10 minutes each, one straight after another. There is no cooling down in between, because only the hot speed matters.
- **What counts:** the speed over the last 2 minutes. If it is still falling by then, the results say so.

The 4×16 measurements and the long runs come first, so the larger networks are timed on a computer that is already hot.

The chip's temperature and macOS's thermal pressure level are logged throughout, the temperature with [macmon](https://github.com/vladkens/macmon). A chart shows them above the training speed over the same time. The temperature explains a slowdown, but the speed decides.

### Learning

A 4×16 network trains for 1,500 steps, about one generation of origin, on generations 91–100. It is then scored on generation 101, which it has not seen: policy loss and value loss, in evaluation mode. This is done with 3 seeds on each device. A seed fixes the starting weights and the batches, so both devices get the same ones. The results list every seed. If a loss is more than 2% higher on the GPU on average but not at every seed, three more seeds are trained on each device and the average of all six decides.

### Runtime

About 60 to 80 minutes: 20 for the short measurements, 20 to 40 for the long runs and up to 20 for learning. Three more seeds would add up to 20. That is more than the usual hour, because a shorter run may not reach the hot speed.

### How the result is used

Later experiments with origin's block and batches of 256 use the fastest setup at their network size, judged at 4×16 by the last 2 minutes of the long runs. An experiment that trains one network uses the device that is faster for one training. An experiment that trains many uses whichever setup gives the most steps per second in total. A different block or batch size needs a short timing of its own first. The learning check is repeated before the GPU trains a network larger than 4×32 or one with a different block. If hypothesis 3 is wrong, training stays on the CPU until the difference is explained.

### What the method can't show

- The times hold for this computer and this version of PyTorch.
- Three seeds of a short training would show a broken calculation, but not a small difference that builds up over a long run.
- Other batch sizes and blocks may favour the other device.
- Long runs are made only at 4×16. Heat may slow larger networks differently.
- Nothing here measures self-play, which evaluates positions one at a time.
