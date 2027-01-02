# 0004: Which building block suits the network best?

## Question

Is there a better building block for the network than origin's? Origin's block is AlphaZero's: two 3×3 convolutions with batch norm and ReLU, and a second ReLU after the shortcut is added. The learning rate (#77) and the network's size (#78) are tuned for one block, so the block comes first. Ticket: [#85](https://github.com/VladislavKorecky/ox-zero/issues/85).

## Hypotheses

"Better" is defined under [Comparing](#comparing).

1. **Another activation is better than ReLU.** Wrong if none of the three is better at 4×16 (blocks × channels).
2. **Global pooling is better than none,** because long games are decided by the whole board. Wrong if it isn't better at 4×16.
3. **Activation before the convolution helps deeper networks more.** Tested on origin's block with only the order changed. Confirmed if the gain at 8×16 is larger than at 4×16 by more than 3.2 standard errors, wrong if it is smaller by as much, and undecided in between.
4. **Changes that help alone also help together.** Wrong if, of the eight combinations in part 2, another one is better than the one that holds exactly the changes that were better alone in part 1, and is better again when both are trained with four new seeds.

## Method

### What is compared

| Part | Origin | Alternatives |
|---|---|---|
| Activation, in the whole network | ReLU | leaky ReLU (slope 0.01), Swish, Mish |
| Order | activation after each convolution and after the shortcut is added | batch norm and activation before each convolution of a block, and once more after the last block; the network's first convolution then has neither of its own |
| Global pooling | none | in every second block (2, 4, …) |

Global pooling works on the output of the block's first convolution, before the batch norm and activation that follow it, in both orders. It takes each channel's mean and maximum over the board, and a linear layer turns them into one number per channel, which is added to that channel on every cell.

The variants live in this folder. If one wins, adding it to the engine is a change of its own.

### Training

- **Data:** origin's generations 96–100, about 120,000 positions.
- **Length:** 7,500 steps with batches of 256, so each position is drawn 16 times on average, as in origin. The last 1,500 steps use a tenth of the learning rate, as origin did late in its run.
- **Score:** policy loss plus value loss on generations 101–105, which no network trains on or is tuned on. That sum is what training minimises. Both losses are also reported separately.
- **Device:** the Apple GPU, four trainings side by side at 4×16 and one at a time at 8×16 ([0003](../0003-training-device/README.md)).

Each variant first trains with two seeds at each of three learning rates: 0.0003, 0.001 and 0.003. The rate with the lowest mean score on generation 106 is used. If that is the lowest or highest, one more rate is tried beyond it, a factor of three away. The chosen rate then trains four new seeds, and only those count in the comparison. A seed fixes the batches, so all variants see the same ones.

### Comparing

Variants are compared seed by seed. One is **better** than another if the mean difference between their scores is more than 3.2 standard errors, the 95% limit for four seeds. A variant that is no better still passes about one time in 40, so hypothesis 1, with its three chances, passes by luck about 7% of the time. Part 3 guards against that, because it trains the winner again at another size.

### Part 1: one change at a time, at 4×16

1. **Learning check.** 0003 asks for one before the GPU trains a new block. Three networks cover every new piece: each new activation together with the other order and global pooling. Each trains for 1,500 steps with three seeds on the CPU and the GPU, judged by 0003's rule. If one fails, the experiment stops until the cause is found. Later combinations are made of the same pieces, so they aren't checked again. The rule lets differences of up to 2% through, so the results show the gap between the devices next to the gains between blocks. A gain smaller than that gap may come from the GPU, and the results say so.
2. **Speed.** For each variant: training steps per second on the GPU, and positions per second on one CPU thread, one position at a time, as self-play evaluates them today.
3. **Six variants:** origin's block, the three activations, the other order, and global pooling.

### Part 2: combinations, at 4×16

The new activation with the lowest score, the other order and global pooling are each switched on or off. That makes eight combinations, of which part 1 has already trained four. All eight count even if a change didn't help alone, because it may help in company.

The winner is the simplest combination that the one with the lowest mean score isn't better than: the one with the fewest changes, and among equals the one that evaluates more positions per second on the CPU. So no change is kept that hasn't shown that it helps. The speed of the new combinations is measured as in part 1.

If hypothesis 4 holds, nothing more is measured. If it doesn't, the choice of activation from part 1 may not hold either. The other two new activations are then trained with the winner's order and pooling, and the winner is picked again by the same rule.

### Part 3: a deeper network, at 8×16

Small networks can mislead, above all about the order, which is meant for deep ones. Only the depth changes, so a different result can't come from the width. These blocks train with four seeds each, at their own best learning rates from 4×16:

- origin's block
- origin's block with the order changed, which settles hypothesis 3
- the winner of part 2, if it is neither of these
- the winner with the order changed, only if hypothesis 3 is confirmed and the winner has origin's order; if it was never trained at 4×16, it gets its search for a learning rate there first

Their speed is measured as in part 1. 8×16 is a smaller network than 4×32, so 0003 asks for no further learning check.

### Runtime

| Part | Estimate |
|---|---|
| 1 | 100 minutes |
| 2 | 55 minutes, and 35 more if hypothesis 4 fails its first test and everything is measured again |
| 3 | 40 minutes, and 15 more for a fourth block |

A little over 3 hours in total, based on 0003's speeds for origin's block. Slower blocks and extra learning rates take longer. It is much longer than the usual hour because every comparison needs its own learning rate and several seeds, or chance would pick the winner. The parts are separate runs, so the computer is free between them, and part 2 or 3 can be changed or dropped after seeing the one before.

### How the result is used

The block for #77 and #78 is chosen from part 3:

1. Only a block that is better than origin's at 8×16 can replace it. Otherwise origin's stays.
2. If several are better than origin's, the one with the lowest score is chosen, or the fastest on the CPU among those that it isn't better than.
3. If the chosen block evaluates positions more than 20% slower than origin's on the CPU, the loss alone can't say whether it pays off, and the choice waits for matches at equal time (#67).

### What the method can't show

- A lower loss on saved games usually means a stronger engine, but only matches prove it.
- The games come from origin's own block, and a network in a real run creates its own.
- The best learning rate at 8×16 may differ from the one at 4×16, and not equally for each block.
- Wider networks aren't tested. #78 and the combined run (#82) train larger ones.
- Four seeds miss small differences.
- Pooling in every block, and bottleneck blocks, aren't tested.
