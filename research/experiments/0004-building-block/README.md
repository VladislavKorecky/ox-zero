# 0004: Which building block suits the network best?

## Question

Is there a better building block for the network than origin's? Origin's block is AlphaZero's: two 3×3 convolutions with batch norm and ReLU, and a second ReLU after the shortcut is added. The learning rate (#77) and the network's size (#78) are tuned for one block, so the block comes first. Ticket: [#85](https://github.com/VladislavKorecky/ox-zero/issues/85).

## Hypotheses

"Better" is defined under [Comparing](#comparing).

1. **Another activation is better than ReLU.** Wrong if none of the three is better at 4×16 (blocks × channels).
2. **Global pooling is better than none,** because long games are decided by the whole board. Wrong if it isn't better at 4×16.
3. **Activation before the convolution helps deeper networks more.** Wrong if its gain at 8×32 isn't larger than at 4×16.
4. **The gains add up.** Wrong if a combination's gain differs from the sum of its parts' gains by more than two standard errors.

## Method

### What is compared

| Part | Origin | Alternatives |
|---|---|---|
| Activation, in the whole network | ReLU | leaky ReLU (slope 0.01), Swish, Mish |
| Order | activation after each convolution and after the shortcut is added | batch norm and activation before each convolution, and once more after the last block |
| Global pooling | none | in every second block |

Global pooling takes each channel's mean and maximum over the board after the block's first convolution. A linear layer turns them into one number per channel, which is added to that channel on every cell.

The variants live in this folder. If one wins, adding it to the engine is a change of its own.

### Training

- **Data:** origin's generations 96–100, about 120,000 positions.
- **Length:** 7,500 steps with batches of 256, so each position is drawn 16 times on average, as in origin. The last 1,500 steps use a tenth of the learning rate, as origin did late in its run.
- **Score:** policy loss plus value loss on generations 101–105, which no network trains on. That sum is what training minimises. Both losses are also reported separately.
- **Device:** the Apple GPU, four trainings side by side at 4×16 and one at a time at 8×32 ([0003](../0003-training-device/README.md)).

Each variant first trains once at each of three learning rates: 0.0003, 0.001 and 0.003. If the best is the lowest or highest, one more rate is tried beyond it, a factor of three away. The best rate then trains four new seeds, and only those count in the comparison. A seed fixes the batches, so all variants see the same ones.

### Comparing

Variants are compared seed by seed. One is **better** than another if its score is lower at all four seeds and the mean difference is more than two standard errors.

### Part 1: one change at a time, at 4×16

1. **Learning check.** 0003 asks for one before the GPU trains a new block. Three networks cover every new piece: each new activation together with the other order and global pooling. Each trains for 1,500 steps with three seeds on the CPU and the GPU, judged by 0003's rule. If one fails, the experiment stops until the cause is found.
2. **Speed.** For each variant: training steps per second on the GPU, and positions per second on one CPU thread, one position at a time, as self-play evaluates them today.
3. **Six variants:** origin's block, the three activations, the other order, and global pooling.

### Part 2: combinations, at 4×16

The best of the three new activations, the other order and global pooling are each switched on or off. That makes eight combinations, of which part 1 has already trained four. All eight count even if a change didn't help alone, because it may help in company.

If the gains add up, the best combination is the winner. If they don't, the parts that affect each other are measured again in the presence of the winner's other parts.

### Part 3: a deeper network, at 8×32

Small networks can mislead, above all about the order, which is meant for deep ones. So three blocks are trained with four seeds each, at their best learning rates from 4×16:

- origin's block
- the winner of part 2
- the winner with the order swapped

The learning check is first repeated at this size with the winner.

### Runtime

| Part | Estimate |
|---|---|
| 1 | 75 minutes |
| 2 | 40 minutes |
| 3 | 85 minutes |

About 3 hours and 20 minutes in total, based on 0003's speeds for origin's block. Slower blocks take longer, and so do extra learning rates and a repeated measurement in part 2. It is much longer than the usual hour because every comparison needs its own learning rate and several seeds, or chance would pick the winner. The parts are separate runs, so the computer is free between them, and part 2 or 3 can be changed or dropped after seeing the one before.

### How the result is used

The winner of part 3 becomes the block for #77 and #78. If none is better than origin's block at 8×32, origin's stays. If the winner evaluates positions more than 20% slower than origin's on the CPU, the loss alone can't say whether it pays off, and the choice waits for matches at equal time (#67).

### What the method can't show

- A lower loss on saved games usually means a stronger engine, but only matches prove it.
- The games come from origin's own block, and a network in a real run creates its own.
- The best learning rate at 8×32 may differ from the one at 4×16, and not equally for each block.
- Four seeds miss small differences.
- Pooling in every block, and bottleneck blocks, aren't tested.
