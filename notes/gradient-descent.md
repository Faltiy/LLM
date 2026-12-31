# Loss, gradient descent and the learning rate

Training is a loop: measure how wrong the model is, work out which way to nudge each weight to make it less wrong, and nudge. The loss is the measurement, the gradient is the direction, and the learning rate is the size of the nudge.

## Loss: how wrong the model is

The model gives every character in the vocabulary a probability of coming next. The loss looks at one of them, the probability `p` it gave to the character that really came next:

```
loss = -ln(p)
```

This is the negative log likelihood. It is 0 when the model was certain and right (`p = 1`), and it grows without limit as `p` gets close to 0, so being confidently wrong costs the most. The loss for a batch is the average over all its predictions. `F.cross_entropy` does all of this, starting from the raw scores.

A model that knows nothing gives every character the same chance:

| Vocabulary | Chance of each | Loss |
| --- | --- | --- |
| 80 characters (the course's example) | 1/80 | `-ln(1/80)` = 4.38 |
| 72 characters (our copy of the book) | 1/72 | `-ln(1/72)` = 4.28 |

That is the number to beat. A loss well above it before training is normal, because random weights make confident guesses about nothing. A loss still stuck there after training means the model has learned nothing.

It also works backwards: `e^-loss` is the model's typical probability for the right character. A loss of 2.5 is about 0.08, or 1 in 12, which is already much better than 1 in 72.

## Gradient descent: walk downhill

Imagine a graph with one weight along the bottom and the loss up the side. The curve has a low point, and training is the search for it. The model can't see the whole curve. It only knows the slope where it is standing, and that is enough:

- The curve slopes up to the right: move the weight left.
- The curve slopes down to the right: move the weight right.

Both cases are the same rule, step against the slope:

```
weight = weight - learning_rate * slope
```

The slope also sets the step size: steps are long where the curve is steep and shrink as it flattens out near the bottom.

A real model has many weights (5,184 in the bigram model) and one slope for each. All those slopes together are the gradient. `loss.backward()` works them out and `optimizer.step()` moves every weight at once. Each batch is a different sample of the book, so the slope is an estimate and the loss jitters on its way down.

## Learning rate: how big a step

Here is that rule on a curve simple enough to do by hand, `loss = w²`. Its slope is `2w` and its lowest point is at `w = 0`. All three runs start at `w = 4` and take 8 steps:

![Three runs of gradient descent on the same curve. With a learning rate of 0.01 the weight barely moves, with 0.3 it reaches the bottom, and with 1.05 it jumps from side to side and climbs.](images/learning-rate.svg)

| Learning rate | `w` after 1 step | `w` after 8 steps | What happens |
| --- | --- | --- | --- |
| 0.01 | 3.92 | 3.40 | Too small: heading the right way, but it will take forever |
| 0.3 | 1.60 | 0.003 | About right: at the bottom in a few steps |
| 1.05 | -4.40 | 8.57 | Too big: every step overshoots the bottom and lands higher up the other side |

These rates only suit this curve. For real models the useful values are much smaller, often between `1e-4` and `1e-2`, and the way to find one is to try a few and compare the losses:

- The loss falls steadily but very slowly: try a bigger rate.
- The loss jumps around, climbs or turns into `nan`: try a smaller one.

<details>
<summary>Code for the table</summary>

The chart comes from [images/learning_rate.py](images/learning_rate.py).

```python
for learning_rate in [0.01, 0.3, 1.05]:
    w = 4.0
    path = [w]
    for step in range(8):
        slope = 2 * w
        w = w - learning_rate * slope
        path.append(w)
    print(learning_rate, round(path[1], 2), round(path[-1], 3))
```

</details>

## Weight decay: keep the weights small

The "W" in AdamW stands for weight decay. On every step, besides following the gradient, the optimizer shrinks each weight by a small fraction of itself:

```
weight = weight - learning_rate * weight_decay * weight
```

A weight of 10 loses ten times as much as a weight of 1, so large weights are held back the most. A weight only stays large if the gradient keeps pushing it there, which means it keeps helping. That stops a few weights from dominating the prediction, and it makes it harder for the model to memorise the training text.

The pull is gentle. With PyTorch's defaults for `torch.optim.AdamW` (learning rate `1e-3`, weight decay `0.01`), one step takes away 1/100,000 of each weight.
