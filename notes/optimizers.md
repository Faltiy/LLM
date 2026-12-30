# Optimizers

After `loss.backward()`, every weight has a gradient: the direction that would raise the loss fastest. The optimizer decides how to change the weights with it when `optimizer.step()` runs. All five below step against the gradient. They differ in what they remember from earlier steps and in how they pick the step size.

## Which one to use

| Optimizer | What it adds | When to use it |
| --- | --- | --- |
| Gradient descent | nothing: the step is the learning rate times the gradient | Simple models, or as a baseline to compare against |
| Momentum | keeps moving in the recent average direction | Image models (CNNs), when there is time to tune the learning rate |
| RMSprop | a separate step size for every weight | When gradient sizes vary a lot between weights or over time, as in RNNs and reinforcement learning |
| Adam | momentum and RMSprop together | A good first choice for most networks when weight decay isn't needed |
| AdamW | Adam with weight decay done properly | Transformers, **including this project** |

## How each one works

**Gradient descent.** Every weight moves downhill by the learning rate times its gradient. Using the whole dataset for each step would be slow, so in practice the gradient comes from one random batch. That is *stochastic* gradient descent (SGD), and it makes the steps noisy. One learning rate has to suit every weight.

**Momentum.** The step follows a running average of the gradients instead of only the latest one. With the usual setting of 0.9, each update keeps 90% of the previous direction and mixes in 10% of the new gradient. Noise that points a different way each step cancels out, and directions that stay the same build up, like a ball rolling downhill.

PyTorch's `momentum=0.9` keeps 90% of the old direction but adds *all* of the new gradient, not 10%. When the gradient holds steady, its steps grow to 10 times the plain ones, so it usually needs a smaller learning rate than plain gradient descent.

**RMSprop.** It keeps a running average of each weight's *squared* gradient and divides the step by the square root of it. Weights with large gradients get their steps scaled down and weights with small gradients get them scaled up, so one learning rate can suit them all.

**Adam.** It keeps both averages: the direction from momentum and the scale from RMSprop. Both start at zero, so Adam also corrects them during the first steps, when they would otherwise be too small. The result is that each weight moves by roughly the learning rate at first, however large or small its gradient is.

**AdamW.** Weight decay shrinks every weight slightly on each step, so no weight grows large unless the data keeps pushing it there. In Adam, `weight_decay` is added to the gradient, which then gets divided by the RMSprop scale, so weights with large gradients are decayed less than intended. AdamW shrinks the weights directly, apart from the gradient (the W is for weight decay), so they all decay at the same rate.

## What this project uses

AdamW, for two reasons:

- The weights in a GPT get gradients of very different sizes. In the embedding table, for example, a row only gets a gradient when its character is in the batch, so rare characters get a gradient less often than common ones. A step size per weight copes with that better than a single one.
- Its weight decay works as intended, which helps against overfitting on a small text such as one book.

It is also the usual choice for training transformers, and the one the course uses.

## In PyTorch

```python
import torch

model = torch.nn.Linear(4, 4)  # any model

torch.optim.SGD(model.parameters(), lr=0.01)                 # gradient descent
torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)   # momentum
torch.optim.RMSprop(model.parameters(), lr=0.001)
torch.optim.Adam(model.parameters(), lr=0.001)               # no weight decay by default
torch.optim.AdamW(model.parameters(), lr=0.001)              # weight_decay=0.01 by default
```

The learning rates are only starting points. The best value depends on the model and the batch size.

## Not an optimizer: mean squared error

The video lists mean squared error (MSE) first among the optimizers, but it is a loss function. A loss function measures how wrong the predictions are; an optimizer changes the weights to make that number smaller. Every training loop needs one of each.

MSE averages the squared difference between the prediction and the target. It suits regression, where the answer is a number, such as a house price. Our model picks one character out of a fixed set, which is classification, so its loss is cross-entropy.

## Further reading

- [`torch.optim` documentation](https://docs.pytorch.org/docs/stable/optim.html)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (Kingma and Ba)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (Loshchilov and Hutter), the AdamW paper
