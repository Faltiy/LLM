# Normalisation

"Normalising" means rescaling a list of numbers so it has some fixed property: a set range, a set length, a set average, or a set sum. The word alone doesn't say which. The video first uses it loosely for softmax and later for LayerNorm, and those two do different jobs:

- **Softmax** turns scores into probabilities.
- **LayerNorm** keeps the numbers inside the network at a steady scale, so that it trains well.

## The kinds, and where our model uses them

The GPT is in [model.py](../model.py) and the bigram model in [bigram.ipynb](../bigram.ipynb).

| Kind | What the result looks like | Where it appears in our model |
| --- | --- | --- |
| Min-max | smallest value is 0, largest is 1 | Nowhere |
| Z-score | mean 0, standard deviation 1 | Not by itself, but it is the first half of LayerNorm |
| Unit vector (L2) | the vector has length 1 | Nowhere |
| Batch norm | z-score of each feature, across the batch | Nowhere |
| Layer norm | z-score of each token's own features, then a learned scale and shift | Twice in every `Block` (with post-norm, our default, `ln1` comes after attention and `ln2` after the feed-forward layer; with pre-norm each comes before), and once after the last block (`ln_f`) |
| Softmax | all values above 0, adding up to 1 | The probabilities for the next character in `generate` (bigram and GPT), inside `F.cross_entropy` (bigram and GPT), and the attention weights in every `Head` |

## How each one works

The examples all use `x = [1, 2, 3, 4]`.

**Min-max.** `(x - min) / (max - min)` gives `[0, 0.33, 0.67, 1]`. It suits data with known limits, such as pixel values. One extreme value squashes all the others together.

**Z-score** (standardisation). `(x - mean) / std` gives `[-1.34, -0.45, 0.45, 1.34]`. The mean becomes 0 and the standard deviation 1. The values have no fixed range, and the shape of the distribution stays the same: it doesn't turn data into a bell curve.

**Unit vector (L2).** `x / length`, where the length is `sqrt(1² + 2² + 3² + 4²)`, gives `[0.18, 0.37, 0.55, 0.73]`. It keeps the direction and drops the size. This is useful for comparing embeddings, because the dot product of two unit vectors is their cosine similarity.

**Batch norm.** A z-score for each feature, using the mean and standard deviation of that feature over the whole batch, followed by a learned scale and shift. It works well in image models. It suits language models less:

- Each example's result depends on what else is in the batch, and small batches give noisy averages.
- At generation time there may be only one sequence, so it has to use running averages saved during training. It behaves differently in `train()` and `eval()` mode.

**Layer norm.** The same calculation in the other direction: a z-score over the features of *one* token, followed by a learned scale and shift for each feature. It needs nothing from other tokens or other sequences, so it works for any batch size and any text length, and does the same thing in training and generation.

**Softmax.** `exp(x) / sum(exp(x))` gives `[0.03, 0.09, 0.24, 0.64]`. Every value is above 0 and they add up to 1, so they can be used as probabilities. Unlike the others it isn't a plain shift and rescale: the exponential widens the gaps, so the largest score takes most of the total. Only the differences between scores matter; adding 100 to all of them changes nothing.

## Batch norm and layer norm side by side

Inside the GPT, the data has shape `(B, T, C)`: `B` sequences, `T` tokens in each and `C` features per token (`n_embd`).

| | Averages over | Uses other sequences | Same in `train()` and `eval()` |
| --- | --- | --- | --- |
| Batch norm | `B` and `T`, separately for each feature | yes | no |
| Layer norm | `C`, separately for each token | no | yes |

PyTorch's `nn.BatchNorm1d` expects the features in the middle, `(B, C, T)`, so our data would need `x.transpose(1, 2)` first. `nn.LayerNorm` takes `(B, T, C)` as it is.

## In the GPT

**Softmax, for the output.** The last layer gives one score per character. `generate` applies softmax to them and samples from the result. The training code never calls softmax itself, because `F.cross_entropy` expects raw scores and applies it internally. Applying it first would do it twice and give the wrong loss.

**Softmax, for attention.** Each head scores how much a token should look at each earlier token. Softmax over each row turns the scores into weights that add up to 1, so the output is a weighted average of the values. Future tokens get a score of `-inf` first, which softmax turns into exactly 0.

**LayerNorm, in every block.** Each block adds the output of attention, and then of the feed-forward layer, to its input. Over many layers those sums can drift in size. LayerNorm brings them back to a steady scale. We follow the video and normalise *after* each addition (post-norm):

```python
x = self.ln1(x + self.sa(x))
x = self.ln2(x + self.ffwd(x))
```

The course's current code normalises before each layer instead (pre-norm). Setting `pre_norm = True` in `gpt-v1.ipynb` does the same, and [notes/runs.md](runs.md#post-norm-against-pre-norm) compares the two.

**LayerNorm, at the end.** `ln_f` normalises once more before the last linear layer turns the features into scores. With post-norm, the last block already ends in a LayerNorm, so this one adds little: [leaving it out](runs.md#with-and-without-the-final-layernorm) made no measurable difference. `final_norm = False` in `gpt-v1.ipynb` does that.

## In PyTorch

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

x = torch.tensor([1.0, 2.0, 3.0, 4.0])

print((x - x.min()) / (x.max() - x.min()))         # min-max
print((x - x.mean()) / x.std(correction=0))        # z-score
print(F.normalize(x, dim=0))                       # unit vector (L2)
print(F.softmax(x, dim=0))                         # softmax

tokens = torch.randn(2, 8, 384)                    # (B, T, C)
out = nn.LayerNorm(384)(tokens)                    # the scale starts at 1 and the shift at 0
print(out.shape)                                   # unchanged: (2, 8, 384)
print(out[0, 0].mean(), out[0, 0].std(correction=0))  # about 0 and 1 for every token
```

`correction=0` divides by `n`, as LayerNorm does. PyTorch's `std` divides by `n - 1` by default. LayerNorm also adds a tiny number (`eps=1e-5`) to the variance, so that it never divides by zero.

## Further reading

- [`nn.LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) and [`nn.BatchNorm1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) in the PyTorch documentation
- [Layer Normalization](https://arxiv.org/abs/1607.06450) (Ba, Kiros and Hinton)
- [Batch Normalization](https://arxiv.org/abs/1502.03167) (Ioffe and Szegedy)
