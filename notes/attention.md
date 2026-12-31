# Self-attention

Attention is how tokens share information. Before it, each token only knows about itself. After it, each token's vector also holds what it picked up from the tokens before it. The bigram model has nothing like this, which is why it only ever uses the current character.

"Self" means the tokens attend to other tokens in the same sequence. The whole calculation is one line from *Attention Is All You Need*, called scaled dot-product attention:

```
attention(Q, K, V) = softmax(Q @ Kᵀ / sqrt(d_k)) @ V
```

The rest of this note takes that line apart. The code for it will be the `Head` class ([issue #46](https://github.com/Faltiy/LLM/issues/46)).

## The steps

The input `x` has shape `(B, T, C)`: `B` sequences, `T` tokens in each, and `C` features per token (`n_embd`). `d_k` is the size of one head's vectors, called `head_size` in the code.

| Step | Code | Shape |
| --- | --- | --- |
| 1. Make a key, query and value for every token | `k, q, v = key(x), query(x), value(x)` | `(B, T, d_k)` each |
| 2. Score every token against every other | `q @ k.transpose(-2, -1)` | `(B, T, T)` |
| 3. Scale the scores | `* d_k ** -0.5` | `(B, T, T)` |
| 4. Hide the future | `masked_fill(tril == 0, float('-inf'))` | `(B, T, T)` |
| 5. Turn scores into weights | `softmax(dim=-1)` | `(B, T, T)` |
| 6. Weighted sum of the values | `weights @ v` | `(B, T, d_k)` |

### 1. Keys, queries and values

Each token produces three vectors:

- **Query:** what am I looking for?
- **Key:** what do I contain?
- **Value:** what do I pass on if you pay attention to me?

A search engine works in a similar way: your search is the query, the page titles are the keys, and the page contents are the values. The query is compared with the keys, but what you get back is the values.

Each is an `nn.Linear` of the same input `x`, with its own weights. Nobody tells the model what to look for. The three layers start out random, and training shapes them.

### 2. Scores

The score of token `i` looking at token `j` is the dot product of `i`'s query and `j`'s key. The more the two vectors point the same way, the higher the score. `q @ k.transpose(-2, -1)` works out every pair at once and gives a `T` by `T` grid: one row for each token that is looking, one column for each token being looked at.

### 3. Scaling by 1/sqrt(d_k)

A dot product adds up `d_k` products, so longer vectors give larger scores. If the numbers in `q` and `k` are independent with mean 0 and standard deviation 1, the scores have standard deviation `sqrt(d_k)`. Dividing by `sqrt(d_k)` brings it back to 1 for any head size.

This matters because of the softmax that comes next. It only looks at the differences between scores, so large scores make it put nearly everything on one token:

| Scores | After softmax |
| --- | --- |
| `[1, 2, 3]` | `[0.09, 0.24, 0.67]` |
| `[10, 20, 30]` | `[0.00, 0.00, 1.00]` |

With random vectors and 8 tokens to choose from, the largest weight comes out at:

| `d_k` | Std of the scores | Largest weight, not scaled | Largest weight, scaled |
| --- | --- | --- | --- |
| 4 | 2.0 | 0.53 | 0.34 |
| 96 (our head size) | 9.8 | 0.90 | 0.36 |
| 384 | 19.6 | 0.95 | 0.36 |

So without scaling, a head would start training already fixed on one token, chosen at random. Softmax is also almost flat out there, so the gradients are tiny and the head is slow to change its mind.

The video's analogy is a room where [everyone talks at once](https://www.youtube.com/watch?v=UU1WVnMk4E8&t=15583s). One way to read it: when they all shout, you only catch the loudest, and scaling turns the volume down so that you can listen to several people.

### 4. The causal mask

The model learns to predict the next token. In training the whole sequence is there at once, so without a mask a token could look at the answer. That would give a low loss and a model that can't generate, because at generation time the future doesn't exist yet.

`torch.tril` gives a grid with 1 on and below the diagonal and 0 above it. Wherever it is 0, the score becomes `-inf`:

```
tril           scores after the mask
1 0 0 0        s    -inf -inf -inf
1 1 0 0        s    s    -inf -inf
1 1 1 0        s    s    s    -inf
1 1 1 1        s    s    s    s
```

Each token can still see itself and everything before it.

### 5. Softmax

Softmax runs along each row (`dim=-1`), so every token's weights add up to 1. `e^-inf` is 0, so the hidden tokens get a weight of exactly 0. This is why the mask uses `-inf` and comes *before* the softmax: a score of 0 would still get some weight, and zeroing the weights afterwards would leave rows that don't add up to 1.

### 6. Weighted sum of the values

`weights @ v` gives each token a mix of the values it can see, in proportion to its weights. If a row is `[0.5, 0.5, 0, 0]`, that token's output is the average of the first two values.

## By hand: "my dog has fleas"

This is an [exercise from the video](https://www.youtube.com/watch?v=UU1WVnMk4E8&t=11874s). Read each row as "how much does this word care about each other word?" These are my own judgements, before any mask:

| Looking ↓ / looked at → | my | dog | has | fleas |
| --- | --- | --- | --- | --- |
| **my** | medium | high | low | low |
| **dog** | medium | medium | low | high |
| **has** | low | high | low | high |
| **fleas** | low | high | medium | medium |

- "my" needs to know what is owned: "dog".
- "dog" is described by what it has: "fleas".
- "has" joins the two nouns, so it cares about both.
- "fleas" needs to know who has them: "dog".

The grid isn't symmetric. "my" cares a lot about "dog", but "dog" cares less about "my". That is why each token needs a separate query and key.

Now use low = 0, medium = 1 and high = 2 as the scores (already scaled), hide the future, and apply softmax to each row:

| Looking ↓ / looked at → | my | dog | has | fleas |
| --- | --- | --- | --- | --- |
| **my** | 1.00 | 0 | 0 | 0 |
| **dog** | 0.50 | 0.50 | 0 | 0 |
| **has** | 0.11 | 0.79 | 0.11 | 0 |
| **fleas** | 0.07 | 0.53 | 0.20 | 0.20 |

For example, the "fleas" row is `e^0, e^2, e^1, e^1` = `1, 7.39, 2.72, 2.72`, each divided by their total, 13.83.

The mask removed three of the "high" scores. "my" can only look at itself, and "dog" can't see "fleas" yet. A GPT has to work this way: when it reads "my", nobody has written "dog".

Our model works on characters, so its real grid has a row for each character. Words just make the idea easier to see. The last section of [gpt-v1.ipynb](../gpt-v1.ipynb) draws the real grids from the trained model.

## Multiple heads

One head gives each token one set of weights, so one way of looking at the text. Multi-head attention runs several heads side by side. Think of several people reading the same book, each noticing something different: one follows the characters, another the places, another the grammar.

Every head has its own key, query and value layers. They start from different random weights, so they can learn to look for different things. Nothing assigns them a topic, and what a trained head looks for isn't always easy to name.

The heads split the features between them. With the planned `n_embd = 384` and `n_head = 4`:

1. Each head works with vectors of size `384 / 4 = 96` and returns `(B, T, 96)`.
2. The four results are joined end to end: `(B, T, 384)`.
3. One more linear layer mixes them, so that what one head found can be combined with what another found.

The result has the same shape as the input, so blocks can be stacked.

## In PyTorch

One head, without the dropout that `Head` will add:

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(0)
B, T, n_embd, head_size = 2, 8, 384, 96

key = nn.Linear(n_embd, head_size, bias=False)
query = nn.Linear(n_embd, head_size, bias=False)
value = nn.Linear(n_embd, head_size, bias=False)

def head(x):
    T = x.shape[1]
    k, q, v = key(x), query(x), value(x)                # (B, T, head_size) each
    scores = q @ k.transpose(-2, -1) * head_size ** -0.5  # (B, T, T)
    tril = torch.tril(torch.ones(T, T))
    scores = scores.masked_fill(tril == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)                 # each row adds up to 1
    return weights @ v, weights                         # (B, T, head_size), (B, T, T)

x = torch.randn(B, T, n_embd)
out, weights = head(x)
print(out.shape, weights.shape)

# The same answer as PyTorch's built-in version
builtin = F.scaled_dot_product_attention(query(x), key(x), value(x), is_causal=True)
print(torch.allclose(out, builtin, atol=1e-5))          # True

# No peeking: changing the tokens from position 5 on leaves positions 0 to 4 alone
changed = x.clone()
changed[:, 5:] = torch.randn(B, T - 5, n_embd)
out2, _ = head(changed)
print(torch.allclose(out[:, :5], out2[:, :5], atol=1e-6))  # True
print(torch.allclose(out[:, 5:], out2[:, 5:], atol=1e-6))  # False
```

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al.), sections 3.2.1 to 3.2.3
- [`F.scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) in the PyTorch documentation
- [Softmax and the other kinds of normalisation](normalization.md)
