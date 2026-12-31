# The original transformer

The transformer comes from the 2017 paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762). It was built to translate, so it has two halves: an **encoder** that reads the source sentence and a **decoder** that writes the translation one token at a time. A GPT keeps only the decoder half, so this note covers the full design first. [The GPT note](gpt.md) covers what gets cut.

## The whole picture

This has the same boxes as figure 1 in the paper. Read it from the top down (the paper's figure runs from the bottom up). Dotted arrows are the residual connections.

```mermaid
flowchart TB
    subgraph inputs [" "]
        direction TB
        IN["Inputs"] --> IE["Input embedding"] --> IP(("+"))
        PE1["Positional encoding"] --> IP
    end

    subgraph enc ["Encoder layer, N times"]
        direction TB
        EA["Multi-head attention"] --> EN1["Add and norm"]
        EN1 --> EF["Feed-forward"] --> EN2["Add and norm"]
        EN1 -.-> EN2
    end

    subgraph outputs [" "]
        direction TB
        OUT["Outputs (shifted right)"] --> OE["Output embedding"] --> OP(("+"))
        PE2["Positional encoding"] --> OP
    end

    subgraph dec ["Decoder layer, N times"]
        direction TB
        DA["Masked multi-head attention"] --> DN1["Add and norm"]
        DN1 -->|queries| DC["Multi-head attention<br>(cross-attention)"] --> DN2["Add and norm"]
        DN1 -.-> DN2
        DN2 --> DF["Feed-forward"] --> DN3["Add and norm"]
        DN2 -.-> DN3
    end

    IP --> EA
    IP -.-> EN1
    OP --> DA
    OP -.-> DN1
    EN2 -->|keys and values| DC
    DN3 --> LIN["Linear"] --> SM["Softmax"] --> PROB["Output probabilities"]
```

The paper's base model has `N = 6` layers in each half, 512 features per token, 8 attention heads and 2,048 features in the middle of the feed-forward layer.

## Into the model

**Embeddings.** Each token looks up a learned vector, as in the bigram model. There the vector was the scores for the next character. Here it is a list of features that the layers go on to refine.

**Positional encodings.** Attention on its own has no sense of order: shuffle the tokens and each one still gets the same result. So a vector that depends only on the position is added to each embedding. The paper uses fixed sine and cosine waves of different wavelengths. It also tried learned positions and got nearly identical results. Our GPT uses learned ones, and [our test](runs.md#learned-against-sinusoidal-positions) found the same, once the waves were scaled down to the size of the embeddings.

**Outputs, shifted right.** The decoder's input is the translation itself, moved along by one place with a start token in front. At each position it sees the tokens before that position and has to predict the one that belongs there. It is the same idea as `x` and `y` in `get_batch`:

| Position | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Decoder sees | `<start>` | the | cat | sat |
| Should predict | the | cat | sat | `<end>` |

In training the whole correct translation is known, so all positions are done at once. When generating, the decoder's own output so far is fed back in, one token at a time.

## Inside the layers

| Layer | Its parts, in order |
| --- | --- |
| Encoder | multi-head attention, feed-forward |
| Decoder | *masked* multi-head attention, cross-attention, feed-forward |

Every part is followed by its own "add and norm".

**Multi-head attention** lets tokens gather information from each other. Several heads run side by side, each free to look for something different. [Issue #37](https://github.com/Faltiy/LLM/issues/37) covers how a head works. The three uses differ in what they may look at:

- **In the encoder**, every token sees the whole source sentence, before and after it.
- **Masked, in the decoder**, a token sees only itself and earlier tokens. Otherwise it could read the answer it is meant to predict.
- **Cross-attention**, in the decoder, is where the halves meet. The queries come from the decoder, and the keys and values come from the encoder's output. Each token being written can look at the whole source sentence.

**Feed-forward** works on each token separately: linear, ReLU, linear. The first linear layer makes the vector wider (4 times in the paper) and the second brings it back. Attention moves information between tokens, and this layer processes what each one gathered.

**N layers.** The layers have the same shape but their own weights, and each takes the previous one's output. The first encoder layer doesn't feed the first decoder layer: the encoder runs all the way through, and its *final* output goes to *every* decoder layer.

## Out of the model

1. **Linear** turns the decoder's last vector for each position into one score per token in the vocabulary.
2. **Softmax** turns the scores into probabilities.
3. **Sampling** picks the next token from them. This step isn't in the figure. Our `generate` picks at random according to the probabilities; the paper used beam search, which keeps the few best partial translations at each step.

## Residual connections: the "add"

Each part's input is added to its output, `x + f(x)`, so the part only has to learn what to *change* about `x`.

Deep networks need this because of how gradients travel. On the way back from the loss, the gradient is multiplied by something at every layer. If those factors are mostly below 1, little is left by the time it reaches the first layers, and they stop learning. The addition gives the gradient a second path that skips `f` and passes through unchanged.

This measures the gradient that reaches the first layer of a stack of small `tanh` layers:

```python
import torch
import torch.nn as nn


def first_layer_gradient(depth, residual):
    torch.manual_seed(0)
    layers = [nn.Sequential(nn.Linear(64, 64), nn.Tanh()) for _ in range(depth)]
    x = torch.randn(32, 64)
    for layer in layers:
        x = x + layer(x) if residual else layer(x)
    x.pow(2).mean().backward()
    return layers[0][0].weight.grad.norm().item()


for depth in [2, 10, 50]:
    plain = first_layer_gradient(depth, residual=False)
    skip = first_layer_gradient(depth, residual=True)
    print(f'{depth} layers: plain {plain:.1e}, residual {skip:.1e}')
```

| Layers | Plain | With residuals |
| --- | --- | --- |
| 2 | 0.051 | 0.50 |
| 10 | 0.00016 | 1.7 |
| 50 | 0.000000000000013 | 16 |

Without residuals, the first of 50 layers gets almost no signal. With them the signal survives, but it grows with depth, because every layer adds to the running total. Keeping that in check is the job of the "norm".

The idea comes from [image models](https://arxiv.org/abs/1512.03385), where making a plain network deeper past some point gave a *higher* error even on its own training data.

## LayerNorm: the "norm", and where it goes

LayerNorm rescales each token's features to mean 0 and standard deviation 1, then applies a learned scale and shift ([more in the normalisation note](normalization.md)). There are two places to put it:

| | Post-norm | Pre-norm |
| --- | --- | --- |
| Order | add, then normalise | normalise, then add |
| Code | `x = ln(x + f(x))` | `x = x + f(ln(x))` |
| Residual path | goes through a LayerNorm at every step | runs untouched from the first layer to the last |
| Used by | the paper, the video and our first GPT | the course's current code |

```mermaid
flowchart LR
    subgraph post ["Post-norm"]
        direction LR
        A1["x"] --> F1["f"] --> P1(("+")) --> L1["LayerNorm"] --> O1["out"]
        A1 -.-> P1
    end
    subgraph pre ["Pre-norm"]
        direction LR
        A2["x"] --> L2["LayerNorm"] --> F2["f"] --> P2(("+")) --> O2["out"]
        A2 -.-> P2
    end
```

Post-norm tends to be harder to train. [A 2020 paper](https://arxiv.org/abs/2002.04745) traced this to large gradients near the output at the start of training, which is why post-norm models need a warm-up: a learning rate that starts small and rises. Pre-norm models could do without it. Pre-norm also needs one extra LayerNorm after the last layer, because nothing else normalises the final sum.

The video says post-norm does better for small models like ours. [Our test](runs.md#post-norm-against-pre-norm) didn't show that: pre-norm learned faster, both reached about the same lowest validation loss, and pre-norm then overfitted sooner.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani and others): figure 1 is the diagram above
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (He and others), where residual connections come from
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (Xiong and others), on post-norm and pre-norm
