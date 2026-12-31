# From RNNs to transformers, and the course's three papers

Our GPT rests on one change made in 2017: read all the tokens at once instead of one after another. This note covers why that mattered, then sums up the three papers the course links to.

## Before transformers: one step after another

A recurrent neural network (RNN) reads text the way a person does, one token at a time. It keeps a list of numbers, the hidden state, as its memory. At each step it mixes the next token into that memory:

```mermaid
flowchart LR
    H0["h0"] --> S1["step 1"] --> S2["step 2"] --> S3["step 3"] --> S4["step 4"]
    A["Follow"] --> S1
    B["the"] --> S2
    C["yellow"] --> S3
    D["brick"] --> S4
```

Two problems come from that chain:

- **It can't be done in parallel.** Step 4 needs the result of step 3, which needs step 2. A GPU is fast because it does thousands of calculations at once, but here most of it waits for the previous step.
- **It forgets.** Whatever step 1 saw has to survive every later update of the same fixed-size memory. Training has the same problem in reverse: the gradient passes back through every step, and it tends to shrink to nothing or blow up on the way. LSTMs, a kind of RNN with gates that protect the memory, made this much better but kept the chain.

Attention was first added to RNNs [as an extra](https://arxiv.org/abs/1409.0473), so that a translator could look back at every word of the source sentence instead of relying on one summary of it. The transformer's step was to drop the RNN and keep the attention.

## What the transformer changed

In [self-attention](attention.md), every token looks at the others directly. Nothing has to be carried along a chain, and one matrix multiplication handles all the positions together. The paper's table 1 compares the two, for `n` tokens with `d` features each:

| | RNN layer | Self-attention layer |
| --- | --- | --- |
| Steps that must wait for each other | `O(n)` | `O(1)` |
| Steps for information to get from one end to the other | `O(n)` | `O(1)` |
| Total work | `O(n · d²)` | `O(n² · d)` |

The last row is the price. Twice the context means four times the attention work, which is one reason `block_size` can't grow freely. Attention also loses the word order that an RNN gets for free, so a transformer needs [position embeddings](gpt.md).

This times both on the same input:

```python
import statistics
import time

import torch
import torch.nn as nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'
B, C = 32, 384
rnn_layer = nn.RNN(C, C, batch_first=True).to(device)
qkv = nn.Linear(C, 3 * C).to(device)


def rnn(x):
    out, _ = rnn_layer(x)  # still one step after another inside: step t needs the result of step t - 1
    return out


def attention(x):
    q, k, v = qkv(x).chunk(3, dim=-1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)  # every position at once


def milliseconds(f, x):
    times = []
    for _ in range(25):
        start = time.perf_counter()
        f(x).sum().item()  # .item() waits for the GPU to finish
        times.append(time.perf_counter() - start)
    return statistics.median(times[5:]) * 1000  # the median, without the warm-up runs


with torch.no_grad():
    for T in [64, 256, 1024]:
        x = torch.randn(B, T, C, device=device)
        print(f'{T} tokens: RNN {milliseconds(rnn, x):.1f} ms, attention {milliseconds(attention, x):.1f} ms')
```

On an RTX 3070 Laptop GPU, with PyTorch 2.16:

| Tokens | RNN | Attention |
| --- | --- | --- |
| 64 | 5.8 ms | 0.5 ms |
| 256 | 20.7 ms | 2.5 ms |
| 1,024 | 58.6 ms | 13.5 ms |

Each number is the middle one of three runs of the script. Single runs differed by up to about two times, so read these as rough sizes.

The RNN's time grows with the number of steps. Attention does more arithmetic at 1,024 tokens and still finishes first, but its lead shrinks as the text gets longer, because its work grows with the square of the length. `nn.RNN` runs its loop over the steps in fast GPU code, so this gap comes from the waiting, not from a slow Python loop.

The parallelism helps in **training**, where the whole text is known and every position is predicted at once. When **generating**, a GPT still makes one token at a time, because each one depends on the last.

## The three papers

### Attention Is All You Need (2017)

[This paper](https://arxiv.org/abs/1706.03762), by Vaswani and others, introduced the transformer: an encoder and a decoder made of attention and feed-forward layers, with no recurrence at all. It was built for translation. It scored 28.4 BLEU (a measure of how closely a translation matches human ones) on a standard English-to-German test, more than 2 points above the best earlier result. Its large model trained in 3.5 days on 8 GPUs, a fraction of what earlier models cost. The core of our GPT comes from here: scaled dot-product attention, multiple heads, the causal mask, and residual connections with LayerNorm around each part. [The transformer note](transformer.md) goes through the design.

### A Survey of Large Language Models (2023, still updated)

[This survey](https://arxiv.org/abs/2303.18223), by Zhao and others, is a map of the field rather than a new method. It follows language modelling from counting which words follow which (our bigram model is a tiny relative), to neural networks such as RNNs, to pre-trained transformers, to *large* language models. A main theme is scale: bigger models trained on more data get steadily better, and some abilities seem to show up only past a certain size. It then covers four topics: pre-training, adapting a model with fine-tuning, using it through prompts, and measuring what it can do. It is long, so use it to look things up, such as which datasets and settings well-known models used.

### QLoRA: Efficient Finetuning of Quantized LLMs (2023)

[This paper](https://arxiv.org/abs/2305.14314), by Dettmers and others, makes [fine-tuning](fine-tuning.md) large models possible on one GPU. It joins two ideas. *Quantising* stores each pre-trained weight in 4 bits instead of 16. [*LoRA*](https://arxiv.org/abs/2106.09685) freezes those weights and trains small added matrices, called adapters, next to them. The weights of a 65-billion-weight model take about 130 GB at 16 bits but about 33 GB at 4 bits. Fine-tuning that model the regular 16-bit way needs more than 780 GB of GPU memory in all; QLoRA did it on a single 48 GB GPU, with results that matched 16-bit fine-tuning. The authors' chatbot, Guanaco, took 24 hours on one GPU and reached 99.3% of ChatGPT's score on one benchmark. They also warn that chatbot benchmarks of the time weren't reliable. Our model is small enough to fine-tune in full, so [issue #62](https://github.com/Faltiy/LLM/issues/62) doesn't need this. It would matter for fine-tuning a large downloaded model at home.

## How they fit the course

| Paper | Stage | In this project |
| --- | --- | --- |
| Attention Is All You Need | the architecture | `gpt-v1.ipynb` |
| A Survey of Large Language Models | the whole field | background for pre-training on OpenWebText |
| QLoRA | fine-tuning | beyond it: useful once a model is too big to fine-tune in full |

## Further reading

- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (Bahdanau and others), attention added to an RNN
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu and others), the method QLoRA builds on
