# Why a GPT is decoder-only

[The original transformer](transformer.md) has an encoder that reads one text and a decoder that writes another. A GPT keeps only the decoder, and drops the part of it that listened to the encoder. This note covers why that works, and exactly what we are going to build.

## Why one half is masked and the other isn't

The difference is what each half has at the moment it is used.

- **The encoder reads a finished text.** When translating, the whole source sentence is there before the first word is written. Looking ahead isn't cheating, and it helps: in "the bank of the river", the last word tells you what "bank" means. So its attention has no mask.
- **The decoder writes a text that doesn't exist yet.** Token 5 has to be chosen before token 6 is known. In training the whole answer is there, so its first attention needs a [causal mask](attention.md#4-the-causal-mask) to hide what comes later. Without it, the model could copy the next token instead of learning to predict it.

The decoder's second attention, cross-attention, has no causal mask. It looks at the encoder's output, which is the finished source sentence.

## Why the encoder can go

The encoder is there to read a *separate* input. Our task has no separate input: the model gets some text and continues it. The text so far is both what it reads and what it adds to, so one masked stack does both jobs.

Without an encoder, cross-attention has nothing to read its keys and values from, so it goes too.

A prompt works the same way. A chatbot doesn't need an encoder for your question: the question is just the start of the text, and the answer is the continuation.

What remains of a decoder layer is attention and a feed-forward layer. That is the same layout as an *encoder* layer. The only difference is the mask.

## What stays and what goes

| Part of the original transformer | In our GPT |
| --- | --- |
| Input embedding and encoder layers | Dropped |
| Cross-attention, and its add and norm | Dropped |
| Output embedding | Kept, as the token embedding |
| Positional encoding (sine and cosine) | Kept, but learned: the position embedding |
| Masked multi-head attention, add and norm | Kept |
| Feed-forward, add and norm | Kept |
| N layers | Kept: `n_layer = 4` blocks |
| Linear, then softmax | Kept |
| *(not in the original)* | Added: a final LayerNorm before the linear layer |

The final LayerNorm comes from later GPTs that use [pre-norm](transformer.md#layernorm-the-norm-and-where-it-goes), where nothing else normalises the last block's output. Our first version is post-norm, so each block already ends in a LayerNorm and the extra one [made no measurable difference](runs.md#with-and-without-the-final-layernorm) when we tested it. The video includes it, so we do too.

## The GPT we will build

The [video draws this](https://www.youtube.com/watch?v=UU1WVnMk4E8&t=12305s) too. The class that owns each box is in **bold**. Dotted arrows are the residual connections.

```mermaid
flowchart TB
    IDX["Token ids, (B, T)"] --> TOK["Token embedding<br><b>GPTLanguageModel</b>"]
    TOK --> ADD(("+"))
    POS["Position embedding<br><b>GPTLanguageModel</b>"] --> ADD

    subgraph block ["Block, n_layer times"]
        direction TB
        subgraph mha ["MultiHeadAttention"]
            direction TB
            H["Masked attention, n_head side by side<br><b>Head</b>"] --> PROJ["Join the heads, linear<br><b>MultiHeadAttention</b>"]
        end
        PROJ --> LN1["Add and norm<br><b>Block</b>"]
        LN1 --> FF["Linear, ReLU, linear<br><b>FeedForward</b>"]
        FF --> LN2["Add and norm<br><b>Block</b>"]
        LN1 -.-> LN2
    end

    ADD --> H
    ADD -.-> LN1
    LN2 --> LNF["Final LayerNorm<br><b>GPTLanguageModel</b>"]
    LNF --> HEAD["Linear (LM head)<br><b>GPTLanguageModel</b>"]
    HEAD --> SM["Softmax<br><b>GPTLanguageModel</b>"]
    SM --> OUT["Next-token probabilities"]
```

The same boxes, with the names the code will use and the shape that comes out of each. `B` is the batch size, `T` the number of tokens, and the sizes are the ones in `gpt-v1.ipynb` (`n_embd = 384`, `n_head = 4`).

| Box | Class | In the code | Output shape | Issue |
| --- | --- | --- | --- | --- |
| Token embedding | `GPTLanguageModel` | `token_embedding_table` | `(B, T, 384)` | [#40](https://github.com/Faltiy/LLM/issues/40) |
| Position embedding | `GPTLanguageModel` | `position_embedding_table` | `(T, 384)` | [#40](https://github.com/Faltiy/LLM/issues/40) |
| + | `GPTLanguageModel` | in `forward` | `(B, T, 384)` | [#41](https://github.com/Faltiy/LLM/issues/41) |
| Masked attention | `Head` | `key`, `query`, `value`, `tril` | `(B, T, 96)` per head | [#46](https://github.com/Faltiy/LLM/issues/46) |
| Join the heads, linear | `MultiHeadAttention` | `heads`, `proj` | `(B, T, 384)` | [#45](https://github.com/Faltiy/LLM/issues/45) |
| Add and norm, after attention | `Block` | `ln1(x + sa(x))` | `(B, T, 384)` | [#43](https://github.com/Faltiy/LLM/issues/43) |
| Linear, ReLU, linear | `FeedForward` | `ffwd` in `Block` | `(B, T, 384)` | [#44](https://github.com/Faltiy/LLM/issues/44) |
| Add and norm, after feed-forward | `Block` | `ln2(x + ffwd(x))` | `(B, T, 384)` | [#43](https://github.com/Faltiy/LLM/issues/43) |
| Final LayerNorm | `GPTLanguageModel` | `ln_f` | `(B, T, 384)` | [#40](https://github.com/Faltiy/LLM/issues/40) |
| Linear (LM head) | `GPTLanguageModel` | `lm_head` | `(B, T, vocab_size)` | [#40](https://github.com/Faltiy/LLM/issues/40) |
| Softmax | `GPTLanguageModel` | in `generate` | `(B, vocab_size)`, last token only | [#47](https://github.com/Faltiy/LLM/issues/47) |

Three details the diagram leaves out:

- **Softmax isn't a layer.** `forward` returns the raw scores. In training, `F.cross_entropy` applies softmax itself; `generate` applies it to the last position before picking a character.
- **Dropout** sits in three places: on the attention weights in `Head`, and at the end of `MultiHeadAttention` and `FeedForward`.
- **The context has a limit.** The position embedding has one row for each of `block_size` positions, so `generate` has to cut longer text down to its last `block_size` characters.

## The other choices

| Design | Example | Can look at | Suits |
| --- | --- | --- | --- |
| Encoder and decoder | the original transformer | the whole input, and the output so far | turning one text into another, such as translation |
| Encoder only | [BERT](https://arxiv.org/abs/1810.04805) | the whole text, both ways | understanding a text, such as sorting it into categories |
| Decoder only | GPT | the text so far | continuing a text |

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani and others), section 3.1 for the two halves and 3.2.3 for the three uses of attention
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (Radford and others), the first GPT: decoder only, with learned positions
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford and others), GPT-2: moves to pre-norm and adds the final LayerNorm
