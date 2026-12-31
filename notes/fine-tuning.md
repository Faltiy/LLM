# Pre-training and fine-tuning

A chatbot is usually trained in two stages:

- **Pre-training** starts from random weights and learns to continue text, any text, from a huge corpus.
- **Fine-tuning** starts from the pre-trained weights and learns from a much smaller set of examples, chosen to show the behaviour we want.

The model and the loss stay the same. What changes is the data, the weights we start from, and one new token that means "stop here".

## Side by side

| | Pre-training | Fine-tuning |
| --- | --- | --- |
| Starts from | random weights | the saved pre-trained weights |
| Data | as much text as possible | chosen prompt and completion pairs |
| In our project | *The Wizard of Oz*, then OpenWebText ([#54](https://github.com/Faltiy/LLM/issues/54)) | a small set of pairs ([#62](https://github.com/Faltiy/LLM/issues/62)) |
| One example | `block_size` characters cut from anywhere in the text | one prompt and its completion |
| Lengths | input and target are always the same length | prompt and completion can each be any length |
| Learns | spelling, grammar, style, some facts | to answer the prompt, and to stop |
| End token | our training doesn't use one | needed after every completion |
| Learning rate | larger | usually smaller, so the model keeps what it has learned |

## A pre-training pair

Cut `block_size + 1` characters out of the text. The input is all but the last one, and the target is all but the first one. With `block_size = 8` and the text `Dorothy l`:

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input `x` | `D` | `o` | `r` | `o` | `t` | `h` | `y` | space |
| Target `y` | `o` | `r` | `o` | `t` | `h` | `y` | space | `l` |

Both have length 8, and `y` is `x` shifted along by one. Every position counts towards the loss. Nobody has to write the answers, because the text is its own answer. That is why pre-training can use so much data.

A model trained this way only continues text. Given a question, it might write an answer, but it might just as well write another question. It also never decides that it has finished: `generate` stops only when it has made `max_new_tokens` characters.

## A fine-tuning pair

- **Prompt:** `Who is Toto?` and a line break, 13 characters
- **Completion:** `A dog.`, 6 characters, followed by the end token

The two have different lengths, so the completion can't be the target for the prompt position by position. Instead, join them into one sequence, with the end token (written `<end>` here) last:

```text
Who is Toto?⏎A dog.<end>
```

That is 13 + 6 + 1 = 20 tokens. Shift it by one as before, which gives an input and a target of 19 tokens each. So the input and target still match in length; it is the prompt and the completion that don't.

| Position | 0 | 1 | … | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input `x` | `W` | `h` | … | `?` | `⏎` | `A` | space | `d` | `o` | `g` | `.` |
| Target `y` | `h` | `o` | … | `⏎` | `A` | space | `d` | `o` | `g` | `.` | `<end>` |
| In the loss | no | no | … | no | yes | yes | yes | yes | yes | yes | yes |

**Leaving the prompt out of the loss.** We want the model to learn to write the answer, not the question, so the targets inside the prompt are usually ignored. `F.cross_entropy` skips any target equal to `-100`. The model still reads the prompt; it just isn't scored on it. The first scored position is the last character of the prompt, where the target is the first character of the completion.

**Batches.** Pairs have different lengths, but a tensor needs rows of equal length. Shorter rows are filled up at the end (padding), and the targets there are set to `-100` too. The end token can be used as the filler. The causal mask keeps the padding from affecting the real tokens, because they can't look ahead to it. If the filler is the end token, mask only the padding: the first `<end>` after the completion must still be scored, or the model never learns to stop.

Generating for several prompts at once is different. `generate` continues from the last position of each row, so the padding has to go at the *start* of the shorter rows (left-padding). The causal mask doesn't hide it there, so attention needs a second mask that leaves the padding out, and the positions should be counted from the first real token. Our `generate` does neither, so give it one prompt at a time, or prompts of equal length.

**Long pairs.** A pair still has to fit in the context: an input longer than `block_size` must be cut or left out.

## The end token

The end token is one extra entry in the vocabulary that stands for no character. During fine-tuning it follows every completion, so the model learns to give it a high probability once an answer is complete. The extra entry needs one more row in `token_embedding_table.weight` and `lm_head.weight`, and one more number in `lm_head.bias`, with the trained values copied into the rest. `generate` checks each token it samples and stops when it gets this one. `max_new_tokens` stays as a safety limit.

**Its id.** The video says `vocab_size + 1`, but ids start at 0. The book has 72 characters with ids 0 to 71, so the end token gets id 72, which is `vocab_size`. The embedding table and the last linear layer then each need `vocab_size + 1` = 73 rows of weights. The 72 old rows are copied from the pre-trained model, and only the new row starts out random.

## In PyTorch

Run this from the repo folder. It builds both pairs with the book's vocabulary.

```python
import torch
from torch.nn import functional as F

with open('wizard_of_oz.txt', 'r', encoding='utf-8') as f:
    chars = sorted(set(f.read()))

vocab_size = len(chars)
string_to_int = {ch: i for i, ch in enumerate(chars)}


def encode(s):
    return [string_to_int[c] for c in s]


# Pre-training: any stretch of text, shifted by one
tokens = torch.tensor(encode('Dorothy l'))
x, y = tokens[:-1], tokens[1:]
print(x.tolist())
print(y.tolist())

# Fine-tuning: prompt + completion + end token, shifted by one
end_token = vocab_size  # the first free id
prompt = encode('Who is Toto?\n')
completion = encode('A dog.') + [end_token]
tokens = torch.tensor(prompt + completion)
x, y = tokens[:-1], tokens[1:].clone()  # clone, so that editing y leaves x alone
y[:max(0, len(prompt) - 1)] = -100  # don't score the prompt; max() because [:-1] would mean "all but the last"
print(x.tolist())
print(y.tolist())

# Random scores stand in for a model with one extra row
logits = torch.randn(len(x), vocab_size + 1)
loss = F.cross_entropy(logits, y)
scored = y != -100
print(scored.sum().item(), 'of', len(y), 'positions scored')
print(torch.isclose(loss, F.cross_entropy(logits[scored], y[scored])).item())
```

It prints:

```text
[18, 55, 58, 55, 60, 48, 65, 1]
[55, 58, 55, 60, 48, 65, 1, 52]
[37, 48, 55, 1, 49, 59, 1, 34, 55, 60, 55, 14, 0, 15, 1, 44, 55, 47, 8]
[-100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, 15, 1, 44, 55, 47, 8, 72]
7 of 19 positions scored
True
```

## Further reading

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (Ouyang and others): fine-tuning GPT-3 on written examples, then on people's preferences
- [`F.cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) in the PyTorch documentation, for `ignore_index`
