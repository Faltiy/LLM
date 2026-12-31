# Finding models and data on Hugging Face

[Hugging Face](https://huggingface.co) is a site where people share trained models and datasets. Each one is a git repository with a page that describes it, so you can read about a dataset, look at its rows and check its licence before downloading anything.

The numbers in this note were read from the site on 30 December 2026.

## What is there

| Section | What it holds | How to search it |
| --- | --- | --- |
| [Models](https://huggingface.co/models) | About 3.4 million sets of trained weights | By [task](https://huggingface.co/tasks), such as text generation, translation or image classification. A GPT like ours is under [text generation](https://huggingface.co/models?pipeline_tag=text-generation). |
| [Datasets](https://huggingface.co/datasets) | About 1.2 million datasets | By task, size, format, language and licence |
| [Spaces](https://huggingface.co/spaces) | Small web apps, often demos of a model | By what the app does. Good for trying a model without installing it. |

Anyone can upload, so quality varies. Before using a dataset, check these on its page:

- **The card** (the README): where the text came from and who wrote it.
- **The licence:** what you may do with the data, and what you owe in return.
- **The size and format:** how much you will download, and what you need to read it.
- **The viewer:** the actual rows. A minute here shows problems that the card leaves out.

## Two datasets for pre-training and fine-tuning

[Pre-training and fine-tuning](fine-tuning.md) need different data: a lot of plain text for the first, and prompt and completion pairs for the second. The video shows OpenOrca as an example of the second.

| | [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) | [OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca) |
| --- | --- | --- |
| Used for | pre-training | fine-tuning |
| What it is | web pages that were linked from Reddit | questions with answers written by GPT-4 and GPT-3.5 |
| Rows | 8,013,769 pages | 4,233,923 pairs |
| Download | 24.2 GB | 4.1 GB |
| Format | Parquet, 80 files | Parquet, 2 files |
| Columns | `text` | `id`, `system_prompt`, `question`, `response` |
| Licence | CC0, for the packaging only: the authors say they don't own the text | MIT |

Parquet is a compressed table format. It isn't plain text, so it needs a library such as [`datasets`](https://huggingface.co/docs/datasets/) or pandas to read it. `datasets` can also [stream](https://huggingface.co/docs/datasets/stream) a dataset, which reads rows as you need them instead of downloading everything first.

This is the same corpus that [#49](https://github.com/Faltiy/LLM/issues/49) downloads, but in Parquet instead of the `.xz` files that the course's extraction script expects.

## A dataset for our fine-tuning

OpenOrca is a poor fit for [#62](https://github.com/Faltiy/LLM/issues/62). Half of its questions are longer than 418 characters, and half of its answers are longer than 313. One of our tokens is one character, and `gpt-v1.ipynb` has `block_size = 64`.

**Use [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) instead.** It is small, and people wrote it, not a model.

| | databricks-dolly-15k |
| --- | --- |
| What it is | instructions and answers written by Databricks employees |
| Rows | 15,011 pairs |
| Download | 13.1 MB |
| Format | JSON Lines: one JSON object per line, read with Python's own `json` |
| Columns | `instruction`, `context`, `response`, `category` |
| Licence | CC BY-SA 3.0: any use is allowed, including commercial, but you must give credit and share changed versions under the same licence |

One pair from it:

- **Prompt:** `Which is a species of fish? Tope or Rope`
- **Completion:** `Tope`

Some rows also have a `context`, a passage that the answer is based on. Those are long, so leave them out.

### How much of it fits

Two things limit which pairs we can use:

- **Length.** The prompt, a line break and the completion must fit in `block_size`. (The end token is only ever a target, so [it doesn't count](fine-tuning.md#a-fine-tuning-pair).)
- **Characters.** `encode` fails on a character that isn't in the vocabulary. *The Wizard of Oz* has curly quotes but no straight `'` or `"`, and no digits except 0, 1 and 9.

Run this from the repo folder to count what is left. It reads the file from the web and saves nothing. The long code in the address is one fixed version of the dataset (a commit), so the counts stay the same if the file is ever changed.

```python
import json
from urllib.request import urlopen

url = 'https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl'
with urlopen(url, timeout=60) as response:
    pairs = [json.loads(line) for line in response]
print(len(pairs), 'pairs')

with open('wizard_of_oz.txt', 'r', encoding='utf-8') as f:
    chars = set(f.read())

pairs = [p for p in pairs if not p['context']]
print(len(pairs), 'without a context')

for block_size in (64, 128, 256, 512):
    fits = [p for p in pairs if len(p['instruction']) + 1 + len(p['response']) <= block_size]
    known = [p for p in fits if set(p['instruction'] + p['response']) <= chars]
    print(f'block_size {block_size}: {len(fits)} fit, {len(known)} of them use only known characters')
```

It prints:

```text
15011 pairs
10544 without a context
block_size 64: 527 fit, 370 of them use only known characters
block_size 128: 2264 fit, 1640 of them use only known characters
block_size 256: 4688 fit, 3121 of them use only known characters
block_size 512: 7695 fit, 4596 of them use only known characters
```

So the context length matters most. At `block_size = 64` only 370 pairs are usable, which is very few to learn from. At 256 there are 3,121. Training on OpenWebText should help with the characters, because its vocabulary will be larger.

Real LLMs avoid most of this by splitting text into **subwords** instead of characters, usually with byte-pair encoding (BPE). One token then covers several characters, so the same `block_size` holds much more text, and a byte-level BPE has no unknown characters at all. [Issue #88](https://github.com/Faltiy/LLM/issues/88) is about trying it here.

Don't commit the data: this repo is public and [its rules](https://github.com/Faltiy/LLM/issues/98) keep datasets out of it. Let the fine-tuning code download it.

## Further reading

- [Hugging Face Hub documentation](https://huggingface.co/docs/hub/index)
- [The Dolly announcement](https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm) from Databricks
- [Orca](https://arxiv.org/abs/2306.02707) (Mukherjee and others): the paper that OpenOrca follows
